from __future__ import annotations

from typing import TYPE_CHECKING, List, NamedTuple, NoReturn, Set, Tuple, TypeAlias

import torch
from minisgl.core import Batch, Req
from minisgl.env import ENV
from minisgl.message import (
    AbortBackendMsg,
    BaseBackendMsg,
    BatchBackendMsg,
    DetokenizeMsg,
    ExitMsg,
    UserMsg,
)
from minisgl.utils import init_logger, load_tokenizer

from .cache import CacheManager
from .config import SchedulerConfig
from .decode import DecodeManager
from .io import SchedulerIOMixin
from .prefill import ChunkedReq, PrefillManager
from .table import TableManager

if TYPE_CHECKING:
    from minisgl.engine import BatchSamplingArgs, ForwardOutput


logger = init_logger(__name__)

# 定义了一个类型别名，Indice2D 表示一个包含两个 torch.Tensor 的 Tuple
Indice2D: TypeAlias = Tuple[torch.Tensor, torch.Tensor]

# For overlap scheduling, we also need to cache some other data to avoid IMA
class ForwardInput(NamedTuple):
    batch: Batch
    sample_args: BatchSamplingArgs
    input_tuple: Indice2D  # (token_mapping, positions)
    write_tuple: Indice2D  # (req_mapping, seq_lens or -1)


ForwardData: TypeAlias = "Tuple[ForwardInput, ForwardOutput]"


class Scheduler(SchedulerIOMixin):
    def __init__(self, config: SchedulerConfig):
        from minisgl.engine import Engine

        self.engine = Engine(config)

        # use another stream to overlap metadata processing with computation
        # stream 是 GPU 上的一条指令队列，同一条 stream 上的操作按顺序执行，不同 stream 上的操作可以并行
        self.device = self.engine.deivce

        # scheduler stream (H2D拷贝(inputs_ids 拷贝 GPU)，page 分配等轻量GPU操作) - 轻活，几十微秒
        self.stream = torch.cuda.Stream(device=self.device)  

        # engine stream: forward 大 kernel(attention/矩阵乘/采样) - 重活，几十毫秒               
        self.engine_stream_ctx = torch.cuda.stream(self.engine.stream)      # engine stream
        torch.cuda.set_stream(self.stream)

        # initialize other managers
        self.table_manager = TableManager(config.max_running_req, self.engine.page_table)
        self.cache_manager = CacheManager(
            self.engine.num_pages, config.page_size, self.engine.page_table, config.cache_type
        )
        self.decode_manager = DecodeManager(config.page_size)
        self.prefill_manager = PrefillManager(
            self.cache_manager, self.table_manager, self.decode_manager
        )

        # some alias for easy access
        self.finished_reqs: Set[Req] = set()
        self.tokenizer = load_tokenizer(config.model_path)
        self.eos_token_id = self.tokenizer.eos_token_id
        self.token_pool = self.table_manager.token_pool
        self.prefill_budget = config.max_extend_tokens
        # self.config = config

        # Initialize the I/O mixin
        super().__init__(config, self.engine.tp_cpu_group)

    def run_when_idle(self) -> None:
        """Called when the scheduler is idle to perform background tasks."""
        logger.info_rank0("Scheduler is idle, waiting for new reqs...")
        self.cache_manager.check_integrity()

    def overlap_loop(self, last_data: ForwardData | None) -> ForwardData | None:
        """
        The main loop of overlapping scheduling and execution.
        It will overlap the execution of current batch and processing of last batch's results,
        which can effectively hide CPU latency and improve GPU utilization.
        """
        blocking = not (
            last_data is not None  # don't block if we have a batch to be processed
            or self.prefill_manager.runnable
            or self.decode_manager.runnable
        )

        # ═══ 阶段 0：收消息 ═══
        for msg in self.receive_msg(blocking=blocking):
            self._process_one_msg(msg)
        # ↑ 纯 CPU（ZMQ recv + Python 处理），不涉及任何 stream

        # ═══ 阶段 1：CPU 组 batch ═══
        # ↑ 这里面混合了两种操作：
        #   - 纯 CPU：Python 循环遍历 pending_list、判断 budget、list.pop 分配槽位
        #   - GPU（scheduler stream）：H2D copy、page_table 写入、free_slots 切片
        #
        # 为什么 free_slots/page_table 操作是 GPU 操作？
        # 因为它们是 device='cuda' 的 tensor——KV cache 住在 GPU 显存上，
        # attention kernel 执行时要直接查 page_table 找物理地址，
        # 所以 page_table 必须在 GPU 上，对它的操作自然排进 stream。
        forward_input = self._schedule_next_batch()
        ongoing_data = None

        if forward_input is not None:
            # ═══ 阶段 2：launch forward（异步！CPU 不等 GPU） ═══
            with self.engine_stream_ctx:  # run the batch in the engine's stream
                self.engine.stream.wait_stream(self.stream)
                ongoing_data = (forward_input, self._forward(forward_input))
            # ← CPU 提交完 kernel 就立刻回来，不等 GPU 算完
            # ↑ _forward 里的 attention / 矩阵乘 / 采样全排在 engine stream
            #   CPU 只是"下单"，不等 GPU 算完就立刻返回（异步！）

        # ═══ 阶段 3：处理上一步的结果 ═══
        # ^^^^^^^^^ 注意！是 last_data，不是 ongoing_data
        # 此刻 GPU 正在算 ongoing_data 对应的 forward
        self._process_last_data(last_data)  # ← 是 last_data，不是 ongoing_data！
        # ↑ 主要是纯 CPU 操作（读 token 值、判结束、发回复）
        # 此刻 GPU 在后台跑 ongoing_data 的 forward，互不干扰

        return ongoing_data                 # 传给下一轮当 last_data

    # CPU 组完batch -> GPU 跑 forward -> CPU 干等 GPU 算完 -> 再处理结果
    def normal_loop(self) -> None:
        # 如果 prefill/decode 的队列都为空（说明没有任务任务），直接阻塞等待，接收 msg
        blocking = not (self.prefill_manager.runnable or self.decode_manager.runnable)

        for msg in self.receive_msg(blocking=blocking):
            self._process_one_msg(msg)                  # ① 收消息

        forward_input = self._schedule_next_batch()     # ② 组 batch
        ongoing_data = None
        if forward_input is not None:
            ongoing_data = (forward_input, self._forward(forward_input))

        self._process_last_data(ongoing_data)           # ④ 处理结果

    # 收消息 -> 组 Batch -> GPU forward -> 处理结果
    @torch.inference_mode()
    def run_forever(self) -> NoReturn:
        if ENV.DISABLE_OVERLAP_SCHEDULING:
            with self.engine_stream_ctx:
                # 等待scheduler stream 上的 copy 完成，才开始跑 forward
                # - 不是CPU 侧的阻塞，是 GPU 侧的依赖标记
                self.engine.stream.wait_stream(self.stream) 
                while True:
                    self.normal_loop()              # 简单模式：串行
        else:
            assert torch.cuda.current_stream() == self.stream
            data = None
            while True:
                data = self.overlap_loop(data)      # 默认模式：流水线

    def shutdown(self) -> None:
        torch.cuda.synchronize(self.device)
        self.sync_all_ranks()
        self.engine.shutdown()

    # eg: req_A: (chunkedReq，还没做完), req_B (正常 Req, 刚 prefill 完), req_C (正常 Req, decode中且本轮生成了 EOS)
    def _process_last_data(self, last_data: ForwardData | None) -> None:
        if last_data is None:
            return                                  # 第一轮冷启动，跳过

        batch, (_, next_tokens_cpu, copy_done) = last_data[0].batch, last_data[1]
        copy_done.synchronize()                     # 等 GPU → CPU 的 token 拷贝完成（上一帧的，几乎不等）

        reply: List[DetokenizeMsg] = []
        new_finished_reqs: Set[Req] = set()

        with self.cache_manager.lazy_free_region(): # 所有释放操作攒到最后一次性 cat
            for i, req in enumerate(batch.reqs):
                # ═══ req_A：ChunkedReq，跳过 ═══
                if isinstance(req, ChunkedReq):
                    continue                        # 还没 prefill 完，不采样，什么都不做

                # ═══ req_B 和 req_C 走到这里 ═══
                next_token = next_tokens_cpu[i]
                req.append_host(next_token.unsqueeze(0))   # 把新 token 追加到 req.input_ids

                next_token = int(next_token.item())
                finished = not req.can_decode
                if not req.sampling_params.ignore_eos:
                    finished |= next_token == self.eos_token_id

                reply.append(DetokenizeMsg(uid=req.uid, next_token=next_token, finished=finished))

                # NOTE: overlap scheduling may make the request freed twice, skip second free
                if finished and req not in self.finished_reqs:
                    # ═══ req_C：生成了 EOS，请求结束 ═══
                    self.decode_manager.remove_req(req)     # 从 running set 踢出
                    self._free_req_resources(req)
                    new_finished_reqs.add(req)
                    # → table_manager.free(req.table_idx)  # 归还行号
                    # → cache_manager.cache_req(req, finished=True)
                    # → KV 入 radix tree，unlock，释放尾部 page
                elif batch.is_prefill:  # for prefill, non-chunk req, cache the prefix
                    # ═══ req_B：刚 prefill 完，还要继续 decode ═══
                    # batch.is_prefill = 这个 batch 的 phase 是 "prefill"
                    # 能走到这里 = 没结束 + 不是 ChunkedReq（上面已经 continue 了）
                    # → 唯一可能：最后一轮 prefill 返回的正常 Req，刚完成了 prefill
                    self.cache_manager.cache_req(req, finished=False)
                    # → prompt 的 KV 入 radix tree 供后续请求复用
                    # → lock 新节点，防止被驱逐
                    #（decode batch 不会走到这里——decode 请求的 KV 在 prefill
                    # 完成时就入树了，decode 每步只追加 1 个 token，不需要重复入树）

        # with 退出：lazy_free_region 一次性 cat 所有延迟释放的 page
        self.finished_reqs = new_finished_reqs
        self.send_result(reply)                 # 把 token 送给 detokenizer → 用户看到文字

    def _process_one_msg(self, msg: BaseBackendMsg) -> None:
        if isinstance(msg, BatchBackendMsg):
            for msg in msg.data:
                self._process_one_msg(msg)
        elif isinstance(msg, ExitMsg):
            raise KeyboardInterrupt
        elif isinstance(msg, UserMsg):
            logger.debug_rank0("Received user msg: %s", msg)
            input_len, max_seq_len = len(msg.input_ids), self.engine.max_seq_len
            max_output_len = max_seq_len - input_len

            if max_output_len <= 0:
                return logger.warning_rank0(
                    f"Input sequence length {input_len} exceeds {max_seq_len}, "
                    f"request {msg.uid} is dropped."
                )
            if msg.sampling_params.max_tokens > max_output_len:
                msg.sampling_params.max_tokens = max_output_len
                logger.warning_rank0(
                    f"Adjust max_tokens to {max_output_len} for request {msg.uid}."
                )

            self.prefill_manager.add_one_req(msg)
        elif isinstance(msg, AbortBackendMsg):
            logger.debug_rank0("Aborting request %d", msg.uid)
            req_to_free = self.prefill_manager.abort_req(msg.uid)
            req_to_free = req_to_free or self.decode_manager.abort_req(msg.uid)
            if req_to_free is not None:
                self._free_req_resources(req_to_free)
        else: 
            logger.error(f"Unknown message type: {type(msg)}")
            raise NotImplementedError

    def _free_req_resources(self, req: Req) -> None:
        self.table_manager.free(req.table_idx)              # 请求结束后，释放行号
        self.cache_manager.cache_req(req, finished=True)    # 结束后，释放给它分配的 slot 物理空间

    def _prepare_batch(self, batch: Batch) -> ForwardInput:
        # decode 时，如果能走 Graph 模式，需要凑齐对齐的 batch 请求数
        self.engine.graph_runner.pad_batch(batch)

        self.cache_manager.allocate_paged(batch.reqs)

        batch.positions = _make_positions(batch, self.device)
        input_mapping = _make_input_tuple(batch, self.device)       # (token_mapping, positions)
        write_mapping = _make_write_tuple(batch, self.device)       # (req_mapping, seq_lens or -1)

        # batch.out_loc: 单步中每个 token 写入的 slot_id 
        batch.out_loc = self.engine.page_table[input_mapping]

        # Q.???
        self.engine.attn_backend.prepare_metadata(batch)

        return ForwardInput(
            batch=batch,
            sample_args=self.engine.sampler.prepare(batch),
            input_tuple=input_mapping,
            write_tuple=write_mapping,
        )

    def _schedule_next_batch(self) -> ForwardInput | None:
        # 一个 or 短路决定了优先级：prefill 先，decode 兜底 - 用户最敏感  TTFT
        # TODO: support other policies: e.g. DECODE first
        batch = (
            self.prefill_manager.schedule_next_batch(self.prefill_budget)
            or self.decode_manager.schedule_next_batch()
        )
        return self._prepare_batch(batch) if batch else None

    def _forward(self, forward_input: ForwardInput) -> ForwardOutput:
        batch, sample_args, input_mapping, output_mapping = forward_input
        batch.input_ids = self.token_pool[input_mapping]

        # GPU 计算 （黑盒）
        forward_output = self.engine.forward_batch(batch, sample_args)
        self.token_pool[output_mapping] = forward_output.next_tokens_gpu

        # 把请求送进 decode 集合，filter_reqs: 就是 prefill -> decode 的交接口
        # 踢掉已结束的，留下还能跑的
        self.decode_manager.filter_reqs(forward_input.batch.reqs)
        return forward_output

'''
  Batch
                           │
          ┌────────────────┼────────────────┐
          │                │                │
          ▼                ▼                ▼
     Req A              Req B              Req C
   table_idx=0        table_idx=1        table_idx=2
   cached_len=2       cached_len=0       ...
   device_len=5       device_len=3
   extend_len=3       extend_len=3
          │                │
          └────────────────┼────────────────┘
                           │
                           ▼
                 ┌───────────────────┐
                 │ ① _make_positions │
                 └───────────────────┘
                           │
        ┌──────────────────┴──────────────────┐
        │                                     │
        ▼                                     ▼
Req A: arange(2, 5)                    Req B: arange(0, 3)
        │                                     │
        ▼                                     ▼
      [2,3,4]                               [0,1,2]
        └─────────────────┬──────────────────┘
                          ▼
               batch.positions
                [2,3,4,0,1,2]
'''
def _make_positions(batch: Batch, device: torch.device) -> torch.Tensor:
    # prefill - req.extend_len >= 1, decode - req.extend_len == 1
    needed_size = sum(r.extend_len for r in batch.padded_reqs)
    # 创建数组 [?, ?, ..., ?]，包含 needed_size 个元素
    indices_host = torch.empty(needed_size, dtype=torch.int32, pin_memory=True)
    offset = 0
    for req in batch.padded_reqs:
        length = req.extend_len
        torch.arange(
            req.cached_len,
            req.device_len,
            dtype=torch.int32,
            out=indices_host[offset : offset + length],
        )
        offset += length
    # CPU 内存拷贝数据到 GPU 内存
    return indices_host.to(device, non_blocking=True)


'''
                batch.positions
                [2,3,4,0,1,2]
                          │
                          │
                          │
                          ▼
              ┌──────────────────────┐
              │ ② _make_input_tuple  │
              └──────────────────────┘
                          │
              生成一个等长数组
                          │
        mapping_host = [0,0,0,1,1,1]
        position     = [2,3,4,0,1,2]
                          │
                          ▼
              每个输入 Token 的坐标
                          │
          ┌───────────────┴───────────────┐
          │                               │
          ▼                               ▼
      (0,2)                           (1,0)
      (0,3)                           (1,1)
      (0,4)                           (1,2)
          │                               │
          └───────────────┬───────────────┘
                          ▼
                    page_table
                          │
                          │
        page_table[table_idx, position]
                          │
                          ▼
                    KV Cache
                    物理地址

'''
def _make_input_tuple(batch: Batch, device: torch.device) -> Indice2D:
    mapping_host = torch.empty(len(batch.positions), dtype=torch.int64, pin_memory=True)
    offset = 0
    for req in batch.padded_reqs:
        length = req.extend_len
        mapping_host[offset : offset + length].fill_(req.table_idx)
        offset += length
    # CPU 内存拷贝数据到 GPU 内存
    return mapping_host.to(device, non_blocking=True), batch.positions.to(torch.int64)


'''
                    Request 级别
                          │
                          ▼
                batch.reqs 中每个请求
                          │
        ┌─────────────────┴─────────────────┐
        │                                   │
        ▼                                   ▼
      Req A                               Req B
  table_idx = 0                       table_idx = 1
  can_decode=True                     can_decode=True
  device_len=5                        device_len=3
        │                                   │
        ▼                                   ▼
     write_pos=5                         write_pos=3
        └─────────────────┬─────────────────┘
                          ▼
                mapping = [0,1,...]
                write_pos = [5,3,...]
                          │
                          ▼
                Decode 阶段新 Token
                          │
                          ▼
              page_table[table_idx, device_len]
                          │
                          ▼
                    写入 KV Cache
'''
# pin_memory=True 的作用: 
# - 普通 : CPU Tensor - CUDA 拷贝-> GPU Tensor
# - Pinned memory, CPU Pinned Tensor - DMA --> GPU
# CPU Scheduler -- 构造 --> CPU Tensor -- H2D --> GPU Kernel
# 函数功能：把每个 Request 的 KV Cache 映射信息和 Decode KV 写入位置，从 CPU 侧整理成 GPU Kernel 可直接使用的两个向量。
def _make_write_tuple(batch: Batch, device: torch.device) -> Indice2D:
    mapping_list = [req.table_idx for req in batch.reqs]
    mapping_host = torch.tensor(mapping_list, dtype=torch.int64, pin_memory=True)

    # Q.??? 为什么非 Decode 请求写入 -1
    # 当前 Request 没有一个有效的 Decode KV Cache 写入位置。
    '''
    req.device_len = 10
    KV Cache:
    位置:  0   1   2   ...   9    10
           │   │   │        │     │
           ▼   ▼   ▼        ▼     ▼
           K   K   K        K    [新 K]
           V   V   V        V    [新 V]
                                   ▲
                                   │
                               write_pos = 10
    '''
    write_list = [(req.device_len if req.can_decode else -1) for req in batch.reqs]
    write_host = torch.tensor(write_list, dtype=torch.int64, pin_memory=True)

    # .to(device)：把 Tensor 拷贝到 GPU，即：（CPU Pinned Memory --- HOST -> DEVICE ---> GPU Tensor)
    return mapping_host.to(device, non_blocking=True), write_host.to(device, non_blocking=True)

'''
_make_input_tuple：准备计算内容（吃什么 token）
_make_positions：准备位置信息（token 在哪里）
_make_write_tuple：准备 KV Cache 信息（数据存哪里）

┌──────────────────────────────────────────────────────────────────────┐
│                         Scheduler (CPU)                              │
│                                                                      │
│                         Batch.reqs                                   │
│                                                                      │
│     Request A                         Request B                      │
│    (Prefill)                         (Decode)                        │
│                                                                      │
│ ┌─────────────────┐             ┌─────────────────┐                  │
│ │ tokens           │             │ tokens           │                │
│ │[101,205,300]     │             │[500,600,700,800] │                │
│ │                  │             │                  │                │
│ │extend_len=3      │             │device_len=4      │                │
│ │can_decode=False  │             │can_decode=True   │                │
│ │table_idx=10      │             │table_idx=20      │                │
│ └────────┬────────┘             └────────┬────────┘                  │
│          │                               │                           │
│          └───────────────┬───────────────┘                           │
│                          │                                           │
│                          ▼                                           │
│                                                                      │
│ ┌──────────────────────────────────────────────────────────────────┐ │
│ │                 _make_input_tuple()                              │ │
│ │                                                                  │ │
│ │  收集本次需要模型计算的 token                                      │ │
│ │                                                                  │ │
│ │  Prefill: [101,205,300]                                          │ │
│ │  Decode : [800]                                                  │ │
│ │                                                                  │ │
│ │  input_ids = [101,205,300,800]                                   │ │
│ └──────────────────────────┬───────────────────────────────────────┘ │
│                             │                                        │
│                             ▼                                        │
│                                                                      │
│ ┌──────────────────────────────────────────────────────────────────┐ │
│ │                 _make_positions()                                │ │
│ │                                                                  │ │
│ │  生成 RoPE / Position Embedding 使用的位置                        │ │
│ │                                                                  │ │
│ │  Request A:                                                      │ │
│ │      token: 101 205 300                                          │ │
│ │      pos :    0   1   2                                          │ │
│ │                                                                  │ │
│ │  Request B:                                                      │ │
│ │      token: 800                                                  │ │
│ │      pos :    4                                                  │ │
│ │                                                                  │ │
│ │  position_ids=[0,1,2,4]                                          │ │
│ └──────────────────────────┬───────────────────────────────────────┘ │
│                             │                                        │
│                             ▼                                        │
│                                                                      │
│ ┌──────────────────────────────────────────────────────────────────┐ │
│ │                 _make_write_tuple()                              │ │
│ │                                                                  │ │
│ │  生成 KV Cache 地址映射和写入位置                                  │ │
│ │                                                                  │ │
│ │  mapping:                                                        │ │
│ │     A.table_idx = 10                                             │ │
│ │     B.table_idx = 20                                             │ │
│ │                                                                  │ │
│ │     mapping=[10,20]                                              │ │
│ │                                                                  │ │
│ │  write:                                                          │ │
│ │     A.can_decode=False → -1                                      │ │
│ │     B.device_len=4     → 4                                       │ │
│ │                                                                  │ │
│ │     write=[-1,4]                                                 │ │
│ └──────────────────────────┬───────────────────────────────────────┘ │
│                             │                                        │
└─────────────────────────────┼────────────────────────────────────────┘
                              │
                              │ CPU Tensor
                              │ pin_memory=True
                              │ non_blocking=True
                              ▼
┌──────────────────────────────────────────────────────────────────────┐
│                              GPU                                     │
│                                                                      │
│  input_ids                position_ids             mapping/write     │
│                                                                      │
│ [101,205,300,800]         [0,1,2,4]                 [10,20]          │
│                                                     [-1,4]           │
│       │                       │                       │              │
│       ▼                       ▼                       ▼              │
│                                                                      │
│ ┌───────────┐        ┌──────────────┐        ┌──────────────────┐    │
│ │Embedding  │        │ RoPE         │        │ KV Cache Manager │    │
│ └─────┬─────┘        └──────┬───────┘        └────────┬─────────┘    │
│       │                     │                         │              │
│       └──────────────┬──────┘                         │              │
│                      ▼                                │              │
│                                                                      │
│                 Transformer Layer                                    │
│                      │                                               │
│                      ▼                                               │
│                 Attention Kernel                                     │
│                                                                      │
│             ┌────────┴────────┐                                      │
│             │                 │                                      │
│             ▼                 ▼                                      │
│       Read KV Cache      Write KV Cache                              │
│                                                                      │
│       table_idx          write_pos                                   │
│                                                                      │
│       A → Block 10       Prefill                                     │
│       B → Block 20       B 写 KV[4]                                  │
│                                                                      │
└──────────────────────────────────────────────────────────────────────┘
'''