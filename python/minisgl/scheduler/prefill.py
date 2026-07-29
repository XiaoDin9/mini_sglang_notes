from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Tuple

import torch
from minisgl.core import Batch, Req
from minisgl.utils import init_logger

from .utils import PendingReq

if TYPE_CHECKING:
    from minisgl.kvcache import BaseCacheHandle
    from minisgl.message import UserMsg

    from .cache import CacheManager
    from .decode import DecodeManager
    from .table import TableManager

logger = init_logger(__name__)

'''
ChunkedReq（"做了一半的工单"——只记录本轮 prefill 到哪了）
    ├── input_ids = prompt[:3048]        ← 截断到本轮做完的位置
    ├── cached_len = 1000                ← 从这里开始算 KV
    ├── table_idx                        ← 已分配的座位号
    └── cache_handle                     ← 已分配的 cache 资源
'''
class ChunkedReq(Req):
    def append_host(self, next_token: torch.Tensor) -> None:
        raise NotImplementedError("ChunkedReq should not be sampled")   # 不许采样！

    @property
    def can_decode(self) -> bool:
        return False  # avoid being added to decode manager, 不许进 decode 集合！


@dataclass
class PrefillAdder:
    token_budget: int               # 单步最大允许执行 prefill 的 token 数量
    reserved_size: int
    cache_manager: CacheManager
    table_manager: TableManager

    def _try_allocate_one(self, req: PendingReq) -> Tuple[BaseCacheHandle, int] | None:
        if self.table_manager.available_size == 0:    # 判断是否还有空闲的行，每个请求对应一个行号（判断是否超过最大允许的并发数）
            return None

        # TODO: consider host cache match case
        handle = self.cache_manager.match_req(req).cuda_handle
        cached_len = handle.cached_len                # 当前请求，白捡的 token 数（前缀命中的 token)

        # TODO: better estimate policy
        extend_len = req.input_len - cached_len         # prefill 阶段还需要计算的 token 数
        estimated_len = extend_len + req.output_len     # 当前 req 总共需要的 token slot 数

        # prefill 的请求 req 需要的 token slot 数 + 已经在做 decode 的所有请求需要的 token slot 数
        # prefill 不能把空间全吃了，必须给 decode 留够未来生成的余量（按最坏情况预留，宁可保守也不能让 decode 跑到一半没空间崩掉）
        if estimated_len + self.reserved_size > self.cache_manager.available_size:
            return None
        
        self.cache_manager.lock(handle)
        if estimated_len + self.reserved_size > self.cache_manager.available_size:
            return self.cache_manager.unlock(handle)

        # 每个当前 req 分配行号
        table_idx = self.table_manager.allocate()

        if cached_len > 0:  # NOTE: set the cached part
            device_ids = self.table_manager.token_pool[table_idx][:cached_len]      # 前缀命中的所有 tokens 要写入的内存空间
            page_entry = self.table_manager.page_table[table_idx][:cached_len]      # 前缀命中的 tokens 对应的 slot_id 需要写入的内存空间

            # 把缓存命中的所有 token 拷贝到 token_pool 的第 table_idx 行的 [:cached_len] 范围
            device_ids.copy_(req.input_ids[:cached_len].pin_memory(), non_blocking=True)
            # 把缓存命中的所有 slot id 拷贝到 page_table 的第 table_idx 行的 [:cached_len] 范围
            page_entry.copy_(handle.get_matched_indices())

        return handle, table_idx

    def _add_one_req(
        self,
        pending_req: PendingReq,
        cache_handle: BaseCacheHandle,
        table_idx: int,
        cached_len: int,
    ) -> Req:
        remain_len = pending_req.input_len - cached_len             # 这个请求还剩多少 Prompt 需要 Prefill。
        chunk_size = min(self.token_budget, remain_len)             # 本轮实际允许 Prefill 多少 Token。
        is_chunked = chunk_size < remain_len                        # 本轮是否无法一次 Prefill 完剩余 Prompt。
        CLS = ChunkedReq if is_chunked else Req         
        self.token_budget -= chunk_size                             # 整个调度批次还剩多少 Token 预算。

        # Notes: self.reserved_size = 所有做 decode 的哪些请求需要最大的 token slot 数 + 当前请求 req 做 prefill 需要的总的 token slot 数量
        self.reserved_size += remain_len + pending_req.output_len   # 为这个请求未来完整生命周期预估需要预留多少 KV Cache 空间。

        # 把本轮要计算的 token_ids 拷贝到 token_pool 的 table_idx 行的范围：[cached_len, cached_len + chunk_size]
        # NOTE: update the tokens ids only; new pages will be allocated in the scheduler
        _slice = slice(cached_len, cached_len + chunk_size)
        device_ids = self.table_manager.token_pool[table_idx, _slice]                      # 当前 req 做 prefill 的这些 token 需要写入的内存空间
        device_ids.copy_(pending_req.input_ids[_slice].pin_memory(), non_blocking=True)    # 拷贝 req 做 prefill 的这些 token 到内存空间中去

        return CLS(
            input_ids=pending_req.input_ids[: cached_len + chunk_size],  # 截断到本轮做完的位置
            table_idx=table_idx,                # 已分配的座位号
            cached_len=cached_len,              # 从这里开始算 k/v
            output_len=pending_req.output_len,
            uid=pending_req.uid,
            cache_handle=cache_handle,          # 已分配的 cache 资源
            sampling_params=pending_req.sampling_params,
        )

    def try_add_one(self, pending_req: PendingReq) -> Req | None:
        if self.token_budget <= 0:
            return None

        # 在 if 条件判断中，同时完成赋值和判断
        if chunked_req := pending_req.chunked_req:
            return self._add_one_req(
                pending_req=pending_req,
                cache_handle=chunked_req.cache_handle,
                table_idx=chunked_req.table_idx,
                cached_len=chunked_req.cached_len,
            )

        if resource := self._try_allocate_one(pending_req):
            cache_handle, table_idx = resource
            return self._add_one_req(
                pending_req=pending_req,
                cache_handle=cache_handle,
                table_idx=table_idx,
                cached_len=cache_handle.cached_len,
            )

        return None


@dataclass
class PrefillManager:
    cache_manager: CacheManager
    table_manager: TableManager
    decode_manager: DecodeManager
    pending_list: List[PendingReq] = field(default_factory=list)

    def add_one_req(self, req: UserMsg) -> None:
        self.pending_list.append(PendingReq(req.uid, req.input_ids, req.sampling_params))

    # 调度：挑选出一批 prefill 请求来进行执行
    def schedule_next_batch(self, prefill_budget: int) -> Batch | None:
        if len(self.pending_list) == 0:     # 判断有没有做 prefill 的请求
            return None

        # estimated offset due to in-flight decode
        # prefill_budget: 单步最大运行做 prefill 的 token 数量
        # self.decode_manager.inflight_tokens: 每次都要重新评估做 decode 的所有请求还需要的的最大 token 数量
        adder = PrefillAdder(
            token_budget=prefill_budget,
            reserved_size=self.decode_manager.inflight_tokens,
            # ↑ 先把 decode 未来要用的显存"扣掉"再给 prefill 分配
            # = sum(每个做 decode 请求还要生成多少 token) + 页对齐浪费
            # 防止 prefill 把显存吃光，decode 跑几步后没空间存新 KV
            cache_manager=self.cache_manager,
            table_manager=self.table_manager,
        )
        reqs: List[Req] = []
        chunked_list: List[PendingReq] = []

        # 从队头开始，逐个往 budget 里塞，塞不下就切一刀只做一部分，切完 budget 就停
        for pending_req in self.pending_list:               # 从队头逐个尝试
            if req := adder.try_add_one(pending_req):       # budget 够吗？显存够吗？
                pending_req.chunked_req = None
                if isinstance(req, ChunkedReq):             # 没做完 → 存书签，下轮继续
                    pending_req.chunked_req = req
                    chunked_list.append(pending_req)
                reqs.append(req)
            else:
                break  # We cannot add more requests        # 资源用完 → 后面的下轮再来
        
        if len(reqs) == 0:      # 判断当前调度的 prefill 请求数量是否为空
            return None

        # 重组队列：没做完的排前面（优先续传），没轮到的排后面
        self.pending_list = chunked_list + self.pending_list[len(reqs) :]
        return Batch(reqs=reqs, phase="prefill")

    def abort_req(self, uid: int) -> Req | None:
        for i, req in enumerate(self.pending_list):
            if req.uid == uid:
                self.pending_list.pop(i)
                return req.chunked_req
        return None

    @property
    def runnable(self) -> bool:
        return len(self.pending_list) > 0
