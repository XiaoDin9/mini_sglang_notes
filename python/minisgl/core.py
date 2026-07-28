from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Literal

import torch

if TYPE_CHECKING:
    from minisgl.attention import BaseAttnBackend, BaseAttnMetadata
    from minisgl.kvcache import BaseCacheHandle, BaseKVCachePool
    from minisgl.moe import BaseMoeBackend


# logits → ÷ temperature → softmax → top_k 截断 → top_p 截断 → 随机抽样 → next_token
@dataclass
class SamplingParams:
    temperature: float = 0.0    # 默认贪心, 控制 ”选择的随机性”
    top_k: int = -1             # -1 = 不截断, softmax 之后只保留概率最高的 k 个 token，其他全部排除
    top_p: float = 1.0          # 按概率从大到小排列 token，取前面累计概率刚超过 p 的那些 token
    ignore_eos: bool = False    # 是否忽略 EOS（End of Sequence）token
    max_tokens: int = 1024

    @property
    def is_greedy(self) -> bool:
        return (self.temperature <= 0.0 or self.top_k == 1) and self.top_p == 1.0


# Req 是单个请求在调度器中的核心表示
@dataclass(eq=False)
class Req:
    input_ids: torch.Tensor         # CPU tensor，prompt 的 token 序列
    table_idx: int                  # 在 page_table 里的行号（KV 存储的"门牌号"）
    cached_len: int                 # Radix Cache 前缀命中了多少（白捡的 KV）
    output_len: int                 # 最多还能生成多少 token（= max_tokens）
    uid: int                        # 唯一标识，和 HTTP 请求一一对应
    sampling_params: SamplingParams
    cache_handle: BaseCacheHandle   # Radix Cache 的句柄

    def __post_init__(self) -> None:
        assert self.input_ids.is_cpu

        # 当前序列总长度（初始 = prompt 长度）
        self.device_len = len(self.input_ids)
        # 生命周期内最大序列长度
        self.max_device_len = len(self.input_ids) + self.output_len
        assert 0 <= self.cached_len < self.device_len <= self.max_device_len

    @property
    def remain_len(self) -> int:
        return self.max_device_len - self.device_len

    @property
    def extend_len(self) -> int:
        return self.device_len - self.cached_len

    def complete_one(self) -> None:
        self.cached_len = self.device_len       # "刚算完的 KV 确认入账"
        self.device_len += 1                    # "序列又长了一个"

    def append_host(self, next_token: torch.Tensor) -> None:
        self.input_ids = torch.cat([self.input_ids, next_token])

    # 当 remain_len 减到 0，表示请求结束
    @property
    def can_decode(self) -> bool:
        return self.remain_len > 0

    def __repr__(self) -> str:
        return (
            f"{type(self)}(table_idx={self.table_idx}, "
            f"cached_len={self.cached_len}, device_len={self.device_len}, "
            f"max_device_len={self.max_device_len})"
        )


# Batch 是一次 forward pass 的输入打包。phase 字段区分 prefill 和 decode 两种计算模式
@dataclass
class Batch:
    reqs: List[Req]                                         # 这一批里有哪些请求
    phase: Literal["prefill", "decode"]                     # 这批是做 prefill 还是 decode
    # these fields should be set by scheduler
    input_ids: torch.Tensor = field(init=False)             # 所有请求的 token 拼接在一起
    positions: torch.Tensor = field(init=False)             # 每个 token 的位置编码
    out_loc: torch.Tensor = field(init=False)               # KV 写到 cache 的哪些 slot
    padded_reqs: List[Req] = field(init=False)              # CUDA Graph 补齐用（CUDA Graph 时,真实请求 + 占位请求）
    # this field should be set by attention backend
    attn_metadata: BaseAttnMetadata = field(init=False)     # 由 attention backend 填充

    @property
    def is_prefill(self) -> bool:
        return self.phase == "prefill"

    @property
    def is_decode(self) -> bool:
        return self.phase == "decode"

    @property
    def size(self) -> int:
        return len(self.reqs)

    @property
    def padded_size(self) -> int:
        return len(self.padded_reqs)


@dataclass
class Context:
    page_size: int                                          # 页大小（KV cache 管理的最小单位）
    # NOTE: this table always treat page_size = 1
    page_table: torch.Tensor = field(init=False)            # 虚拟→物理页映射表
    attn_backend: BaseAttnBackend = field(init=False)       # attention 计算后端（FA2/FlashInfer/TRT-LLM）
    moe_backend: BaseMoeBackend = field(init=False)
    kv_cache: BaseKVCachePool = field(init=False)           # KV cache 物理内存池
    _batch: Batch | None = field(default=None, init=False)  # 当前正在算的 batch

    @property
    def batch(self) -> Batch:
        assert self._batch is not None, "No active batch in context"
        return self._batch

    @contextmanager
    def forward_batch(self, batch: Batch):
        assert self._batch is None, "Nested forward_batch is not allowed"
        try:
            self._batch = batch     # 进入with时，把 batch 写上白板
            yield                   # 我暂停，调用方你去干活吧 （model.forward() 在这里执行）
        finally:
            self._batch = None      # 退出with时: 不管成功还是出错，擦干净白板

# 全局变量
_GLOBAL_CTX: Context | None = None


def set_global_ctx(ctx: Context):
    global _GLOBAL_CTX
    assert _GLOBAL_CTX is None, "Global context is already set"
    _GLOBAL_CTX = ctx


def get_global_ctx() -> Context:
    assert _GLOBAL_CTX is not None, "Global context is not set"
    return _GLOBAL_CTX
