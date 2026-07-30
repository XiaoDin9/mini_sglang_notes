from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, List, Tuple

import torch
from minisgl.core import Req
from minisgl.kvcache import BaseCacheHandle, MatchResult, create_prefix_cache
from minisgl.utils import div_ceil

if TYPE_CHECKING:
    from .utils import PendingReq

'''
    * page_table 的形状: [num_requests, max_tokens]
'''
class CacheManager:
    def __init__(self, num_pages: int, page_size: int, page_table: torch.Tensor, type: str):
        # The `_free_slots` follows a page-aligned manner. For example, if page_size = 2,
        # the `_free_slots` may look like [0, 2, 4, 6, ...], and each slot represents a page.
        device = page_table.device

        # self.free_slots: 包含 num_pages 个值，每个值表示每个页起始 slot_id (存 “页起始地址” 而不是 “页号”)
        self.free_slots = torch.arange(num_pages, dtype=torch.int32, device=device) * page_size
        self.prefix_cache = create_prefix_cache(device=device, type=type)       # radix tree
        self.device = device
        self.num_pages = num_pages
        self.page_table = page_table
        self.page_size = page_size

    # 计算当前 req 前缀命中的 token 数量
    def match_req(self, req: PendingReq) -> MatchResult:
        input_len = req.input_len
        assert input_len > 0, "Input length must be greater than 0."
        return self.prefix_cache.match_prefix(req.input_ids[: input_len - 1])

    # 物理总可用量 = 完全空闲的 slot + prefix cache 里可驱逐的节点。
    # 两部分都能拿来给新请求用——空闲的直接用，可驱逐的需要时驱逐后再用。
    @property
    def available_size(self) -> int:
        return self.prefix_cache.size_info.evictable_size + len(self.free_slots) * self.page_size

    def lock(self, handle: BaseCacheHandle) -> None:
        self.prefix_cache.lock_handle(handle, unlock=False)

    def unlock(self, handle: BaseCacheHandle) -> None:
        self.prefix_cache.lock_handle(handle, unlock=True)

    '''
    关键思路 ~ 攒一批统一操作 (减少 GPU 的交互次数)
    * 先遍历所有请求算总共要多少 page -> 一次性从 free_slots 切走 -> 一次性写入 page_table 
    '''
    def allocate_paged(self, reqs: List[Req]) -> None:
        # 第一步：算需要多少新 page
        needed_pages = 0
        allocation_info: List[Tuple[int, int, int]] = []    # （req.table_idx, first_page, last_page）

        for req in reqs:
            first_page = div_ceil(req.cached_len, self.page_size)
            last_page = div_ceil(req.device_len, self.page_size)
            if last_page > first_page:
                needed_pages += last_page - first_page
                allocation_info.append((req.table_idx, first_page, last_page))

        if needed_pages > 0:
            allocated = self._page_to_token(self._allocate(needed_pages))
            _write_page_table(self.page_table, allocated, allocation_info, self.page_size)

    # lock 防止“正在用的 KV 被驱逐
    # unlock 节点变成 "可驱逐但不立即释放",留给后续请求 ”白捡“ 复用，只有显存真不够时 evict 才动手回收
    def cache_req(self, req: Req, *, finished: bool) -> None:
        # ==================================== valid cache region ====================================
        # [0, req.cached_len)                       This part is valid for attention kernel read/write.
        # [0, old_handle.cached_len)                This part is in the prefix cache before prefill.
        # [old_handle.cached_len, req.cached_len)   This part is allocated by cache manager for this request.
        # ================================== allocated cache region ==================================
        # [old_handle.cached_len, cached_len)       This part was not in the prefix cache when prefill,
        #                                           but later cached by other requests.
        #                                           We must free them to avoid memory leak.
        # [cached_len, new_handle.cached_len)       This part is newly inserted into the prefix cache.
        # [new_handle.cached_len, req.cached_len)   This part is tailing part that can not inserted into the prefix cache.
        #                                           We should free it if the request has finished.
        # 取出这个请求的 token 序列和对应的物理地址
        insert_ids = req.input_ids[: req.cached_len]                        # [10, 20, 30, 40, 50]
        page_indices = self.page_table[req.table_idx, : req.cached_len]     # [s0, s1, s2, s3, s4]
        old_handle = req.cache_handle

        # 插入 radix tree：树会记住"这串 token 对应这些物理地址"
        cached_len, new_handle = self.prefix_cache.insert_prefix(insert_ids, page_indices)
        
        # 释放旧保护（match_req 时锁住的前 2 个 token 的节点）
        # unlock until all operations on handle is done
        self.unlock(old_handle)
        # this part is already in the prefix cache, free it
        self._free(page_indices[old_handle.cached_len : cached_len])

        if finished:  # this tail part should be freed
            # 请求彻底结束：尾巴（decode 生成的部分）也释放
            self._free(page_indices[new_handle.cached_len :])
        else:  # keep the tail part, update the handle
            # prefill 完成但还要 decode：锁住新节点，防止被驱逐
            req.cache_handle = new_handle
            self.lock(new_handle)

    def check_integrity(self) -> None:
        self.prefix_cache.check_integrity()
        cache_pages = self.prefix_cache.size_info.total_size // self.page_size
        if len(self.free_slots) + cache_pages != self.num_pages:
            raise RuntimeError(
                "CacheManager integrity check failed:"
                f" free_pages({len(self.free_slots)}) +"
                f" cache_pages({cache_pages}) != num_pages({self.num_pages})"
            )
        if self.page_size > 1:
            assert torch.all(self.free_slots % self.page_size == 0)

    @contextmanager
    def lazy_free_region(self):
        def lazy_free(indices: torch.Tensor) -> None:
            lazy_free_list.append(indices[:: self.page_size])   # [start,end,step]

        # ① 在实例上塞一个"假的 _free"，遮住类上的"真 _free"
        lazy_free_list: List[torch.Tensor] = []
        try:
            self._free = lazy_free
            yield           # ② with 块内的代码执行
        finally:
            del self._free  # ③ 删掉实例上的假 _free
            self.free_slots = torch.cat([self.free_slots] + lazy_free_list) # ④ 一次性合并

    # 分配 needed_pgaes 个 page, 返回每一页的起始地址 (slot_id)
    def _allocate(self, needed_pages: int) -> torch.Tensor:
        if needed_pages > (free_pages := len(self.free_slots)):
            # free_slots 不够！向 prefix_cache 要
            # 驱逐一些 "没人在用但还占着空间" 的缓存节点，把它们的 page 回收到 free_slots
            # ref_count = 0 的节点 - 没有任何请求正在使用它的kv, 只是留着“以防后续请求能复用相同的前缀”，
            #    真正空间紧张时，这些“预留”就得让路。
            evicted = self.prefix_cache.evict((needed_pages - free_pages) * self.page_size)
            self.free_slots = torch.cat([self.free_slots, evicted[:: self.page_size]])
            assert len(self.free_slots) >= needed_pages, "Eviction did not free enough space."
        
        # 现在够了，取前 needed_pages 个
        allocated = self.free_slots[:needed_pages]
        self.free_slots = self.free_slots[needed_pages:]
        return allocated

    # 释放 page
    def _free(self, indices: torch.Tensor) -> None:
        if len(indices) > 0:
            # 真的释放：立刻 cat 到 free_slots（GPU 操作)
            # indices[start:end:step] 切片操作， eg: [0 1 2 3 4 5 6 7 8 9] => [0, 2, 4, 6, 8]
            self.free_slots = torch.cat([self.free_slots, indices[:: self.page_size]])

    # 把 pages 展开成 token 级地址 slot, eg: pages: [0, 2, 4] 每个 + offset [0, 1] -> [0, 1, 2, 3, 4, 5]
    def _page_to_token(self, pages: torch.Tensor) -> torch.Tensor:
        if self.page_size == 1:
            return pages
        
        # [X * page_size] -> [X * page_size, ..., X * page_size + page_size - 1]
        offsets = torch.arange(self.page_size, device=self.device, dtype=torch.int32)
        return (pages.unsqueeze(1) + offsets).flatten()


'''
把每个页的 slot_id 值写入到 page_table 对应的 table_idx 行里（每个请求分配一个行号）
eg: 5 个 token, 分配了 3 个页
allocated: [0, 1, 2, 3, 4, 5]  <---- 给 token 分配的 slot id list
allocation_info: [(0, 0, 3)]   <---- （req.table_idx, first_page, last_page）
page_size = 2
'''
def _write_page_table(
    page_table: torch.Tensor,
    allocated: torch.Tensor,
    allocation_info: List[Tuple[int, int, int]],
    page_size: int,
) -> None:
    needed_tokens = len(allocated)

    # CPU 内存, Pinned Host Memory (页锁定内存), CPU RAM
    table_idx_host = torch.empty(needed_tokens, dtype=torch.int64, pin_memory=True)     # pin_memory
    positions_host = torch.empty(needed_tokens, dtype=torch.int64, pin_memory=True)
    offset = 0

    for table_idx, first_page, last_page in allocation_info:
        first_pos, last_pos = first_page * page_size, last_page * page_size              # 0, 6
        length = last_pos - first_pos
        table_idx_host[offset : offset + length].fill_(table_idx)                        # table_idx_host[0:0+6].fill_(0)，即: [0, 0, 0, 0, 0, 0]
        torch.arange(first_pos, last_pos, out=positions_host[offset : offset + length])  # positions_host[0:0+6] = [first_pos, ... , last_pos)
        offset += length

    assert offset == needed_tokens, "Mismatch in allocated tokens and filled tokens."

    # 1. 把 CPU 生成的索引搬到 GPU
    # .to(device, non_blocking=True), CPU pinned memory -> DMA异步拷贝 -> GPU (提高 HOST 到 DEVICE 的性能)
    table_idxs = table_idx_host.to(page_table.device, non_blocking=True)
    offsets = positions_host.to(page_table.device, non_blocking=True)

    # 2. 使用 GPU 索引批量更新 page_table
    # 等价于: page_table[0, 0] = 0, page_table[0, 1] = 1,...., page_table[0, 5] = 5;
    # 即: page_table[table_idx, 0:6] = [0, 1, 2, 3, 4, 5]
    page_table[table_idxs, offsets] = allocated
