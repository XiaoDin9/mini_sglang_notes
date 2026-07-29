import torch

'''
TableManager - 行号分配器
    * table_idx: 决定了请求在 GPU 上两张表里 “住哪一行”
    * token_pool[table_idx]: 存这个请求的 input_ids 序列，PrefillAddr 做 H2D Copy 时写入, _forward 读取送给模型
    * page_table[table_idx]: 存这个请求的 每个token 的 kv 物理地址，CacheManager 分配 page 时写入，attention kernel 查地址找 kv
'''
class TableManager:
    def __init__(self, max_running_reqs: int, page_table: torch.Tensor) -> None:
        self._max_running_reqs = max_running_reqs
        self._free_slots = list(range(max_running_reqs)) 

        # 每一行存 "一个请求" 的所有 token 的k/v写入的 slot id 序列(物理地址)
        self.page_table = page_table
        # NOTE: dummy request also use this pool to get the input ids, so we need to
        # make sure the token pool is initialized with valid values (token_id = 0).

        # 每一行存 "一个请求" 的 token 序列
        self.token_pool = torch.zeros_like(page_table, dtype=torch.int32)

    @property
    def available_size(self) -> int:
        return len(self._free_slots)

    def allocate(self) -> int:
        return self._free_slots.pop()       # 取一个号

    def free(self, slot: int) -> None:
        self._free_slots.append(slot)       # 还回去
