import asyncio
import torch

class AsyncKVCacheManager:
    """Block-based asynchronous KV-cache to prevent memory fragmentation."""

    def __init__(self, block_size: int = 16, max_blocks: int = 256, hidden_dim: int = 128):
        self.block_size = block_size
        self.max_blocks = max_blocks
        self.hidden_dim = hidden_dim
        self.free_blocks = list(range(max_blocks))
        self.block_table: dict[str, list[int]] = {}
        self.kv_pool = torch.zeros((max_blocks, 2, block_size, hidden_dim))
        self._lock = asyncio.Lock()

    async def allocate_sequence(self, seq_id: str, num_tokens: int) -> list[int]:
        async with self._lock:
            needed = (num_tokens + self.block_size - 1) // self.block_size
            if len(self.free_blocks) < needed:
                raise MemoryError("KV-cache pool exhausted")
            allocated = [self.free_blocks.pop(0) for _ in range(needed)]
            self.block_table[seq_id] = allocated
            return allocated

    async def free_sequence(self, seq_id: str):
        async with self._lock:
            blocks = self.block_table.pop(seq_id, [])
            self.free_blocks.extend(blocks)
