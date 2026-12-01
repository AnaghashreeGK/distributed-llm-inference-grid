import os
import torch
import torch.distributed as dist

class TensorParallelEngine:
    """Handles distributed tensor parallelism across worker nodes."""

    def __init__(self, rank: int, world_size: int, backend: str = "gloo"):
        self.rank = rank
        self.world_size = world_size
        self.backend = backend

    def init_group(self, master_addr: str = "127.0.0.1", master_port: str = "29500"):
        os.environ["MASTER_ADDR"] = master_addr
        os.environ["MASTER_PORT"] = master_port
        if not dist.is_initialized():
            dist.init_process_group(backend=self.backend, rank=self.rank, world_size=self.world_size)

    def column_parallel_forward(self, x: torch.Tensor, weight_shard: torch.Tensor) -> torch.Tensor:
        local_out = torch.matmul(x, weight_shard.t())
        if dist.is_initialized() and self.world_size > 1:
            gathered = [torch.zeros_like(local_out) for _ in range(self.world_size)]
            dist.all_gather(gathered, local_out)
            return torch.cat(gathered, dim=-1)
        return local_out

    def row_parallel_forward(self, x_shard: torch.Tensor, weight_shard: torch.Tensor) -> torch.Tensor:
        partial_out = torch.matmul(x_shard, weight_shard.t())
        if dist.is_initialized() and self.world_size > 1:
            dist.all_reduce(partial_out, op=dist.ReduceOp.SUM)
        return partial_out
