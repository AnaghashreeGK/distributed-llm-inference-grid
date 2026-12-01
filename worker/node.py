import logging
import time
import torch
from worker.loader import MemoryMappedShardLoader
from worker.parallel import TensorParallelEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("WorkerNode")

class InferenceWorker:
    def __init__(self, worker_id: str, rank: int, world_size: int, model_path: str = "model_weights.safetensors"):
        self.worker_id = worker_id
        self.rank = rank
        self.world_size = world_size
        MemoryMappedShardLoader.create_dummy_checkpoint(model_path)
        self.loader = MemoryMappedShardLoader(model_path, rank, world_size)
        self.shards = self.loader.load_shard()
        self.tp_engine = TensorParallelEngine(rank, world_size)

    async def execute_step(self, token_ids: list[int]) -> tuple[list[float], float]:
        start = time.perf_counter()
        x = self.shards["embed.weight"][token_ids].mean(dim=0, keepdim=True)
        qkv = self.tp_engine.column_parallel_forward(x, self.shards["attn.qkv_proj"])
        hidden = torch.relu(qkv[:, : self.shards["lm_head.weight"].shape[1]])
        logits = torch.matmul(hidden, self.shards["lm_head.weight"].t()).squeeze(0)
        latency_ms = (time.perf_counter() - start) * 1000
        return logits.tolist(), latency_ms
