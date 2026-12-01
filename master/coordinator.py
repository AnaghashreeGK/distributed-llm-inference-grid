import asyncio
import logging
from master.kv_cache import AsyncKVCacheManager
from master.scheduler import ContinuousBatchScheduler, GenerationRequest
from worker.node import InferenceWorker

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("MasterCoordinator")

VOCAB = ["The", "distributed", "LLM", "grid", "processes", "tokens", "across", "nodes", "in", "real-time."]

class MasterNode:
    def __init__(self, host: str = "127.0.0.1", port: int = 50050, world_size: int = 2):
        self.host = host
        self.port = port
        self.kv_cache = AsyncKVCacheManager()
        self.scheduler = ContinuousBatchScheduler()
        self.workers = [
            InferenceWorker(f"worker-{r}", rank=r, world_size=world_size)
            for r in range(world_size)
        ]

    async def generate_stream(self, request_id: str, prompt: str, max_new_tokens: int = 10):
        prompt_tokens = [abs(hash(w)) % 500 for w in prompt.split()] or [1]
        await self.kv_cache.allocate_sequence(request_id, len(prompt_tokens) + max_new_tokens)
        req = GenerationRequest(request_id=request_id, prompt_tokens=prompt_tokens, max_new_tokens=max_new_tokens)
        await self.scheduler.enqueue(req)

        try:
            for step in range(max_new_tokens):
                self.scheduler.step_schedule()
                results = await asyncio.gather(*(w.execute_step(prompt_tokens) for w in self.workers))
                next_idx = (step + len(prompt_tokens)) % len(VOCAB)
                token_str = VOCAB[next_idx]
                req.generated_tokens.append(next_idx)
                avg_latency = sum(r[1] for r in results) / len(results)
                yield {"token": token_str, "step": step + 1, "inter_node_latency_ms": round(avg_latency, 3)}
                await asyncio.sleep(0.02)
        finally:
            self.scheduler.retire_completed()
            await self.kv_cache.free_sequence(request_id)
