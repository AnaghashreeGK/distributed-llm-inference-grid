import asyncio
from dataclasses import dataclass, field

@dataclass
class GenerationRequest:
    request_id: str
    prompt_tokens: list[int]
    max_new_tokens: int
    output_queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    generated_tokens: list[int] = field(default_factory=list)

class ContinuousBatchScheduler:
    """Iteration-level scheduler dynamically injecting new requests per step."""

    def __init__(self, max_batch_size: int = 8):
        self.max_batch_size = max_batch_size
        self.waiting_queue: asyncio.Queue[GenerationRequest] = asyncio.Queue()
        self.active_batch: list[GenerationRequest] = []

    async def enqueue(self, req: GenerationRequest):
        await self.waiting_queue.put(req)

    def step_schedule(self) -> list[GenerationRequest]:
        while len(self.active_batch) < self.max_batch_size and not self.waiting_queue.empty():
            self.active_batch.append(self.waiting_queue.get_nowait())
        return self.active_batch

    def retire_completed(self):
        self.active_batch = [
            r for r in self.active_batch if len(r.generated_tokens) < r.max_new_tokens
        ]
