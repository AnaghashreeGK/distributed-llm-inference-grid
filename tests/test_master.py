import asyncio
from master.kv_cache import AsyncKVCacheManager
from master.scheduler import ContinuousBatchScheduler, GenerationRequest

async def run_tests():
    kv = AsyncKVCacheManager(block_size=4, max_blocks=8)
    blocks = await kv.allocate_sequence("seq-1", num_tokens=10)
    assert len(blocks) == 3
    await kv.free_sequence("seq-1")
    assert len(kv.free_blocks) == 8

    sched = ContinuousBatchScheduler(max_batch_size=2)
    await sched.enqueue(GenerationRequest("r1", [1, 2], 3))
    await sched.enqueue(GenerationRequest("r2", [3, 4], 3))
    batch = sched.step_schedule()
    assert len(batch) == 2
    print("All KV-Cache & Scheduler tests passed!")

if __name__ == "__main__":
    asyncio.run(run_tests())

async def test_sequence_cleanup():
    kv = AsyncKVCacheManager(block_size=4, max_blocks=4)
    await kv.allocate_sequence("seq-cleanup", num_tokens=6)
    assert len(kv.free_blocks) == 2
    await kv.free_sequence("seq-cleanup")
    assert len(kv.free_blocks) == 4

async def test_scheduler_queue_drain():
    sched = ContinuousBatchScheduler(max_batch_size=4)
    await sched.enqueue(GenerationRequest("r-drain-1", [10, 20], 2))
    batch = sched.step_schedule()
    assert len(batch) == 1
