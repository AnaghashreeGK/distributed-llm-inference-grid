import asyncio
import time
from master.coordinator import MasterNode

async def run_load_test(concurrent_requests: int = 10):
    master = MasterNode(world_size=2)
    ttft_list = []

    async def single_client(idx: int):
        start = time.perf_counter()
        first_token_time = None
        async for _ in master.generate_stream(f"req-{idx}", "Benchmark distributed inference", max_new_tokens=8):
            if first_token_time is None:
                first_token_time = (time.perf_counter() - start) * 1000
        ttft_list.append(first_token_time)

    t0 = time.perf_counter()
    await asyncio.gather(*(single_client(i) for i in range(concurrent_requests)))
    total_s = time.perf_counter() - t0
    print(f"Concurrent Requests: {concurrent_requests}")
    print(f"Average TTFT: {sum(ttft_list)/len(ttft_list):.2f} ms")
    print(f"Total Throughput: {(concurrent_requests * 8)/total_s:.2f} tokens/sec")

if __name__ == "__main__":
    asyncio.run(run_load_test())
