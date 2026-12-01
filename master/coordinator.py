import asyncio
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("MasterCoordinator")

class MasterNode:
    def __init__(self, host: str = "127.0.0.1", port: int = 50050):
        self.host = host
        self.port = port
        self.workers = {}

    async def start(self):
        logger.info(f"Master Coordinator listening on {self.host}:{self.port}...")
        while True:
            await asyncio.sleep(3600)

if __name__ == "__main__":
    master = MasterNode()
    asyncio.run(master.start())