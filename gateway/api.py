import uuid
from fastapi import FastAPI, WebSocket
from master.coordinator import MasterNode

app = FastAPI(title="Distributed LLM Inference Grid Gateway")
master = MasterNode(world_size=2)

@app.get("/health")
async def health():
    return {"status": "healthy", "workers": len(master.workers)}

@app.websocket("/ws/generate")
async def websocket_generate(websocket: WebSocket):
    await websocket.accept()
    data = await websocket.receive_json()
    prompt = data.get("prompt", "Hello distributed world")
    max_tokens = int(data.get("max_tokens", 10))
    req_id = str(uuid.uuid4())

    async for chunk in master.generate_stream(req_id, prompt, max_tokens):
        await websocket.send_json(chunk)
    await websocket.close()

@app.get("/health")
async def health_check():
    return {"status": "healthy", "workers_connected": len(coordinator.workers)}
