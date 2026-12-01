import os
import torch
from safetensors import safe_open
from safetensors.torch import save_file

class MemoryMappedShardLoader:
    """Loads and shards LLM weights using HuggingFace safetensors memory-mapping."""

    def __init__(self, model_path: str, rank: int, world_size: int):
        self.model_path = model_path
        self.rank = rank
        self.world_size = world_size

    @staticmethod
    def create_dummy_checkpoint(path: str = "model_weights.safetensors", hidden_size: int = 128, vocab_size: int = 1000):
        if not os.path.exists(path):
            tensors = {
                "embed.weight": torch.randn(vocab_size, hidden_size),
                "attn.qkv_proj": torch.randn(hidden_size, hidden_size * 3),
                "mlp.fc_in": torch.randn(hidden_size, hidden_size * 4),
                "mlp.fc_out": torch.randn(hidden_size * 4, hidden_size),
                "lm_head.weight": torch.randn(vocab_size, hidden_size),
            }
            save_file(tensors, path)

    def load_shard(self) -> dict[str, torch.Tensor]:
        shards = {}
        with safe_open(self.model_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                if tensor.ndim == 2 and tensor.shape[0] >= self.world_size:
                    chunks = torch.chunk(tensor, self.world_size, dim=0)
                    shards[key] = chunks[self.rank].contiguous()
                else:
                    shards[key] = tensor
        return shards
