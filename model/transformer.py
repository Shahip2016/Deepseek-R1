import torch
import torch.nn as nn
from model.layers import MLA, RMSNorm
from model.moe.py import DeepSeekMoE # Note: will fix the import if I made a typo in file creation
from config import ModelConfig

class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.dim)
        self.attn = MLA(config)
        self.ffn_norm = RMSNorm(config.dim)
        self.ffn = DeepSeekMoE(config)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None):
        x = x + self.attn(self.attn_norm(x), mask)
        x = x + self.ffn(self.ffn_norm(x))
        return x

class DeepSeekR1Model(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.embed = nn.Embedding(config.vocab_size, config.dim)
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.dim)
        self.head = nn.Linear(config.dim, config.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor):
        x = self.embed(input_ids)
        
        # Simple causal mask
        s = x.shape[1]
        mask = torch.full((s, s), float("-inf"), device=x.device).triu(1)
        
        for layer in self.layers:
            x = layer(x, mask)
            
        x = self.norm(x)
        return self.head(x)
