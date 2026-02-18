import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from config import ModelConfig

class MLA(nn.Module):
    """
    Multi-head Latent Attention (MLA)
    Introduced in DeepSeek-V2 and used in V3/R1 to optimize KV cache.
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.dim = config.dim
        self.n_heads = config.n_heads
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        self.head_dim = config.dim // config.n_heads

        # Q projection
        self.q_down_proj = nn.Linear(self.dim, self.q_lora_rank, bias=False)
        self.q_up_proj = nn.Linear(self.q_lora_rank, self.n_heads * (self.head_dim + self.qk_rope_head_dim), bias=False)
        
        # KV projection
        self.kv_down_proj = nn.Linear(self.dim, self.kv_lora_rank, bias=False)
        self.kv_up_proj = nn.Linear(self.kv_lora_rank, self.n_heads * (self.v_head_dim + self.qk_rope_head_dim), bias=False)
        
        self.o_proj = nn.Linear(self.n_heads * self.v_head_dim, self.dim, bias=False)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        b, s, _ = x.shape
        
        # Q projection with LoRA
        q_latent = self.q_down_proj(x)
        q = self.q_up_proj(q_latent)
        q = q.view(b, s, self.n_heads, -1)
        q_content, q_rope = q.split([self.head_dim, self.qk_rope_head_dim], dim=-1)
        
        # KV projection with LoRA
        kv_latent = self.kv_down_proj(x)
        kv = self.kv_up_proj(kv_latent)
        kv = kv.view(b, s, self.n_heads, -1)
        k_rope, v = kv.split([self.qk_rope_head_dim, self.v_head_dim], dim=-1)
        
        # In a real implementation, RoPE would be applied here to q_rope and k_rope
        
        # Compute attention
        # Simplified: content-based attention + rope-based attention
        # This is a conceptual implementation of MLA
        attn_weights = torch.einsum("bshd,bthd->bsht", q_content, q_content) / (self.head_dim ** 0.5) 
        # Add rope component
        attn_weights += torch.einsum("bshd,bthd->bsht", q_rope, k_rope) / (self.qk_rope_head_dim ** 0.5)
        
        if mask is not None:
            attn_weights += mask
            
        attn_weights = F.softmax(attn_weights, dim=-1)
        
        out = torch.einsum("bsht,bthd->bshd", attn_weights, v)
        out = out.reshape(b, s, -1)
        return self.o_proj(out)

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        return self.weight * self._norm(x.float()).type_as(x)
