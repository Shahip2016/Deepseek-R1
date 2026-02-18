import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
from config import ModelConfig

class DeepSeekMoE(nn.Module):
    """
    DeepSeekMoE architecture with fine-grained experts and shared experts.
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.dim = config.dim
        self.n_routed_experts = config.n_routed_experts
        self.n_shared_experts = config.n_shared_experts
        self.n_activated_experts = config.n_activated_experts
        
        # Gating network
        self.gate = nn.Linear(self.dim, self.n_routed_experts, bias=False)
        
        # Routed experts
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.dim, config.moe_inter_dim, bias=False),
                nn.SiLU(),
                nn.Linear(config.moe_inter_dim, self.dim, bias=False)
            ) for _ in range(self.n_routed_experts)
        ])
        
        # Shared experts
        self.shared_experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.dim, config.moe_inter_dim * self.n_shared_experts, bias=False),
                nn.SiLU(),
                nn.Linear(config.moe_inter_dim * self.n_shared_experts, self.dim, bias=False)
            ) for _ in range(self.n_shared_experts)
        ])

    def forward(self, x: torch.Tensor):
        b, s, d = x.shape
        x_flat = x.view(-1, d)
        
        # Gating
        logits = self.gate(x_flat)
        scores = F.softmax(logits, dim=-1)
        
        # Select top-k experts
        topk_scores, topk_indices = torch.topk(scores, self.n_activated_experts, dim=-1)
        topk_scores = topk_scores / topk_scores.sum(dim=-1, keepdim=True)
        
        # Execute routed experts
        expert_outputs = torch.zeros_like(x_flat)
        for i in range(self.n_activated_experts):
            expert_idx = topk_indices[:, i]
            expert_score = topk_scores[:, i].unsqueeze(-1)
            
            # This is inefficient but clear for implementation demonstration
            # In production, we'd use scatter/gather or custom kernels like Triton
            for j in range(self.n_routed_experts):
                mask = (expert_idx == j)
                if mask.any():
                    expert_outputs[mask] += expert_score[mask] * self.experts[j](x_flat[mask])
                    
        # Execute shared experts
        shared_output = sum(expert(x_flat) for expert in self.shared_experts)
        
        final_output = expert_outputs + shared_output
        return final_output.view(b, s, d)
