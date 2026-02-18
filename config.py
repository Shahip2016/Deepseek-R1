# DeepSeek-R1 Training Configuration

from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class ModelConfig:
    vocab_size: int = 129280
    dim: int = 7168
    inter_dim: int = 18432
    moe_inter_dim: int = 1536
    n_layers: int = 61
    n_heads: int = 128
    n_routed_experts: int = 256
    n_shared_experts: int = 1
    n_activated_experts: int = 8
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    max_seq_len: int = 16384
    rope_theta: float = 10000.0

@dataclass
class GRPOConfig:
    group_size: int = 64
    epsilon: float = 0.2
    gamma: float = 1.0
    lam: float = 0.95
    beta: float = 0.01
    learning_rate: float = 1e-5
    warmup_steps: int = 100
    max_steps: int = 1000

@dataclass
class TrainingConfig:
    batch_size: int = 1
    grad_accum_steps: int = 8
    seed: int = 42
    output_dir: str = "outputs"
    cold_start_samples: int = 5000
