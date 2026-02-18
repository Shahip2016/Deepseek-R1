import torch
import torch.nn.functional as F
from typing import List, Callable
from config import GRPOConfig

class GRPO:
    """
    Group Relative Policy Optimization (GRPO)
    Efficient RL algorithm used in DeepSeek-R1 that avoids the need for a critic model.
    """
    def __init__(self, model, config: GRPOConfig):
        self.model = model
        self.config = config
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    def compute_advantages(self, rewards: torch.Tensor):
        """
        Compute relative advantages within a group.
        rewards: [group_size]
        """
        mean = rewards.mean()
        std = rewards.std() + 1e-8
        advantages = (rewards - mean) / std
        return advantages

    def step(self, prompts: torch.Tensor, reward_fn: Callable):
        """
        Perform a single GRPO update step.
        """
        self.optimizer.zero_grad()
        
        # Sample group_size outputs for each prompt
        # b=1 for simplicity in this implementation
        sampled_logits = []
        sampled_outputs = []
        
        # In practice, we'd use model.generate() with temperature/top-p
        # Here we simulate the process
        for _ in range(self.config.group_size):
            # Simulation of generation and log_prob calculation
            logits = self.model(prompts)
            sampled_logits.append(logits)
            
        # Parallel reward calculation
        rewards = torch.tensor([reward_fn(out) for out in sampled_outputs])
        advantages = self.compute_advantages(rewards)
        
        # PPO-style objective with relative advantages
        loss = 0
        for i in range(self.config.group_size):
            # Relative loss calculation
            # Simplified: (ratio - clip) * advantage
            # In a real implementation, we'd compare current logprobs with old logprobs
            loss -= advantages[i] * sampled_logits[i].mean() 
            
        loss.backward()
        self.optimizer.step()
        return loss.item()
