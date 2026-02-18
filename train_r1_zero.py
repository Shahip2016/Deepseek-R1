import torch
from model.transformer import DeepSeekR1Model
from training.grpo import GRPO
from training.rewards import combined_reward
from config import ModelConfig, GRPOConfig, TrainingConfig

def train_r1_zero():
    """
    Main training loop for DeepSeek-R1-Zero.
    Starts directly from a base model using GRPO with reasoning rewards.
    """
    model_cfg = ModelConfig()
    grpo_cfg = GRPOConfig()
    train_cfg = TrainingConfig()
    
    # Initialize model (Base version)
    model = DeepSeekR1Model(model_cfg)
    
    # Initialize GRPO trainer
    trainer = GRPO(model, grpo_cfg)
    
    print("Starting DeepSeek-R1-Zero training (Pure RL)...")
    
    # Simple training loop simulation
    for step in range(grpo_cfg.max_steps):
        # In a real scenario, we'd load prompts from a dataset (e.g., GSM8K, MATH)
        dummy_prompt = torch.randint(0, model_cfg.vocab_size, (1, 32))
        dummy_ground_truth = "42"
        
        # Define reward wrapper for this specific ground truth
        def current_reward_fn(output):
            return combined_reward(output, dummy_ground_truth)
            
        loss = trainer.step(dummy_prompt, current_reward_fn)
        
        if step % 10 == 0:
            print(f"Step {step}, Loss: {loss:.4f}")

if __name__ == "__main__":
    train_r1_zero()
