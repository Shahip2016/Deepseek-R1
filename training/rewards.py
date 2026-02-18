import re

def accuracy_reward(model_output: str, ground_truth: str) -> float:
    """
    Reward function based on mathematical accuracy.
    """
    if ground_truth.strip() in model_output:
        return 1.0
    return 0.0

def format_reward(model_output: str) -> float:
    """
    Reward function to encourage Chain-of-Thought format.
    DeepSeek-R1 uses <thought> and <answer> tags.
    """
    pattern = r"<thought>.*?</thought>\s*<answer>.*?</answer>"
    if re.search(pattern, model_output, re.DOTALL):
        return 1.0
    
    # Partial reward for having tags
    reward = 0.0
    if "<thought>" in model_output: reward += 0.2
    if "</thought>" in model_output: reward += 0.2
    if "<answer>" in model_output: reward += 0.2
    if "</answer>" in model_output: reward += 0.2
    return reward

def combined_reward(model_output: str, ground_truth: str) -> float:
    return accuracy_reward(model_output, ground_truth) + format_reward(model_output)
