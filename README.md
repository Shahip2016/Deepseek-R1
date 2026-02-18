# DeepSeek-R1 Implementation

This repository contains an implementation of the [DeepSeek-R1](https://github.com/deepseek-ai/DeepSeek-R1) paper, focusing on the development of reasoning capabilities through multi-stage Reinforcement Learning (RL) and Group Relative Policy Optimization (GRPO).

## Overview

DeepSeek-R1 represents a significant advancement in open-source reasoning models. It demonstrates that reasoning capabilities can emerge through pure RL (DeepSeek-R1-Zero) and can be significantly refined through a multi-stage training pipeline (DeepSeek-R1).

### Key Features

- **GRPO (Group Relative Policy Optimization):** An efficient RL algorithm that eliminates the need for a separate critic model, reducing memory overhead.
- **Multi-stage Training:**
  - **Cold-start SFT:** Initial fine-tuning on high-quality CoT data.
  - **Reasoning RL:** Boosting math, code, and logic capabilities.
  - **Rejection Sampling:** Collecting and training on successful reasoning paths.
- **DeepSeek-MLA (Multi-head Latent Attention):** Optimized attention mechanism for efficient inference.
- **DeepSeekMoE:** Mixture-of-Experts architecture with fine-grained and shared experts.

## Project Structure

```text
.
├── model/                  # Model architecture (MLA, MoE)
├── training/               # RL algorithms (GRPO)
├── data/                   # Data processing utilities
├── scripts/                # Training and evaluation scripts
├── config.py               # Hyperparameters and configuration
├── train_r1_zero.py        # Pure RL training entry point
└── train_r1.py             # Multi-stage training entry point
```

## Getting Started

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Configure hyperparameters in `config.py`.

3. Run training:
   ```bash
   python train_r1.py
   ```

## References

- [DeepSeek-R1 Paper](https://github.com/deepseek-ai/DeepSeek-R1/blob/main/DeepSeek_R1.pdf)
- [DeepSeek-V3](https://github.com/deepseek-ai/DeepSeek-V3)
