# DeepSeek-R1 Implementation

<p align="center">
  <img src="https://img.shields.io/badge/Model-DeepSeek--R1-blue?style=for-the-badge" alt="DeepSeek-R1 Badge">
  <img src="https://img.shields.io/badge/Framework-PyTorch-ee4c2c?style=for-the-badge&logo=pytorch" alt="PyTorch Badge">
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License Badge">
</p>

---

## 🚀 Overview

DeepSeek-R1 is a state-of-the-art open-source reasoning model that demonstrates that high-level reasoning capabilities can be achieved through innovative reinforcement learning techniques. This repository provides a clean, modular implementation of the DeepSeek-R1 architecture and training pipeline.

## 🏗️ Technical Architecture

This implementation focuses on the core innovations introduced in the DeepSeek-R1 paper:

### 1. Multi-head Latent Attention (MLA)
MLA significantly reduces memory overhead during inference by compressing the Key-Value (KV) cache into a latent vector, allowing for much larger context windows and higher throughput.

### 2. DeepSeekMoE (Mixture of Experts)
A sophisticated Expert architecture featuring:
- **Routed Experts**: Specialization across different tasks.
- **Shared Experts**: Capturing general knowledge across all tokens.
- **Fine-grained Expert Design**: Higher density of experts for better representation.

### 3. Group Relative Policy Optimization (GRPO)
An efficient Reinforcement Learning algorithm designed for Large Language Models. GRPO eliminates the need for a separate Critic (Value) model by estimating advantages within a group of samples, drastically reducing GPU memory requirements.

## 🛠️ Multi-Stage Training Pipeline

We implement the four critical stages of DeepSeek-R1 training:

1.  **Cold-start SFT**: Initial fine-tuning on high-quality Chain-of-Thought (CoT) data.
2.  **Reasoning RL**: Boosting mathematical and logical performance using GRPO.
3.  **Rejection Sampling & SFT**: Massive supervised fine-tuning on successful reasoning traces.
4.  **Alignment RL**: Final RL stage to ensure human preference alignment (helpfulness & safety).

## 📂 Project Structure

```text
├── model/           # Core architecture (MLA, MoE, Transformer)
├── training/        # RL algorithms and Reward implementation
├── data/            # Data processing and CoT formatting
├── scripts/         # Utility scripts
├── config.py        # Centralized configuration and hyperparameters
├── train_r1_zero.py # Pure RL entry point
└── train_r1.py      # Multi-stage training entry point
```

## 🚥 Quick Start

### Installation

```bash
git clone git@github.com:Shahip2016/Deepseek-R1.git
cd Deepseek-R1
pip install -r requirements.txt
```

### Configuration

Modify `config.py` to adjust model dimensions, expert counts, and training hyperparameters.

### Training

To start the pure RL training (DeepSeek-R1-Zero):
```bash
python train_r1_zero.py
```

To start the full multi-stage pipeline (DeepSeek-R1):
```bash
python train_r1.py
```

## 📚 Citation

If you find this implementation useful, please cite the original paper:

```bibtex
@article{deepseek_r1_2025,
  title={DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning},
  author={DeepSeek-AI},
  journal={arXiv preprint arXiv:2501.12948},
  year={2025}
}
```

## ⚖️ License

Distributed under the MIT License. See `LICENSE` for more information.
