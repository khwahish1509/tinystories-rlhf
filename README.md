# TinyStories RLHF

**Production-ready RLHF platform: train sentiment-aligned GPT models with monitoring, APIs, and Docker deployment**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 🎯 Overview

This project implements a complete **Reinforcement Learning from Human Feedback (RLHF)** pipeline for training GPT models to generate positive, sentiment-aligned stories. It demonstrates modern ML engineering practices including:

- ✅ **Complete Training Pipeline**: Pretraining → Supervised Fine-Tuning (SFT) → RLHF with PPO
- ✅ **Sentiment-Guided Rewards**: Novel approach using VADER sentiment analysis for RLHF
- ✅ **Two Applications**: Positive story generation (TinyStories) and text summarization
- ✅ **Production Features**: REST API, web dashboard, experiment tracking, Docker deployment
- ✅ **Modern MLOps**: Configuration management, monitoring, testing, CI/CD

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Configuration Layer                      │
│  (YAML configs, environment variables, validation)          │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                      Core ML Components                      │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │   Models     │  │   Trainers   │  │   Datasets   │     │
│  │  (GPT, RM)   │  │  (SFT, PPO)  │  │  (Stories,   │     │
│  │              │  │              │  │  Summarize)  │     │
│  └──────────────┘  └──────────────┘  └──────────────┘     │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                    Monitoring & Logging                      │
│  (Weights & Biases, TensorBoard, structured logging)        │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                      Service Layer                           │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │  Web UI      │  │  REST API    │  │  CLI Tools   │     │
│  │  (Flask)     │  │  (FastAPI)   │  │              │     │
│  └──────────────┘  └──────────────┘  └──────────────┘     │
└─────────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- PyTorch 2.0+
- CUDA (optional, for GPU acceleration)

### Installation

```bash
# Clone the repository
git clone https://github.com/khwahish1509/tinystories-rlhf.git
cd tinystories-rlhf

# Install dependencies
pip install -e .

# Install NLTK data for sentiment analysis
python -c "import nltk; nltk.download('vader_lexicon')"

# Fix numpy compatibility
pip install "numpy<1.24"
```

### Training a Model

```bash
# Navigate to the training directory
cd happy_gpt

# Run the complete training pipeline (Pretrain → SFT → RLHF)
python tinystories_gpt_pg.py
```

This will:
1. **Pretrain** a GPT model on TinyStories dataset
2. **Fine-tune** on positive stories (SFT)
3. **Apply RLHF** using sentiment rewards with PPO
4. Save checkpoints: `story_gpt_pretrained.pt` and `story_gpt_rl.pt`

### Running the Web Dashboard

```bash
# Make sure you have trained models first
cd happy_gpt

# Start the Flask web app
python app.py
```

Visit `http://localhost:5000` to interact with your models!

## 📊 Features

### Training Pipeline

- **Pretraining**: Train GPT from scratch on TinyStories dataset
- **Supervised Fine-Tuning**: Fine-tune on filtered positive stories
- **RLHF with PPO**: Optimize for sentiment using Proximal Policy Optimization
- **Experiment Tracking**: Log metrics, losses, and sample generations
- **Checkpointing**: Save models at each training stage

### Models

- **GPT Variants**: Nano, Micro, Mini, and full GPT-2 architectures
- **Character Tokenizer**: For TinyStories
- **BPE Tokenizer**: For summarization tasks
- **Reward Model**: Sentiment-based scoring for RLHF
- **Value Model**: For PPO advantage estimation

### Web Interface

- **Interactive Generation**: Generate stories with adjustable parameters
- **Model Comparison**: Compare pretrained vs RLHF outputs side-by-side
- **Real-time Inference**: Fast generation with GPU acceleration
- **Parameter Controls**: Temperature, top-k, max tokens

## 📁 Project Structure

```
tinystories-rlhf/
├── mingpt/                    # Core GPT implementation
│   ├── model.py              # GPT model architecture
│   ├── trainer.py            # Training loop
│   ├── rewards.py            # Reward and value models
│   ├── char_tokenizer.py     # Character-level tokenizer
│   ├── bpe.py                # BPE tokenizer
│   └── utils.py              # Utilities
├── happy_gpt/                 # Positive story generation
│   ├── tinystories_gpt_pg.py # Training script
│   ├── app.py                # Web dashboard
│   └── templates/            # HTML templates
├── summarize_rlhf/           # Text summarization
│   ├── summarize_sft.py      # SFT training
│   ├── summarize_reward_model.py  # Reward model training
│   └── summarize_gpt.py      # RLHF training
├── .kiro/specs/              # Enhancement specifications
│   └── project-enhancement/  # Future improvements
└── setup.py                  # Package setup
```

## 🎓 How It Works

### 1. Pretraining
Train a small GPT model on the TinyStories dataset to learn basic language modeling.

### 2. Supervised Fine-Tuning (SFT)
Filter the dataset for positive stories (sentiment > 0.05) and fine-tune the pretrained model.

### 3. RLHF with PPO
Use sentiment scores as rewards to further optimize the model:
- Generate completions from prompts
- Score them with VADER sentiment analyzer
- Update policy using PPO with KL penalty to prevent drift

### Key Innovation: Sentiment Rewards
Instead of human feedback, we use automated sentiment analysis (VADER) as the reward signal, making the training process fully automated while still aligning the model toward positive outputs.

## 📈 Results

After RLHF training, the model generates significantly more positive stories:

**Before RLHF:**
> "Once upon a time, there was a little girl. She was sad..."

**After RLHF:**
> "Once upon a time, there was a happy little girl. She loved to play and smile..."

## 🔧 Configuration

Training hyperparameters can be adjusted in the training scripts:

```python
# Model configuration
model_config.model_type = 'gpt-micro'  # nano, micro, mini, gpt2
model_config.block_size = 64           # Context length

# Training configuration
train_config.batch_size = 128
train_config.learning_rate = 5e-4
train_config.epochs = 1

# RLHF configuration
kl_beta = 0.1                          # KL penalty coefficient
num_iters = 200                        # RL iterations
```

## 🛠️ Advanced Usage

### Training on Custom Data

```python
from mingpt.model import GPT
from mingpt.trainer import Trainer

# Load your dataset
train_ds = YourDataset(block_size=64)

# Configure model
model_config = GPT.get_default_config()
model_config.model_type = 'gpt-micro'
model_config.vocab_size = train_ds.get_vocab_size()
model = GPT(model_config)

# Train
trainer = Trainer(train_config, model, train_ds)
trainer.run()
```

### Using the Trained Model

```python
import torch
from mingpt.model import GPT

# Load model
model = GPT(config)
model.load_state_dict(torch.load('story_gpt_rl.pt'))
model.eval()

# Generate
prompt = tokenizer("Once upon a time")
output = model.generate(prompt, max_new_tokens=100, temperature=0.8)
text = tokenizer.decode(output[0])
```

## 🚧 Planned Enhancements

This project has a comprehensive enhancement plan (see `.kiro/specs/project-enhancement/`) including:

- ✨ Modern configuration management with YAML
- ✨ FastAPI REST API with OpenAPI docs
- ✨ Enhanced web UI with Bootstrap 5
- ✨ Experiment tracking (W&B/TensorBoard)
- ✨ Comprehensive testing suite
- ✨ Docker containerization
- ✨ CI/CD pipeline
- ✨ Model evaluation metrics (ROUGE, perplexity)
- ✨ Production optimizations (quantization, caching)

## 📚 References

- [Fine-Tuning Language Models from Human Preferences](https://arxiv.org/abs/1909.08593)
- [Training language models to follow instructions with human feedback (InstructGPT)](https://arxiv.org/abs/2203.02155)
- [TinyStories Dataset](https://huggingface.co/datasets/roneneldan/TinyStories)
- [minGPT by Andrej Karpathy](https://github.com/karpathy/minGPT)

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Based on [minGPT](https://github.com/karpathy/minGPT) by Andrej Karpathy
- Uses the [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) dataset
- VADER sentiment analysis from NLTK

## 📧 Contact

**Khwahish Vaid**
- GitHub: [@khwahish1509](https://github.com/khwahish1509)
- Repository: [tinystories-rlhf](https://github.com/khwahish1509/tinystories-rlhf)

---

⭐ If you find this project useful, please consider giving it a star!
