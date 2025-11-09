# Design Document

## Overview

This design document outlines the architecture and implementation approach for enhancing the minGPT RLHF project. The enhancements will transform the existing research-oriented codebase into a production-ready machine learning application with modern software engineering practices, comprehensive documentation, and deployment capabilities.

The design follows a modular architecture that preserves the existing core functionality while adding new layers for configuration management, monitoring, API services, and deployment infrastructure. The implementation prioritizes maintainability, testability, and ease of deployment.

## Architecture

### High-Level Architecture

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
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                   Deployment Infrastructure                  │
│  (Docker, docker-compose, health checks)                    │
└─────────────────────────────────────────────────────────────┘
```

### Directory Structure

```
mingpt-rlhf/
├── .github/
│   └── workflows/
│       ├── ci.yml                 # CI/CD pipeline
│       └── docs.yml               # Documentation deployment
├── configs/
│   ├── model/
│   │   ├── gpt_micro.yaml        # Model architecture configs
│   │   ├── gpt2.yaml
│   │   └── gpt2_medium.yaml
│   ├── training/
│   │   ├── pretrain.yaml         # Training hyperparameters
│   │   ├── sft.yaml
│   │   └── rlhf.yaml
│   ├── data/
│   │   ├── tinystories.yaml      # Dataset configurations
│   │   └── summarize.yaml
│   └── deployment/
│       ├── dev.yaml              # Environment configs
│       ├── prod.yaml
│       └── api.yaml
├── mingpt/
│   ├── __init__.py
│   ├── model.py                  # Enhanced with type hints
│   ├── trainer.py                # Enhanced with monitoring
│   ├── rewards.py
│   ├── bpe.py
│   ├── char_tokenizer.py
│   ├── logger.py                 # Enhanced logging
│   ├── utils.py
│   └── config.py                 # NEW: Config management
├── src/
│   ├── training/
│   │   ├── __init__.py
│   │   ├── pretrain.py           # Refactored training scripts
│   │   ├── sft.py
│   │   └── rlhf.py
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py            # NEW: Evaluation metrics
│   │   └── benchmarks.py         # NEW: Benchmark suite
│   ├── data/
│   │   ├── __init__.py
│   │   ├── preprocessing.py      # NEW: Data utilities
│   │   └── augmentation.py       # NEW: Data augmentation
│   └── api/
│       ├── __init__.py
│       ├── app.py                # NEW: FastAPI application
│       ├── models.py             # NEW: Pydantic models
│       └── routes.py             # NEW: API routes
├── web/
│   ├── app.py                    # Enhanced Flask app
│   ├── static/
│   │   ├── css/
│   │   │   └── style.css         # NEW: Modern styling
│   │   └── js/
│   │       └── app.js            # NEW: Interactive features
│   └── templates/
│       ├── index.html            # Enhanced UI
│       ├── compare.html          # NEW: Model comparison
│       └── metrics.html          # NEW: Metrics dashboard
├── tests/
│   ├── __init__.py
│   ├── test_model.py             # NEW: Model tests
│   ├── test_trainer.py           # NEW: Trainer tests
│   ├── test_api.py               # NEW: API tests
│   └── test_integration.py       # NEW: Integration tests
├── scripts/
│   ├── download_data.py          # NEW: Data download
│   ├── preprocess.py             # NEW: Preprocessing
│   ├── evaluate.py               # NEW: Model evaluation
│   └── serve.py                  # NEW: Model serving
├── docs/
│   ├── README.md                 # Enhanced documentation
│   ├── ARCHITECTURE.md           # NEW: Architecture guide
│   ├── API.md                    # NEW: API documentation
│   ├── TRAINING.md               # NEW: Training guide
│   └── DEPLOYMENT.md             # NEW: Deployment guide
├── docker/
│   ├── Dockerfile                # NEW: Container definition
│   ├── Dockerfile.dev            # NEW: Development container
│   └── docker-compose.yml        # NEW: Multi-service setup
├── requirements/
│   ├── base.txt                  # Core dependencies
│   ├── dev.txt                   # Development dependencies
│   └── prod.txt                  # Production dependencies
├── .dockerignore
├── .gitignore
├── pyproject.toml                # NEW: Project metadata
├── setup.py                      # Enhanced setup
└── README.md                     # Enhanced main README
```

## Components and Interfaces

### 1. Configuration Management System

**Purpose**: Centralize all hyperparameters and settings in YAML files with validation

**Components**:
- `mingpt/config.py`: Configuration loader and validator
- `configs/`: Directory containing all configuration files

**Key Classes**:
```python
class ConfigLoader:
    """Loads and validates configuration from YAML files"""
    def load(path: str) -> Dict[str, Any]
    def validate(config: Dict, schema: Dict) -> bool
    def merge_configs(*configs: Dict) -> Dict
    
class ModelConfig:
    """Model architecture configuration"""
    model_type: str
    n_layer: int
    n_head: int
    n_embd: int
    vocab_size: int
    block_size: int
    
class TrainingConfig:
    """Training hyperparameters"""
    batch_size: int
    learning_rate: float
    epochs: int
    device: str
    compile: bool
```

**Interface**:
- Load configs via: `config = ConfigLoader.load('configs/training/sft.yaml')`
- Access values via: `config.training.batch_size`
- Validate before use: `ConfigLoader.validate(config, schema)`

### 2. Enhanced Monitoring and Logging

**Purpose**: Track experiments, log metrics, and enable comparison across runs

**Components**:
- Integration with Weights & Biases or TensorBoard
- Structured logging with Python's logging module
- Checkpoint management with metadata

**Key Classes**:
```python
class ExperimentTracker:
    """Tracks experiments and logs metrics"""
    def init_experiment(name: str, config: Dict)
    def log_metrics(metrics: Dict, step: int)
    def log_model(model: nn.Module, step: int)
    def log_samples(texts: List[str], step: int)
    def finish()
    
class CheckpointManager:
    """Manages model checkpoints"""
    def save(model: nn.Module, path: str, metadata: Dict)
    def load(path: str) -> Tuple[nn.Module, Dict]
    def list_checkpoints(dir: str) -> List[str]
    def cleanup_old_checkpoints(dir: str, keep: int)
```

**Integration Points**:
- Trainer callbacks for automatic logging
- CLI commands for viewing experiment history
- Web dashboard for visualization

### 3. RESTful API Service

**Purpose**: Provide programmatic access to trained models

**Technology**: FastAPI for modern async API with automatic documentation

**Endpoints**:
```
POST /api/v1/generate
  - Generate text from a prompt
  - Request: {prompt, max_tokens, temperature, top_k, model_type}
  - Response: {generated_text, metadata}

POST /api/v1/compare
  - Compare outputs from multiple models
  - Request: {prompt, models, generation_params}
  - Response: {outputs: [{model, text, metrics}]}

GET /api/v1/models
  - List available models
  - Response: {models: [{name, type, metrics}]}

GET /api/v1/health
  - Health check endpoint
  - Response: {status, version, uptime}

GET /api/v1/metrics
  - Get model performance metrics
  - Response: {metrics: {perplexity, rouge, sentiment}}
```

**Key Classes**:
```python
class GenerationRequest(BaseModel):
    """Pydantic model for generation requests"""
    prompt: str
    max_tokens: int = 100
    temperature: float = 0.8
    top_k: int = 30
    model_type: str = "rl"
    
class GenerationResponse(BaseModel):
    """Pydantic model for generation responses"""
    generated_text: str
    prompt: str
    model_type: str
    generation_time: float
    metadata: Dict
    
class ModelService:
    """Service for model inference"""
    def __init__(self, model_path: str, config: Dict)
    async def generate(request: GenerationRequest) -> GenerationResponse
    def get_available_models() -> List[str]
```

### 4. Enhanced Web Dashboard

**Purpose**: Provide interactive UI for model interaction and comparison

**Technology**: Flask with modern frontend (Bootstrap 5 + vanilla JS)

**Features**:
- Side-by-side model comparison
- Real-time generation with progress indicators
- Parameter adjustment sliders
- Example prompts library
- Metrics visualization
- Responsive design for mobile

**Pages**:
1. **Home** (`/`): Main generation interface
2. **Compare** (`/compare`): Multi-model comparison
3. **Metrics** (`/metrics`): Training and evaluation metrics
4. **About** (`/about`): Project documentation

**Key Components**:
```javascript
// Frontend JavaScript
class GenerationController {
    async generate(prompt, params)
    updateUI(response)
    showProgress()
    handleError(error)
}

class ComparisonView {
    async compareModels(prompt, models)
    renderComparison(results)
    highlightDifferences()
}
```

### 5. Evaluation and Metrics System

**Purpose**: Objectively assess model quality with standard metrics

**Metrics Implemented**:
- **Perplexity**: Language modeling quality
- **ROUGE scores**: Summarization quality (ROUGE-1, ROUGE-2, ROUGE-L)
- **Sentiment scores**: Story positivity (VADER)
- **Generation diversity**: Unique n-grams, self-BLEU
- **Inference latency**: Speed metrics

**Key Classes**:
```python
class MetricsCalculator:
    """Calculate evaluation metrics"""
    def perplexity(model, dataset) -> float
    def rouge_scores(predictions, references) -> Dict
    def sentiment_score(text) -> float
    def diversity_metrics(texts) -> Dict
    
class BenchmarkSuite:
    """Run comprehensive benchmarks"""
    def run_all(model, datasets) -> Dict
    def compare_models(models, dataset) -> pd.DataFrame
    def generate_report(results) -> str
```

### 6. Data Processing Pipeline

**Purpose**: Standardize data loading, preprocessing, and augmentation

**Components**:
```python
class DatasetLoader:
    """Load and cache datasets"""
    def load(name: str, split: str, cache_dir: str) -> Dataset
    def get_statistics(dataset) -> Dict
    
class TextPreprocessor:
    """Preprocess text data"""
    def clean(text: str) -> str
    def normalize(text: str) -> str
    def filter_by_length(dataset, min_len, max_len) -> Dataset
    
class TextAugmenter:
    """Augment training data"""
    def back_translate(text: str) -> str
    def synonym_replacement(text: str, n: int) -> str
    def random_insertion(text: str, n: int) -> str
```

### 7. Docker Containerization

**Purpose**: Enable consistent deployment across environments

**Containers**:
1. **Training Container**: For model training with GPU support
2. **API Container**: For serving the REST API
3. **Web Container**: For the Flask dashboard
4. **Nginx Container**: For reverse proxy and load balancing

**Docker Compose Services**:
```yaml
services:
  api:
    build: ./docker
    ports: ["8000:8000"]
    volumes: ["./models:/app/models"]
    environment:
      - MODEL_PATH=/app/models/story_gpt_rl.pt
      
  web:
    build: ./docker
    ports: ["5000:5000"]
    depends_on: [api]
    
  nginx:
    image: nginx:alpine
    ports: ["80:80"]
    depends_on: [api, web]
```

## Data Models

### Configuration Schema

```yaml
# configs/training/rlhf.yaml
model:
  type: gpt-micro
  n_layer: 4
  n_head: 4
  n_embd: 128
  block_size: 64

training:
  batch_size: 64
  learning_rate: 1.0e-5
  epochs: 1
  device: auto
  compile: true
  
rlhf:
  kl_beta: 0.1
  gamma: 1.0
  lambda: 0.95
  n_updates: 2
  sample_batch_size: 64
  train_batch_size: 8
  
logging:
  log_every: 10
  generate_every: 50
  save_every: 100
  experiment_name: story_rlhf
  
data:
  dataset: tinystories
  split: train
  filter_sentiment: positive
  max_samples: 50000
```

### API Request/Response Models

```python
# Pydantic models for API
class GenerationRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=512)
    max_tokens: int = Field(100, ge=1, le=512)
    temperature: float = Field(0.8, ge=0.1, le=2.0)
    top_k: int = Field(30, ge=1, le=100)
    model_type: str = Field("rl", regex="^(pretrained|sft|rl)$")
    
class GenerationResponse(BaseModel):
    generated_text: str
    prompt: str
    model_type: str
    generation_time: float
    tokens_generated: int
    metadata: Dict[str, Any]
```

### Checkpoint Metadata

```python
checkpoint_metadata = {
    "model_type": "gpt-micro",
    "training_stage": "rlhf",
    "step": 1000,
    "epoch": 1,
    "metrics": {
        "train_loss": 2.34,
        "val_loss": 2.45,
        "avg_reward": 0.67
    },
    "config": {...},
    "timestamp": "2025-11-09T10:30:00Z"
}
```

## Error Handling

### Error Categories

1. **Configuration Errors**: Invalid config values, missing files
2. **Data Errors**: Dataset loading failures, preprocessing errors
3. **Model Errors**: Loading failures, inference errors
4. **API Errors**: Invalid requests, rate limiting, timeouts
5. **System Errors**: Out of memory, CUDA errors, disk space

### Error Handling Strategy

```python
class MLError(Exception):
    """Base exception for ML errors"""
    pass

class ConfigurationError(MLError):
    """Configuration validation failed"""
    pass

class ModelLoadError(MLError):
    """Model loading failed"""
    pass

class InferenceError(MLError):
    """Model inference failed"""
    pass

# Error handling in API
@app.exception_handler(MLError)
async def ml_error_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={
            "error": exc.__class__.__name__,
            "message": str(exc),
            "timestamp": datetime.now().isoformat()
        }
    )
```

### Logging Strategy

```python
# Structured logging
import logging
import json

class StructuredLogger:
    def __init__(self, name: str):
        self.logger = logging.getLogger(name)
        
    def log(self, level: str, message: str, **kwargs):
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "level": level,
            "message": message,
            **kwargs
        }
        self.logger.log(getattr(logging, level), json.dumps(log_entry))
```

## Testing Strategy

### Test Levels

1. **Unit Tests**: Test individual functions and classes
   - Model components (attention, blocks)
   - Tokenizers
   - Configuration loading
   - Metrics calculation

2. **Integration Tests**: Test component interactions
   - Training pipeline end-to-end
   - Data loading and preprocessing
   - Model saving and loading

3. **API Tests**: Test API endpoints
   - Request validation
   - Response format
   - Error handling
   - Rate limiting

4. **Performance Tests**: Test system performance
   - Inference latency
   - Memory usage
   - Throughput

### Test Structure

```python
# tests/test_model.py
import pytest
import torch
from mingpt.model import GPT

class TestGPT:
    @pytest.fixture
    def model_config(self):
        config = GPT.get_default_config()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        return config
        
    def test_forward_pass(self, model_config):
        model = GPT(model_config)
        x = torch.randint(0, 100, (2, 32))
        logits, loss = model(x, x)
        assert logits.shape == (2, 32, 100)
        
    def test_generation(self, model_config):
        model = GPT(model_config)
        x = torch.randint(0, 100, (1, 10))
        output = model.generate(x, max_new_tokens=20)
        assert output.shape[1] == 30
```

### CI/CD Pipeline

```yaml
# .github/workflows/ci.yml
name: CI

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Set up Python
        uses: actions/setup-python@v2
        with:
          python-version: 3.9
      - name: Install dependencies
        run: |
          pip install -r requirements/dev.txt
      - name: Run linting
        run: |
          flake8 mingpt/ src/ tests/
          black --check mingpt/ src/ tests/
      - name: Run tests
        run: |
          pytest tests/ --cov=mingpt --cov-report=html
      - name: Build Docker image
        run: |
          docker build -t mingpt-rlhf:test -f docker/Dockerfile .
```

## Performance Considerations

### Model Optimization

1. **Torch Compile**: Use `torch.compile()` for 20-30% speedup
2. **Mixed Precision**: Use automatic mixed precision (AMP) for faster training
3. **Gradient Accumulation**: Support larger effective batch sizes
4. **Model Quantization**: INT8 quantization for inference

### Caching Strategy

1. **Dataset Caching**: Cache preprocessed datasets to disk
2. **Model Caching**: Keep loaded models in memory
3. **Generation Caching**: Cache common prompt completions
4. **Response Caching**: HTTP response caching for API

### Resource Management

```python
class ModelManager:
    """Manage model loading and memory"""
    def __init__(self, max_models: int = 3):
        self.models = {}
        self.max_models = max_models
        self.lru = []
        
    def load_model(self, name: str) -> nn.Module:
        if name in self.models:
            self._update_lru(name)
            return self.models[name]
            
        if len(self.models) >= self.max_models:
            self._evict_lru()
            
        model = self._load_from_disk(name)
        self.models[name] = model
        self.lru.append(name)
        return model
```

## Security Considerations

1. **Input Validation**: Validate all user inputs (prompt length, parameters)
2. **Rate Limiting**: Prevent API abuse with rate limits
3. **Resource Limits**: Set max generation length, timeout limits
4. **Dependency Security**: Regular security audits of dependencies
5. **Environment Variables**: Store sensitive config in environment variables

## Deployment Architecture

### Production Deployment

```
                    ┌─────────────┐
                    │   Nginx     │
                    │ (Port 80)   │
                    └──────┬──────┘
                           │
              ┌────────────┴────────────┐
              │                         │
        ┌─────▼─────┐           ┌──────▼──────┐
        │  Web UI   │           │  REST API   │
        │  (Flask)  │           │  (FastAPI)  │
        │ Port 5000 │           │  Port 8000  │
        └───────────┘           └──────┬──────┘
                                       │
                                ┌──────▼──────┐
                                │   Models    │
                                │  (Shared    │
                                │   Volume)   │
                                └─────────────┘
```

### Scaling Strategy

1. **Horizontal Scaling**: Multiple API containers behind load balancer
2. **Model Sharding**: Different models on different containers
3. **Async Processing**: Queue-based generation for long requests
4. **Caching Layer**: Redis for response caching

This design provides a comprehensive blueprint for transforming the minGPT RLHF project into a production-ready application with modern software engineering practices, making it an excellent portfolio piece for job applications.
