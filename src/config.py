"""
Model Configuration — Dataclasses for Modern GPT Architecture

Defines model hyperparameters with multiple size presets (Small, Base, Medium)
that can be used for pretraining experiments on consumer hardware.

Architecture choices follow LLaMA/Mistral conventions:
    - RoPE (Rotary Positional Embeddings) instead of learned absolute
    - RMSNorm (pre-normalization) instead of LayerNorm
    - SwiGLU activation instead of GELU
    - Grouped-Query Attention (GQA) instead of standard MHA
"""

from dataclasses import dataclass, field
from typing import Optional
import json
import yaml
from pathlib import Path


@dataclass
class ModelConfig:
    """
    Configuration for the Modern GPT architecture.

    This config follows the LLaMA-style convention where:
    - `num_attention_heads` = number of query heads
    - `num_kv_heads` = number of key/value heads (GQA)
    - When num_kv_heads == num_attention_heads → standard MHA
    - When num_kv_heads == 1 → Multi-Query Attention (MQA)
    - When 1 < num_kv_heads < num_attention_heads → Grouped-Query Attention (GQA)
    """

    # --- Model Architecture ---
    vocab_size: int = 32_000
    hidden_size: int = 768
    num_layers: int = 12
    num_attention_heads: int = 12
    num_kv_heads: int = 4                # GQA: 4 KV heads for 12 query heads
    intermediate_size: int = 2048        # SwiGLU FFN hidden dim
    max_position_embeddings: int = 1024

    # --- Normalization ---
    rms_norm_eps: float = 1e-5

    # --- RoPE ---
    rope_theta: float = 10_000.0

    # --- Regularization ---
    attention_dropout: float = 0.0
    residual_dropout: float = 0.0
    embedding_dropout: float = 0.0

    # --- Training ---
    initializer_range: float = 0.02
    tie_word_embeddings: bool = False

    # --- Tokenizer ---
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: int = 0

    # --- Metadata ---
    model_type: str = "modern_gpt"

    def __post_init__(self):
        """Validate configuration after initialization."""
        for name in ("vocab_size", "hidden_size", "num_layers", "num_attention_heads",
                     "num_kv_heads", "intermediate_size", "max_position_embeddings"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.num_attention_heads % self.num_kv_heads:
            raise ValueError("num_attention_heads must be divisible by num_kv_heads")
        if self.head_dim % 2:
            raise ValueError("RoPE requires an even attention head dimension")
        if self.max_position_embeddings < 2:
            raise ValueError("Context length must be at least two")
        if self.rope_theta <= 0 or self.rms_norm_eps <= 0:
            raise ValueError("rope_theta and rms_norm_eps must be positive")
        for name in ("bos_token_id", "eos_token_id", "pad_token_id"):
            if not 0 <= getattr(self, name) < self.vocab_size:
                raise ValueError(f"{name} must be inside the vocabulary")
        for name in ("attention_dropout", "residual_dropout", "embedding_dropout"):
            if not 0 <= getattr(self, name) < 1:
                raise ValueError(f"{name} must be in [0, 1)")

    @property
    def head_dim(self) -> int:
        """Dimension of each attention head."""
        return self.hidden_size // self.num_attention_heads

    @property
    def num_query_groups(self) -> int:
        """Number of query heads per KV head (for GQA)."""
        return self.num_attention_heads // self.num_kv_heads

    def estimate_parameters(self) -> dict:
        """
        Estimate the number of parameters in each component.

        Returns:
            Dictionary with parameter counts per component and total.
        """
        h = self.hidden_size
        V = self.vocab_size
        L = self.num_layers
        d_kv = self.head_dim * self.num_kv_heads
        d_q = self.head_dim * self.num_attention_heads
        ffn = self.intermediate_size

        # Embedding layer
        embed_params = V * h  # token embeddings (no position embeddings with RoPE)

        # Per-layer parameters
        # Attention: Q, K, V projections + output projection
        attn_params = (h * d_q) + (h * d_kv) + (h * d_kv) + (d_q * h)  # Wq + Wk + Wv + Wo

        # SwiGLU FFN: gate_proj, up_proj (both h -> ffn), down_proj (ffn -> h)
        ffn_params = (h * ffn) + (h * ffn) + (ffn * h)  # gate + up + down

        # RMSNorm: 2 per layer (attention norm + FFN norm), each has `h` params
        norm_params = 2 * h

        per_layer = attn_params + ffn_params + norm_params

        # Final layer norm + LM head
        final_norm = h
        lm_head = V * h if not self.tie_word_embeddings else 0

        total = embed_params + (L * per_layer) + final_norm + lm_head

        return {
            "embedding": embed_params,
            "per_layer_attention": attn_params,
            "per_layer_ffn": ffn_params,
            "per_layer_norm": norm_params,
            "per_layer_total": per_layer,
            "all_layers": L * per_layer,
            "final_norm": final_norm,
            "lm_head": lm_head,
            "total": total,
            "total_millions": round(total / 1e6, 1),
        }

    def to_dict(self) -> dict:
        """Convert config to dictionary."""
        return {
            k: v for k, v in self.__dict__.items()
            if not k.startswith("_")
        }

    def save(self, path: str):
        """Save config to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        """Create config from dictionary."""
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    @classmethod
    def from_json(cls, path: str) -> "ModelConfig":
        """Load config from JSON file."""
        with open(path) as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def from_yaml(cls, path: str) -> "ModelConfig":
        """Load config from YAML file."""
        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f))

    def __repr__(self) -> str:
        params = self.estimate_parameters()
        return (
            f"ModelConfig(\n"
            f"  model_type='{self.model_type}',\n"
            f"  params={params['total_millions']}M,\n"
            f"  hidden_size={self.hidden_size},\n"
            f"  num_layers={self.num_layers},\n"
            f"  num_attention_heads={self.num_attention_heads},\n"
            f"  num_kv_heads={self.num_kv_heads},\n"
            f"  intermediate_size={self.intermediate_size},\n"
            f"  vocab_size={self.vocab_size},\n"
            f"  max_position_embeddings={self.max_position_embeddings},\n"
            f")"
        )


# ============================================================================
# Predefined Model Size Presets
# ============================================================================

def get_small_config() -> ModelConfig:
    """
    Small model (~25M parameters).
    Good for quick debugging and architecture validation.
    Trains in minutes on a T4 GPU.
    """
    return ModelConfig(
        hidden_size=384,
        num_layers=6,
        num_attention_heads=6,
        num_kv_heads=2,
        intermediate_size=1024,
        max_position_embeddings=512,
        model_type="modern_gpt_small",
    )


def get_base_config() -> ModelConfig:
    """
    Base model (~125M parameters).
    The primary training target. Fits comfortably on a T4 GPU.
    Comparable to GPT-2 Small in parameter count.
    """
    return ModelConfig(
        hidden_size=768,
        num_layers=12,
        num_attention_heads=12,
        num_kv_heads=4,
        intermediate_size=2048,
        max_position_embeddings=1024,
        model_type="modern_gpt_base",
    )


def get_medium_config() -> ModelConfig:
    """
    Medium model (~350M parameters).
    Requires gradient checkpointing and careful batch sizing on T4.
    Comparable to GPT-2 Medium in parameter count.
    """
    return ModelConfig(
        hidden_size=1024,
        num_layers=24,
        num_attention_heads=16,
        num_kv_heads=4,
        intermediate_size=2816,
        max_position_embeddings=2048,
        model_type="modern_gpt_medium",
    )


# Quick-access registry
MODEL_CONFIGS = {
    "small": get_small_config,
    "base": get_base_config,
    "medium": get_medium_config,
}


def get_config(size: str = "base") -> ModelConfig:
    """
    Get a predefined model configuration by size name.

    Args:
        size: One of 'small', 'base', 'medium'

    Returns:
        ModelConfig instance
    """
    if size not in MODEL_CONFIGS:
        raise ValueError(f"Unknown config size '{size}'. Choose from: {list(MODEL_CONFIGS.keys())}")
    return MODEL_CONFIGS[size]()


# ============================================================================
# Training Configuration
# ============================================================================

@dataclass
class TrainingConfig:
    """
    Training hyperparameters for pretraining.

    Designed for Google Colab T4 GPU (16GB VRAM).
    """

    # --- Optimization ---
    learning_rate: float = 6e-4
    min_learning_rate: float = 6e-5          # 10% of peak LR
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_steps: int = 500

    # --- Batch ---
    per_device_batch_size: int = 8
    gradient_accumulation_steps: int = 4     # effective batch = 32

    # --- Schedule ---
    max_steps: int = 50_000
    lr_scheduler_type: str = "cosine"

    # --- Precision ---
    fp16: bool = True                         # T4 optimized
    bf16: bool = False                        # T4 doesn't support bf16

    # --- Checkpointing ---
    save_steps: int = 1_000
    eval_steps: int = 500
    logging_steps: int = 50

    # --- I/O ---
    output_dir: str = "./checkpoints"
    resume_from_checkpoint: Optional[str] = None
    save_total_limit: int = 3                 # Keep only 3 most recent checkpoints

    # --- Wandb ---
    use_wandb: bool = True
    wandb_project: str = "modern-gpt-pretrain"
    wandb_run_name: Optional[str] = None

    @property
    def effective_batch_size(self) -> int:
        return self.per_device_batch_size * self.gradient_accumulation_steps

    def to_dict(self) -> dict:
        return {
            k: v for k, v in self.__dict__.items()
            if not k.startswith("_")
        }

    def save(self, path: str):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)

    @classmethod
    def from_yaml(cls, path: str) -> "TrainingConfig":
        with open(path) as f:
            return cls(**{k: v for k, v in yaml.safe_load(f).items() if k in cls.__dataclass_fields__})
