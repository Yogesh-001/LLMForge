"""
Training Utilities — Checkpointing, Metrics, and Colab Integration

Provides utilities for managing the training lifecycle:
    1. Checkpoint saving/loading with Google Drive integration
    2. Training metrics tracking and visualization
    3. Learning rate scheduling helpers
    4. Colab-specific session management

Designed for multi-session training on Google Colab free tier,
where sessions are ephemeral and can disconnect at any time.
"""

import os
import json
import time
import math
import shutil
from pathlib import Path
from typing import Optional, Dict, List, Any
from dataclasses import dataclass, field
from datetime import datetime

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np


# ============================================================================
# Training Metrics Tracker
# ============================================================================

@dataclass
class TrainingMetrics:
    """
    Tracks and stores training metrics across multiple sessions.

    Persists metrics to disk so they survive Colab disconnections.
    """
    losses: List[float] = field(default_factory=list)
    learning_rates: List[float] = field(default_factory=list)
    steps: List[int] = field(default_factory=list)
    val_losses: List[float] = field(default_factory=list)
    val_steps: List[int] = field(default_factory=list)
    tokens_per_sec: List[float] = field(default_factory=list)
    grad_norms: List[float] = field(default_factory=list)
    start_time: Optional[float] = None
    total_tokens: int = 0
    total_steps: int = 0

    def log_step(
        self,
        step: int,
        loss: float,
        lr: float,
        tokens_sec: float = 0.0,
        grad_norm: float = 0.0,
    ):
        """Log metrics for a training step."""
        self.steps.append(step)
        self.losses.append(loss)
        self.learning_rates.append(lr)
        self.tokens_per_sec.append(tokens_sec)
        self.grad_norms.append(grad_norm)
        self.total_steps = step

    def log_validation(self, step: int, val_loss: float):
        """Log validation metrics."""
        self.val_steps.append(step)
        self.val_losses.append(val_loss)

    def save(self, filepath: str):
        """Save metrics to JSON."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "losses": self.losses,
            "learning_rates": self.learning_rates,
            "steps": self.steps,
            "val_losses": self.val_losses,
            "val_steps": self.val_steps,
            "tokens_per_sec": self.tokens_per_sec,
            "grad_norms": self.grad_norms,
            "total_tokens": self.total_tokens,
            "total_steps": self.total_steps,
        }
        with open(filepath, "w") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, filepath: str) -> "TrainingMetrics":
        """Load metrics from JSON."""
        with open(filepath) as f:
            data = json.load(f)
        metrics = cls()
        for key, value in data.items():
            if hasattr(metrics, key):
                setattr(metrics, key, value)
        return metrics


# ============================================================================
# Training Visualization
# ============================================================================

def plot_training_curves(
    metrics: TrainingMetrics,
    title: str = "Training Progress",
    save_path: Optional[str] = None,
    show: bool = True,
) -> None:
    """
    Plot comprehensive training curves.

    Creates a 2x2 grid showing:
        - Training loss (with smoothing)
        - Learning rate schedule
        - Validation loss
        - Throughput (tokens/sec)

    Args:
        metrics: TrainingMetrics object
        title: Plot title
        save_path: Path to save the figure
        show: Whether to display the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(title, fontsize=16, fontweight="bold")

    # Color scheme
    colors = {
        "train": "#3b82f6",
        "val": "#ef4444",
        "lr": "#10b981",
        "throughput": "#f59e0b",
        "smooth": "#1e40af",
    }

    # 1. Training Loss
    ax = axes[0, 0]
    if metrics.steps and metrics.losses:
        ax.plot(metrics.steps, metrics.losses, alpha=0.3, color=colors["train"], label="Raw")

        # Exponential moving average for smoothing
        if len(metrics.losses) > 10:
            smoothed = _ema_smooth(metrics.losses, alpha=0.05)
            ax.plot(metrics.steps, smoothed, color=colors["smooth"], linewidth=2, label="Smoothed")

        ax.set_xlabel("Step")
        ax.set_ylabel("Loss")
        ax.set_title("Training Loss")
        ax.legend()
        ax.grid(True, alpha=0.3)

    # 2. Learning Rate
    ax = axes[0, 1]
    if metrics.steps and metrics.learning_rates:
        ax.plot(metrics.steps, metrics.learning_rates, color=colors["lr"], linewidth=2)
        ax.set_xlabel("Step")
        ax.set_ylabel("Learning Rate")
        ax.set_title("Learning Rate Schedule")
        ax.grid(True, alpha=0.3)
        ax.ticklabel_format(style="scientific", axis="y", scilimits=(0, 0))

    # 3. Validation Loss
    ax = axes[1, 0]
    if metrics.val_steps and metrics.val_losses:
        ax.plot(metrics.val_steps, metrics.val_losses, "o-", color=colors["val"], linewidth=2, markersize=4)
        ax.set_xlabel("Step")
        ax.set_ylabel("Validation Loss")
        ax.set_title("Validation Loss")
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, "No validation data yet", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Validation Loss")

    # 4. Throughput
    ax = axes[1, 1]
    if metrics.steps and metrics.tokens_per_sec:
        non_zero = [(s, t) for s, t in zip(metrics.steps, metrics.tokens_per_sec) if t > 0]
        if non_zero:
            steps, tps = zip(*non_zero)
            ax.plot(steps, tps, color=colors["throughput"], alpha=0.5)
            if len(tps) > 10:
                smoothed = _ema_smooth(list(tps), alpha=0.1)
                ax.plot(steps, smoothed, color=colors["throughput"], linewidth=2)
            ax.set_xlabel("Step")
            ax.set_ylabel("Tokens/sec")
            ax.set_title("Training Throughput")
            ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Training curves saved to {save_path}")

    if show:
        plt.show()

    plt.close()


def _ema_smooth(values: list, alpha: float = 0.1) -> list:
    """Exponential moving average smoothing."""
    smoothed = []
    last = values[0]
    for v in values:
        last = alpha * v + (1 - alpha) * last
        smoothed.append(last)
    return smoothed


# ============================================================================
# Checkpoint Management
# ============================================================================

class CheckpointManager:
    """
    Manages model checkpoints with Google Drive integration.

    Key features:
    - Saves model, optimizer, scheduler, and training state
    - Copies checkpoints to Google Drive for persistence
    - Handles checkpoint rotation (keeps N most recent)
    - Supports seamless resume after Colab disconnection
    """

    def __init__(
        self,
        output_dir: str,
        drive_dir: Optional[str] = None,
        max_checkpoints: int = 3,
    ):
        """
        Args:
            output_dir: Local directory for checkpoints
            drive_dir: Google Drive directory (e.g., /content/drive/MyDrive/checkpoints)
            max_checkpoints: Maximum number of checkpoints to keep
        """
        self.output_dir = Path(output_dir)
        self.drive_dir = Path(drive_dir) if drive_dir else None
        self.max_checkpoints = max_checkpoints

        self.output_dir.mkdir(parents=True, exist_ok=True)
        if self.drive_dir:
            self.drive_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        step: int,
        metrics: TrainingMetrics,
        config: Any = None,
    ):
        """
        Save a complete training checkpoint.

        Args:
            model: The model
            optimizer: The optimizer
            scheduler: The learning rate scheduler
            step: Current training step
            metrics: Training metrics object
            config: Model configuration
        """
        checkpoint_dir = self.output_dir / f"checkpoint-{step}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Save model weights
        torch.save(model.state_dict(), checkpoint_dir / "model.pt")

        # Save optimizer and scheduler state
        torch.save({
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler else None,
            "step": step,
            "timestamp": datetime.now().isoformat(),
        }, checkpoint_dir / "training_state.pt")

        # Save metrics
        metrics.save(str(checkpoint_dir / "metrics.json"))

        # Save config
        if config is not None and hasattr(config, "save"):
            config.save(str(checkpoint_dir / "config.json"))

        print(f"💾 Checkpoint saved: {checkpoint_dir}")

        # Copy to Google Drive
        if self.drive_dir:
            drive_checkpoint = self.drive_dir / f"checkpoint-{step}"
            if drive_checkpoint.exists():
                shutil.rmtree(drive_checkpoint)
            shutil.copytree(checkpoint_dir, drive_checkpoint)
            print(f"☁️  Synced to Drive: {drive_checkpoint}")

        # Rotate old checkpoints
        self._rotate_checkpoints()

    def load_latest_checkpoint(
        self,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        device: str = "cpu",
    ) -> Optional[Dict]:
        """
        Load the most recent checkpoint.

        Checks both local directory and Google Drive, preferring the
        most recent one by step number.

        Returns:
            Dictionary with checkpoint info, or None if no checkpoint found
        """
        checkpoint_dir = self._find_latest_checkpoint()

        if checkpoint_dir is None:
            print("No checkpoint found. Starting from scratch.")
            return None

        print(f"📂 Loading checkpoint: {checkpoint_dir}")

        # Load model weights
        model_path = checkpoint_dir / "model.pt"
        if model_path.exists():
            state_dict = torch.load(model_path, map_location=device, weights_only=True)
            model.load_state_dict(state_dict)
            print("  ✓ Model weights loaded")

        # Load training state
        state_path = checkpoint_dir / "training_state.pt"
        result = {"step": 0}
        if state_path.exists():
            state = torch.load(state_path, map_location=device, weights_only=False)
            if optimizer:
                optimizer.load_state_dict(state["optimizer"])
                print("  ✓ Optimizer state loaded")
            if scheduler and state.get("scheduler"):
                scheduler.load_state_dict(state["scheduler"])
                print("  ✓ Scheduler state loaded")
            result["step"] = state["step"]
            result["timestamp"] = state.get("timestamp", "unknown")

        # Load metrics
        metrics_path = checkpoint_dir / "metrics.json"
        if metrics_path.exists():
            result["metrics"] = TrainingMetrics.load(str(metrics_path))
            print("  ✓ Metrics loaded")

        print(f"  → Resuming from step {result['step']}")
        return result

    def _find_latest_checkpoint(self) -> Optional[Path]:
        """Find the most recent checkpoint directory."""
        candidates = []

        # Check local directory
        for d in self.output_dir.iterdir():
            if d.is_dir() and d.name.startswith("checkpoint-"):
                try:
                    step = int(d.name.split("-")[1])
                    candidates.append((step, d))
                except (ValueError, IndexError):
                    continue

        # Check Google Drive
        if self.drive_dir and self.drive_dir.exists():
            for d in self.drive_dir.iterdir():
                if d.is_dir() and d.name.startswith("checkpoint-"):
                    try:
                        step = int(d.name.split("-")[1])
                        candidates.append((step, d))
                    except (ValueError, IndexError):
                        continue

        if not candidates:
            return None

        # Return the one with highest step
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]

    def _rotate_checkpoints(self):
        """Remove old checkpoints, keeping only `max_checkpoints` most recent."""
        checkpoints = []
        for d in self.output_dir.iterdir():
            if d.is_dir() and d.name.startswith("checkpoint-"):
                try:
                    step = int(d.name.split("-")[1])
                    checkpoints.append((step, d))
                except (ValueError, IndexError):
                    continue

        checkpoints.sort(key=lambda x: x[0], reverse=True)

        # Remove excess checkpoints
        for _, path in checkpoints[self.max_checkpoints:]:
            shutil.rmtree(path)
            print(f"🗑️  Removed old checkpoint: {path.name}")


# ============================================================================
# Learning Rate Schedulers
# ============================================================================

def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.1,
) -> torch.optim.lr_scheduler.LambdaLR:
    """
    Cosine learning rate schedule with linear warmup.

    This is the standard schedule used for pretraining LLMs:
    1. Linear warmup from 0 to peak LR over `warmup_steps`
    2. Cosine decay from peak LR to `min_lr` over remaining steps

    Args:
        optimizer: The optimizer
        warmup_steps: Number of warmup steps
        total_steps: Total training steps
        min_lr_ratio: Minimum LR as a fraction of peak LR (default: 10%)

    Returns:
        Learning rate scheduler
    """
    def lr_lambda(step: int) -> float:
        # Linear warmup
        if step < warmup_steps:
            return step / max(1, warmup_steps)

        # Cosine decay
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))

        # Scale between min_lr_ratio and 1.0
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ============================================================================
# Colab Utilities
# ============================================================================

def setup_colab_environment() -> dict:
    """
    Set up the training environment for Google Colab.

    - Checks GPU availability and type
    - Mounts Google Drive (if available)
    - Returns environment info

    Returns:
        Dictionary with environment information
    """
    env_info = {
        "gpu_available": torch.cuda.is_available(),
        "gpu_name": None,
        "gpu_memory_gb": None,
        "colab": False,
        "drive_mounted": False,
        "drive_path": None,
    }

    if torch.cuda.is_available():
        env_info["gpu_name"] = torch.cuda.get_device_name(0)
        env_info["gpu_memory_gb"] = round(
            torch.cuda.get_device_properties(0).total_mem / 1e9, 1
        )

    # Check if running in Colab
    try:
        import google.colab
        env_info["colab"] = True

        # Mount Google Drive
        try:
            from google.colab import drive
            drive.mount("/content/drive")
            env_info["drive_mounted"] = True
            env_info["drive_path"] = "/content/drive/MyDrive"
        except Exception:
            pass
    except ImportError:
        pass

    # Print environment summary
    print("=" * 50)
    print("🖥️  Training Environment")
    print("=" * 50)
    print(f"  GPU: {env_info['gpu_name'] or 'None (CPU only)'}")
    if env_info["gpu_memory_gb"]:
        print(f"  VRAM: {env_info['gpu_memory_gb']} GB")
    print(f"  Colab: {'Yes' if env_info['colab'] else 'No'}")
    print(f"  Drive: {'Mounted' if env_info['drive_mounted'] else 'Not mounted'}")
    print(f"  PyTorch: {torch.__version__}")
    print("=" * 50)

    return env_info


def estimate_training_time(
    model: nn.Module,
    batch_size: int,
    seq_length: int,
    total_steps: int,
    device: str = "cuda",
) -> dict:
    """
    Estimate total training time by running a few warmup steps.

    Args:
        model: The model
        batch_size: Per-device batch size
        seq_length: Sequence length
        total_steps: Total training steps planned
        device: Device to benchmark on

    Returns:
        Dictionary with timing estimates
    """
    model = model.to(device)
    model.train()

    # Create dummy data
    dummy_input = torch.randint(0, 1000, (batch_size, seq_length), device=device)

    # Warmup
    for _ in range(3):
        with torch.cuda.amp.autocast(enabled=True):
            output = model(dummy_input, labels=dummy_input)
            loss = output["loss"]
        loss.backward()
        model.zero_grad()

    # Benchmark
    torch.cuda.synchronize()
    times = []

    for _ in range(10):
        start = time.time()
        with torch.cuda.amp.autocast(enabled=True):
            output = model(dummy_input, labels=dummy_input)
            loss = output["loss"]
        loss.backward()
        model.zero_grad()
        torch.cuda.synchronize()
        times.append(time.time() - start)

    avg_step_time = np.mean(times)
    tokens_per_step = batch_size * seq_length
    tokens_per_sec = tokens_per_step / avg_step_time

    total_time_hours = (avg_step_time * total_steps) / 3600

    return {
        "avg_step_time_ms": round(avg_step_time * 1000, 1),
        "tokens_per_sec": round(tokens_per_sec),
        "total_time_hours": round(total_time_hours, 1),
        "colab_sessions_needed": math.ceil(total_time_hours / 4),  # ~4 hours per session
        "gpu_memory_used_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }
