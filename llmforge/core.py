"""First framework milestone: deterministic, bounded pretraining experiments.

The pilot API operates on in-memory, fixed-length token blocks.
Streaming, restartable training and Hub export are separate future milestones.
"""
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Iterable
import json
import math
import time

import torch
from src.config import ModelConfig
from src.model import ModernGPT


def pack_tokens(documents: Iterable[Iterable[int]], *, eos_id: int,
                block_size: int, max_blocks: int) -> torch.Tensor:
    """Pack documents across boundaries, retaining every complete block.

    Append EOS to each document. The final incomplete block is discarded.
    Bounded by max_blocks; suitable for small local experiments.
    """
    if block_size < 2 or max_blocks < 1:
        raise ValueError("block_size must be >= 2 and max_blocks >= 1")
    blocks, pending = [], []
    for document in documents:
        for token in chain(document, (eos_id,)):
            pending.append(token)
            if len(pending) == block_size:
                blocks.append(pending)
                pending = []
                if len(blocks) == max_blocks:
                    return torch.tensor(blocks, dtype=torch.long)
    if not blocks:
        raise ValueError("Corpus does not contain one complete token block")
    return torch.tensor(blocks, dtype=torch.long)


@dataclass(frozen=True)
class PretrainConfig:
    steps: int = 20
    batch_size: int = 4
    gradient_accumulation_steps: int = 1
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    seed: int = 42

    def __post_init__(self):
        for name in ("steps", "batch_size", "gradient_accumulation_steps"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("learning_rate", "grad_clip"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")


class Forge:
    """Own the model lifecycle for an experiment, without notebook state."""

    def __init__(self, config: ModelConfig, *, device: str = "cpu", seed: int = 42):
        self.config = config
        self.device = torch.device(device)
        self.seed = seed
        self.model = None
        self.history = []

    def build_model(self) -> ModernGPT:
        torch.manual_seed(self.seed)
        self.model = ModernGPT(self.config).to(self.device)
        self.history = []
        return self.model

    def _require_model(self):
        if self.model is None:
            raise RuntimeError("Call build_model() first")
        return self.model

    def _validate_blocks(self, blocks):
        if not isinstance(blocks, torch.Tensor) or blocks.dtype != torch.long:
            raise ValueError("Token blocks must be a torch.long tensor")
        if blocks.ndim != 2 or blocks.shape[0] == 0:
            raise ValueError("Token blocks must be nonempty [examples, length]")
        if not 2 <= blocks.shape[1] <= self.config.max_position_embeddings:
            raise ValueError("Block length must be within the model context")
        if blocks.min().item() < 0 or blocks.max().item() >= self.config.vocab_size:
            raise ValueError("Token IDs must be within the model vocabulary")
        return blocks.cpu()

    def prepare_data(self, documents, *, block_size: int, max_blocks: int):
        """Pack already-tokenized documents; split train/validation upstream."""
        if block_size > self.config.max_position_embeddings:
            raise ValueError("Block size exceeds model context")
        return self._validate_blocks(pack_tokens(
            documents, eos_id=self.config.eos_token_id,
            block_size=block_size, max_blocks=max_blocks))

    def pretrain(self, train_blocks, settings: PretrainConfig = PretrainConfig()):
        """Run fixed-step AdamW pretraining; return measured per-step metrics.

        Each call starts a new optimizer on current weights. It is not a
        checkpoint-resume API. Sampling is with replacement and no padding.
        """
        model = self._require_model()
        blocks = self._validate_blocks(train_blocks)
        rng = torch.Generator().manual_seed(settings.seed)
        torch.manual_seed(settings.seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate,
                                      weight_decay=settings.weight_decay)
        model.train()
        self.history = []
        total_targets = 0
        for step in range(1, settings.steps + 1):
            started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            targets = 0
            for _ in range(settings.gradient_accumulation_steps):
                indices = torch.randint(len(blocks), (settings.batch_size,), generator=rng)
                batch = blocks[indices].to(self.device)
                loss = model(batch, labels=batch)["loss"]
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at step {step}")
                (loss / settings.gradient_accumulation_steps).backward()
                loss_sum += loss.detach().item()
                targets += batch.shape[0] * (batch.shape[1] - 1)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings.grad_clip,
                                                 error_if_nonfinite=True)
            optimizer.step()
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            elapsed = time.perf_counter() - started
            total_targets += targets
            self.history.append({"step": step,
                                 "loss": loss_sum / settings.gradient_accumulation_steps,
                                 "gradient_norm": norm.item(),
                                 "target_tokens": total_targets,
                                 "target_tokens_per_second": targets / max(elapsed, 1e-9)})
        return list(self.history)

    @torch.no_grad()
    def evaluate(self, validation_blocks, *, batch_size: int = 8):
        """Compute token-weighted validation loss and perplexity."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        model = self._require_model()
        blocks = self._validate_blocks(validation_blocks)
        was_training = model.training
        model.eval()
        nll, targets = 0.0, 0
        try:
            for batch in blocks.split(batch_size):
                batch = batch.to(self.device)
                loss = model(batch, labels=batch)["loss"].item()
                count = batch.shape[0] * (batch.shape[1] - 1)
                nll += loss * count
                targets += count
        finally:
            model.train(was_training)
        mean = nll / targets
        return {"loss": mean, "perplexity": math.exp(mean), "target_tokens": targets}

    def save(self, directory):
        """Save local weights, configuration and metrics (not a Hub export)."""
        model = self._require_model()
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        self.config.save(str(path / "config.json"))
        torch.save(model.state_dict(), path / "model.pt")
        (path / "training_metrics.json").write_text(json.dumps(self.history, indent=2))
        return path

    @classmethod
    def load(cls, directory, *, device="cpu"):
        """Reconstruct a local model from weights and config."""
        path = Path(directory)
        forge = cls(ModelConfig.from_json(str(path / "config.json")), device=device)
        model = forge.build_model()
        model.load_state_dict(torch.load(path / "model.pt", map_location=device,
                                         weights_only=True))
        metrics = path / "training_metrics.json"
        if metrics.exists():
            forge.history = json.loads(metrics.read_text())
        return forge
