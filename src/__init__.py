# Pre-train LLM — Source Package
"""
End-to-End LLM: From Pretraining to Alignment

A professional portfolio project demonstrating the full LLM lifecycle:
tokenizer training → pretraining from scratch → continued pretraining →
supervised fine-tuning → DPO alignment → evaluation.

Modules:
    config          — Model configuration dataclasses with size presets
    model           — Modern transformer architecture (RoPE, RMSNorm, SwiGLU, GQA)
    tokenizer_utils — BPE tokenizer training and loading
    data_utils      — FineWeb-Edu streaming and preprocessing
    train_utils     — Training loop, checkpointing, metrics logging
    eval_utils      — Evaluation utilities and benchmark wrappers
"""

__version__ = "0.1.0"
