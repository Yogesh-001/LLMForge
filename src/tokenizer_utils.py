"""
Tokenizer Utilities — BPE Tokenizer Training and Management

Provides utilities for:
    1. Training a custom BPE tokenizer from scratch using HuggingFace `tokenizers`
    2. Loading and using the trained tokenizer
    3. Analyzing tokenizer quality (compression ratio, fertility)
    4. Converting between HuggingFace tokenizer formats

The tokenizer design follows modern conventions:
    - Byte-level BPE (handles any UTF-8 text without UNK tokens)
    - Special tokens for chat/instruction formatting
    - 32K vocabulary (standard for small-medium models)
"""

import os
import json
from pathlib import Path
from typing import Optional, List, Iterator
from collections import Counter

from tokenizers import (
    Tokenizer,
    models,
    trainers,
    pre_tokenizers,
    decoders,
    processors,
)
from transformers import PreTrainedTokenizerFast


# ============================================================================
# Special Tokens
# ============================================================================

SPECIAL_TOKENS = {
    "pad_token": "<|pad|>",
    "bos_token": "<|bos|>",
    "eos_token": "<|eos|>",
    "unk_token": "<|unk|>",
    # Chat/instruction tokens (for SFT stage)
    "additional_special_tokens": [
        "<|im_start|>",
        "<|im_end|>",
        "<|system|>",
        "<|user|>",
        "<|assistant|>",
    ],
}


# ============================================================================
# Tokenizer Training
# ============================================================================

def train_bpe_tokenizer(
    text_iterator: Iterator[str],
    vocab_size: int = 32_000,
    min_frequency: int = 2,
    save_dir: str = "./tokenizer",
    show_progress: bool = True,
) -> Tokenizer:
    """
    Train a Byte-Level BPE tokenizer from scratch.

    This creates a tokenizer similar to those used in GPT-2, LLaMA, and Mistral:
    - Byte-level BPE means every byte is a token, so there are no UNK tokens
    - The merges are learned from the training corpus
    - Special tokens are added for padding, BOS, EOS, and chat formatting

    Args:
        text_iterator: Iterator yielding text strings for training
        vocab_size: Target vocabulary size (32K is standard for small models)
        min_frequency: Minimum frequency for a merge to be learned
        save_dir: Directory to save the trained tokenizer
        show_progress: Show training progress

    Returns:
        Trained Tokenizer object
    """
    # Initialize a byte-level BPE model
    tokenizer = Tokenizer(models.BPE())

    # Pre-tokenization: split on whitespace + punctuation (byte-level)
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

    # Decoder: inverse of byte-level encoding
    tokenizer.decoder = decoders.ByteLevel()

    # Post-processor: add BOS/EOS tokens
    # (will be configured after training when we know the token IDs)

    # Collect all special token strings
    all_special = [
        SPECIAL_TOKENS["pad_token"],
        SPECIAL_TOKENS["bos_token"],
        SPECIAL_TOKENS["eos_token"],
        SPECIAL_TOKENS["unk_token"],
    ] + SPECIAL_TOKENS["additional_special_tokens"]

    # Configure the trainer
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=all_special,
        show_progress=show_progress,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    # Train the tokenizer
    print(f"Training BPE tokenizer with vocab_size={vocab_size}...")
    tokenizer.train_from_iterator(text_iterator, trainer=trainer)

    # Configure post-processing with BOS/EOS
    bos_id = tokenizer.token_to_id(SPECIAL_TOKENS["bos_token"])
    eos_id = tokenizer.token_to_id(SPECIAL_TOKENS["eos_token"])

    tokenizer.post_processor = processors.TemplateProcessing(
        single=f"{SPECIAL_TOKENS['bos_token']}:0 $A:0 {SPECIAL_TOKENS['eos_token']}:0",
        pair=f"{SPECIAL_TOKENS['bos_token']}:0 $A:0 {SPECIAL_TOKENS['eos_token']}:0 "
             f"{SPECIAL_TOKENS['bos_token']}:1 $B:1 {SPECIAL_TOKENS['eos_token']}:1",
        special_tokens=[
            (SPECIAL_TOKENS["bos_token"], bos_id),
            (SPECIAL_TOKENS["eos_token"], eos_id),
        ],
    )

    # Enable padding
    pad_id = tokenizer.token_to_id(SPECIAL_TOKENS["pad_token"])
    tokenizer.enable_padding(pad_id=pad_id, pad_token=SPECIAL_TOKENS["pad_token"])

    # Save
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_path = str(save_dir / "tokenizer.json")
    tokenizer.save(tokenizer_path)

    print(f"Tokenizer saved to {tokenizer_path}")
    print(f"Vocabulary size: {tokenizer.get_vocab_size()}")

    return tokenizer


def convert_to_hf_tokenizer(
    tokenizer_path: str,
    save_dir: Optional[str] = None,
) -> PreTrainedTokenizerFast:
    """
    Convert a raw HuggingFace `tokenizers` tokenizer to a
    `PreTrainedTokenizerFast` for compatibility with HuggingFace Trainer.

    Args:
        tokenizer_path: Path to the tokenizer.json file
        save_dir: Optional directory to save the HF tokenizer

    Returns:
        PreTrainedTokenizerFast instance
    """
    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=tokenizer_path,
        bos_token=SPECIAL_TOKENS["bos_token"],
        eos_token=SPECIAL_TOKENS["eos_token"],
        pad_token=SPECIAL_TOKENS["pad_token"],
        unk_token=SPECIAL_TOKENS["unk_token"],
        additional_special_tokens=SPECIAL_TOKENS["additional_special_tokens"],
    )

    # Set padding side (left for generation, right for training)
    hf_tokenizer.padding_side = "right"

    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        hf_tokenizer.save_pretrained(str(save_dir))
        print(f"HF tokenizer saved to {save_dir}")

    return hf_tokenizer


def load_tokenizer(tokenizer_dir: str) -> PreTrainedTokenizerFast:
    """
    Load a saved HuggingFace tokenizer.

    Args:
        tokenizer_dir: Directory containing the saved tokenizer files

    Returns:
        PreTrainedTokenizerFast instance
    """
    return PreTrainedTokenizerFast.from_pretrained(tokenizer_dir)


# ============================================================================
# Tokenizer Analysis
# ============================================================================

def analyze_tokenizer(
    tokenizer: PreTrainedTokenizerFast,
    sample_texts: List[str],
) -> dict:
    """
    Analyze tokenizer quality on sample texts.

    Computes:
        - Compression ratio: bytes per token (higher = more efficient)
        - Fertility: tokens per word (lower = more efficient)
        - Token length distribution
        - Special token IDs

    Args:
        tokenizer: The tokenizer to analyze
        sample_texts: List of sample texts for analysis

    Returns:
        Dictionary with analysis results
    """
    total_chars = 0
    total_bytes = 0
    total_tokens = 0
    total_words = 0
    token_lengths = []

    for text in sample_texts:
        encoded = tokenizer.encode(text, add_special_tokens=False)
        tokens = tokenizer.convert_ids_to_tokens(encoded)

        total_chars += len(text)
        total_bytes += len(text.encode("utf-8"))
        total_tokens += len(encoded)
        total_words += len(text.split())

        for token in tokens:
            token_lengths.append(len(token))

    # Token length distribution
    length_counter = Counter(token_lengths)
    length_dist = dict(sorted(length_counter.items())[:20])

    return {
        "vocab_size": tokenizer.vocab_size,
        "total_chars": total_chars,
        "total_bytes": total_bytes,
        "total_tokens": total_tokens,
        "total_words": total_words,
        "compression_ratio": round(total_bytes / total_tokens, 2) if total_tokens > 0 else 0,
        "fertility": round(total_tokens / total_words, 2) if total_words > 0 else 0,
        "chars_per_token": round(total_chars / total_tokens, 2) if total_tokens > 0 else 0,
        "token_length_distribution": length_dist,
        "special_tokens": {
            "pad": {"token": tokenizer.pad_token, "id": tokenizer.pad_token_id},
            "bos": {"token": tokenizer.bos_token, "id": tokenizer.bos_token_id},
            "eos": {"token": tokenizer.eos_token, "id": tokenizer.eos_token_id},
            "unk": {"token": tokenizer.unk_token, "id": tokenizer.unk_token_id},
        },
    }


def visualize_tokenization(
    tokenizer: PreTrainedTokenizerFast,
    text: str,
    add_special_tokens: bool = True,
) -> str:
    """
    Create a visual representation of how text is tokenized.

    Returns a formatted string showing each token with its ID.
    Useful for debugging and demonstration in notebooks.

    Args:
        tokenizer: The tokenizer
        text: Text to tokenize
        add_special_tokens: Whether to include BOS/EOS

    Returns:
        Formatted string showing tokenization
    """
    encoded = tokenizer.encode(text, add_special_tokens=add_special_tokens)
    tokens = tokenizer.convert_ids_to_tokens(encoded)

    lines = [f"Input: {text!r}", f"Tokens ({len(encoded)}):"]
    for i, (token, token_id) in enumerate(zip(tokens, encoded)):
        decoded = tokenizer.decode([token_id])
        lines.append(f"  [{i:3d}] ID={token_id:5d}  token={token!r:20s}  decoded={decoded!r}")

    return "\n".join(lines)
