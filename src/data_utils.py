"""
Data Utilities — Dataset Loading, Streaming, and Preprocessing

Handles data pipeline for all training phases:
    1. Pretraining: FineWeb-Edu streaming with tokenization
    2. SFT: Instruction dataset formatting with chat templates
    3. DPO: Preference pair dataset loading

Key design choices:
    - Streaming mode to avoid downloading full datasets
    - On-the-fly tokenization and packing for efficiency
    - Google Drive checkpoint integration for Colab
"""

from typing import Optional, Iterator, Dict, Any, List
from itertools import islice

from datasets import load_dataset, IterableDataset, Dataset
from transformers import PreTrainedTokenizerFast


# ============================================================================
# Pretraining Data — FineWeb-Edu Streaming
# ============================================================================

def stream_fineweb_edu(
    split: str = "train",
    name: str = "sample-10BT",
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> IterableDataset:
    """
    Stream FineWeb-Edu dataset from HuggingFace Hub.

    FineWeb-Edu is a high-quality, education-focused subset of web text,
    filtered using a classifier trained on Llama-3-70B annotations.

    Available subsets:
        - "sample-10BT": 10 billion tokens (recommended for experiments)
        - "sample-100BT": 100 billion tokens
        - "sample-350BT": 350 billion tokens
        - "default": Full 1.3 trillion tokens

    Args:
        split: Dataset split ("train")
        name: Subset name (controls dataset size)
        max_samples: Limit number of samples (None = all)
        seed: Random seed for shuffling

    Returns:
        IterableDataset streaming text samples
    """
    dataset = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name=name,
        split=split,
        streaming=True,
    )

    # Shuffle with a buffer for randomization
    dataset = dataset.shuffle(seed=seed, buffer_size=10_000)

    if max_samples is not None:
        dataset = dataset.take(max_samples)

    return dataset


def text_iterator_from_dataset(
    dataset: IterableDataset,
    text_column: str = "text",
    batch_size: int = 1000,
) -> Iterator[str]:
    """
    Create a text iterator from a streaming dataset.

    Yields individual text strings, which is the format expected
    by the tokenizer trainer and data collators.

    Args:
        dataset: Streaming dataset
        text_column: Name of the text column
        batch_size: Number of texts to yield per batch

    Yields:
        Text strings from the dataset
    """
    batch = []
    for sample in dataset:
        text = sample.get(text_column, "")
        if text and len(text.strip()) > 50:  # Skip very short texts
            batch.append(text)
            if len(batch) >= batch_size:
                yield from batch
                batch = []

    # Yield remaining
    if batch:
        yield from batch


# ============================================================================
# Tokenized Pretraining Dataset
# ============================================================================

def create_pretraining_dataset(
    dataset: IterableDataset,
    tokenizer: PreTrainedTokenizerFast,
    max_length: int = 1024,
    text_column: str = "text",
) -> IterableDataset:
    """
    Create a tokenized, packed dataset for pretraining.

    This function:
    1. Tokenizes each text sample
    2. Concatenates all tokens into a single stream
    3. Chunks into fixed-length sequences (packing)

    Packing is crucial for training efficiency — it ensures every
    sequence is exactly `max_length` tokens with no padding waste.

    Args:
        dataset: Streaming text dataset
        tokenizer: Trained tokenizer
        max_length: Sequence length for training
        text_column: Column name containing text

    Returns:
        IterableDataset yielding {input_ids, attention_mask, labels}
    """

    def tokenize_and_pack(examples):
        """Tokenize and concatenate into fixed-length chunks."""
        # Tokenize without special tokens (we'll handle BOS/EOS in packing)
        tokenized = tokenizer(
            examples[text_column],
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
        )

        # Concatenate all token sequences with EOS separator
        all_ids = []
        eos_id = tokenizer.eos_token_id
        for ids in tokenized["input_ids"]:
            all_ids.extend(ids)
            all_ids.append(eos_id)

        # Chunk into fixed-length sequences
        chunks = []
        for i in range(0, len(all_ids) - max_length, max_length):
            chunk = all_ids[i: i + max_length]
            if len(chunk) == max_length:
                chunks.append(chunk)

        return {
            "input_ids": chunks,
            "labels": chunks,  # For causal LM, labels = input_ids (shifted internally by model)
            "attention_mask": [[1] * max_length for _ in chunks],
        }

    # Apply tokenization and packing
    tokenized_dataset = dataset.map(
        tokenize_and_pack,
        batched=True,
        batch_size=100,
        remove_columns=dataset.column_names if hasattr(dataset, 'column_names') else [text_column],
    )

    return tokenized_dataset


# ============================================================================
# SFT Data — Instruction Following
# ============================================================================

def format_chat_template(
    example: Dict[str, Any],
    system_message: str = "You are a helpful, harmless, and honest assistant.",
) -> str:
    """
    Format a conversation into a chat template string.

    Uses the ChatML-style format:
        <|im_start|>system
        {system_message}<|im_end|>
        <|im_start|>user
        {user_message}<|im_end|>
        <|im_start|>assistant
        {assistant_message}<|im_end|>

    Args:
        example: Dictionary with conversation data
        system_message: System prompt

    Returns:
        Formatted chat string
    """
    chat = f"<|im_start|>system\n{system_message}<|im_end|>\n"

    # Handle different dataset formats
    if "messages" in example:
        for msg in example["messages"]:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            chat += f"<|im_start|>{role}\n{content}<|im_end|>\n"
    elif "prompt" in example and "response" in example:
        chat += f"<|im_start|>user\n{example['prompt']}<|im_end|>\n"
        chat += f"<|im_start|>assistant\n{example['response']}<|im_end|>\n"
    elif "instruction" in example:
        instruction = example["instruction"]
        if example.get("input"):
            instruction += f"\n\nInput: {example['input']}"
        chat += f"<|im_start|>user\n{instruction}<|im_end|>\n"
        chat += f"<|im_start|>assistant\n{example.get('output', '')}<|im_end|>\n"

    return chat


def load_sft_dataset(
    dataset_name: str = "HuggingFaceH4/ultrachat_200k",
    split: str = "train_sft",
    max_samples: Optional[int] = None,
    tokenizer: Optional[PreTrainedTokenizerFast] = None,
    max_length: int = 1024,
) -> Dataset:
    """
    Load and prepare an instruction-following dataset for SFT.

    Args:
        dataset_name: HuggingFace dataset name
        split: Dataset split
        max_samples: Maximum number of samples
        tokenizer: Tokenizer for length filtering
        max_length: Maximum sequence length

    Returns:
        Processed Dataset ready for SFTTrainer
    """
    dataset = load_dataset(dataset_name, split=split)

    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))

    # Format with chat template
    dataset = dataset.map(
        lambda x: {"text": format_chat_template(x)},
        remove_columns=dataset.column_names,
    )

    # Optional: filter by length
    if tokenizer:
        def filter_by_length(example):
            tokens = tokenizer.encode(example["text"], add_special_tokens=False)
            return len(tokens) <= max_length

        dataset = dataset.filter(filter_by_length)

    return dataset


# ============================================================================
# DPO Data — Preference Pairs
# ============================================================================

def load_dpo_dataset(
    dataset_name: str = "argilla/ultrafeedback-binarized-preferences-cleaned",
    split: str = "train",
    max_samples: Optional[int] = None,
) -> Dataset:
    """
    Load a preference dataset for DPO training.

    DPO requires triplets of (prompt, chosen_response, rejected_response)
    where 'chosen' is preferred over 'rejected'.

    Args:
        dataset_name: HuggingFace dataset name
        split: Dataset split
        max_samples: Maximum number of samples

    Returns:
        Dataset with columns: prompt, chosen, rejected
    """
    dataset = load_dataset(dataset_name, split=split)

    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))

    def format_dpo_example(example):
        """Extract prompt, chosen, and rejected from the dataset."""
        prompt = ""
        chosen = ""
        rejected = ""

        if "chosen" in example and "rejected" in example:
            # Standard format with message lists
            if isinstance(example["chosen"], list):
                # Extract from message format
                for msg in example["chosen"]:
                    if msg["role"] == "user":
                        prompt = msg["content"]
                    elif msg["role"] == "assistant":
                        chosen = msg["content"]

                for msg in example["rejected"]:
                    if msg["role"] == "assistant":
                        rejected = msg["content"]
            else:
                # Simple string format
                prompt = example.get("prompt", "")
                chosen = example["chosen"]
                rejected = example["rejected"]

        return {
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
        }

    dataset = dataset.map(
        format_dpo_example,
        remove_columns=dataset.column_names,
    )

    # Filter out empty entries
    dataset = dataset.filter(
        lambda x: len(x["prompt"]) > 0 and len(x["chosen"]) > 0 and len(x["rejected"]) > 0
    )

    return dataset


# ============================================================================
# Data Utilities
# ============================================================================

def get_dataset_stats(dataset) -> dict:
    """
    Get basic statistics about a dataset.

    Works with both regular and streaming datasets.

    Args:
        dataset: HuggingFace Dataset or IterableDataset

    Returns:
        Dictionary with dataset statistics
    """
    stats = {
        "type": type(dataset).__name__,
        "columns": list(dataset.column_names) if hasattr(dataset, 'column_names') else "unknown",
    }

    if hasattr(dataset, "__len__"):
        stats["num_samples"] = len(dataset)

    return stats
