"""
Evaluation Utilities — Benchmarking and Quality Assessment

Provides utilities for evaluating language models across all training stages:
    1. Perplexity computation on held-out data
    2. Text generation quality assessment
    3. lm-eval-harness benchmark wrapper
    4. Side-by-side model comparison (SFT vs DPO)
    5. Win-rate analysis using LLM-as-judge
"""

import json
import time
from pathlib import Path
from typing import Optional, List, Dict, Any

import torch
import torch.nn.functional as F
from tqdm import tqdm


# ============================================================================
# Perplexity Evaluation
# ============================================================================

@torch.no_grad()
def compute_perplexity(
    model,
    eval_dataloader,
    device: str = "cuda",
    max_batches: Optional[int] = None,
) -> dict:
    """
    Compute perplexity on an evaluation dataset.

    Perplexity = exp(average cross-entropy loss)
    Lower perplexity = better language modeling capability.

    Args:
        model: The language model (must have forward() returning {"loss": ...})
        eval_dataloader: DataLoader yielding batches with input_ids and labels
        device: Device for computation
        max_batches: Maximum number of batches to evaluate

    Returns:
        Dictionary with perplexity and related metrics
    """
    model.eval()
    model = model.to(device)

    total_loss = 0.0
    total_tokens = 0
    num_batches = 0

    for batch in tqdm(eval_dataloader, desc="Computing perplexity", leave=False):
        if max_batches and num_batches >= max_batches:
            break

        input_ids = batch["input_ids"].to(device)
        labels = batch.get("labels", input_ids).to(device)

        outputs = model(input_ids, labels=labels)
        loss = outputs["loss"]

        # Count non-padding tokens
        num_tokens = (labels != -100).sum().item()
        total_loss += loss.item() * num_tokens
        total_tokens += num_tokens
        num_batches += 1

    avg_loss = total_loss / max(total_tokens, 1)
    perplexity = torch.exp(torch.tensor(avg_loss)).item()

    return {
        "perplexity": round(perplexity, 2),
        "avg_loss": round(avg_loss, 4),
        "total_tokens": total_tokens,
        "num_batches": num_batches,
    }


# ============================================================================
# Text Generation Evaluation
# ============================================================================

@torch.no_grad()
def generate_samples(
    model,
    tokenizer,
    prompts: List[str],
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.95,
    device: str = "cuda",
) -> List[Dict[str, str]]:
    """
    Generate text samples from a list of prompts.

    Useful for qualitative evaluation at each training stage.

    Args:
        model: The language model
        tokenizer: The tokenizer
        prompts: List of text prompts
        max_new_tokens: Maximum tokens to generate per prompt
        temperature: Sampling temperature
        top_k: Top-k filtering
        top_p: Nucleus sampling threshold
        device: Device for computation

    Returns:
        List of dictionaries with prompt and generated text
    """
    model.eval()
    model = model.to(device)
    results = []

    for prompt in prompts:
        input_ids = tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=True)
        input_ids = input_ids.to(device)

        # Generate
        output_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_token_id=tokenizer.eos_token_id,
        )

        # Decode the generated part only
        generated_ids = output_ids[0][input_ids.shape[1]:]
        generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

        results.append({
            "prompt": prompt,
            "generated": generated_text,
            "total_tokens": len(output_ids[0]),
            "new_tokens": len(generated_ids),
        })

    return results


def format_generation_comparison(
    results_by_stage: Dict[str, List[Dict[str, str]]],
) -> str:
    """
    Format generation results for side-by-side comparison across training stages.

    Args:
        results_by_stage: Dictionary mapping stage names to generation results

    Returns:
        Formatted comparison string (Markdown)
    """
    stages = list(results_by_stage.keys())
    if not stages:
        return "No results to compare."

    num_prompts = len(results_by_stage[stages[0]])
    lines = ["# Generation Comparison\n"]

    for i in range(num_prompts):
        prompt = results_by_stage[stages[0]][i]["prompt"]
        lines.append(f"## Prompt {i + 1}\n")
        lines.append(f"**Input:** `{prompt}`\n")

        for stage in stages:
            result = results_by_stage[stage][i]
            lines.append(f"### {stage}")
            lines.append(f"```\n{result['generated'][:500]}\n```\n")

        lines.append("---\n")

    return "\n".join(lines)


# ============================================================================
# Standard Evaluation Prompts
# ============================================================================

EVAL_PROMPTS = {
    "knowledge": [
        "The capital of France is",
        "Water freezes at a temperature of",
        "The theory of relativity was developed by",
        "Photosynthesis is the process by which",
        "The largest planet in our solar system is",
    ],
    "reasoning": [
        "If all cats are animals, and some animals are pets, then",
        "The main difference between a virus and a bacteria is",
        "To solve the equation 2x + 5 = 15, first we",
    ],
    "creative": [
        "Once upon a time, in a kingdom far away,",
        "The future of artificial intelligence will",
        "A scientist walked into the laboratory and discovered",
    ],
    "instruction": [
        "Explain the concept of machine learning in simple terms.",
        "Write a Python function that calculates the factorial of a number.",
        "What are the main causes of climate change?",
    ],
}


# ============================================================================
# lm-eval-harness Wrapper
# ============================================================================

def run_lm_eval_benchmarks(
    model_path: str,
    tasks: List[str] = None,
    batch_size: str = "auto",
    device: str = "cuda:0",
    num_fewshot: Optional[int] = None,
    output_dir: Optional[str] = None,
) -> dict:
    """
    Run evaluation benchmarks using EleutherAI's lm-evaluation-harness.

    This is the industry-standard evaluation framework used by
    the HuggingFace Open LLM Leaderboard.

    Note: Requires `lm-eval` package to be installed.

    Args:
        model_path: Path to the model (local or HuggingFace Hub)
        tasks: List of benchmark tasks (default: standard suite)
        batch_size: Batch size for evaluation ("auto" recommended)
        device: Device for evaluation
        num_fewshot: Number of few-shot examples (None = task default)
        output_dir: Directory to save results

    Returns:
        Dictionary with benchmark results
    """
    if tasks is None:
        tasks = ["hellaswag", "arc_challenge", "winogrande", "truthfulqa_mc2"]

    try:
        import lm_eval

        results = lm_eval.simple_evaluate(
            model="hf",
            model_args=f"pretrained={model_path}",
            tasks=tasks,
            batch_size=batch_size,
            device=device,
            num_fewshot=num_fewshot,
        )

        # Extract key metrics
        summary = {}
        for task_name, task_results in results.get("results", {}).items():
            summary[task_name] = {
                k: round(v, 4) if isinstance(v, float) else v
                for k, v in task_results.items()
                if not k.startswith("_")
            }

        # Save results
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            with open(output_dir / "benchmark_results.json", "w") as f:
                json.dump(summary, f, indent=2)

        return summary

    except ImportError:
        print("lm-eval not installed. Install with: pip install lm-eval[hf]")
        return {"error": "lm-eval not installed"}
    except Exception as e:
        print(f"Evaluation error: {e}")
        return {"error": str(e)}


def format_benchmark_table(results: dict) -> str:
    """
    Format benchmark results as a Markdown table.

    Args:
        results: Dictionary of benchmark results

    Returns:
        Markdown table string
    """
    lines = ["| Benchmark | Metric | Score |", "|-----------|--------|-------|"]

    for task_name, task_results in results.items():
        if task_name == "error":
            continue
        for metric, score in task_results.items():
            if isinstance(score, (int, float)):
                if isinstance(score, float) and score <= 1.0:
                    score_str = f"{score:.1%}"
                else:
                    score_str = f"{score:.4f}"
                lines.append(f"| {task_name} | {metric} | {score_str} |")

    return "\n".join(lines)


# ============================================================================
# Model Comparison — Win Rate Analysis
# ============================================================================

def compute_win_rate(
    model_a_responses: List[str],
    model_b_responses: List[str],
    prompts: List[str],
    judge_fn=None,
) -> dict:
    """
    Compare two models using win-rate analysis.

    For each prompt, compares the responses and determines a winner
    based on length, coherence heuristics, or an external judge.

    Args:
        model_a_responses: Responses from model A
        model_b_responses: Responses from model B
        prompts: The prompts used
        judge_fn: Optional external judge function

    Returns:
        Dictionary with win rates and comparisons
    """
    assert len(model_a_responses) == len(model_b_responses) == len(prompts)

    wins_a = 0
    wins_b = 0
    ties = 0
    comparisons = []

    for prompt, resp_a, resp_b in zip(prompts, model_a_responses, model_b_responses):
        if judge_fn:
            result = judge_fn(prompt, resp_a, resp_b)
        else:
            # Simple heuristic: prefer longer, more coherent responses
            result = _simple_comparison(resp_a, resp_b)

        if result == "A":
            wins_a += 1
        elif result == "B":
            wins_b += 1
        else:
            ties += 1

        comparisons.append({
            "prompt": prompt,
            "response_a": resp_a[:200],
            "response_b": resp_b[:200],
            "winner": result,
        })

    total = len(prompts)
    return {
        "model_a_wins": wins_a,
        "model_b_wins": wins_b,
        "ties": ties,
        "model_a_win_rate": round(wins_a / total * 100, 1),
        "model_b_win_rate": round(wins_b / total * 100, 1),
        "comparisons": comparisons,
    }


def _simple_comparison(resp_a: str, resp_b: str) -> str:
    """Simple heuristic comparison between two responses."""
    # Prefer responses that are substantive but not too long
    score_a = min(len(resp_a.split()), 100) + (10 if resp_a.endswith(".") else 0)
    score_b = min(len(resp_b.split()), 100) + (10 if resp_b.endswith(".") else 0)

    # Penalize very short or empty responses
    if len(resp_a.strip()) < 10:
        score_a -= 50
    if len(resp_b.strip()) < 10:
        score_b -= 50

    if score_a > score_b + 5:
        return "A"
    elif score_b > score_a + 5:
        return "B"
    else:
        return "Tie"
