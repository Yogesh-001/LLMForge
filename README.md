# LLMForge — Language Model Development Framework

LLMForge is evolving from research notebooks into a reusable framework for developing, training, evaluating and eventually distributing language models. Models produced by the framework are separate artifacts.

## V2 foundation (development branch)

- Installable Python package and public API: `Forge`, `ModelConfig`, `PretrainConfig`, `pack_tokens`.
- Existing custom decoder-only Transformer with corrected interleaved RoPE, padding-mask handling and FP32 RMS normalization.
- Bounded in-memory pretraining with AdamW, gradient accumulation, clipping, real target-token and throughput accounting, and validation perplexity.
- Local weight/config/metric save and load, plus regression tests and a CPU smoke example.

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python examples/cpu_pilot.py
```

The smoke example uses synthetic token IDs to validate engineering behavior; it is not a trained language-model release or benchmark. Pretraining currently accepts already-tokenized fixed-length blocks. The existing tokenizer and dataset modules remain available via the optional `data` dependencies. A unified text/tokenizer pipeline, streaming dataset snapshots, mixed precision and precise training-state resume, Hugging Face export, and connected SFT/DPO stages are subsequent milestones. The legacy post-training notebooks use external base models unless explicitly reconfigured.

No full-scale run or benchmark is claimed. The 125M target is a reference model to be trained and published only after the framework is validated.

---

## Experimental OpenCL backend

A standalone FP32 linear training experiment for non-CUDA laptops. The backend implements tiled rectangular matrix multiplication, transpose-aware gradients, mean squared error, GPU-resident SGD and explicit host snapshots. It is not yet integrated into the Transformer or an autograd system.

From the repository root, in an environment with NumPy and PyOpenCL installed:

```bash
python -m pip install numpy pyopencl
python -m unittest discover -s tests -p test_opencl_backend.py -v
python -m examples.opencl_linear --device Iceland
python -m examples.opencl_linear --device Intel
```

The synthetic linear regression example compares forward/backward/weight updates and final held-out MSE to NumPy. GPU setup is measured separately; training-step wall time includes synchronization at the end. Reported timings are not a claim of end-to-end model acceleration. See [the user-reported laptop baseline](benchmarks/opencl-laptop-baseline.md) for the earlier GEMM experiments.

---

## Synthetic tool-token training experiment

A fixed-context, one-hidden-layer neural token classifier trains on synthetic
tool-routing prompts with cross-entropy, tanh and SGD. Its OpenCL backend
keeps intermediate tensors and weights resident on the GPU. This is a
small correctness milestone, not a Transformer or real tool-calling benchmark.
Validation holds out entity identifiers; intent verbs and templates are shared.

```bash
python -m unittest discover -s tests -p test_opencl_token.py -v
python -m examples.opencl_tool_token --cpu-only
python -m examples.opencl_tool_token --device Iceland
```

## Causal attention experiment

The attention-only decoder uses trainable token and position embeddings,
single-head scaled dot-product attention, a residual output projection and
cross-entropy. Only last-position queries are required in this one-layer
fixed-context task. It has no FFN, normalization or autoregressive generation
loop yet: it is not a full Transformer. GPU code uses explicit manual
gradients rather than PyTorch autograd.

```bash
python -m unittest discover -s tests -p test_opencl_attention.py -v
python -m examples.opencl_attention_tool --cpu-only
python -m examples.opencl_attention_tool --device Iceland
```

The dataset is synthetic with held-out entity identifiers and shared
templates/verbs. Results are engineering validation, not a real-world
tool-calling benchmark.

If independent CPU/GPU final weights diverge, run the untimed diagnostic:

```bash
python -m examples.opencl_attention_diagnose
```

It separately reports one-ULP CPU trajectory sensitivity and same-state
GPU logits/gradient/update comparisons at several checkpoints. Independent
final-weight tolerances remain unchanged and failures remain visible.


## One-block decoder experiment

The experimental OpenCL decoder adds trainable RMSNorm scales, a SwiGLU
feed-forward block and residual connections to the single-head attention
prototype. It computes the last position of one block and trains via manual
FP32 backpropagation. This is not a stacked or production LLM. It uses the
same synthetic routing dataset, and separately checks same-state first/final
gradients instead of requiring identical independent parameter trajectories.

```bash
python -m unittest discover -s tests -p test_opencl_decoder.py -v
python -m examples.opencl_decoder_tool --device Iceland --save-dir outputs/opencl-decoder
```

The optional local checkpoint contains NumPy weights and JSON configuration;
it is not Hugging Face-compatible inference packaging.

## CLINC150 intent-routing pilot

The next experiment uses the crowdsourced English intent examples from
[CLINC150](https://archive.ics.uci.edu/dataset/570/clinc150) (UCI, CC BY 4.0,
DOI 10.24432/C5MP58; Larson et al., EMNLP-IJCNLP 2019,
[paper](https://aclanthology.org/D19-1131/)). This is a closed-set intent
classification task, not structured tool invocation or general text generation.
Select the first 20 alphabetical training intents (no performance-based
selection), preserve the official splits, remove cross-split token-identical
inputs, and build the vocabulary only from training text. Download is
cached beneath ignored outputs; no dataset is vendored.

```bash
python -m unittest discover -s tests -p test_intent_data.py -v
python -m examples.opencl_clinc_intent --device Iceland
```

The default 15 epochs use shuffled fixed-size minibatches. The GPU trainer
uploads new IDs and labels each batch while parameters, gradients and
intermediates reside on the device. Timed epoch training includes input
uploads and synchronization; NumPy validation and weight snapshots are
excluded. Compare with CPU using `--cpu-only`. Reports include dataset
hash, split statistics, baseline accuracy/macro-F1 (majority and Naive
Bayes), validation metrics, unrestricted and intent-restricted accuracy,
training throughput, and local selected-checkpoint weights/config.

Choose checkpoints by validation macro-F1, then loss. Only use
`--evaluate-test` after freezing the experiment; it retrains with the
specified seed and reports test scores. Do not tune on test results.
There is no OOS rejection or argument generation. The SGD pilot falls
below Naive Bayes. See the benchmark log for measured results.

### Optimizer experiment: AdamW

Custom OpenCL AdamW uses persistent first/second moment buffers, bias
correction and decoupled weight decay (except RMSNorm scales); all
updates run on the GPU. NumPy provides an independent reference.
SGD remains the default and is unchanged. AdamW defaults to lr=0.003,
weight decay=0.01. Its extra moment storage is twice the FP32 parameter
size, about 352 KiB for this pilot (not total device memory).

```bash
python -m unittest discover -s tests -p test_opencl_optimizer.py -v
python -m examples.opencl_clinc_intent --device Iceland --optimizer adamw --save-dir outputs/clinc-adamw
```

CPU comparison across seeds 42, 43, 44: mean selected validation accuracy
92.25% SGD vs 96.08% AdamW (Naive Bayes 94.50%). Same architecture and
15-epoch budget. AMD laptop seed 42 achieved 96.00% validation accuracy (selected epoch 3);
both optimizer tests and checkpoint audits passed. The first/selected-checkpoint
audit checks gradients against NumPy and AdamW updates/moments using
identical GPU gradients and freshly initialized optimizer state. A
separate multi-step unit test checks persistent moments. The saved
checkpoint is for inference, not resumable training. Keep the official
test set unscored until the recipe is frozen.

### Indexed embedding-gradient reduction benchmark

The original scan checks every input position for every vocabulary row
and embedding dimension, O(V*B*T*D) token comparisons. The experimental
indexed path builds ordered position lists per vocabulary row once on the
GPU, then reduces over occurrences for each dimension. It avoids floating
point atomics and retains the same summation order. The prototype trades
extra dense scratch storage (V*B*T + V int32 entries, ~1.31 MiB for this
pilot) for less repeated work, capped at 64 MiB per position allocation.

```bash
python -m unittest discover -s tests -p test_opencl_indexed.py -v
python -m examples.opencl_clinc_benchmark --device Iceland
```

The benchmark audits both implementations, profiles the original kernel
vs the sum of both indexed kernels on identical GPU activations, and
compares median full AdamW training-step wall time with the same laptop's
NumPy reference. Warmup and validation/checks are outside measured steps;
GPU batch upload and synchronization are included. Runs alternate order.
The optimized kernel is experimental and is not enabled by default.
No GPU speedup is claimed until hardware measurements are available.

### Frozen checkpoint evaluation

The release candidate is the **original AMD AdamW seed-42 checkpoint**:
45,056 parameters, 15-epoch run, best epoch 3 by validation macro-F1.
Freeze this recipe before examining test results. Reloading checks the
dataset SHA256, token mapping, tensor names/shapes/dtypes, and reproduces
the recorded validation metrics without training. Score test once:

```bash
python -m examples.opencl_clinc_evaluate --checkpoint outputs/clinc-adamw/Iceland --test
```

The exact weights-file SHA256 and held-out metrics, including Naive Bayes
and majority baseline, are written to `test_report.json` locally. This is
NumPy inference on GPU-trained weights. Do not tune the released recipe
using its test results. No public model upload is performed by this script.

### First model release: LLMForge-Intent-45K

Frozen AMD checkpoint: 96.00% validation, 93.67% independent test
(562/600), macro-F1 0.93528. Naive Bayes test 95.00%; the model does not
beat it. The indexed GPU kernel was also slower than the default scan.
Both negative results are documented in the benchmark log.

Package the original GPU-trained checkpoint (no training) as a compact
Safetensors model. The exporter checks the fixed source checkpoint hash,
dataset hash, saved test report and validation/test metrics, then verifies
exact tensor round-trip and NumPy inference logits on the validation set.
It generates a model card, minimal config, original training config,
evaluation report, requirements and standalone inference script. The
output contains no raw dataset or credentials.

```bash
python -m pip install safetensors huggingface_hub
python -m unittest discover -s tests -p test_intent_export.py -v
python -m examples.export_clinc_hub
python outputs/hf/LLMForge-Intent-45K/inference.py "set an alarm for seven"
```

The frozen weights live on the laptop; tests exercise the export using a
small fixture. Existing export directories are never overwritten.
Custom NumPy inference, not Transformers AutoModel or managed serving
out of the box. No automatic upload. To review the export privately on
Hugging Face, authenticate locally and substitute your own namespace:

```bash
hf auth login
hf upload YOUR_USERNAME/LLMForge-Intent-45K outputs/hf/LLMForge-Intent-45K . --private
```

Use a new repository ID; the private flag does not change existing
repository visibility. Choose a model/code license and verify the card
before changing visibility to public. Dataset attribution is included.




## Original research notebooks


A professional portfolio project demonstrating the **complete LLM lifecycle** — from training a tokenizer and building a transformer architecture from scratch, to pretraining, instruction tuning, and preference alignment.

The core Transformer is implemented in PyTorch using RoPE, RMSNorm, SwiGLU and GQA. Existing notebooks use established libraries for later training stages.

---

## 🎯 Project Overview

```
Tokenizer → Architecture → Pretrain → Continue Pretrain → SFT → DPO → Evaluate
```

| Phase | What | Key Techniques |
|-------|------|---------------|
| **01: Tokenizer** | Train custom BPE tokenizer | Byte-Level BPE, 32K vocab, HuggingFace `tokenizers` |
| **02: Architecture** | Build modern transformer from scratch | RoPE, RMSNorm, SwiGLU, GQA |
| **03: Pretrain** | Pretrain 125M model on FineWeb-Edu | Streaming, FP16, gradient accumulation, cosine schedule |
| **04: Continue Pretrain** | Domain-adapt a larger model | QLoRA, 4-bit quantization, LoRA adapters |
| **05: SFT** | Instruction-tune for following | SFTTrainer, UltraChat, chat templates |
| **06: DPO** | Align to human preferences | DPOTrainer, preference pairs, KL penalty |
| **07: Evaluate** | Benchmark across all stages | lm-eval-harness, perplexity, generation quality |

---

## 🏗️ Architecture: Modern GPT

Our model upgrades the classic GPT-2 architecture with 4 innovations used in production LLMs:

| Component | Classic GPT-2 | Our Modern GPT | Used In |
|-----------|:---:|:---:|:---:|
| Position Encoding | Learned Absolute | **RoPE** (Rotary) | LLaMA, Mistral |
| Normalization | LayerNorm (post) | **RMSNorm** (pre) | LLaMA, Gemma |
| Activation | GELU | **SwiGLU** | LLaMA, PaLM |
| Attention | Multi-Head (MHA) | **GQA** (Grouped-Query) | LLaMA 2/3, Mistral |

### Model Sizes

| Config | Params | Hidden | Layers | Heads (Q/KV) | FFN | Use Case |
|--------|--------|--------|--------|:---:|-----|----------|
| Small | ~25M | 384 | 6 | 6/2 | 1024 | Quick debugging |
| **Base** | **~125M** | **768** | **12** | **12/4** | **2048** | **Primary target** |
| Medium | ~350M | 1024 | 24 | 16/4 | 2816 | Extended experiments |

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.10+**
- **Google Colab** (T4 GPU, free tier) or local GPU
- **HuggingFace account** (for dataset streaming)

### Run on Google Colab

1. Open any notebook in Google Colab
2. Set runtime to **GPU (T4)**
3. Run cells sequentially

### Run Locally

```bash
# Clone the repository
git clone https://github.com/Yogesh-001/LLMForge.git
cd LLMForge

# Install dependencies
pip install -r requirements.txt

# Run notebooks with Jupyter
jupyter notebook notebooks/01_tokenizer.ipynb
```

---

## 📂 Project Structure

```
Pre-train LLM/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
│
├── notebooks/                         # Core Colab-ready notebooks
│   ├── 01_tokenizer.ipynb             # Train BPE tokenizer from scratch
│   ├── 02_architecture.ipynb          # Build & verify modern transformer
│   ├── 03_pretrain.ipynb              # Pretrain 125M model on FineWeb-Edu
│   ├── 04_continued_pretrain.ipynb    # Continue pretrain larger model (QLoRA)
│   ├── 05_sft.ipynb                   # Supervised fine-tuning
│   ├── 06_dpo.ipynb                   # DPO alignment
│   └── 07_evaluation.ipynb            # Comprehensive benchmarking
│
├── src/                               # Reusable Python modules
│   ├── __init__.py                    # Package initialization
│   ├── model.py                       # Modern GPT architecture (PyTorch)
│   ├── config.py                      # Model & training configurations
│   ├── tokenizer_utils.py             # Tokenizer training & analysis
│   ├── data_utils.py                  # Dataset loading & preprocessing
│   ├── train_utils.py                 # Training loop & checkpointing
│   └── eval_utils.py                  # Evaluation & benchmarking
│
├── configs/                           # Training configuration files
│   ├── pretrain_125m.yaml             # Pretraining hyperparameters
│   ├── sft_config.yaml                # SFT configuration
│   └── dpo_config.yaml                # DPO configuration
│
└── assets/                            # Diagrams and training curves
```

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Framework** | PyTorch 2.x | Model implementation & training |
| **Tokenizer** | HuggingFace `tokenizers` | BPE tokenizer training |
| **Data** | HuggingFace `datasets` | Streaming FineWeb-Edu |
| **Training** | HuggingFace `transformers` | Trainer API integration |
| **Efficient FT** | PEFT + bitsandbytes | QLoRA (4-bit + LoRA) |
| **Alignment** | TRL | SFTTrainer + DPOTrainer |
| **Evaluation** | lm-eval-harness | Standard benchmarks |
| **Visualization** | matplotlib + Plotly | Training curves & analysis |
| **Experiment Tracking** | Weights & Biases | Loss, LR, throughput logging |

---

## 📊 Key Results

> *Results will be populated after training completes*

### Benchmark Scores

| Benchmark | Base Model | After SFT | After DPO |
|-----------|:---:|:---:|:---:|
| HellaSwag | — | — | — |
| ARC-Challenge | — | — | — |
| Winogrande | — | — | — |
| TruthfulQA | — | — | — |

### Training Progress

| Metric | Value |
|--------|-------|
| Planned token budget | ~1.6B (not measured) |
| Training time | Not measured |
| Final training loss | — |
| Final perplexity | — |

---

## 📚 Key Concepts Demonstrated

### Pretraining
- Transformer architecture from scratch (no library magic)
- Byte-Level BPE tokenizer training
- Streaming data pipeline for large datasets
- Mixed-precision training (FP16) on consumer GPU
- Cosine learning rate schedule with warmup
- Gradient accumulation and clipping
- Multi-session training with checkpoint resumption

### Post-Training
- Parameter-Efficient Fine-Tuning (LoRA/QLoRA)
- 4-bit quantization (NF4) for memory efficiency
- Chat template formatting (ChatML)
- Supervised Fine-Tuning on instruction data
- Direct Preference Optimization (DPO)
- Preference pair dataset construction

### Evaluation
- Standard benchmarks via lm-eval-harness
- Perplexity computation
- Generation quality comparison across stages
- Win-rate analysis

---

## 🤝 Related Projects

- **[Industrial Knowledge Intelligence](../Industrial_Knowledge_Intelligence/)** — RAG + Knowledge Graph system for industrial documents. Demonstrates how pretrained LLMs are *deployed* in production applications.

---

## 📝 License

This project is for educational and portfolio purposes.

---

*Built with ❤️ to demonstrate end-to-end LLM engineering expertise.*
