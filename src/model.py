"""
Modern GPT — Transformer Architecture with LLaMA-Style Improvements

A clean, from-scratch implementation of a decoder-only transformer that
incorporates modern architectural advances:

    1. RoPE (Rotary Positional Embeddings) — better length generalization
    2. RMSNorm (Pre-normalization) — faster and more stable than LayerNorm
    3. SwiGLU Activation — better performance per parameter
    4. Grouped-Query Attention (GQA) — memory-efficient KV cache

This implementation is designed to be:
    - Educational: Every component is clearly documented
    - Modular: Each layer can be tested independently
    - Efficient: Uses PyTorch best practices for GPU training
    - Compatible: Works with HuggingFace Trainer and TRL

Architecture Reference:
    - LLaMA (Touvron et al., 2023)
    - LLaMA 2 (Touvron et al., 2023)
    - Mistral 7B (Jiang et al., 2023)
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import ModelConfig


# ============================================================================
# RMSNorm — Root Mean Square Layer Normalization
# ============================================================================

class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (Zhang & Sennrich, 2019).

    Unlike standard LayerNorm, RMSNorm:
    - Does NOT subtract the mean (no re-centering)
    - Only rescales by the RMS (root mean square) of activations
    - Is faster and more numerically stable

    Used in: LLaMA, Mistral, Gemma, Qwen

    Formula:
        RMSNorm(x) = x / sqrt(mean(x²) + ε) * γ

    Args:
        hidden_size: Dimension of the input features
        eps: Small constant for numerical stability
    """

    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Calculate RMS: sqrt(mean(x²) + ε)
        normalized = x.float() * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + self.eps)
        return (normalized * self.weight.float()).to(x.dtype)


# ============================================================================
# Rotary Positional Embeddings (RoPE)
# ============================================================================

def precompute_rope_frequencies(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10_000.0,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Precompute the sin/cos frequencies for Rotary Positional Embeddings.

    RoPE encodes position information by rotating pairs of dimensions
    in the query/key vectors. This enables:
    - Relative position awareness (attention score depends on distance)
    - Length extrapolation (can handle longer sequences than training)
    - No additional parameters needed

    Args:
        head_dim: Dimension of each attention head (must be even)
        max_seq_len: Maximum sequence length to precompute
        theta: Base frequency (higher = slower rotation)
        device: Target device

    Returns:
        cos_cached, sin_cached: Shape [max_seq_len, head_dim]
    """
    assert head_dim % 2 == 0, f"head_dim must be even, got {head_dim}"

    # Frequency for each dimension pair: θ_i = 1 / (θ^(2i/d))
    # Shape: [head_dim // 2]
    freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))

    # Position indices: [0, 1, 2, ..., max_seq_len-1]
    # Shape: [max_seq_len]
    positions = torch.arange(max_seq_len, device=device).float()

    # Outer product: position × frequency → angles
    # Shape: [max_seq_len, head_dim // 2]
    angles = torch.outer(positions, freq)

    # Duplicate to cover full head_dim: [max_seq_len, head_dim]
    angles = angles.repeat_interleave(2, dim=-1)

    return angles.cos(), angles.sin()


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """
    Apply Rotary Positional Embeddings to input tensor.

    The rotation is applied to pairs of dimensions:
        x_rot[..., 2i]   = x[..., 2i] * cos - x[..., 2i+1] * sin
        x_rot[..., 2i+1] = x[..., 2i] * sin + x[..., 2i+1] * cos

    Args:
        x: Input tensor of shape [batch, num_heads, seq_len, head_dim]
        cos: Cosine frequencies [seq_len, head_dim]
        sin: Sine frequencies [seq_len, head_dim]

    Returns:
        Rotated tensor with same shape as input
    """
    seq_len = x.shape[2]

    # Slice to actual sequence length and reshape for broadcasting
    cos = cos[:seq_len].unsqueeze(0).unsqueeze(0).to(dtype=x.dtype)
    sin = sin[:seq_len].unsqueeze(0).unsqueeze(0)

    # Split into even and odd dimension pairs and rotate
    # Rotate pairs: swap adjacent dimensions and negate
    x_rotated = torch.stack([-x[..., 1::2], x[..., ::2]], dim=-1)
    x_rotated = x_rotated.reshape(x.shape)

    return x * cos + x_rotated * sin


# ============================================================================
# SwiGLU Feed-Forward Network
# ============================================================================

class SwiGLUFFN(nn.Module):
    """
    SwiGLU Feed-Forward Network (Shazeer, 2020).

    Replaces the standard FFN (Linear → GELU → Linear) with a gated variant:
        SwiGLU(x) = (Swish(x · W_gate) ⊙ (x · W_up)) · W_down

    Where:
        - W_gate: Projects input to intermediate dimension (gating signal)
        - W_up: Projects input to intermediate dimension (value)
        - Swish: SiLU activation (x * sigmoid(x))
        - ⊙: Element-wise multiplication (gating)
        - W_down: Projects back to hidden dimension

    Note: SwiGLU uses 3 weight matrices instead of 2, but the intermediate
    dimension is typically set to 2/3 of what a standard FFN would use,
    keeping the parameter count similar.

    Used in: LLaMA, Mistral, Gemma, Qwen, PaLM

    Args:
        hidden_size: Model hidden dimension
        intermediate_size: FFN intermediate dimension
    """

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Gate: apply Swish/SiLU activation to gating pathway
        gate = F.silu(self.gate_proj(x))
        # Up: value pathway (no activation)
        up = self.up_proj(x)
        # Gated combination → project back down
        return self.down_proj(gate * up)


# ============================================================================
# Grouped-Query Attention (GQA)
# ============================================================================

class GroupedQueryAttention(nn.Module):
    """
    Grouped-Query Attention (Ainslie et al., 2023).

    An efficient attention variant where multiple query heads share
    a single key-value head:

        Standard MHA:  Q heads = K heads = V heads = 12
        GQA:           Q heads = 12, K heads = V heads = 4
        MQA:           Q heads = 12, K heads = V heads = 1

    Benefits:
        - Reduces KV cache memory by num_q_heads/num_kv_heads (3x in our case)
        - Faster inference with minimal quality loss
        - Particularly beneficial for long-context generation

    Used in: LLaMA 2/3, Mistral, Gemma 2

    Args:
        config: ModelConfig with attention parameters
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.num_query_groups = config.num_query_groups

        # Query projection: full num_heads
        self.q_proj = nn.Linear(
            config.hidden_size,
            config.num_attention_heads * config.head_dim,
            bias=False,
        )
        # Key & Value projections: reduced num_kv_heads
        self.k_proj = nn.Linear(
            config.hidden_size,
            config.num_kv_heads * config.head_dim,
            bias=False,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            config.num_kv_heads * config.head_dim,
            bias=False,
        )
        # Output projection
        self.o_proj = nn.Linear(
            config.num_attention_heads * config.head_dim,
            config.hidden_size,
            bias=False,
        )

        self.attn_dropout = nn.Dropout(config.attention_dropout)
        self.scale = self.head_dim ** -0.5

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass with GQA + RoPE.

        Args:
            x: Input tensor [batch, seq_len, hidden_size]
            cos: RoPE cosine frequencies [max_seq_len, head_dim]
            sin: RoPE sine frequencies [max_seq_len, head_dim]
            attention_mask: Causal mask [batch, 1, seq_len, seq_len]

        Returns:
            Output tensor [batch, seq_len, hidden_size]
        """
        batch_size, seq_len, _ = x.shape

        # Project to Q, K, V
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_kv_heads, self.head_dim)

        # Transpose: [batch, num_heads, seq_len, head_dim]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Apply RoPE to queries and keys
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # GQA: Expand KV heads to match query heads by repeating
        # Each KV head is shared by `num_query_groups` query heads
        if self.num_query_groups > 1:
            k = k.repeat_interleave(self.num_query_groups, dim=1)
            v = v.repeat_interleave(self.num_query_groups, dim=1)

        # Scaled dot-product attention
        # [batch, num_heads, seq_len, seq_len]
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # Apply causal mask
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask.to(attn_weights.dtype)

        # Softmax + dropout
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_weights = self.attn_dropout(torch.nan_to_num(attn_weights, nan=0.0))

        # Weighted sum of values
        # [batch, num_heads, seq_len, head_dim]
        attn_output = torch.matmul(attn_weights, v)

        # Reshape back: [batch, seq_len, hidden_size]
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, -1)

        # Output projection
        return self.o_proj(attn_output)


# ============================================================================
# Transformer Block
# ============================================================================

class TransformerBlock(nn.Module):
    """
    A single transformer decoder block with pre-normalization.

    Architecture (pre-norm, LLaMA-style):
        x → RMSNorm → GQA Attention → + residual
        x → RMSNorm → SwiGLU FFN → + residual

    Pre-normalization (applying norm before attention/FFN rather than after)
    improves training stability, especially for deeper models.

    Args:
        config: ModelConfig
        layer_idx: Layer index (for debugging)
    """

    def __init__(self, config: ModelConfig, layer_idx: int = 0):
        super().__init__()
        self.layer_idx = layer_idx

        # Pre-normalization layers
        self.input_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

        # Core components
        self.attention = GroupedQueryAttention(config)
        self.ffn = SwiGLUFFN(config.hidden_size, config.intermediate_size)

        # Residual dropout
        self.residual_dropout = nn.Dropout(config.residual_dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass through one transformer block.

        Args:
            x: Input tensor [batch, seq_len, hidden_size]
            cos, sin: RoPE frequencies
            attention_mask: Causal attention mask

        Returns:
            Output tensor [batch, seq_len, hidden_size]
        """
        # Self-attention with residual connection
        residual = x
        x = self.input_norm(x)
        x = self.attention(x, cos, sin, attention_mask)
        x = self.residual_dropout(x)
        x = residual + x

        # Feed-forward with residual connection
        residual = x
        x = self.post_attn_norm(x)
        x = self.ffn(x)
        x = self.residual_dropout(x)
        x = residual + x

        return x


# ============================================================================
# Modern GPT — Full Model
# ============================================================================

class ModernGPT(nn.Module):
    """
    Modern GPT: A decoder-only transformer language model.

    Combines all modern components into a complete language model:
        - Token embeddings (no position embeddings — RoPE handles positions)
        - N × TransformerBlock (RMSNorm + GQA + SwiGLU)
        - Final RMSNorm
        - LM Head (linear projection to vocabulary)

    The model uses causal (autoregressive) attention masking so each
    token can only attend to previous tokens and itself.

    Args:
        config: ModelConfig defining the architecture
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # Token embeddings (no learned position embeddings — RoPE is used)
        self.token_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embedding_dropout = nn.Dropout(config.embedding_dropout)

        # Transformer blocks
        self.layers = nn.ModuleList([
            TransformerBlock(config, layer_idx=i)
            for i in range(config.num_layers)
        ])

        # Final normalization
        self.final_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

        # Language model head
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Optionally tie embeddings and LM head weights
        if config.tie_word_embeddings:
            self.lm_head.weight = self.token_embeddings.weight

        # Precompute RoPE frequencies (cached, not parameters)
        cos, sin = precompute_rope_frequencies(
            config.head_dim,
            config.max_position_embeddings,
            config.rope_theta,
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        # Initialize weights
        self.apply(self._init_weights)

        # Report parameter count
        n_params = sum(p.numel() for p in self.parameters())
        print(f"ModernGPT initialized: {n_params / 1e6:.1f}M parameters")

    def _init_weights(self, module: nn.Module):
        """
        Initialize weights using the approach from GPT-2/LLaMA.

        - Linear layers: Normal distribution with std = initializer_range
        - Embeddings: Normal distribution with std = initializer_range
        - RMSNorm: Weight initialized to 1 (already default)
        """
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)

    def _create_causal_mask(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """
        Create a causal attention mask.

        Returns a mask where position i can attend to positions [0, ..., i].
        Masked positions are filled with -inf, unmasked positions with 0.

        Shape: [1, 1, seq_len, seq_len] (broadcastable over batch and heads)
        """
        mask = torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=dtype)
        mask = torch.triu(mask, diagonal=1)
        return mask.unsqueeze(0).unsqueeze(0)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Forward pass through the complete model.

        Args:
            input_ids: Token IDs [batch, seq_len]
            labels: Target token IDs for loss computation [batch, seq_len]
                    Shifted internally (label[i] = input_ids[i+1])
            attention_mask: Optional padding mask (not causal mask)

        Returns:
            Dictionary with:
                - logits: [batch, seq_len, vocab_size]
                - loss: scalar (if labels provided)
        """
        batch_size, seq_len = input_ids.shape
        if not 0 < seq_len <= self.config.max_position_embeddings:
            raise ValueError("Input length must be within configured context length")
        device = input_ids.device

        # Token embeddings
        x = self.token_embeddings(input_ids)
        x = self.embedding_dropout(x)

        # Create causal mask
        causal_mask = self._create_causal_mask(seq_len, device, x.dtype)
        if attention_mask is not None:
            if attention_mask.shape != input_ids.shape:
                raise ValueError("attention_mask must match input_ids shape")
            valid = attention_mask.to(device=device, dtype=torch.bool)
            causal_mask = causal_mask.masked_fill(~valid[:, None, None, :], float("-inf"))
            # Padded queries cannot attend anywhere; zero their attention scores
            # before softmax to avoid NaN gradients for fully masked rows.
            causal_mask = causal_mask.masked_fill(~valid[:, None, :, None], 0.0)
            if labels is not None:
                labels = labels.masked_fill(~valid, -100)
                # Do not predict the first real token from a left-padding query.
                labels = labels.clone()
                labels[:, 1:] = labels[:, 1:].masked_fill(~valid[:, :-1], -100)

        # Get RoPE frequencies for this device
        cos = self.rope_cos.to(device)
        sin = self.rope_sin.to(device)

        # Pass through transformer blocks
        for layer in self.layers:
            x = layer(x, cos, sin, causal_mask)

        # Final normalization
        x = self.final_norm(x)

        # Language model head → logits
        logits = self.lm_head(x)

        # Compute loss if labels are provided
        loss = None
        if labels is not None:
            # Shift: predict next token
            # logits: [batch, seq_len, vocab] → [batch, seq_len-1, vocab]
            # labels: [batch, seq_len] → [batch, seq_len-1]
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            if not (shift_labels != -100).any():
                raise ValueError("No valid next-token targets in batch")

            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,  # Standard ignore index for padding
            )

        return {"logits": logits, "loss": loss}

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.95,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Autoregressive text generation.

        Uses top-k + top-p (nucleus) sampling with temperature scaling.

        Args:
            input_ids: Prompt token IDs [batch, prompt_len]
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature (lower = more deterministic)
            top_k: Keep only top-k tokens for sampling
            top_p: Keep tokens with cumulative probability ≤ top_p
            eos_token_id: Stop generation when this token is produced

        Returns:
            Generated token IDs [batch, prompt_len + generated_len]
        """
        self.eval()

        for _ in range(max_new_tokens):
            # Crop to max context length
            idx_cond = input_ids
            if input_ids.shape[1] > self.config.max_position_embeddings:
                idx_cond = input_ids[:, -self.config.max_position_embeddings:]

            # Forward pass
            outputs = self(idx_cond)
            logits = outputs["logits"][:, -1, :]  # Last position logits

            # Temperature scaling
            if temperature > 0:
                logits = logits / temperature

                # Top-k filtering
                if top_k > 0:
                    top_k_values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < top_k_values[:, -1:]] = float("-inf")

                # Top-p (nucleus) filtering
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

                    # Remove tokens with cumulative probability above threshold
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                    sorted_indices_to_remove[:, 0] = False

                    indices_to_remove = sorted_indices_to_remove.scatter(
                        1, sorted_indices, sorted_indices_to_remove
                    )
                    logits[indices_to_remove] = float("-inf")

                # Sample
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                # Greedy decoding
                next_token = logits.argmax(dim=-1, keepdim=True)

            # Append generated token
            input_ids = torch.cat([input_ids, next_token], dim=1)

            # Stop at EOS
            if eos_token_id is not None and (next_token == eos_token_id).all():
                break

        return input_ids

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Count model parameters."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def get_parameter_breakdown(self) -> dict:
        """Get detailed parameter breakdown by component."""
        breakdown = {}
        for name, param in self.named_parameters():
            # Group by top-level component
            parts = name.split(".")
            component = parts[0]
            if component == "layers":
                # Further break down by layer component
                component = f"layers.{parts[1]}.{parts[2]}"

            if component not in breakdown:
                breakdown[component] = 0
            breakdown[component] += param.numel()

        return {k: {"params": v, "millions": round(v / 1e6, 2)} for k, v in breakdown.items()}
