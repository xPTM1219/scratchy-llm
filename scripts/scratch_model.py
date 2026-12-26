#!/usr/bin/env python3
"""Minimal GPT model (nanoGPT style) for the scratch training track.

Architecture: RMSNorm, rotary embeddings (RoPE), SwiGLU MLP, causal
scaled-dot-product attention, and tied input/output embeddings.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root-mean-square layer normalization."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        """Normalize *x* by its RMS and scale by the learnable weight."""
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


def rope_cache(seq_len, head_dim, device, dtype):
    """Build rotary cos/sin tables of shape (seq_len, head_dim/2)."""
    half = head_dim // 2
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / half)
    )
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def apply_rope(x, cos, sin):
    """Apply rotary embeddings to *x* of shape (B, H, T, D)."""
    x1, x2 = x[..., ::2], x[..., 1::2]
    cos = cos[None, None, : x.shape[-2], :]
    sin = sin[None, None, : x.shape[-2], :]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE."""

    def __init__(self, dim, n_head):
        super().__init__()
        assert dim % n_head == 0
        self.n_head = n_head
        self.head_dim = dim // n_head
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        """Run attention over (B, T, D) hidden states using cached RoPE."""
        bsz, seqlen, dim = x.shape
        q, k, v = self.qkv(x).split(dim, dim=2)
        q = q.view(bsz, seqlen, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seqlen, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seqlen, self.n_head, self.head_dim).transpose(1, 2)
        cos, sin = self._cos, self._sin
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(bsz, seqlen, dim)
        return self.proj(y)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward block."""

    def __init__(self, dim, hidden):
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        """Apply SwiGLU: down(silu(gate(x)) * up(x))."""
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    """One transformer block with pre-norm attention and MLP."""

    def __init__(self, dim, n_head, hidden):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = CausalSelfAttention(dim, n_head)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, hidden)

    def forward(self, x):
        """Apply residual attention then residual MLP."""
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class GPT(nn.Module):
    """Decoder-only GPT with tied token embeddings."""

    def __init__(self, vocab_size, dim, n_layer, n_head, seq_len, dropout=0.0):
        super().__init__()
        self.config = {
            "vocab_size": vocab_size,
            "dim": dim,
            "n_layer": n_layer,
            "n_head": n_head,
            "seq_len": seq_len,
            "dropout": dropout,
        }
        hidden = int(8 * dim / 3)
        hidden = ((hidden + 63) // 64) * 64
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [Block(dim, n_head, hidden) for _ in range(n_layer)]
        )
        self.norm_f = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        head_dim = dim // n_head
        for block in self.blocks:
            cos, sin = rope_cache(seq_len, head_dim, torch.device("cpu"), torch.float32)
            block.attn.register_buffer("_cos", cos, persistent=False)
            block.attn.register_buffer("_sin", sin, persistent=False)
        self.apply(self._init_weights)
        # Scale residual projections by 1/sqrt(2 * n_layer).
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    def _init_weights(self, module):
        """Initialize linear and embedding weights with small normal values."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _rope_for(self, device, dtype):
        """Move RoPE tables to *device* and cast to *dtype*."""
        head_dim = self.config["dim"] // self.config["n_head"]
        cos, sin = rope_cache(self.config["seq_len"], head_dim, device, dtype)
        for block in self.blocks:
            block.attn._cos = cos
            block.attn._sin = sin

    def forward(self, idx, targets=None, use_checkpoint=False):
        """Return (logits, loss) for token ids *idx* of shape (B, T)."""
        bsz, seqlen = idx.shape
        if seqlen > self.config["seq_len"]:
            raise ValueError(f"sequence length {seqlen} > {self.config['seq_len']}")
        x = self.tok_emb(idx)
        self._rope_for(x.device, x.dtype)
        x = self.drop(x)
        for block in self.blocks:
            if use_checkpoint and self.training:
                x = torch.utils.checkpoint.checkpoint(
                    block, x, use_reentrant=False
                )
            else:
                x = block(x)
        x = self.norm_f(x)
        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
            )
            return logits, loss
        logits = self.lm_head(x[:, -1:, :])
        return logits, None

    def num_params(self):
        """Return the number of parameters, counting tied weights once."""
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=None):
        """Autoregressively sample *max_new_tokens* tokens after *idx*."""
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config["seq_len"] :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :].float() / max(temperature, 1e-6)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx
