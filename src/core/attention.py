"""Grouped-Query Attention (GQA) with RoPE, explicit causal mask, and KV Cache."""

import math
from typing import Optional

import torch
import torch.nn as nn

from src.config import ModelConfig
from src.core.kv_cache import DynamicKVCache
from src.core.primitives import ScratchDropout, ScratchLinear, scratch_softmax
from src.core.rope import RotaryPositionEmbedding, apply_rotary_emb


class GroupedQueryAttention(nn.Module):
    """Multi-head / Grouped-Query Attention implemented from scratch."""

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.d_model // config.n_heads
        self.n_rep = self.n_heads // self.n_kv_heads

        self.q_proj = ScratchLinear(config.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = ScratchLinear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = ScratchLinear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = ScratchLinear(self.n_heads * self.head_dim, config.d_model, bias=False)

        self.rope = RotaryPositionEmbedding(
            head_dim=self.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
            scaling_type=config.rope_scaling_type,
            scale=config.rope_scale,
        )
        self.attn_dropout = ScratchDropout(config.dropout)
        self.resid_dropout = ScratchDropout(config.dropout)

    def set_rope_scaling(self, scaling_type: str, scale: float) -> None:
        """Rebuild RoPE module dynamically for context-length scaling evaluation."""
        device = self.rope.inv_freq.device
        self.rope = RotaryPositionEmbedding(
            head_dim=self.head_dim,
            max_seq_len=self.config.max_seq_len,
            theta=self.config.rope_theta,
            scaling_type=scaling_type,
            scale=scale,
        ).to(device)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[DynamicKVCache] = None,
        start_pos: Optional[int] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if start_pos is None:
            offset = kv_cache.get_seq_len(self.layer_idx) if kv_cache is not None else 0
        else:
            offset = start_pos

        cos, sin = self.rope(seq_len, offset=offset, device=x.device, dtype=q.dtype)
        q, k = apply_rotary_emb(q, k, cos, sin)

        if kv_cache is not None:
            k, v = kv_cache.update(self.layer_idx, k, v)
            k = k.to(dtype=q.dtype)
            v = v.to(dtype=q.dtype)

        total_kv_len = k.shape[2]

        if self.n_rep > 1:
            k = (
                k.unsqueeze(2)
                .expand(bsz, self.n_kv_heads, self.n_rep, total_kv_len, self.head_dim)
                .reshape(bsz, self.n_heads, total_kv_len, self.head_dim)
            )
            v = (
                v.unsqueeze(2)
                .expand(bsz, self.n_kv_heads, self.n_rep, total_kv_len, self.head_dim)
                .reshape(bsz, self.n_heads, total_kv_len, self.head_dim)
            )

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = (q @ k.transpose(-2, -1)) * scale

        if seq_len > 1:
            causal_mask = torch.triu(
                torch.ones((seq_len, total_kv_len), device=x.device, dtype=torch.bool),
                diagonal=total_kv_len - seq_len + 1,
            )
            scores = scores.masked_fill(causal_mask, float("-inf"))

        attn_weights = scratch_softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        out = attn_weights @ v
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.resid_dropout(self.o_proj(out))
