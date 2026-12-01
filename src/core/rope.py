"""Rotary Position Embedding (RoPE) with Linear, NTK-aware, and YaRN scaling."""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the second half of the last dimension into the first half negated."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to query and key tensors.

    Args:
        q: Query tensor of shape (B, n_heads, T, head_dim) or (B, T, n_heads, head_dim)
        k: Key tensor of matching layout
        cos: Cosine tensor broadcastable to (..., T, head_dim)
        sin: Sine tensor broadcastable to (..., T, head_dim)
    """
    if cos.shape[-1] == q.shape[-1] // 2:
        cos = torch.cat((cos, cos), dim=-1)
        sin = torch.cat((sin, sin), dim=-1)

    if cos.dim() == 2:
        # Assume q/k layout (B, n_heads, T, head_dim) unless dim 1 matches seq_len
        if q.dim() == 4:
            if q.shape[2] == cos.shape[0]:
                cos = cos.unsqueeze(0).unsqueeze(0)
                sin = sin.unsqueeze(0).unsqueeze(0)
            elif q.shape[1] == cos.shape[0]:
                cos = cos.unsqueeze(0).unsqueeze(2)
                sin = sin.unsqueeze(0).unsqueeze(2)
            else:
                cos = cos.unsqueeze(0).unsqueeze(0)
                sin = sin.unsqueeze(0).unsqueeze(0)
        elif q.dim() == 3:
            cos = cos.unsqueeze(0)
            sin = sin.unsqueeze(0)

    cos = cos.to(device=q.device, dtype=q.dtype)
    sin = sin.to(device=q.device, dtype=q.dtype)

    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot, k_rot


class RotaryPositionEmbedding(nn.Module):
    """RoPE with dynamic cache extension and none/linear/ntk/yarn scaling."""

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 512,
        theta: float = 10000.0,
        scaling_type: str = "none",
        scale: float = 1.0,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        if scaling_type not in ("none", "linear", "ntk", "yarn"):
            raise ValueError(f"Unsupported scaling_type: {scaling_type}")

        self.head_dim = head_dim
        self.orig_max_seq_len = max_seq_len
        self.theta = float(theta)
        self.scaling_type = scaling_type
        self.scale = float(scale)

        inv_freq, mscale = self._compute_inv_freq_and_mscale()
        self.mscale = mscale
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)
        self.max_seq_len_cached = 0

        self._build_cache(max_seq_len)

    def _compute_inv_freq_and_mscale(self) -> Tuple[torch.Tensor, float]:
        dim = self.head_dim
        idx = torch.arange(0, dim, 2, dtype=torch.float32)

        if self.scaling_type == "none" or self.scale <= 1.0:
            inv_freq = 1.0 / (self.theta ** (idx / dim))
            return inv_freq, 1.0

        if self.scaling_type == "linear":
            # Position t is divided by scale during cache construction
            inv_freq = 1.0 / (self.theta ** (idx / dim))
            return inv_freq, 1.0

        if self.scaling_type == "ntk":
            # NTK-aware base scaling: theta' = theta * scale^(dim / (dim - 2))
            exponent = float(dim) / float(max(2, dim - 2))
            scaled_theta = self.theta * (self.scale ** exponent)
            inv_freq = 1.0 / (scaled_theta ** (idx / dim))
            return inv_freq, 1.0

        # YaRN: frequency-band smooth ramp between interpolation and extrapolation + mscale
        inv_freq_base = 1.0 / (self.theta ** (idx / dim))
        inv_freq_interp = inv_freq_base / self.scale
        inv_freq_extrap = inv_freq_base

        beta_fast = 32.0
        beta_slow = 1.0
        wavelengths = (2.0 * math.pi) / inv_freq_base
        rotations = float(self.orig_max_seq_len) / wavelengths
        gamma = torch.clamp((rotations - beta_slow) / (beta_fast - beta_slow), 0.0, 1.0)

        inv_freq = (1.0 - gamma) * inv_freq_interp + gamma * inv_freq_extrap
        mscale = 0.1 * math.log(self.scale) + 1.0
        return inv_freq, mscale

    def _build_cache(self, seq_len: int) -> None:
        if seq_len <= self.max_seq_len_cached:
            return
        device = self.inv_freq.device
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        if self.scaling_type == "linear" and self.scale > 1.0:
            t = t / self.scale

        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos_cached = torch.cos(emb) * self.mscale
        self.sin_cached = torch.sin(emb) * self.mscale
        self.max_seq_len_cached = seq_len

    def forward(
        self,
        seq_len: int,
        offset: int = 0,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        needed = offset + seq_len
        if needed > self.max_seq_len_cached:
            new_cap = max(needed, self.max_seq_len_cached * 2 if self.max_seq_len_cached > 0 else needed)
            self._build_cache(new_cap)

        cos = self.cos_cached[offset:needed]
        sin = self.sin_cached[offset:needed]

        if device is not None:
            cos = cos.to(device=device)
            sin = sin.to(device=device)
        if dtype is not None:
            cos = cos.to(dtype=dtype)
            sin = sin.to(dtype=dtype)

        return cos, sin
