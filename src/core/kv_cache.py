"""Preallocated dynamic-doubling KV Cache for autoregressive decoding."""

from typing import List, Tuple

import torch


class DynamicKVCache:
    """Preallocated per-layer KV Cache with exponential capacity doubling."""

    def __init__(
        self,
        n_layers: int,
        max_batch_size: int = 1,
        n_kv_heads: int = 4,
        head_dim: int = 48,
        init_capacity: int = 128,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        self.n_layers = n_layers
        self.max_batch_size = max_batch_size
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.init_capacity = max(1, init_capacity)
        self.dtype = dtype
        self.device = torch.device(device)

        self.k_caches: List[torch.Tensor] = []
        self.v_caches: List[torch.Tensor] = []
        self.seq_lens: List[int] = [0] * n_layers
        self._active_batch_size: int = max_batch_size

        for _ in range(n_layers):
            self.k_caches.append(
                torch.empty(
                    (max_batch_size, n_kv_heads, self.init_capacity, head_dim),
                    dtype=self.dtype,
                    device=self.device,
                )
            )
            self.v_caches.append(
                torch.empty(
                    (max_batch_size, n_kv_heads, self.init_capacity, head_dim),
                    dtype=self.dtype,
                    device=self.device,
                )
            )

    def _ensure_capacity(self, layer_idx: int, batch_size: int, needed_seq_len: int) -> None:
        cur_k = self.k_caches[layer_idx]
        cur_v = self.v_caches[layer_idx]
        cur_batch, _, cur_cap, _ = cur_k.shape
        cur_len = self.seq_lens[layer_idx]

        need_resize = needed_seq_len > cur_cap or batch_size > cur_batch
        if not need_resize:
            return

        new_batch = max(cur_batch, batch_size)
        new_cap = cur_cap
        while new_cap < needed_seq_len:
            new_cap *= 2

        new_k = torch.empty(
            (new_batch, self.n_kv_heads, new_cap, self.head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        new_v = torch.empty(
            (new_batch, self.n_kv_heads, new_cap, self.head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        if cur_len > 0:
            new_k[:cur_batch, :, :cur_len, :] = cur_k[:, :, :cur_len, :]
            new_v[:cur_batch, :, :cur_len, :] = cur_v[:, :, :cur_len, :]

        self.k_caches[layer_idx] = new_k
        self.v_caches[layer_idx] = new_v
        self.max_batch_size = max(self.max_batch_size, new_batch)

    def update(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Append new (k, v) of shape (B, n_kv_heads, T_new, head_dim) and return full cached prefix."""
        batch_size, n_kv_heads, t_new, head_dim = k.shape
        if n_kv_heads != self.n_kv_heads or head_dim != self.head_dim:
            raise ValueError(
                f"Expected KV shape (*, {self.n_kv_heads}, *, {self.head_dim}), got {tuple(k.shape)}"
            )

        cur_len = self.seq_lens[layer_idx]
        needed = cur_len + t_new
        self._ensure_capacity(layer_idx, batch_size, needed)
        self._active_batch_size = batch_size

        k_store = k.to(device=self.device, dtype=self.dtype)
        v_store = v.to(device=self.device, dtype=self.dtype)

        self.k_caches[layer_idx][:batch_size, :, cur_len:needed, :] = k_store
        self.v_caches[layer_idx][:batch_size, :, cur_len:needed, :] = v_store
        self.seq_lens[layer_idx] = needed

        return (
            self.k_caches[layer_idx][:batch_size, :, :needed, :],
            self.v_caches[layer_idx][:batch_size, :, :needed, :],
        )

    def get_seq_len(self, layer_idx: int = 0) -> int:
        return self.seq_lens[layer_idx]

    def memory_bytes(self) -> int:
        total = 0
        for k_buf, v_buf in zip(self.k_caches, self.v_caches):
            total += k_buf.numel() * k_buf.element_size()
            total += v_buf.numel() * v_buf.element_size()
        return total

    def active_bytes(self) -> int:
        if self.n_layers == 0:
            return 0
        elem_size = self.k_caches[0].element_size()
        total = 0
        for seq_len in self.seq_lens:
            total += 2 * self._active_batch_size * self.n_kv_heads * seq_len * self.head_dim * elem_size
        return total

    def reset(self) -> None:
        self.seq_lens = [0] * self.n_layers
