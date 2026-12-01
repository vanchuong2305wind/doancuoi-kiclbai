"""TransformerBlock and ScratchLLM dense decoder-only language model."""

import math
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from src.config import ModelConfig
from src.core.attention import GroupedQueryAttention
from src.core.ffn import ScratchSwiGLU
from src.core.kv_cache import DynamicKVCache
from src.core.primitives import (
    ScratchDropout,
    ScratchEmbedding,
    ScratchLinear,
    ScratchRMSNorm,
    scratch_cross_entropy,
)


class TransformerBlock(nn.Module):
    """Pre-norm decoder Transformer block with GQA and SwiGLU FFN."""

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx

        self.attn_norm = ScratchRMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = GroupedQueryAttention(config, layer_idx)
        self.ffn_norm = ScratchRMSNorm(config.d_model, eps=config.norm_eps)
        self.ffn = ScratchSwiGLU(config.d_model, config.d_ff, dropout=config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[DynamicKVCache] = None,
        start_pos: Optional[int] = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), kv_cache=kv_cache, start_pos=start_pos)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class ScratchLLM(nn.Module):
    """Pure-PyTorch dense decoder-only LLM with GQA, RoPE, and SwiGLU."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        self.tok_emb = ScratchEmbedding(config.vocab_size, config.d_model)
        self.emb_dropout = ScratchDropout(config.dropout)
        self.layers = nn.ModuleList(
            [TransformerBlock(config, i) for i in range(config.n_layers)]
        )
        self.norm = ScratchRMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = ScratchLinear(config.d_model, config.vocab_size, bias=False)

        self._init_weights()

        if config.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

    def _init_weights(self) -> None:
        resid_std = 0.02 / math.sqrt(2.0 * max(1, self.config.n_layers))
        for name, module in self.named_modules():
            if isinstance(module, ScratchLinear):
                std = resid_std if (name.endswith("o_proj") or name.endswith("down_proj")) else 0.02
                with torch.no_grad():
                    module.weight.normal_(mean=0.0, std=std)
                    if module.bias is not None:
                        module.bias.zero_()
            elif isinstance(module, ScratchEmbedding):
                with torch.no_grad():
                    module.weight.normal_(mean=0.0, std=0.02)

    def set_rope_scaling(self, scaling_type: str, scale: float) -> None:
        """Update RoPE scaling configuration across all attention layers."""
        self.config.rope_scaling_type = scaling_type
        self.config.rope_scale = float(scale)
        for layer in self.layers:
            layer.attn.set_rope_scaling(scaling_type, float(scale))

    def count_parameters(self, trainable_only: bool = False) -> int:
        """Count unique parameters, or unique trainable parameters when trainable_only=True."""
        seen = set()
        total = 0
        for p in self.parameters():
            if trainable_only and not p.requires_grad:
                continue
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                total += p.numel()
        return total

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        kv_cache: Optional[DynamicKVCache] = None,
        start_pos: Optional[int] = None,
    ) -> Dict[str, Any]:
        x = self.emb_dropout(self.tok_emb(input_ids))

        for layer in self.layers:
            x = layer(x, kv_cache=kv_cache, start_pos=start_pos)

        x = self.norm(x)
        logits = self.lm_head(x)

        ce_loss: Optional[torch.Tensor] = None
        if targets is not None:
            ce_loss = scratch_cross_entropy(logits, targets, ignore_index=-100)

        return {
            "logits": logits,
            "loss": ce_loss,
            "ce_loss": ce_loss,
        }
