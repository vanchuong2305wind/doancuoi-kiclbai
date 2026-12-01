"""Core pure-PyTorch Transformer building blocks."""

from src.core.primitives import (
    ScratchAdamW,
    ScratchDropout,
    ScratchEmbedding,
    ScratchLinear,
    ScratchRMSNorm,
    get_cosine_lr,
    scratch_cross_entropy,
    scratch_log_sigmoid,
    scratch_log_softmax,
    scratch_sigmoid,
    scratch_silu,
    scratch_softmax,
)
from src.core.rope import RotaryPositionEmbedding, apply_rotary_emb
from src.core.kv_cache import DynamicKVCache
from src.core.attention import GroupedQueryAttention
from src.core.ffn import ScratchSwiGLU
from src.core.transformer import ScratchLLM, TransformerBlock

__all__ = [
    "ScratchLinear",
    "ScratchEmbedding",
    "ScratchRMSNorm",
    "ScratchDropout",
    "scratch_sigmoid",
    "scratch_log_sigmoid",
    "scratch_silu",
    "scratch_softmax",
    "scratch_log_softmax",
    "scratch_cross_entropy",
    "ScratchAdamW",
    "get_cosine_lr",
    "RotaryPositionEmbedding",
    "apply_rotary_emb",
    "DynamicKVCache",
    "GroupedQueryAttention",
    "ScratchSwiGLU",
    "TransformerBlock",
    "ScratchLLM",
]
