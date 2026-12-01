"""SwiGLU Feed-Forward Network implemented from scratch."""

import torch
import torch.nn as nn

from src.core.primitives import ScratchDropout, ScratchLinear, scratch_silu


class ScratchSwiGLU(nn.Module):
    """SwiGLU FFN: down_proj(silu(gate_proj(x)) * up_proj(x))."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.gate_proj = ScratchLinear(d_model, d_ff, bias=False)
        self.up_proj = ScratchLinear(d_model, d_ff, bias=False)
        self.down_proj = ScratchLinear(d_ff, d_model, bias=False)
        self.dropout = ScratchDropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = scratch_silu(self.gate_proj(x)) * self.up_proj(x)
        return self.dropout(self.down_proj(gated))
