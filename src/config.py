"""Model and alignment configuration dataclasses."""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Configuration for ScratchLLM Dense Decoder-Only and LoRA/DoRA/DPO alignment."""

    vocab_size: int = 4096
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 4
    d_ff: int = 1024
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    rope_scaling_type: str = "none"  # "none" | "linear" | "ntk" | "yarn"
    rope_scale: float = 1.0
    dropout: float = 0.0
    norm_eps: float = 1e-5
    tie_weights: bool = True
    lora_r: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.05
    use_dora: bool = False
    dpo_beta: float = 0.1

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if self.rope_scaling_type not in ("none", "linear", "ntk", "yarn"):
            raise ValueError(f"Unsupported rope_scaling_type: {self.rope_scaling_type}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads
