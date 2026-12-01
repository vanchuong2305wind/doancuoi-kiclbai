"""From-scratch LoRA and DoRA (Weight-Decomposed Low-Rank Adaptation) layers."""

from __future__ import annotations

import copy
import math
from typing import Dict, Iterable, Tuple

import torch
import torch.nn as nn

from src.core.primitives import ScratchDropout, ScratchLinear


class ScratchLoRALinear(nn.Module):
    """Low-Rank Adaptation (LoRA) and DoRA wrapper around ScratchLinear."""

    def __init__(
        self,
        base_layer: ScratchLinear,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
        use_dora: bool = False,
    ) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank r must be positive, got {r}")

        self.in_features: int = base_layer.in_features
        self.out_features: int = base_layer.out_features
        self.r: int = int(r)
        self.alpha: float = float(alpha)
        self.scaling: float = float(alpha) / float(r)
        self.use_dora: bool = bool(use_dora)
        self.lora_enabled: bool = True

        self.base_layer = base_layer
        for param in self.base_layer.parameters():
            param.requires_grad_(False)

        device = base_layer.weight.device
        dtype = base_layer.weight.dtype

        self.lora_dropout = ScratchDropout(dropout)
        self.lora_A = nn.Parameter(torch.empty((self.r, self.in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.r), device=device, dtype=dtype))

        with torch.no_grad():
            std = 1.0 / math.sqrt(float(self.r))
            self.lora_A.normal_(mean=0.0, std=std)

        if self.use_dora:
            with torch.no_grad():
                w0 = self.base_layer.weight.detach().float()
                row_norms = torch.sqrt((w0 * w0).sum(dim=1) + 1e-12).to(dtype)
            self.dora_m = nn.Parameter(row_norms.clone())
        else:
            self.register_parameter("dora_m", None)

    def _effective_delta_weight(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.lora_enabled:
            return self.base_layer(x)

        if not self.use_dora:
            base_out = self.base_layer(x)
            x_drop = self.lora_dropout(x)
            lora_out = (x_drop @ self.lora_A.t() @ self.lora_B.t()) * self.scaling
            return base_out + lora_out

        # DoRA (Liu et al., ICML 2024): W' = m * (W_0 + scaling * B @ A) / ||W_0 + scaling * B @ A||_row
        w0 = self.base_layer.weight
        delta_w = self._effective_delta_weight()
        w_combined = w0 + delta_w
        row_norm = torch.sqrt((w_combined * w_combined).sum(dim=1, keepdim=True) + 1e-12)
        mag_scale = self.dora_m.view(-1, 1) / row_norm

        base_part = x @ (w0 * mag_scale).t()
        if self.base_layer.bias is not None:
            base_part = base_part + self.base_layer.bias

        x_drop = self.lora_dropout(x)
        lora_part = (x_drop @ delta_w.t()) * mag_scale.t()
        return base_part + lora_part

    def merge(self) -> ScratchLinear:
        """Fold LoRA/DoRA weights into a standalone ScratchLinear layer."""
        has_bias = self.base_layer.bias is not None
        merged = ScratchLinear(self.in_features, self.out_features, bias=has_bias).to(
            device=self.base_layer.weight.device,
            dtype=self.base_layer.weight.dtype,
        )
        with torch.no_grad():
            w0 = self.base_layer.weight.detach()
            if not self.lora_enabled:
                w_eff = w0.clone()
            elif not self.use_dora:
                w_eff = w0 + self._effective_delta_weight().detach()
            else:
                w_combined = w0 + self._effective_delta_weight().detach()
                row_norm = torch.sqrt((w_combined * w_combined).sum(dim=1, keepdim=True) + 1e-12)
                mag_scale = self.dora_m.detach().view(-1, 1) / row_norm
                w_eff = w_combined * mag_scale

            merged.weight.copy_(w_eff)
            if has_bias:
                merged.bias.copy_(self.base_layer.bias.detach())
        return merged

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"r={self.r}, alpha={self.alpha}, use_dora={self.use_dora}"
        )


def _set_submodule(parent: nn.Module, name: str, new_module: nn.Module) -> None:
    if isinstance(parent, nn.ModuleList):
        parent[int(name)] = new_module
    elif isinstance(parent, nn.ModuleDict):
        parent[name] = new_module
    else:
        setattr(parent, name, new_module)


def _apply_lora_recursive(
    module: nn.Module,
    r: int,
    alpha: float,
    dropout: float,
    target_set: set,
    use_dora: bool,
) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, ScratchLinear) and name in target_set:
            wrapped = ScratchLoRALinear(
                child,
                r=r,
                alpha=alpha,
                dropout=dropout,
                use_dora=use_dora,
            )
            _set_submodule(module, name, wrapped)
        elif not isinstance(child, ScratchLoRALinear):
            _apply_lora_recursive(child, r, alpha, dropout, target_set, use_dora)


def apply_lora_to_model(
    model: nn.Module,
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    target_modules: Iterable[str] = ("q_proj", "v_proj"),
    use_dora: bool = False,
    inplace: bool = False,
) -> nn.Module:
    """Freeze base parameters and wrap target ScratchLinear layers with ScratchLoRALinear."""
    target_model = model if inplace else copy.deepcopy(model)
    for param in target_model.parameters():
        param.requires_grad_(False)

    target_set = set(target_modules)
    root = target_model.layers if hasattr(target_model, "layers") else target_model
    _apply_lora_recursive(root, r=r, alpha=alpha, dropout=dropout, target_set=target_set, use_dora=use_dora)
    return target_model


def _merge_lora_recursive(module: nn.Module) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, ScratchLoRALinear):
            _set_submodule(module, name, child.merge())
        else:
            _merge_lora_recursive(child)


def merge_lora_weights(model: nn.Module, inplace: bool = False) -> nn.Module:
    """Merge all ScratchLoRALinear adapters back into standard ScratchLinear layers."""
    target_model = model if inplace else copy.deepcopy(model)
    _merge_lora_recursive(target_model)
    return target_model


def get_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Extract only trainable LoRA/DoRA adapter parameters."""
    state: Dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if name.endswith("lora_A") or name.endswith("lora_B") or name.endswith("dora_m"):
            state[name] = param.detach().clone()
    return state


def load_lora_state_dict(model: nn.Module, state_dict: Dict[str, torch.Tensor]) -> None:
    """Load saved LoRA/DoRA adapter weights into a model with matching adapter layers."""
    model_params = dict(model.named_parameters())
    missing = [k for k in state_dict if k not in model_params]
    if missing:
        raise KeyError(f"Missing LoRA parameters in target model: {missing[:5]}")
    with torch.no_grad():
        for k, tensor in state_dict.items():
            model_params[k].copy_(tensor.to(device=model_params[k].device, dtype=model_params[k].dtype))


def summarize_peft_parameters(model: nn.Module) -> Dict[str, float]:
    """Compute unique total and trainable parameter counts and storage in MB."""
    seen = set()
    total_params = 0
    trainable_params = 0
    total_bytes = 0
    trainable_bytes = 0

    for param in model.parameters():
        pid = id(param)
        if pid in seen:
            continue
        seen.add(pid)
        n = param.numel()
        nb = param.nbytes
        total_params += n
        total_bytes += nb
        if param.requires_grad:
            trainable_params += n
            trainable_bytes += nb

    trainable_pct = 100.0 * float(trainable_params) / float(max(1, total_params))
    return {
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "trainable_pct": float(trainable_pct),
        "trainable_mb": float(trainable_bytes) / (1024.0 * 1024.0),
        "total_mb": float(total_bytes) / (1024.0 * 1024.0),
    }
