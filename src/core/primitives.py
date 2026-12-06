"""From-scratch neural network primitives, losses, and optimizer in pure PyTorch."""

import math
from typing import Iterable, Optional, Tuple

import torch
import torch.nn as nn


class ScratchLinear(nn.Module):
    """Linear projection implemented with explicit Parameter and matmul."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(max(1, self.in_features))
        with torch.no_grad():
            self.weight.uniform_(-bound, bound)
            if self.bias is not None:
                self.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x @ self.weight.t()
        if self.bias is not None:
            out = out + self.bias
        return out

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"


class ScratchEmbedding(nn.Module):
    """Token embedding lookup table implemented via tensor indexing."""

    def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.weight.normal_(mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[input_ids]

    def extra_repr(self) -> str:
        return f"num_embeddings={self.num_embeddings}, embedding_dim={self.embedding_dim}"


class ScratchRMSNorm(nn.Module):
    """Root Mean Square Layer Normalization computed in float32 for stability."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.float()
        variance = (x_f32 * x_f32).mean(dim=-1, keepdim=True)
        x_norm = x_f32 * torch.rsqrt(variance + self.eps)
        return x_norm.to(orig_dtype) * self.weight.to(orig_dtype)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, eps={self.eps}"


class ScratchDropout(nn.Module):
    """Inverted dropout implemented via torch.rand."""

    def __init__(self, p: float = 0.0) -> None:
        super().__init__()
        if p < 0.0 or p > 1.0:
            raise ValueError(f"Dropout probability must be in [0, 1], got {p}")
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p <= 0.0:
            return x
        if self.p >= 1.0:
            return torch.zeros_like(x)
        keep_prob = 1.0 - self.p
        mask = (torch.rand(x.shape, device=x.device, dtype=torch.float32) < keep_prob).to(x.dtype)
        return (x * mask) / keep_prob

    def extra_repr(self) -> str:
        return f"p={self.p}"


def scratch_sigmoid(x: torch.Tensor) -> torch.Tensor:
    """Numerically safe sigmoid: 1 / (1 + exp(-x)) computed in float32."""
    orig_dtype = x.dtype
    x_clamped = torch.clamp(x.float(), min=-80.0, max=80.0)
    return (1.0 / (1.0 + torch.exp(-x_clamped))).to(orig_dtype)


def scratch_log_sigmoid(x: torch.Tensor) -> torch.Tensor:
    """Numerically stable log(sigmoid(x)): -log1p(exp(-|x|)) + min(x, 0)."""
    orig_dtype = x.dtype
    x_f32 = x.float()
    res = -torch.log1p(torch.exp(-torch.abs(x_f32))) + torch.clamp(x_f32, max=0.0)
    return res.to(orig_dtype)


def scratch_silu(x: torch.Tensor) -> torch.Tensor:
    """Sigmoid Linear Unit (Swish) activation: x * scratch_sigmoid(x)."""
    return x * scratch_sigmoid(x)


def scratch_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Numerically stable softmax computed in float32 and cast back to input dtype."""
    orig_dtype = x.dtype
    x_f32 = x.float()
    x_max = torch.max(x_f32, dim=dim, keepdim=True).values
    exp_x = torch.exp(x_f32 - x_max)
    probs = exp_x / torch.sum(exp_x, dim=dim, keepdim=True)
    return probs.to(orig_dtype)


def scratch_log_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Numerically stable log-softmax: (x - max) - log(sum(exp(x - max)))."""
    orig_dtype = x.dtype
    x_f32 = x.float()
    x_max = torch.max(x_f32, dim=dim, keepdim=True).values
    shifted = x_f32 - x_max
    log_sum_exp = torch.log(torch.sum(torch.exp(shifted), dim=dim, keepdim=True))
    return (shifted - log_sum_exp).to(orig_dtype)


def scratch_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    class_weights: Optional[torch.Tensor] = None,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Manual cross-entropy loss using scratch_log_softmax and gather (optional class weights & label smoothing)."""
    vocab_size = logits.shape[-1]
    logits_flat = logits.reshape(-1, vocab_size)
    targets_flat = targets.reshape(-1)

    log_probs = scratch_log_softmax(logits_flat.float(), dim=-1)
    valid_mask = targets_flat != ignore_index
    safe_targets = torch.where(valid_mask, targets_flat, torch.zeros_like(targets_flat))

    nll = -log_probs.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
    if label_smoothing > 0.0:
        eps = float(min(max(label_smoothing, 0.0), 0.5))
        smooth_loss = -log_probs.mean(dim=-1)
        nll = (1.0 - eps) * nll + eps * smooth_loss
    weights = valid_mask.float()
    if class_weights is not None:
        cw = class_weights.to(device=logits.device, dtype=torch.float32)
        weights = weights * cw.gather(dim=0, index=safe_targets)
    nll = nll * weights
    denom = weights.sum().clamp(min=1.0)
    return nll.sum() / denom


class ScratchAdamW(torch.optim.Optimizer):
    """Decoupled AdamW optimizer with bias-corrected first and second moments."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 3e-4,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameters: {betas}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[callable] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("ScratchAdamW does not support sparse gradients")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)

                state["step"] += 1
                step = state["step"]
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]

                # Decoupled weight decay
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)

                # Update biased first and second moment estimates
                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                bias_correction1 = 1.0 - beta1**step
                bias_correction2 = 1.0 - beta2**step

                step_size = lr / bias_correction1
                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss


def get_cosine_lr(
    step: int,
    max_steps: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    """Linear warmup followed by cosine annealing learning rate schedule."""
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * float(step + 1) / float(warmup_steps)
    if step >= max_steps:
        return min_lr
    decay_steps = max(1, max_steps - warmup_steps)
    progress = float(step - warmup_steps) / float(decay_steps)
    progress = min(1.0, max(0.0, progress))
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)
