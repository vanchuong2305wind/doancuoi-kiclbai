"""Perplexity and SFT validation loss evaluation using scratch_cross_entropy."""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch

from src.core.primitives import scratch_cross_entropy


def compute_perplexity(
    model: torch.nn.Module,
    token_ids: Sequence[int] | torch.Tensor,
    block_size: int = 512,
    stride: int = 256,
    max_tokens: int | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, float | int]:
    """Compute sliding-window perplexity using scratch_cross_entropy."""
    model.eval()
    dev = torch.device(device)
    model.to(dev)

    if isinstance(token_ids, torch.Tensor):
        ids_tensor = token_ids.reshape(-1).to(dtype=torch.long)
    else:
        ids_tensor = torch.tensor(list(token_ids), dtype=torch.long)

    if max_tokens is not None and ids_tensor.numel() > max_tokens:
        ids_tensor = ids_tensor[:max_tokens]

    seq_total = int(ids_tensor.numel())
    if seq_total < 2:
        raise ValueError("Need at least 2 tokens to compute perplexity.")

    step = max(1, min(int(stride), int(block_size)))
    total_nll = 0.0
    total_eval_tokens = 0
    prev_end = 0

    with torch.no_grad():
        for begin in range(0, seq_total - 1, step):
            end = min(begin + int(block_size) + 1, seq_total)
            chunk = ids_tensor[begin:end]
            if chunk.numel() < 2:
                break

            x = chunk[:-1].unsqueeze(0).to(dev)
            y = chunk[1:].clone()
            trg_len = end - prev_end
            if begin > 0:
                valid_start = max(0, y.numel() - trg_len)
                y[:valid_start] = -100
            y_dev = y.unsqueeze(0).to(dev)

            out = model(x)
            logits = out["logits"]
            n_valid = int((y_dev != -100).sum().item())
            if n_valid > 0:
                ce = scratch_cross_entropy(logits.float(), y_dev, ignore_index=-100)
                total_nll += float(ce.item()) * n_valid
                total_eval_tokens += n_valid

            prev_end = end
            if end == seq_total:
                break

    mean_loss = total_nll / max(1, total_eval_tokens)
    return {
        "ppl": float(math.exp(min(mean_loss, 20.0))),
        "loss": float(mean_loss),
        "num_tokens": int(total_eval_tokens),
    }


def compute_sft_val_loss(
    model: torch.nn.Module,
    sft_loader: Any,
    max_batches: int | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, float | int]:
    """Evaluate response-only cross-entropy loss and perplexity on an SFT validation DataLoader."""
    model.eval()
    dev = torch.device(device)
    model.to(dev)

    total_nll = 0.0
    total_valid_tokens = 0

    with torch.no_grad():
        for b_idx, (xb, yb) in enumerate(sft_loader):
            if max_batches is not None and b_idx >= max_batches:
                break
            xb = xb.to(dev)
            yb = yb.to(dev)
            out = model(xb)
            n_valid = int((yb != -100).sum().item())
            if n_valid > 0:
                ce = scratch_cross_entropy(out["logits"].float(), yb, ignore_index=-100)
                total_nll += float(ce.item()) * n_valid
                total_valid_tokens += n_valid

    mean_loss = total_nll / max(1, total_valid_tokens)
    return {
        "val_loss": float(mean_loss),
        "val_ppl": float(math.exp(min(mean_loss, 20.0))),
        "num_tokens": int(total_valid_tokens),
    }


def evaluate_sft_perplexity(
    models_dict: dict[str, torch.nn.Module],
    sft_loader: Any,
    max_batches: int | None = None,
    device: str | torch.device = "cpu",
) -> list[dict[str, Any]]:
    """Compare Alpaca response-only Val Loss & PPL across Base, Full-FT, LoRA ranks, and DoRA."""
    rows: list[dict[str, Any]] = []
    for name, model in models_dict.items():
        res = compute_sft_val_loss(model, sft_loader, max_batches=max_batches, device=device)
        rows.append(
            {
                "model_name": name,
                "val_loss": float(res["val_loss"]),
                "val_ppl": float(res["val_ppl"]),
                "num_tokens": int(res["num_tokens"]),
                "total_params": int(model.count_parameters(trainable_only=False)),
                "trainable_params": int(model.count_parameters(trainable_only=True)),
            }
        )
    return rows
