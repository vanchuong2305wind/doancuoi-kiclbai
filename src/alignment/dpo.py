"""From-scratch Direct Preference Optimization (DPO), IPO, and NLL-anchored DPO."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn

from src.core.primitives import scratch_log_sigmoid, scratch_log_softmax


def compute_sequence_logps(
    model: nn.Module,
    input_ids: torch.Tensor,
    response_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-sequence summed and average log-probabilities over masked response tokens."""
    outputs = model(input_ids)
    logits = outputs["logits"] if isinstance(outputs, dict) else outputs

    # Next-token shift: logits[:, :-1] predict input_ids[:, 1:]
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]
    shift_mask = (response_mask[:, 1:] > 0).float()

    log_probs = scratch_log_softmax(shift_logits.float(), dim=-1)
    safe_labels = shift_labels.clamp(min=0)
    per_token_logps = log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)

    masked_logps = per_token_logps * shift_mask
    sum_logps = masked_logps.sum(dim=-1)
    token_counts = shift_mask.sum(dim=-1).clamp(min=1.0)
    avg_logps = sum_logps / token_counts
    return sum_logps, avg_logps


def scratch_dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
    loss_type: str = "dpo",
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute DPO or IPO preference loss and reward margin metrics from sequence log-probs."""
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps
    logits = pi_logratios - ref_logratios

    if loss_type == "dpo":
        scaled = float(beta) * logits
        if label_smoothing > 0.0:
            losses = -(1.0 - label_smoothing) * scratch_log_sigmoid(
                scaled
            ) - label_smoothing * scratch_log_sigmoid(-scaled)
        else:
            losses = -scratch_log_sigmoid(scaled)
    elif loss_type == "ipo":
        # Beta-normalized IPO loss: (beta * logits - 0.5)^2 == beta^2 * (logits - 1/(2*beta))^2
        # Step-0 loss is exactly 0.25 with gradient scale matching logistic DPO.
        losses = (float(beta) * logits - 0.5) ** 2
    else:
        raise ValueError(f"Unsupported loss_type '{loss_type}'. Expected 'dpo' or 'ipo'.")

    loss = losses.mean()

    chosen_rewards = (float(beta) * (policy_chosen_logps - ref_chosen_logps)).detach()
    rejected_rewards = (float(beta) * (policy_rejected_logps - ref_rejected_logps)).detach()
    reward_margin = (chosen_rewards - rejected_rewards).mean()
    reward_accuracy = (chosen_rewards > rejected_rewards).float().mean()

    metrics = {
        "chosen_rewards": float(chosen_rewards.mean().item()),
        "rejected_rewards": float(rejected_rewards.mean().item()),
        "reward_margin": float(reward_margin.item()),
        "reward_accuracy": float(reward_accuracy.item()),
    }
    return loss, metrics


def dpo_step_from_batches(
    policy_model: nn.Module,
    ref_model: nn.Module,
    chosen_ids: torch.Tensor,
    chosen_mask: torch.Tensor,
    rejected_ids: torch.Tensor,
    rejected_mask: torch.Tensor,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
    loss_type: str = "dpo",
    sft_anchor_coef: float = 0.05,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Run one forward DPO/IPO + optional NLL-anchor loss step on chosen/rejected batches."""
    policy_chosen_sum, policy_chosen_avg = compute_sequence_logps(
        policy_model, chosen_ids, chosen_mask
    )
    policy_rejected_sum, _ = compute_sequence_logps(
        policy_model, rejected_ids, rejected_mask
    )

    with torch.no_grad():
        ref_chosen_sum, _ = compute_sequence_logps(ref_model, chosen_ids, chosen_mask)
        ref_rejected_sum, _ = compute_sequence_logps(ref_model, rejected_ids, rejected_mask)

    dpo_loss, metrics = scratch_dpo_loss(
        policy_chosen_sum,
        policy_rejected_sum,
        ref_chosen_sum,
        ref_rejected_sum,
        beta=beta,
        label_smoothing=label_smoothing,
        loss_type=loss_type,
    )

    nll_loss = -policy_chosen_avg.mean()
    total_loss = dpo_loss + float(sft_anchor_coef) * nll_loss
    metrics["dpo_loss"] = float(dpo_loss.detach().item())
    metrics["nll_loss"] = float(nll_loss.detach().item())
    return total_loss, metrics
