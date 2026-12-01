"""From-scratch PEFT (LoRA / DoRA), DPO/IPO alignment, and multi-layer safety guardrails."""

from src.alignment.dpo import (
    compute_sequence_logps,
    dpo_step_from_batches,
    scratch_dpo_loss,
)
from src.alignment.guardrails import (
    SAFETY_LABELS,
    SafetyGuardrailPipeline,
    ScratchSafetyClassifier,
    normalize_text,
)
from src.alignment.lora import (
    ScratchLoRALinear,
    apply_lora_to_model,
    get_lora_state_dict,
    load_lora_state_dict,
    merge_lora_weights,
    summarize_peft_parameters,
)

__all__ = [
    "ScratchLoRALinear",
    "apply_lora_to_model",
    "merge_lora_weights",
    "get_lora_state_dict",
    "load_lora_state_dict",
    "summarize_peft_parameters",
    "compute_sequence_logps",
    "scratch_dpo_loss",
    "dpo_step_from_batches",
    "SAFETY_LABELS",
    "ScratchSafetyClassifier",
    "SafetyGuardrailPipeline",
    "normalize_text",
]
