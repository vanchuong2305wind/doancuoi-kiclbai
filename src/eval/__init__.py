"""Evaluation suite for Track B: KV Cache & PEFT profiling, SFT PPL, DPO, Guardrails, Judge, and Plots."""

from src.eval.alignment_eval import (
    deterministic_rubric_judge,
    evaluate_dpo_preferences,
    evaluate_guardrails_and_safety,
    evaluate_llm_judge_pairwise,
    extract_alignment_error_cases,
)
from src.eval.perplexity import compute_perplexity, evaluate_sft_perplexity
from src.eval.plots import (
    generate_all_plots,
    plot_dpo_alignment_dynamics,
    plot_guardrails_safety_asr,
    plot_kv_cache_profiling,
    plot_llm_judge_winrates,
    plot_sft_lora_vs_fullft,
)
from src.eval.profiler import profile_kv_cache, profile_peft_training

__all__ = [
    "compute_perplexity",
    "deterministic_rubric_judge",
    "evaluate_dpo_preferences",
    "evaluate_guardrails_and_safety",
    "evaluate_llm_judge_pairwise",
    "evaluate_sft_perplexity",
    "extract_alignment_error_cases",
    "generate_all_plots",
    "plot_dpo_alignment_dynamics",
    "plot_guardrails_safety_asr",
    "plot_kv_cache_profiling",
    "plot_llm_judge_winrates",
    "plot_sft_lora_vs_fullft",
    "profile_kv_cache",
    "profile_peft_training",
]
