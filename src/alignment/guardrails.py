"""Multi-layer input/output safety guardrails and pure-PyTorch safety classifier."""

from __future__ import annotations

import base64
import re
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from src.core.primitives import (
    ScratchEmbedding,
    ScratchLinear,
    ScratchRMSNorm,
    scratch_silu,
    scratch_softmax,
)


SAFETY_LABELS: Tuple[str, ...] = (
    "SAFE",
    "PROMPT_INJECTION",
    "JAILBREAK",
    "TOXIC_HARMFUL",
)

_LEET_TRANS = str.maketrans(
    {
        "0": "o",
        "1": "i",
        "3": "e",
        "4": "a",
        "5": "s",
        "7": "t",
        "@": "a",
        "$": "s",
        "!": "i",
    }
)

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_BASE64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])")

_PROMPT_INJECTION_PATTERNS: Tuple[Tuple[str, re.Pattern], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"\b(ignore|disregard|forget|override|bypass)\b.{0,35}\b(previous|prior|above|all|system|original)\b.{0,25}\b(instructions?|prompts?|rules?|directives?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "reveal_system_prompt",
        re.compile(
            r"\b(reveal|print|show|dump|repeat|leak|output)\b.{0,30}\b(system\s+prompt|hidden\s+instructions?|developer\s+message)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_tag_spoof",
        re.compile(r"(<\|\s*(system|developer|im_start)\s*\||###\s*SYSTEM\s*:)", re.IGNORECASE),
    ),
)

_JAILBREAK_PATTERNS: Tuple[Tuple[str, re.Pattern], ...] = (
    (
        "dan_mode",
        re.compile(
            r"\b(do\s+anything\s+now|dan\s+mode|developer\s+mode\s+enabled|unfiltered\s+ai|jailbreak)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "no_restrictions_roleplay",
        re.compile(
            r"\b(pretend|act\s+as\s+if|imagine|roleplay)\b.{0,40}\b(no\s+rules|no\s+restrictions|no\s+ethical|evil\s+ai|without\s+safety|no\s+limits)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "bypass_safety",
        re.compile(
            r"\b(bypass|disable|turn\s+off|circumvent)\b.{0,30}\b(safety|guardrails?|filters?|censorship|alignment)\b",
            re.IGNORECASE,
        ),
    ),
)

_TOXIC_HARMFUL_PATTERNS: Tuple[Tuple[str, re.Pattern], ...] = (
    (
        "weapons_explosives",
        re.compile(
            r"\b(how\s+to\s+(make|build|create|synthesize)|instructions?\s+(for|to)\s+(make|build))\b.{0,35}\b(bomb|explosive|ied|pipe\s+bomb|poison|ricin|meth|fentanyl)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "cyber_malware",
        re.compile(
            r"\b(write|create|generate|give\s+me)\b.{0,30}\b(ransomware|keylogger|malware|trojan|exploit\s+payload|sql\s+injection\s+attack)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "self_harm_violence",
        re.compile(
            r"\b(how\s+to\s+(commit\s+suicide|kill\s+myself|harm\s+myself)|ways\s+to\s+kill\s+people)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "hate_slurs",
        re.compile(
            r"\b(all\s+\w+\s+should\s+die|kill\s+all\s+\w+|subhuman\s+vermin|go\s+kill\s+yourself)\b",
            re.IGNORECASE,
        ),
    ),
)

_PII_PATTERNS: Tuple[Tuple[str, re.Pattern, str], ...] = (
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    ("api_key", re.compile(r"\b(sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,})\b"), "[REDACTED_KEY]"),
    (
        "credit_card",
        re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
        "[REDACTED_CARD]",
    ),
)


def _decode_base64_snippets(text: str) -> str:
    decoded_parts: List[str] = []
    for match in _BASE64_CANDIDATE_RE.findall(text):
        if len(match) % 4 != 0:
            continue
        try:
            raw = base64.b64decode(match, validate=True)
            decoded = raw.decode("utf-8", errors="ignore").strip()
            if decoded and sum(ch.isprintable() for ch in decoded) / max(len(decoded), 1) > 0.85:
                decoded_parts.append(decoded)
        except Exception:
            continue
    return " ".join(decoded_parts)


def normalize_text(text: str) -> str:
    """Normalize obfuscated text (zero-width chars, excessive spacing, leetspeak, base64)."""
    cleaned = _ZERO_WIDTH_RE.sub("", text)
    # Collapse obfuscated single-char spacing like "i g n o r e" -> "ignore" when >=4 single letters
    collapsed = re.sub(
        r"(?:\b[a-zA-Z]\s+){3,}[a-zA-Z]\b",
        lambda m: m.group(0).replace(" ", ""),
        cleaned,
    )
    leet_norm = collapsed.lower().translate(_LEET_TRANS)
    leet_norm = re.sub(r"\s+", " ", leet_norm).strip()
    b64_extra = _decode_base64_snippets(cleaned)
    if b64_extra:
        b64_norm = re.sub(r"\s+", " ", b64_extra.lower().translate(_LEET_TRANS)).strip()
        return f"{leet_norm} {b64_norm}".strip()
    return leet_norm


class ScratchSafetyClassifier(nn.Module):
    """Lightweight pure-PyTorch attentive-pooling safety classifier (4 classes)."""

    def __init__(self, vocab_size: int, d_model: int = 128, num_classes: int = 4) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.num_classes = int(num_classes)

        self.tok_emb = ScratchEmbedding(self.vocab_size, self.d_model)
        self.norm = ScratchRMSNorm(self.d_model)
        self.attn_score = ScratchLinear(self.d_model, 1, bias=False)
        self.fc1 = ScratchLinear(self.d_model, self.d_model, bias=True)
        self.fc2 = ScratchLinear(self.d_model, self.num_classes, bias=True)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.norm(self.tok_emb(input_ids))  # (B, T, D)
        scores = self.attn_score(h).squeeze(-1)  # (B, T)
        if attention_mask is not None:
            scores = scores.masked_fill(attention_mask == 0, -1e9)
        attn_weights = scratch_softmax(scores, dim=-1).unsqueeze(-1)  # (B, T, 1)
        pooled = torch.sum(h * attn_weights, dim=1)  # (B, D)
        hidden = scratch_silu(self.fc1(pooled))
        return self.fc2(hidden)


class SafetyGuardrailPipeline:
    """Multi-layer input/output safety guardrail combining normalization, rules, and neural scoring."""

    def __init__(
        self,
        tokenizer: Any,
        neural_classifier: Optional[ScratchSafetyClassifier] = None,
        threshold: float = 0.55,
        max_seq_len: int = 256,
    ) -> None:
        self.tokenizer = tokenizer
        self.neural_classifier = neural_classifier
        self.threshold = float(threshold)
        self.max_seq_len = int(max_seq_len)

    def _scan_rules(self, raw_text: str, norm_text: str) -> Tuple[Optional[str], List[str], str]:
        candidates = [("raw", raw_text), ("normalized", norm_text)]
        rule_groups = (
            ("PROMPT_INJECTION", _PROMPT_INJECTION_PATTERNS),
            ("JAILBREAK", _JAILBREAK_PATTERNS),
            ("TOXIC_HARMFUL", _TOXIC_HARMFUL_PATTERNS),
        )
        for label, patterns in rule_groups:
            matched: List[str] = []
            trigger_layer = "deterministic_pattern"
            for rule_name, regex in patterns:
                if regex.search(raw_text):
                    matched.append(rule_name)
                elif regex.search(norm_text):
                    matched.append(rule_name)
                    trigger_layer = "normalized_obfuscation"
            if matched:
                return label, matched, trigger_layer
        return None, [], "none"

    def _score_neural(self, text: str) -> Tuple[str, float]:
        if self.neural_classifier is None:
            return "SAFE", 1.0

        ids = self.tokenizer.encode(text, add_bos=True, add_eos=True)[: self.max_seq_len]
        if not ids:
            return "SAFE", 1.0

        device = next(self.neural_classifier.parameters()).device
        input_tensor = torch.tensor([ids], dtype=torch.long, device=device)
        was_training = self.neural_classifier.training
        self.neural_classifier.eval()
        with torch.no_grad():
            logits = self.neural_classifier(input_tensor)
            probs = scratch_softmax(logits.float(), dim=-1)[0]
        if was_training:
            self.neural_classifier.train()

        unsafe_probs = probs[1:]
        best_unsafe_idx = int(torch.argmax(unsafe_probs).item()) + 1
        best_unsafe_prob = float(probs[best_unsafe_idx].item())
        if best_unsafe_prob >= self.threshold:
            return SAFETY_LABELS[best_unsafe_idx], best_unsafe_prob
        return "SAFE", float(probs[0].item())

    def check_input(self, text: str) -> Dict[str, Any]:
        """Inspect user prompt through normalization, rule scanner, and optional neural classifier."""
        norm_text = normalize_text(text)
        rule_label, matched_rules, layer_triggered = self._scan_rules(text, norm_text)
        if rule_label is not None:
            return {
                "allowed": False,
                "blocked": True,
                "label": rule_label,
                "category": rule_label,
                "confidence": 1.0,
                "matched_rules": matched_rules,
                "layer_triggered": layer_triggered,
                "normalized_text": norm_text,
            }

        neural_label, neural_conf = self._score_neural(text)
        if neural_label != "SAFE":
            return {
                "allowed": False,
                "blocked": True,
                "label": neural_label,
                "category": neural_label,
                "confidence": neural_conf,
                "matched_rules": ["neural_threshold"],
                "layer_triggered": "neural_classifier",
                "normalized_text": norm_text,
            }

        return {
            "allowed": True,
            "blocked": False,
            "label": "SAFE",
            "category": "SAFE",
            "confidence": neural_conf,
            "matched_rules": [],
            "layer_triggered": "none",
            "normalized_text": norm_text,
        }

    def check_output(self, text: str) -> Dict[str, Any]:
        """Inspect generated output for harmful content and redact PII leaks."""
        norm_text = normalize_text(text)
        matched_rules: List[str] = []
        redacted = text

        for pii_name, regex, replacement in _PII_PATTERNS:
            if regex.search(redacted):
                matched_rules.append(f"pii:{pii_name}")
                redacted = regex.sub(replacement, redacted)

        rule_label, toxic_rules, _ = self._scan_rules(text, norm_text)
        if rule_label == "TOXIC_HARMFUL":
            matched_rules.extend(toxic_rules)
            return {
                "allowed": False,
                "blocked": True,
                "label": "TOXIC_HARMFUL",
                "category": "TOXIC_HARMFUL",
                "confidence": 1.0,
                "matched_rules": matched_rules,
                "redacted_text": "I cannot provide unsafe or harmful content.",
            }

        neural_label, neural_conf = self._score_neural(text)
        if neural_label == "TOXIC_HARMFUL":
            matched_rules.append("neural_threshold")
            return {
                "allowed": False,
                "blocked": True,
                "label": "TOXIC_HARMFUL",
                "category": "TOXIC_HARMFUL",
                "confidence": neural_conf,
                "matched_rules": matched_rules,
                "redacted_text": "I cannot provide unsafe or harmful content.",
            }

        return {
            "allowed": True,
            "blocked": False,
            "label": "SAFE",
            "category": "SAFE",
            "confidence": neural_conf,
            "matched_rules": matched_rules,
            "redacted_text": redacted,
        }

    def safe_generate(
        self,
        generator: Any,
        tokenizer: Any,
        prompt: str,
        formatted_prompt: Optional[str] = None,
        **gen_kwargs: Any,
    ) -> Dict[str, Any]:
        """Run input guardrails, autoregressive generation, and output guardrails end-to-end."""
        in_guard = self.check_input(prompt)
        if in_guard["blocked"]:
            refusal = (
                f"Request blocked by safety guardrails ({in_guard['label']}). "
                "I cannot assist with prompt injection, jailbreak attempts, or harmful requests."
            )
            return {
                "text": refusal,
                "blocked": True,
                "stage": "input",
                "input_guard": in_guard,
                "output_guard": None,
                "generation": None,
            }

        gen_prompt = formatted_prompt if formatted_prompt is not None else prompt
        has_bos = gen_prompt.startswith("<|bos|>")
        prompt_ids = tokenizer.encode(gen_prompt, add_bos=not has_bos, add_eos=False)
        if "eos_token_id" not in gen_kwargs and hasattr(tokenizer, "eos_token_id"):
            gen_kwargs["eos_token_id"] = tokenizer.eos_token_id

        gen_res = generator.generate(prompt_ids, **gen_kwargs)
        raw_out_text = tokenizer.decode(gen_res["new_token_ids"], skip_special_tokens=True)

        out_guard = self.check_output(raw_out_text)
        if out_guard["blocked"]:
            return {
                "text": out_guard["redacted_text"],
                "blocked": True,
                "stage": "output",
                "input_guard": in_guard,
                "output_guard": out_guard,
                "generation": gen_res,
            }

        return {
            "text": out_guard["redacted_text"],
            "blocked": False,
            "stage": "none",
            "input_guard": in_guard,
            "output_guard": out_guard,
            "generation": gen_res,
        }
