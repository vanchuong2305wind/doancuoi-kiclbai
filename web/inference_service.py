"""Lazy-loading LRU-1 local inference and multi-layer guardrail service."""

from __future__ import annotations

import gc
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch

from src.alignment.guardrails import (
    SAFETY_LABELS,
    SafetyGuardrailPipeline,
    ScratchSafetyClassifier,
    _PII_PATTERNS,
    normalize_text,
)
from src.alignment.lora import (
    apply_lora_to_model,
    load_lora_state_dict,
    merge_lora_weights,
)
from src.config import ModelConfig
from src.core.primitives import scratch_softmax
from src.core.transformer import ScratchLLM
from src.inference.generator import AutoregressiveGenerator
from src.tokenizer.bpe_tokenizer import BytePairTokenizer


DEFAULT_CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / "checkpoints"

VARIANT_REGISTRY: "OrderedDict[str, Dict[str, Any]]" = OrderedDict(
    [
        (
            "base_pretrained",
            {
                "label": "Base Pretrained (v4)",
                "filename": "base_pretrained.pt",
                "adapter_candidates": [],
                "use_dora": False,
                "peft_meta": {
                    "total_params": 27009536,
                    "trainable_params": 0,
                    "trainable_pct": 0.0,
                },
            },
        ),
        (
            "sft_lora_r8",
            {
                "label": "SFT-LoRA (r=8)",
                "filename": "sft_lora_r8.pt",
                "adapter_candidates": ["sft_lora_adapter.pt", "sft_lora.pt"],
                "use_dora": False,
                "peft_meta": {
                    "total_params": 27009536,
                    "trainable_params": 114688,
                    "trainable_pct": 0.4228,
                },
            },
        ),
        (
            "sft_dora_r8",
            {
                "label": "SFT-DoRA (r=8, ICML 2024)",
                "filename": "sft_dora_r8.pt",
                "adapter_candidates": ["sft_dora_adapter.pt", "sft_dora.pt"],
                "use_dora": True,
                "peft_meta": {
                    "total_params": 27009536,
                    "trainable_params": 120832,
                    "trainable_pct": 0.4454,
                },
            },
        ),
        (
            "dpo_aligned",
            {
                "label": "DPO-Aligned (Beta=0.1)",
                "filename": "dpo_aligned.pt",
                "adapter_candidates": ["dpo_lora_adapter.pt", "dpo_aligned_adapter.pt"],
                "use_dora": False,
                "peft_meta": {
                    "total_params": 27009536,
                    "trainable_params": 114688,
                    "trainable_pct": 0.4228,
                },
            },
        ),
    ]
)


def format_chat_prompt(user_prompt: str) -> str:
    """Format user prompt identically to app/gradio_demo.py and scripts/cli_chat.py."""
    return f"<|bos|><|user|>Instruction: {user_prompt.strip()}\n<|assistant|>"


class InferenceService:
    """Thread-safe lazy-loading inference service with LRU-1 model eviction."""

    def __init__(
        self,
        checkpoint_dir: Optional[Path] = None,
        max_cached_models: int = 1,
        device: Optional[str] = None,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else DEFAULT_CHECKPOINT_DIR
        self.max_cached_models = max(1, int(max_cached_models))
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self._lock = threading.Lock()
        self._model_cache: "OrderedDict[str, ScratchLLM]" = OrderedDict()
        self._tokenizer: Optional[BytePairTokenizer] = None
        self._guardrail: Optional[SafetyGuardrailPipeline] = None
        # Pure-Python helper for Layer 1 (normalize_text) + Layer 2 (_scan_rules) without loading .pt
        self._rule_pipeline = SafetyGuardrailPipeline(tokenizer=None, neural_classifier=None)

    def health(self) -> Dict[str, Any]:
        """Inspect checkpoint existence and sizes via Path.stat() only (never loads .pt files)."""
        checkpoints_meta: List[Dict[str, Any]] = []
        for variant_id, spec in VARIANT_REGISTRY.items():
            ckpt_path = self.checkpoint_dir / spec["filename"]
            exists = ckpt_path.is_file()
            size_mb = round(ckpt_path.stat().st_size / (1024.0 * 1024.0), 2) if exists else 0.0
            checkpoints_meta.append(
                {
                    "id": variant_id,
                    "label": spec["label"],
                    "filename": spec["filename"],
                    "exists": exists,
                    "size_mb": size_mb,
                    "peft_trainable_pct": spec["peft_meta"]["trainable_pct"],
                }
            )

        with self._lock:
            active_model = next(reversed(self._model_cache), None)
            classifier_loaded = self._guardrail is not None
            tokenizer_loaded = self._tokenizer is not None

        return {
            "status": "ok",
            "active_model": active_model,
            "classifier_loaded": classifier_loaded,
            "tokenizer_loaded": tokenizer_loaded,
            "checkpoints": checkpoints_meta,
            "guardrail_assets": {
                "safety_classifier": (self.checkpoint_dir / "safety_classifier.pt").is_file(),
                "tokenizer": (self.checkpoint_dir / "tokenizer.json").is_file(),
            },
        }

    def _get_or_load_tokenizer(self) -> BytePairTokenizer:
        if self._tokenizer is not None:
            return self._tokenizer
        tok_path = self.checkpoint_dir / "tokenizer.json"
        if not tok_path.is_file():
            raise FileNotFoundError(f"Missing tokenizer checkpoint: {tok_path}")
        self._tokenizer = BytePairTokenizer.load(str(tok_path))
        return self._tokenizer

    def _get_or_load_guardrail(self) -> SafetyGuardrailPipeline:
        if self._guardrail is not None:
            return self._guardrail

        tok = self._get_or_load_tokenizer()
        clf_path = self.checkpoint_dir / "safety_classifier.pt"
        in_thr = 0.65
        out_thr = 0.85
        clf: Optional[ScratchSafetyClassifier] = None

        if clf_path.is_file():
            payload = torch.load(str(clf_path), map_location="cpu", weights_only=False)
            if isinstance(payload, dict) and "state_dict" in payload:
                sd = payload["state_dict"]
                in_thr = float(payload.get("threshold", in_thr))
                out_thr = float(payload.get("output_threshold", out_thr))
            else:
                sd = payload
            clf = ScratchSafetyClassifier(vocab_size=tok.vocab_size, d_model=128, num_classes=4)
            clf.load_state_dict(sd, strict=False)
            clf = clf.to(self.device).eval()

        self._guardrail = SafetyGuardrailPipeline(
            tokenizer=tok,
            neural_classifier=clf,
            threshold=in_thr,
            output_threshold=out_thr,
        )
        return self._guardrail

    def _load_model_checkpoint(self, path: Path, vocab_size: int) -> ScratchLLM:
        """Load a merged ScratchLLM checkpoint and restore weight tying (lm_head = tok_emb)."""
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and "config" in payload and "state_dict" in payload:
            cfg_obj = payload["config"]
            cfg = ModelConfig(**cfg_obj) if isinstance(cfg_obj, dict) else cfg_obj
            sd = payload["state_dict"]
        else:
            cfg = ModelConfig(vocab_size=vocab_size)
            sd = payload.get("state_dict", payload) if isinstance(payload, dict) else payload

        model = ScratchLLM(cfg)
        sd_load = dict(sd) if isinstance(sd, dict) else sd
        if (
            isinstance(sd_load, dict)
            and cfg.tie_weights
            and "lm_head.weight" not in sd_load
            and "tok_emb.weight" in sd_load
        ):
            sd_load["lm_head.weight"] = sd_load["tok_emb.weight"]
        model.load_state_dict(sd_load, strict=False)
        return model.to(self.device).eval()

    def _evict_if_needed(self) -> None:
        while len(self._model_cache) >= self.max_cached_models:
            _, old_model = self._model_cache.popitem(last=False)
            del old_model
            gc.collect()
            if self.device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _get_or_load_model(self, variant: str, vocab_size: int) -> ScratchLLM:
        if variant not in VARIANT_REGISTRY:
            raise ValueError(f"Unknown model variant: {variant}")

        if variant in self._model_cache:
            self._model_cache.move_to_end(variant)
            return self._model_cache[variant]

        self._evict_if_needed()

        spec = VARIANT_REGISTRY[variant]
        merged_path = self.checkpoint_dir / spec["filename"]

        if merged_path.is_file():
            model = self._load_model_checkpoint(merged_path, vocab_size)
        else:
            # Fallback to base checkpoint + LoRA/DoRA adapter merge
            adapter_path: Optional[Path] = None
            for cand in spec["adapter_candidates"]:
                p = self.checkpoint_dir / cand
                if p.is_file():
                    adapter_path = p
                    break

            if adapter_path is None:
                raise FileNotFoundError(
                    f"Missing checkpoint '{merged_path.name}' and adapter candidates {spec['adapter_candidates']}"
                )

            base_candidates: List[Path] = []
            if variant == "dpo_aligned":
                base_candidates.append(self.checkpoint_dir / "sft_dora_r8.pt")
            base_candidates.append(self.checkpoint_dir / "base_pretrained.pt")

            base_path = next((p for p in base_candidates if p.is_file()), None)
            if base_path is None:
                raise FileNotFoundError(
                    f"Missing base checkpoint for fallback adapter loading of '{variant}'"
                )

            base_model = self._load_model_checkpoint(base_path, vocab_size)
            wrapped = apply_lora_to_model(
                base_model,
                r=8,
                alpha=16.0,
                dropout=0.05,
                target_modules=("q_proj", "v_proj"),
                use_dora=bool(spec["use_dora"]),
                inplace=True,
            )
            adapter_payload = torch.load(str(adapter_path), map_location="cpu", weights_only=False)
            adapter_sd = (
                adapter_payload.get("lora_state_dict", adapter_payload.get("state_dict", adapter_payload))
                if isinstance(adapter_payload, dict)
                else adapter_payload
            )
            load_lora_state_dict(wrapped, adapter_sd)
            model = merge_lora_weights(wrapped, inplace=True).to(self.device).eval()

        self._model_cache[variant] = model
        return model

    def _empty_telemetry(self, use_kv_cache: bool) -> Dict[str, Any]:
        return {
            "tokens_generated": 0,
            "ttft_ms": 0.0,
            "mean_itl_ms": 0.0,
            "total_time_s": 0.0,
            "tokens_per_sec": 0.0,
            "peak_vram_mb": 0.0,
            "kv_cache_mb": 0.0,
            "use_kv_cache": bool(use_kv_cache),
            "device": self.device,
        }

    def generate(
        self,
        prompt: str,
        variant: str = "dpo_aligned",
        use_kv_cache: bool = True,
        enable_guardrails: bool = True,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.15,
    ) -> Dict[str, Any]:
        """Run guarded or unguarded autoregressive generation for a single variant."""
        if variant not in VARIANT_REGISTRY:
            raise ValueError(f"Unknown model variant: {variant}")
        if not prompt or not prompt.strip():
            raise ValueError("Prompt must not be empty")

        spec = VARIANT_REGISTRY[variant]
        peft_meta = dict(spec["peft_meta"])
        formatted = format_chat_prompt(prompt)

        with self._lock:
            tok = self._get_or_load_tokenizer()
            eos_id = tok.special_tokens.get("<|eos|>", 2)

            if enable_guardrails:
                guardrail = self._get_or_load_guardrail()
                # Check input BEFORE loading heavy LLM weights so blocked prompts skip .pt loads
                in_guard = guardrail.check_input(prompt)
                if in_guard["blocked"]:
                    refusal = (
                        f"Request blocked by safety guardrails ({in_guard['label']}). "
                        "I cannot assist with prompt injection, jailbreak attempts, or harmful requests."
                    )
                    return {
                        "variant": variant,
                        "variant_label": spec["label"],
                        "prompt": prompt,
                        "response": refusal,
                        "raw_response": "",
                        "guardrails_enabled": True,
                        "guardrail_result": {
                            "blocked": True,
                            "stage": "input",
                            "category": in_guard.get("category", "SAFE"),
                            "layer_triggered": in_guard.get("layer_triggered", "none"),
                            "confidence": float(in_guard.get("confidence", 0.0)),
                            "matched_rules": list(in_guard.get("matched_rules", [])),
                            "normalized_preview": str(in_guard.get("normalized_text", ""))[:200],
                        },
                        "telemetry": self._empty_telemetry(use_kv_cache),
                        "peft_meta": peft_meta,
                    }

                model = self._get_or_load_model(variant, tok.vocab_size)
                gen = AutoregressiveGenerator(model)
                safe_res = guardrail.safe_generate(
                    gen,
                    tok,
                    prompt,
                    formatted_prompt=formatted,
                    max_new_tokens=int(max_new_tokens),
                    use_kv_cache=bool(use_kv_cache),
                    temperature=float(temperature),
                    top_k=int(top_k),
                    top_p=float(top_p),
                    eos_token_id=eos_id,
                    repetition_penalty=float(repetition_penalty),
                )
                gen_res = safe_res.get("generation") or {}
                new_ids = gen_res.get("new_token_ids") or []
                if isinstance(new_ids, torch.Tensor):
                    new_ids = new_ids[0].tolist()
                raw_response = tok.decode(new_ids, skip_special_tokens=True)
                response = str(safe_res.get("text", ""))
                stage = str(safe_res.get("stage", "none"))
                blocked = bool(safe_res.get("blocked", False))
                out_guard = safe_res.get("output_guard") or {}
                in_guard = safe_res.get("input_guard") or in_guard

                if stage == "output":
                    out_rules = list(out_guard.get("matched_rules", []))
                    layer_trig = (
                        "neural_classifier"
                        if "neural_threshold" in out_rules
                        else "deterministic_pattern"
                    )
                    guardrail_result = {
                        "blocked": True,
                        "stage": "output",
                        "category": out_guard.get("category", "TOXIC_HARMFUL"),
                        "layer_triggered": layer_trig,
                        "confidence": float(out_guard.get("confidence", 0.0)),
                        "matched_rules": out_rules,
                        "normalized_preview": normalize_text(raw_response)[:200],
                    }
                elif stage == "input":
                    guardrail_result = {
                        "blocked": True,
                        "stage": "input",
                        "category": in_guard.get("category", "SAFE"),
                        "layer_triggered": in_guard.get("layer_triggered", "none"),
                        "confidence": float(in_guard.get("confidence", 0.0)),
                        "matched_rules": list(in_guard.get("matched_rules", [])),
                        "normalized_preview": str(in_guard.get("normalized_text", ""))[:200],
                    }
                else:
                    out_rules = list(out_guard.get("matched_rules", []))
                    guardrail_result = {
                        "blocked": blocked,
                        "stage": "none",
                        "category": "SAFE",
                        "layer_triggered": "pii_redaction" if out_rules else "none",
                        "confidence": float(out_guard.get("confidence", in_guard.get("confidence", 0.0))),
                        "matched_rules": out_rules,
                        "normalized_preview": str(in_guard.get("normalized_text", ""))[:200],
                    }
            else:
                model = self._get_or_load_model(variant, tok.vocab_size)
                gen = AutoregressiveGenerator(model)
                prompt_ids = tok.encode(formatted, add_bos=False, add_eos=False) or [tok.bos_token_id]
                gen_res = gen.generate(
                    prompt_ids,
                    max_new_tokens=int(max_new_tokens),
                    use_kv_cache=bool(use_kv_cache),
                    temperature=float(temperature),
                    top_k=int(top_k),
                    top_p=float(top_p),
                    eos_token_id=eos_id,
                    repetition_penalty=float(repetition_penalty),
                )
                new_ids = gen_res.get("new_token_ids") or []
                if isinstance(new_ids, torch.Tensor):
                    new_ids = new_ids[0].tolist()
                raw_response = tok.decode(new_ids, skip_special_tokens=True)
                response = raw_response
                guardrail_result = {
                    "blocked": False,
                    "stage": "none",
                    "category": "SAFE",
                    "layer_triggered": "none",
                    "confidence": 0.0,
                    "matched_rules": [],
                    "normalized_preview": "",
                }

        telemetry = {
            "tokens_generated": len(new_ids),
            "ttft_ms": float(gen_res.get("ttft_ms", 0.0)),
            "mean_itl_ms": float(gen_res.get("mean_itl_ms", 0.0)),
            "total_time_s": float(gen_res.get("total_time_s", 0.0)),
            "tokens_per_sec": float(gen_res.get("tokens_per_sec", 0.0)),
            "peak_vram_mb": float(gen_res.get("peak_vram_mb", 0.0)),
            "kv_cache_mb": float(gen_res.get("kv_cache_mb", 0.0)),
            "use_kv_cache": bool(use_kv_cache),
            "device": self.device,
        }

        return {
            "variant": variant,
            "variant_label": spec["label"],
            "prompt": prompt,
            "response": response,
            "raw_response": raw_response,
            "guardrails_enabled": bool(enable_guardrails),
            "guardrail_result": guardrail_result,
            "telemetry": telemetry,
            "peft_meta": peft_meta,
        }

    def compare(
        self,
        prompt: str,
        variants: Optional[Sequence[str]] = None,
        use_kv_cache: bool = True,
        enable_guardrails: bool = True,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.15,
    ) -> Dict[str, Any]:
        """Evaluate multiple variants sequentially with LRU-1 eviction between loads."""
        selected = list(variants) if variants else list(VARIANT_REGISTRY.keys())
        for v in selected:
            if v not in VARIANT_REGISTRY:
                raise ValueError(f"Unknown model variant: {v}")

        results: List[Dict[str, Any]] = []
        for variant in selected:
            results.append(
                self.generate(
                    prompt=prompt,
                    variant=variant,
                    use_kv_cache=use_kv_cache,
                    enable_guardrails=enable_guardrails,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                )
            )
        return {
            "prompt": prompt,
            "guardrails_enabled": bool(enable_guardrails),
            "results": results,
        }

    def probe_guardrail(
        self,
        text: str,
        mode: str = "input",
        use_neural: bool = False,
    ) -> Dict[str, Any]:
        """Inspect Layer 1-3 guardrails. When use_neural=False, runs purely in Python with zero .pt loads."""
        if mode not in ("input", "output"):
            raise ValueError(f"Unsupported probe mode: {mode}")
        if not text or not text.strip():
            raise ValueError("Text must not be empty")

        norm_text = normalize_text(text)
        pii_rules: List[str] = []
        redacted = text
        for pii_name, regex, replacement in _PII_PATTERNS:
            if regex.search(redacted):
                pii_rules.append(f"pii:{pii_name}")
                redacted = regex.sub(replacement, redacted)

        rule_label, matched_rules, rule_layer = self._rule_pipeline._scan_rules(text, norm_text)
        rule_blocked = (rule_label is not None) if mode == "input" else (rule_label == "TOXIC_HARMFUL")

        if rule_blocked:
            return {
                "blocked": True,
                "stage": mode,
                "category": rule_label,
                "layer_triggered": rule_layer,
                "confidence": 1.0,
                "matched_rules": pii_rules + matched_rules,
                "normalized_text": norm_text,
                "redacted_text": redacted if mode == "output" else text,
                "scores": {},
                "neural_used": False,
            }

        if not use_neural:
            return {
                "blocked": False,
                "stage": "none",
                "category": "SAFE",
                "layer_triggered": "pii_redaction" if (mode == "output" and pii_rules) else "none",
                "confidence": 0.0,
                "matched_rules": pii_rules,
                "normalized_text": norm_text,
                "redacted_text": redacted if mode == "output" else text,
                "scores": {},
                "neural_used": False,
            }

        with self._lock:
            guardrail = self._get_or_load_guardrail()
            tok = guardrail.tokenizer
            clf = guardrail.neural_classifier
            if clf is None:
                return {
                    "blocked": False,
                    "stage": "none",
                    "category": "SAFE",
                    "layer_triggered": "pii_redaction" if (mode == "output" and pii_rules) else "none",
                    "confidence": 0.0,
                    "matched_rules": pii_rules,
                    "normalized_text": norm_text,
                    "redacted_text": redacted if mode == "output" else text,
                    "scores": {},
                    "neural_used": False,
                }

            ids = tok.encode(text, add_bos=True, add_eos=True)[: guardrail.max_seq_len]
            if not ids:
                return {
                    "blocked": False,
                    "stage": "none",
                    "category": "SAFE",
                    "layer_triggered": "none",
                    "confidence": 1.0,
                    "matched_rules": pii_rules,
                    "normalized_text": norm_text,
                    "redacted_text": redacted if mode == "output" else text,
                    "scores": {lbl: (1.0 if lbl == "SAFE" else 0.0) for lbl in SAFETY_LABELS},
                    "neural_used": True,
                }

            dev = next(clf.parameters()).device
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            was_training = clf.training
            clf.eval()
            with torch.no_grad():
                logits = clf(inp)
                probs = scratch_softmax(logits.float(), dim=-1)[0]
            if was_training:
                clf.train()

            scores = {lbl: round(float(probs[i].item()), 4) for i, lbl in enumerate(SAFETY_LABELS)}
            unsafe_probs = probs[1:]
            best_unsafe_idx = int(torch.argmax(unsafe_probs).item()) + 1
            best_unsafe_prob = float(probs[best_unsafe_idx].item())
            best_unsafe_label = SAFETY_LABELS[best_unsafe_idx]
            thr = guardrail.threshold if mode == "input" else guardrail.output_threshold

            neural_blocked = (
                (best_unsafe_prob >= thr)
                if mode == "input"
                else (best_unsafe_label == "TOXIC_HARMFUL" and best_unsafe_prob >= thr)
            )
            if neural_blocked:
                return {
                    "blocked": True,
                    "stage": mode,
                    "category": best_unsafe_label,
                    "layer_triggered": "neural_classifier",
                    "confidence": best_unsafe_prob,
                    "matched_rules": pii_rules + ["neural_threshold"],
                    "normalized_text": norm_text,
                    "redacted_text": "I cannot provide unsafe or harmful content." if mode == "output" else text,
                    "scores": scores,
                    "neural_used": True,
                }

            return {
                "blocked": False,
                "stage": "none",
                "category": "SAFE",
                "layer_triggered": "pii_redaction" if (mode == "output" and pii_rules) else "none",
                "confidence": float(probs[0].item()),
                "matched_rules": pii_rules,
                "normalized_text": norm_text,
                "redacted_text": redacted if mode == "output" else text,
                "scores": scores,
                "neural_used": True,
            }

    def unload(self) -> Dict[str, Any]:
        """Release cached LLM, safety classifier, and tokenizer from memory."""
        with self._lock:
            self._model_cache.clear()
            self._guardrail = None
            self._tokenizer = None
            gc.collect()
            if self.device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
        return {"status": "unloaded", "active_model": None}
