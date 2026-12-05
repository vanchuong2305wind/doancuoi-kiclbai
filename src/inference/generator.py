"""Autoregressive decoding engine with KV Cache, sampling, and latency/VRAM telemetry."""

import time
from typing import Any, Dict, List, Optional, Sequence, Union

import torch

from src.core.kv_cache import DynamicKVCache
from src.core.primitives import scratch_softmax
from src.core.transformer import ScratchLLM


class AutoregressiveGenerator:
    """Autoregressive text generator with TTFT/ITL/VRAM profiling."""

    def __init__(self, model: ScratchLLM) -> None:
        self.model = model

    @staticmethod
    def _apply_repetition_penalty(
        logits: torch.Tensor,
        generated_ids: torch.Tensor,
        repetition_penalty: float = 1.0,
    ) -> torch.Tensor:
        """Apply Keskar et al. (CTRL) repetition penalty using pure tensor ops."""
        if repetition_penalty <= 1.0 or generated_ids.numel() == 0:
            return logits
        out = logits.clone()
        rp = float(repetition_penalty)
        bsz = out.shape[0]
        for b in range(bsz):
            seen = torch.unique(generated_ids[b])
            vals = out[b, seen]
            out[b, seen] = torch.where(vals > 0, vals / rp, vals * rp)
        return out

    @staticmethod
    def _sample_next_token(
        logits: torch.Tensor,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> torch.Tensor:
        """Sample next token ID of shape (B, 1) from logits of shape (B, V)."""
        if temperature <= 0.0:
            return torch.argmax(logits, dim=-1, keepdim=True)

        scaled = logits.float() / float(temperature)

        if top_k > 0 and top_k < scaled.shape[-1]:
            top_vals, _ = torch.topk(scaled, k=top_k, dim=-1)
            threshold = top_vals[:, -1].unsqueeze(-1)
            scaled = torch.where(
                scaled < threshold,
                torch.full_like(scaled, float("-inf")),
                scaled,
            )

        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
            sorted_probs = scratch_softmax(sorted_logits, dim=-1)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

            sorted_remove = cumulative_probs > top_p
            sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
            sorted_remove[..., 0] = False

            remove_mask = torch.zeros_like(sorted_remove).scatter_(
                dim=-1, index=sorted_indices, src=sorted_remove
            )
            scaled = torch.where(
                remove_mask,
                torch.full_like(scaled, float("-inf")),
                scaled,
            )

        probs = scratch_softmax(scaled, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: Union[Sequence[int], torch.Tensor],
        max_new_tokens: int = 64,
        use_kv_cache: bool = True,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        eos_token_id: Optional[int] = None,
        repetition_penalty: float = 1.0,
    ) -> Dict[str, Any]:
        """Generate tokens autoregressively and measure TTFT, ITL, throughput, and VRAM."""
        device = self.model.tok_emb.weight.device
        act_dtype = self.model.tok_emb.weight.dtype
        is_cuda = device.type == "cuda"

        if isinstance(prompt_ids, torch.Tensor):
            tokens = prompt_ids.to(device=device, dtype=torch.long)
            if tokens.dim() == 1:
                tokens = tokens.unsqueeze(0)
        else:
            tokens = torch.tensor(list(prompt_ids), device=device, dtype=torch.long).unsqueeze(0)

        if tokens.shape[1] == 0:
            raise ValueError("prompt_ids must contain at least one token")

        bsz = tokens.shape[0]
        was_training = self.model.training
        self.model.eval()

        cfg = self.model.config
        kv_cache: Optional[DynamicKVCache] = None
        if use_kv_cache:
            kv_cache = DynamicKVCache(
                n_layers=cfg.n_layers,
                max_batch_size=bsz,
                n_kv_heads=cfg.n_kv_heads,
                head_dim=cfg.d_model // cfg.n_heads,
                init_capacity=128,
                dtype=act_dtype,
                device=device,
            )

        new_token_ids: List[int] = []
        next_token_latencies_ms: List[float] = []
        ttft_ms = 0.0
        peak_vram_mb = 0.0

        try:
            if max_new_tokens <= 0:
                return {
                    "output_ids": tokens[0].tolist(),
                    "new_token_ids": [],
                    "ttft_ms": 0.0,
                    "next_token_latencies_ms": [],
                    "mean_itl_ms": 0.0,
                    "total_time_s": 0.0,
                    "tokens_per_sec": 0.0,
                    "peak_vram_mb": 0.0,
                    "kv_cache_mb": 0.0,
                }

            if is_cuda:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)

            t_start = time.perf_counter()

            # Prefill + first generated token
            out = self.model(tokens, kv_cache=kv_cache, start_pos=0 if use_kv_cache else None)
            first_logits = self._apply_repetition_penalty(
                out["logits"][:, -1, :], tokens, repetition_penalty=repetition_penalty
            )
            next_tok = self._sample_next_token(
                first_logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
            if is_cuda:
                torch.cuda.synchronize(device)
            t_first = time.perf_counter()
            ttft_ms = (t_first - t_start) * 1000.0

            generated = torch.cat([tokens, next_tok], dim=1)
            tok_val = int(next_tok[0, 0].item())
            new_token_ids.append(tok_val)

            if eos_token_id is None or tok_val != eos_token_id:
                for _ in range(1, max_new_tokens):
                    step_start = time.perf_counter()
                    if use_kv_cache:
                        step_out = self.model(next_tok, kv_cache=kv_cache)
                    else:
                        step_out = self.model(generated, kv_cache=None)

                    step_logits = self._apply_repetition_penalty(
                        step_out["logits"][:, -1, :],
                        generated,
                        repetition_penalty=repetition_penalty,
                    )
                    next_tok = self._sample_next_token(
                        step_logits,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                    )
                    if is_cuda:
                        torch.cuda.synchronize(device)
                    step_end = time.perf_counter()

                    next_token_latencies_ms.append((step_end - step_start) * 1000.0)
                    generated = torch.cat([generated, next_tok], dim=1)
                    tok_val = int(next_tok[0, 0].item())
                    new_token_ids.append(tok_val)

                    if eos_token_id is not None and tok_val == eos_token_id:
                        break

            t_end = time.perf_counter()
            total_time_s = max(t_end - t_start, 1e-9)

            if is_cuda:
                peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

            mean_itl_ms = (
                sum(next_token_latencies_ms) / len(next_token_latencies_ms)
                if next_token_latencies_ms
                else 0.0
            )
            tokens_per_sec = len(new_token_ids) / total_time_s
            kv_cache_mb = (
                kv_cache.memory_bytes() / (1024.0 * 1024.0) if kv_cache is not None else 0.0
            )

            return {
                "output_ids": generated[0].tolist(),
                "new_token_ids": new_token_ids,
                "ttft_ms": ttft_ms,
                "next_token_latencies_ms": next_token_latencies_ms,
                "mean_itl_ms": mean_itl_ms,
                "total_time_s": total_time_s,
                "tokens_per_sec": tokens_per_sec,
                "peak_vram_mb": peak_vram_mb,
                "kv_cache_mb": kv_cache_mb,
            }
        finally:
            if was_training:
                self.model.train()
