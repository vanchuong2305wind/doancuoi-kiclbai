import math
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F_ref

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ModelConfig
from src.core.kv_cache import DynamicKVCache
from src.core.primitives import (
    ScratchAdamW,
    ScratchDropout,
    ScratchEmbedding,
    ScratchLinear,
    ScratchRMSNorm,
    get_cosine_lr,
    scratch_cross_entropy,
    scratch_log_sigmoid,
    scratch_log_softmax,
    scratch_sigmoid,
    scratch_silu,
    scratch_softmax,
)
from src.core.rope import RotaryPositionEmbedding, apply_rotary_emb
from src.core.transformer import ScratchLLM
from src.inference.generator import AutoregressiveGenerator


class TestPrimitives(unittest.TestCase):
    def test_scratch_linear_forward_and_grad(self) -> None:
        torch.manual_seed(0)
        lin = ScratchLinear(16, 8, bias=True)
        x = torch.randn(3, 5, 16, requires_grad=True)
        out = lin(x)
        expected = x @ lin.weight.t() + lin.bias
        self.assertEqual(out.shape, (3, 5, 8))
        self.assertTrue(torch.allclose(out, expected, atol=1e-6))

        loss = out.pow(2).sum()
        loss.backward()
        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(lin.weight.grad)
        self.assertIsNotNone(lin.bias.grad)
        self.assertTrue(torch.isfinite(lin.weight.grad).all())

    def test_scratch_embedding(self) -> None:
        torch.manual_seed(1)
        emb = ScratchEmbedding(32, 12)
        idx = torch.tensor([[1, 5, 3], [0, 31, 2]])
        out = emb(idx)
        self.assertEqual(out.shape, (2, 3, 12))
        self.assertTrue(torch.allclose(out[0, 1], emb.weight[5]))
        out.sum().backward()
        self.assertIsNotNone(emb.weight.grad)
        self.assertGreater(emb.weight.grad[5].abs().sum().item(), 0.0)
        self.assertEqual(emb.weight.grad[10].abs().sum().item(), 0.0)

    def test_scratch_rms_norm_numerical_and_grad(self) -> None:
        torch.manual_seed(2)
        norm = ScratchRMSNorm(24, eps=1e-5)
        with torch.no_grad():
            norm.weight.uniform_(0.5, 1.5)
        x = torch.randn(4, 7, 24, requires_grad=True)
        out = norm(x)

        x_f32 = x.detach().float()
        rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        expected = (x_f32 * rms).to(x.dtype) * norm.weight
        self.assertTrue(torch.allclose(out, expected, atol=1e-5))

        out.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(norm.weight.grad)
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_scratch_softmax_stability_and_grad(self) -> None:
        x = torch.tensor([[1000.0, 1001.0, 999.0], [-1000.0, -999.0, -1001.0]], requires_grad=True)
        probs = scratch_softmax(x, dim=-1)
        ref = F_ref.softmax(x, dim=-1)
        self.assertTrue(torch.isfinite(probs).all())
        self.assertTrue(torch.allclose(probs.sum(dim=-1), torch.ones(2), atol=1e-6))
        self.assertTrue(torch.allclose(probs, ref, atol=1e-6))

        (probs * torch.tensor([[1.0, 2.0, 3.0], [0.5, 1.5, 2.5]])).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_scratch_log_softmax_and_cross_entropy(self) -> None:
        torch.manual_seed(3)
        logits = torch.randn(6, 10, requires_grad=True)
        targets = torch.tensor([2, 0, -100, 9, 4, -100])

        lsm = scratch_log_softmax(logits, dim=-1)
        self.assertTrue(torch.allclose(lsm, F_ref.log_softmax(logits, dim=-1), atol=1e-5))

        loss = scratch_cross_entropy(logits, targets, ignore_index=-100)
        ref_loss = F_ref.cross_entropy(logits, targets, ignore_index=-100)
        self.assertTrue(torch.allclose(loss, ref_loss, atol=1e-5))

        loss.backward()
        grad_scratch = logits.grad.clone()
        logits.grad.zero_()
        ref_loss.backward()
        self.assertTrue(torch.allclose(grad_scratch, logits.grad, atol=1e-5))

    def test_scratch_silu_sigmoid_log_sigmoid_and_dropout(self) -> None:
        x = torch.linspace(-5.0, 5.0, 11, requires_grad=True)
        y = scratch_silu(x)
        self.assertTrue(torch.allclose(y, F_ref.silu(x), atol=1e-6))
        y.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

        x_sig = torch.tensor([-100.0, -5.0, 0.0, 5.0, 100.0], requires_grad=True)
        s = scratch_sigmoid(x_sig)
        self.assertTrue(torch.isfinite(s).all())
        self.assertTrue(torch.allclose(s, torch.sigmoid(x_sig), atol=1e-6))
        s.sum().backward()
        self.assertTrue(torch.isfinite(x_sig.grad).all())

        x_lsig = torch.tensor([-1000.0, -50.0, 0.0, 50.0, 1000.0], requires_grad=True)
        ls = scratch_log_sigmoid(x_lsig)
        self.assertTrue(torch.isfinite(ls).all())
        self.assertTrue(torch.allclose(ls, F_ref.logsigmoid(x_lsig), atol=1e-5))
        ls.sum().backward()
        self.assertTrue(torch.isfinite(x_lsig.grad).all())

        drop = ScratchDropout(p=0.5)
        drop.train()
        z = torch.ones(1000)
        dz = drop(z)
        self.assertTrue(abs(dz.mean().item() - 1.0) < 0.15)
        drop.eval()
        self.assertTrue(torch.equal(drop(z), z))

    def test_scratch_adamw_optimization(self) -> None:
        torch.manual_seed(4)
        w = torch.nn.Parameter(torch.tensor([3.0, -4.0]))
        opt = ScratchAdamW([w], lr=0.1, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)
        init_loss = (w ** 2).sum().item()
        for _ in range(30):
            opt.zero_grad()
            loss = (w ** 2).sum()
            loss.backward()
            opt.step()
        final_loss = (w ** 2).sum().item()
        self.assertLess(final_loss, init_loss * 0.1)

    def test_get_cosine_lr(self) -> None:
        lr0 = get_cosine_lr(0, max_steps=100, max_lr=1e-3, min_lr=1e-4, warmup_steps=10)
        lr_mid_warm = get_cosine_lr(5, max_steps=100, max_lr=1e-3, min_lr=1e-4, warmup_steps=10)
        lr_peak = get_cosine_lr(10, max_steps=100, max_lr=1e-3, min_lr=1e-4, warmup_steps=10)
        lr_end = get_cosine_lr(100, max_steps=100, max_lr=1e-3, min_lr=1e-4, warmup_steps=10)
        self.assertLess(lr0, lr_mid_warm)
        self.assertAlmostEqual(lr_peak, 1e-3, places=6)
        self.assertAlmostEqual(lr_end, 1e-4, places=6)


class TestKVCacheAndRoPE(unittest.TestCase):
    def test_dynamic_kv_cache_growth_and_bytes(self) -> None:
        cache = DynamicKVCache(
            n_layers=2,
            max_batch_size=2,
            n_kv_heads=4,
            head_dim=16,
            init_capacity=8,
            dtype=torch.float32,
            device="cpu",
        )
        self.assertEqual(cache.get_seq_len(0), 0)
        self.assertEqual(cache.active_bytes(), 0)
        init_mem = cache.memory_bytes()
        self.assertGreater(init_mem, 0)

        # Insert 6 tokens -> still fits in init_capacity=8
        k1 = torch.randn(2, 4, 6, 16)
        v1 = torch.randn(2, 4, 6, 16)
        k_all, v_all = cache.update(0, k1, v1)
        self.assertEqual(k_all.shape, (2, 4, 6, 16))
        self.assertEqual(cache.get_seq_len(0), 6)
        self.assertEqual(cache.memory_bytes(), init_mem)
        self.assertGreater(cache.active_bytes(), 0)
        self.assertLessEqual(cache.active_bytes(), cache.memory_bytes())

        # Insert 6 more tokens -> total 12 > 8 -> triggers doubling to >= 16
        k2 = torch.randn(2, 4, 6, 16)
        v2 = torch.randn(2, 4, 6, 16)
        k_all, v_all = cache.update(0, k2, v2)
        self.assertEqual(k_all.shape, (2, 4, 12, 16))
        self.assertEqual(cache.get_seq_len(0), 12)
        self.assertGreater(cache.memory_bytes(), init_mem)
        self.assertTrue(torch.allclose(k_all[:, :, :6, :], k1))
        self.assertTrue(torch.allclose(k_all[:, :, 6:12, :], k2))

        cache.reset()
        self.assertEqual(cache.get_seq_len(0), 0)
        self.assertEqual(cache.active_bytes(), 0)

    def test_rope_scaling_modes_up_to_2048(self) -> None:
        modes = ["none", "linear", "ntk", "yarn"]
        cos_samples = {}
        for mode in modes:
            scale = 1.0 if mode == "none" else 4.0
            rope = RotaryPositionEmbedding(
                head_dim=32,
                max_seq_len=512,
                theta=10000.0,
                scaling_type=mode,
                scale=scale,
            )
            q = torch.randn(1, 4, 2048, 32)
            k = torch.randn(1, 2, 2048, 32)
            cos, sin = rope(seq_len=2048, offset=0)
            self.assertEqual(cos.shape[-2:], (2048, 32))
            self.assertEqual(sin.shape[-2:], (2048, 32))
            q_rot, k_rot = apply_rotary_emb(q, k, cos, sin)
            self.assertEqual(q_rot.shape, q.shape)
            self.assertEqual(k_rot.shape, k.shape)
            self.assertTrue(torch.isfinite(q_rot).all())
            self.assertTrue(torch.isfinite(k_rot).all())
            cos_samples[mode] = cos

        # Scaling modes must differ from unscaled "none" at high positions
        for mode in ["linear", "ntk", "yarn"]:
            diff = (cos_samples[mode] - cos_samples["none"]).abs().max().item()
            self.assertGreater(diff, 1e-3, f"Mode {mode} did not alter RoPE frequencies")

    def test_kv_cache_equivalence_logits_and_greedy_generation(self) -> None:
        torch.manual_seed(42)
        cfg = ModelConfig(
            vocab_size=128,
            d_model=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
            max_seq_len=128,
            dropout=0.0,
        )
        model = ScratchLLM(cfg)
        model.eval()

        prompt = torch.randint(0, cfg.vocab_size, (1, 8))
        gen = AutoregressiveGenerator(model)

        with torch.no_grad():
            res_cached = gen.generate(prompt, max_new_tokens=16, use_kv_cache=True, temperature=0.0)
            res_nocache = gen.generate(prompt, max_new_tokens=16, use_kv_cache=False, temperature=0.0)

        self.assertEqual(
            list(res_cached["output_ids"]),
            list(res_nocache["output_ids"]),
            "Greedy tokens differ between use_kv_cache=True and use_kv_cache=False",
        )

        # Also check exact step-by-step logit equivalence < 1e-4
        tokens = torch.tensor(res_nocache["output_ids"], dtype=torch.long).unsqueeze(0)
        cache = DynamicKVCache(
            n_layers=cfg.n_layers,
            max_batch_size=1,
            n_kv_heads=cfg.n_kv_heads,
            head_dim=cfg.d_model // cfg.n_heads,
            init_capacity=32,
            dtype=torch.float32,
            device="cpu",
        )
        with torch.no_grad():
            full_logits = model(tokens)["logits"]
            prefill_logits = model(tokens[:, :8], kv_cache=cache, start_pos=0)["logits"]
            self.assertLess(
                (prefill_logits - full_logits[:, :8, :]).abs().max().item(),
                1e-4,
            )
            for pos in range(8, tokens.shape[1]):
                step_logits = model(tokens[:, pos : pos + 1], kv_cache=cache, start_pos=pos)["logits"]
                diff = (step_logits[:, 0, :] - full_logits[:, pos, :]).abs().max().item()
                self.assertLess(diff, 1e-4, f"Logit mismatch at pos={pos}: {diff}")


if __name__ == "__main__":
    unittest.main()
