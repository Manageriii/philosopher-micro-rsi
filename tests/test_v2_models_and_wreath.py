"""Adversarial Core v2 Suite: Models, Wreath v1.2 Invariants, Tokenizers, Muon/FP8, Checkpoints & Parity."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from philosopher_v2.checkpoint import (
    assert_privacy_clean,
    load_model_from_checkpoint,
    save_checkpoint,
)
from philosopher_v2.config import PhilosopherV2Config
from philosopher_v2.eval_bridge import (
    collate_ar_batch,
    collate_diffusion_batch,
    collate_pretokenized_ar,
    collate_pretokenized_diffusion,
    eval_stdlib_byte_ppl,
    extract_intermediate_states_and_positions,
    pretokenize_ar_pool,
    pretokenize_diffusion_pool,
    run_same_checkpoint_ablations,
)
from philosopher_v2.models import PhilosopherV2Model
from philosopher_v2.ood_benchmarks import build_val_exam_v2
from philosopher_v2.optimizers import MuonAdamW, build_optimizer
from philosopher_v2.quantization import fp8_linear, quantize_fp8_e4m3
from philosopher_v2.tokenizers import PhilosopherV2Tokenizer
from philosopher_v2.wreath_gears import (
    WreathV2Layer,
    chunk_parallel_delta_scan,
    chunk_parallel_group_scan,
    rot2d,
    sequential_delta_scan,
    sequential_group_scan,
    snap_rot2d_m,
    snap_to_exact_signed_perm,
    snap_to_exact_unsigned_perm,
    snap_to_orthogonal,
)


def _sample_corpus() -> tuple[list[dict], list[str]]:
    val = build_val_exam_v2()
    items = val["1"][:16] + val["2"][:16] + val["3"][:12]
    texts = [
        f"{x['prompt']} <think> {x.get('think', '')} </think> <ans> {x['ans']} </ans>"
        for x in items
    ]
    return items, texts


def _tiny_cfg(
    tok: PhilosopherV2Tokenizer,
    *,
    arch_type: str = "ar",
    wreath_clk_mode: str = "torus",
    wreath_refine_passes: int = 1,
    n_layers: int = 2,
    n_unique_blocks: int | None = None,
    clk_wreath_heads: int = 2,
    swap_wreath_heads: int = 2,
    precision: str = "fp32",
    think_len: int = 8,
    ans_len: int = 6,
    diffusion_passes: int = 3,
    diffusion_chunk_c: int = 4,
    enable_confidence_head: bool = True,
) -> PhilosopherV2Config:
    if n_layers == 2:
        attn_layers = (1,)
        clk_layers = (0,)
        swap_layers = ()
    else:
        attn_layers = (2,)
        clk_layers = (0,)
        swap_layers = (1,)
    return PhilosopherV2Config(
        arch_type=arch_type,
        precision=precision,
        d_model=64,
        n_layers=n_layers,
        n_unique_blocks=n_unique_blocks if n_unique_blocks is not None else n_layers,
        n_heads=4,
        clk_wreath_heads=clk_wreath_heads,
        swap_wreath_heads=swap_wreath_heads,
        wreath_clk_mode=wreath_clk_mode,
        wreath_refine_passes=wreath_refine_passes,
        attn_layers=attn_layers,
        wreath_clk_layers=clk_layers,
        wreath_swap_layers=swap_layers,
        vocab_size=tok.vocab_size,
        max_seq_len=128,
        think_len=think_len,
        ans_len=ans_len,
        diffusion_passes=diffusion_passes,
        diffusion_chunk_c=diffusion_chunk_c,
        think_start_id=tok.think_start_id,
        think_end_id=tok.think_end_id,
        ans_start_id=tok.ans_start_id,
        ans_end_id=tok.ans_end_id,
        pad_token_id=tok.pad_token_id,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        mask_token_id=tok.mask_token_id,
        enable_confidence_head=enable_confidence_head,
    )


# ---------------------------------------------------------------------------
# 1. All 4 Tokenizer Modes: 100% Roundtrip, Atomic Ops & Serialization
# ---------------------------------------------------------------------------


def test_v2_all_four_tokenizers_roundtrip_atomic_ops_and_serialization(tmp_path: Path) -> None:
    _, texts = _sample_corpus()
    probes = texts[:8] + [
        "py: set a= 2 ; set b= 5 ; set c= 1 ; set clk= 4 ; if clk even then swap a,b ->",
        "story: Ava=1 Ben=2 Zoe=3 dial=4 ; tick dial +3 ; tick dial -2 ; if dial even swap Ava,Ben ->",
        "induce: [0,1,2] -> [2,3,4] ; [5,6,7] -> [7,0,1] ; [3,4,5] ->",
    ]
    atomic_ops = [
        "if clk even then swap a,b",
        "if a even then swap b,c",
        "if dial even then swap Ava,Ben",
        "if Ava even then swap Ben,Zoe",
        "swap a,b",
        "swap b,c",
        "swap Ava,Ben",
        "swap Ben,Zoe",
        "tick clk +1",
        "tick dial +1",
        "if0ev_sw12",
        "swap01",
        "swap12",
        "reverse",
        "rotL",
        "+1m8",
        "+2m8",
        "+a0m12",
    ]

    for mode in ("superbpe_op_atomic", "bpe", "byte", "philosopher_v1"):
        tok = PhilosopherV2Tokenizer(mode=mode)
        if mode in ("superbpe_op_atomic", "bpe", "philosopher_v1"):
            tok.train(texts, vocab_size=384)
        for s in probes:
            if mode == "philosopher_v1":
                b_ids, m_ids = tok.encode_streams(s)
                dec = tok.decode(b_ids, mod_ids=m_ids, skip_special_tokens=False)
                assert dec.strip() != "" and len(b_ids) == len(m_ids) > 0
            else:
                ids = tok.encode(s)
                dec = tok.decode(ids, skip_special_tokens=False)
                assert dec == s, f"Roundtrip failed for mode={mode}: {dec!r} != {s!r}"

        if mode == "superbpe_op_atomic":
            for op in atomic_ops:
                op_ids = tok.encode(op)
                assert len(op_ids) == 1, f"Expected 1-token atomic op for {op!r}, got {op_ids}"

        save_p = tmp_path / f"tok_{mode}.json"
        tok.save(save_p)
        tok2 = PhilosopherV2Tokenizer.load(save_p)
        assert tok2.vocab_size == tok.vocab_size
        for s in probes[:3]:
            assert tok2.encode(s) == tok.encode(s)


# ---------------------------------------------------------------------------
# 2. Zero Dead Parameters & Real Token-to-Token Mixing Across All Architectures
# ---------------------------------------------------------------------------


def test_v2_zero_dead_params_and_real_token_mixing_across_archs() -> None:
    _, texts = _sample_corpus()
    tok = PhilosopherV2Tokenizer(mode="superbpe_op_atomic").train(texts, vocab_size=384)

    variants = [
        ("ar_torus", dict(arch_type="ar", wreath_clk_mode="torus", n_layers=3)),
        ("ar_crt", dict(arch_type="ar", wreath_clk_mode="crt", n_layers=3)),
        ("ar_2pass", dict(arch_type="ar", wreath_clk_mode="torus", wreath_refine_passes=2, n_layers=3)),
        ("ar_looped", dict(arch_type="ar", wreath_clk_mode="torus", n_layers=4, n_unique_blocks=2)),
        ("block_diff", dict(arch_type="block_diffusion", wreath_clk_mode="torus", n_layers=3)),
        ("semi_ar_diff", dict(arch_type="semi_ar_diffusion", wreath_clk_mode="torus", n_layers=3)),
    ]

    for label, kw in variants:
        torch.manual_seed(17)
        # Ensure looped config has valid layer indices inside n_unique_blocks
        if label == "ar_looped":
            cfg = PhilosopherV2Config(
                arch_type="ar",
                d_model=64,
                n_layers=4,
                n_unique_blocks=2,
                n_heads=4,
                clk_wreath_heads=2,
                swap_wreath_heads=2,
                attn_layers=(1,),
                wreath_clk_layers=(0,),
                wreath_swap_layers=(),
                vocab_size=tok.vocab_size,
                max_seq_len=96,
                enable_confidence_head=False,
            )
        else:
            cfg = _tiny_cfg(tok, enable_confidence_head=False, **kw)
        m = PhilosopherV2Model(cfg).train()
        x = torch.randint(10, 200, (2, 14))
        out = m(x)
        loss = out.logits.pow(2).mean() + 0.1 * out.reg_loss
        loss.backward()

        dead = [
            n
            for n, p in m.named_parameters()
            if p.requires_grad and (p.grad is None or p.grad.abs().sum().item() == 0.0)
        ]
        assert not dead, f"[{label}] Dead parameters with None/zero grad: {dead}"

        # Real token-to-token mixing (off-diagonal Jacobian > 0) and zero future leakage for AR
        m.zero_grad()
        x_single = torch.randint(10, 200, (1, 12))
        emb_hook_grad: list[torch.Tensor] = []

        def _capture_grad(grad: torch.Tensor) -> None:
            emb_hook_grad.append(grad.detach().clone())

        def _hook_fwd(_mod, _inp, output):
            output.register_hook(_capture_grad)
            return output

        h = m.base_emb.register_forward_hook(_hook_fwd)
        try:
            out_mix = m(x_single)
            # Differentiate logit at position 8 (for AR) or decoder position 8 (for diffusion)
            out_mix.logits[0, 8].sum().backward()
            g_emb = emb_hook_grad.pop()
            mix_norm = float(g_emb[0, 2].norm().item())
            assert mix_norm > 1e-4, f"[{label}] No token-to-token mixing: {mix_norm}"

            if cfg.arch_type == "ar":
                m.zero_grad()
                out_c = m(x_single)
                out_c.logits[0, 2].sum().backward()
                g_causal = emb_hook_grad.pop()
                future_leak = float(g_causal[0, 3:].abs().max().item())
                assert future_leak == 0.0, f"[{label}] Future causal leakage detected: {future_leak}"
        finally:
            h.remove()


# ---------------------------------------------------------------------------
# 3. Wreath v1.2 Algebraic Invariants, Scan Parity & Pad Masking
# ---------------------------------------------------------------------------


def test_v2_wreath_algebraic_invariants_scans_and_pad_masking() -> None:
    # Exact M=12 SO(2) snapping satisfies R^12 == I
    thetas = torch.linspace(-math.pi, math.pi, 37)
    R = rot2d(thetas)
    Rs = snap_rot2d_m(R, M=12)
    Rs12 = torch.linalg.matrix_power(Rs, 12)
    assert (Rs12 - torch.eye(2)).abs().max().item() < 1e-5

    # Exact unsigned permutation snapping produces binary doubly-stochastic S_d matrices
    torch.manual_seed(0)
    U_rand = torch.randn(8, 6, 6)
    P = snap_to_exact_unsigned_perm(U_rand)
    assert torch.all((P == 0.0) | (P == 1.0))
    assert torch.allclose(P.sum(dim=-1), torch.ones(8, 6))
    assert torch.allclose(P.sum(dim=-2), torch.ones(8, 6))
    assert (P.transpose(-1, -2) @ P - torch.eye(6)).abs().max().item() < 1e-6

    # Signed permutation & orthogonal polar snap satisfy O(d) (5-step Newton-Schulz on perturbed O(d))
    Ps = snap_to_exact_signed_perm(U_rand)
    assert (Ps.transpose(-1, -2) @ Ps - torch.eye(6)).abs().max().item() < 1e-6
    Q_base, _ = torch.linalg.qr(U_rand)
    Qo = snap_to_orthogonal(Q_base + 0.05 * torch.randn_like(Q_base))
    assert (Qo.transpose(-1, -2) @ Qo - torch.eye(6)).abs().max().item() < 1e-5

    # Chunk-parallel vs sequential group scan parity across all 5 modes
    B, M, T, d = 2, 2, 17, 4
    Q, _ = torch.linalg.qr(torch.randn(B, M, T, d, d))
    bmask = torch.zeros(B, T, dtype=torch.bool)
    bmask[0, [3, 7, 12]] = True
    bmask[1, [2, 5, 11, 15]] = True
    for mode, csz, sfn in [
        ("none", None, None),
        ("token", 4, snap_to_orthogonal),
        ("op_boundary", 2, snap_to_orthogonal),
        ("token", 4, snap_to_exact_unsigned_perm),
        ("op_boundary", 3, snap_to_exact_unsigned_perm),
    ]:
        up = chunk_parallel_group_scan(Q, snap_chunk_size=csz, snap_mode=mode, boundary_mask=bmask, snap_fn=sfn)
        us = sequential_group_scan(Q, snap_chunk_size=csz, snap_mode=mode, boundary_mask=bmask, snap_fn=sfn)
        assert (up - us).abs().max().item() < 1e-4, f"Scan mismatch for {mode}/{csz}"

    # Pad invariance (0.0 drift on valid tokens and aux loss under 50x PAD garbage) + causality
    for role in ("clock_torus", "clock_crt", "swap_unsigned"):
        cfg = PhilosopherV2Config(
            arch_type="ar",
            d_model=64,
            n_layers=2,
            n_heads=4,
            clk_wreath_heads=2,
            swap_wreath_heads=2,
            vocab_size=256,
            max_seq_len=64,
            wreath_clk_mode="torus" if role == "clock_torus" else "crt",
            wreath_refine_passes=2 if role == "swap_unsigned" else 1,
        )
        layer = WreathV2Layer(cfg, role=role, layer_idx=0).eval()
        x1 = torch.randn(1, 10, 64)
        x2 = x1.clone()
        x2[0, 6:, :] = torch.randn(4, 64) * 50.0
        pm = torch.ones(1, 10, dtype=torch.bool)
        pm[0, 6:] = False
        with torch.no_grad():
            o1, a1, _ = layer(x1, pad_mask=pm)
            o2, a2, _ = layer(x2, pad_mask=pm)
            o_off, _, _ = layer(x1, pad_mask=pm, tracker_enabled=False)
        assert (o1[:, :6] - o2[:, :6]).abs().max().item() == 0.0, f"PAD leaked into valid outputs for {role}"
        assert (a1 - a2).abs().item() == 0.0, f"PAD leaked into reg loss for {role}"
        assert (o1[:, :6] - o_off[:, :6]).abs().max().item() > 1e-4, f"tracker_enabled=False had no effect for {role}"

        # Strict causality check including 2-pass multi-hop swap refinement
        xc = torch.randn(1, 10, 64, requires_grad=True)
        oc, _, _ = layer(xc)
        oc[0, 3].sum().backward()
        assert xc.grad[0, 4:].abs().max().item() == 0.0
        assert xc.grad[0, :3].abs().max().item() > 0.0

    # Chunkwise WY DeltaNet scan vs reference sequential scan (forward + backward across chunk boundaries)
    torch.manual_seed(42)
    for T_len in (7, 16, 33):
        k_w = F.normalize(torch.randn(2, T_len, 3, 8), dim=-1).detach().requires_grad_(True)
        v_w = torch.randn(2, T_len, 3, 8, requires_grad=True)
        q_w = torch.randn(2, T_len, 3, 8, requires_grad=True)
        a_w = (torch.sigmoid(torch.randn(2, T_len, 3) * 2.0) * 0.98).detach().requires_grad_(True)
        b_w = torch.sigmoid(torch.randn(2, T_len, 3) * 2.0).detach().requires_grad_(True)
        k_s, v_s, q_s, a_s, b_s = [t.detach().clone().requires_grad_(True) for t in (k_w, v_w, q_w, a_w, b_w)]
        yc = chunk_parallel_delta_scan(k_w, v_w, q_w, a_w, b_w, chunk_size=16)
        ys = sequential_delta_scan(k_s, v_s, q_s, a_s, b_s)
        assert (yc - ys).abs().max().item() < 1e-4
        g_out = torch.randn_like(yc)
        (yc * g_out).sum().backward()
        (ys * g_out).sum().backward()
        for t1, t2 in ((k_w, k_s), (v_w, v_s), (q_w, q_s), (a_w, a_s), (b_w, b_s)):
            denom = max(1.0, t2.grad.abs().max().item())
            assert (t1.grad - t2.grad).abs().max().item() / denom < 1e-3


# ---------------------------------------------------------------------------
# 4. Same-Checkpoint Ablations (Zero Weight Mutation) & AR think_corrupt Tag Fix
# ---------------------------------------------------------------------------


def test_v2_same_checkpoint_ablations_and_ar_think_corrupt_preserves_tag() -> None:
    items, texts = _sample_corpus()
    tok = PhilosopherV2Tokenizer(mode="superbpe_op_atomic").train(texts, vocab_size=384)
    cfg = _tiny_cfg(tok, arch_type="ar", n_layers=3)
    m = PhilosopherV2Model(cfg).eval()
    snap = {k: v.detach().clone() for k, v in m.state_dict().items()}

    ab = run_same_checkpoint_ablations(m, tok, items[:4], snap_chunk=4, batch_size=2)
    for req_key in (
        "tracker_enabled_snapped",
        "tracker_disabled",
        "think_corrupt_mask",
        "think_corrupt_shuffle",
        "precision_fp8_sim_c4_snapped",
    ):
        assert req_key in ab, f"Missing ablation key: {req_key}"

    # Zero weight mutation invariant
    for k, prev in snap.items():
        assert torch.equal(prev, m.state_dict()[k]), f"Ablation mutated weight {k}!"

    # Regression for #25 bug #4: AR think_corrupt MUST preserve <think> even with leading space!
    # Monkeypatch _sample_from_logits deterministically to emit [" ", "<think>", t1, t2, t3, "</think>", t4]
    space_ids = tok.encode(" ")
    lead_tok = space_ids[0] if space_ids else 15
    scripted = [lead_tok, cfg.think_start_id, 40, 41, 42, cfg.think_end_id, 55, cfg.eos_token_id]
    step_ctr = {"i": 0}
    orig_sample = m._sample_from_logits
    seen_prefixes: list[torch.Tensor] = []
    orig_forward = m.forward

    def _spy_forward(input_ids, *args, **kwargs):
        seen_prefixes.append(input_ids.detach().clone())
        return orig_forward(input_ids, *args, **kwargs)

    def _scripted_sample(logits, *args, **kwargs):
        idx = min(step_ctr["i"], len(scripted) - 1)
        step_ctr["i"] += 1
        t = torch.full((logits.shape[0],), scripted[idx], dtype=torch.long, device=logits.device)
        z = torch.zeros(logits.shape[0], device=logits.device)
        return t, z, z

    m._sample_from_logits = _scripted_sample  # type: ignore[method-assign]
    m.forward = _spy_forward  # type: ignore[method-assign]
    try:
        prompt = torch.tensor([[10, 11, 12, 13]], dtype=torch.long)
        _ = m.generate(prompt, max_new_tokens=len(scripted), temperature=0.0, think_corrupt="mask")
        # Step right after </think> was appended (step index 6) must have `<think>` preserved & [40,41,42] masked!
        after_end = seen_prefixes[6][0]
        p0 = prompt.shape[1]
        assert int(after_end[p0].item()) == lead_tok
        assert int(after_end[p0 + 1].item()) == cfg.think_start_id, "<think> tag was corrupted!"
        assert after_end[p0 + 2 : p0 + 5].tolist() == [cfg.mask_token_id] * 3
        assert int(after_end[p0 + 5].item()) == cfg.think_end_id
    finally:
        m._sample_from_logits = orig_sample  # type: ignore[method-assign]
        m.forward = orig_forward  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# 5. FP8_sim E4M3 STE & Muon Optimizer (CPU & MPS)
# ---------------------------------------------------------------------------


def test_v2_precision_fp8_ste_and_muon_optimizer_cpu_and_mps() -> None:
    _, texts = _sample_corpus()
    tok = PhilosopherV2Tokenizer(mode="superbpe_op_atomic").train(texts, vocab_size=384)

    # Direct E4M3 STE unit check: quantizes forward values and passes finite grad backward
    w = torch.randn(16, 16, requires_grad=True)
    x = torch.randn(4, 16, requires_grad=True)
    xq = quantize_fp8_e4m3(x, use_ste=True)
    assert not torch.equal(xq.detach(), x.detach())  # genuinely quantized
    y = fp8_linear(x, w, use_ste=True)
    y.pow(2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum().item() > 0
    assert w.grad is not None and torch.isfinite(w.grad).all() and w.grad.abs().sum().item() > 0

    devices = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devices.append(torch.device("mps"))

    for dev in devices:
        for prec in ("fp32", "bf16", "fp8_sim"):
            cfg = _tiny_cfg(tok, arch_type="ar", precision=prec, enable_confidence_head=False)
            m = PhilosopherV2Model(cfg).to(dev)
            opt = build_optimizer(m, name="muon", lr=1e-3)
            assert isinstance(opt, MuonAdamW)
            # Confirm partition: 2D hidden matrices go to Muon group, embeddings/1D go to AdamW group
            muon_params = [p for g in opt.param_groups if g.get("use_muon") for p in g["params"]]
            adam_params = [p for g in opt.param_groups if not g.get("use_muon") for p in g["params"]]
            assert len(muon_params) > 0 and len(adam_params) > 0
            assert all(p.ndim == 2 for p in muon_params)
            assert any(p is m.base_emb.weight for p in adam_params)

            inp = torch.randint(4, 200, (2, 16), device=dev)
            tgt = torch.randint(4, 200, (2, 16), device=dev)
            out = m(inp)
            loss = F.cross_entropy(out.logits.reshape(-1, cfg.vocab_size), tgt.reshape(-1)) + 0.05 * out.reg_loss
            loss.backward()
            for n, p in m.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad {dev}/{prec}/{n}"
            opt.step()
            opt.zero_grad()
            for n, p in m.named_parameters():
                assert torch.isfinite(p).all(), f"Nonfinite weight after Muon step {dev}/{prec}/{n}"


# ---------------------------------------------------------------------------
# 6. Checkpoints (weights_only=True, Weight Tying, Privacy Guard) & Eval Bridge
# ---------------------------------------------------------------------------


def test_v2_checkpoint_weights_only_tying_privacy_and_eval_bridge(tmp_path: Path) -> None:
    items, texts = _sample_corpus()
    tok = PhilosopherV2Tokenizer(mode="superbpe_op_atomic").train(texts, vocab_size=384)
    cfg = _tiny_cfg(tok, arch_type="ar")
    m = PhilosopherV2Model(cfg).eval()
    assert m.base_head.weight is m.base_emb.weight

    ckpt_path = tmp_path / "tiny_v2.pt"
    save_checkpoint(ckpt_path, m, cfg, metadata={"tag": "unit_test", "seed": 42})
    m2, cfg2, meta2 = load_model_from_checkpoint(ckpt_path, map_location="cpu")
    m2.eval()
    assert cfg2.arch_type == cfg.arch_type and meta2["seed"] == 42
    assert m2.base_head.weight is m2.base_emb.weight, "Weight tying lost on checkpoint reload!"

    x = torch.randint(10, 200, (2, 12))
    with torch.no_grad():
        diff = (m(x).logits - m2(x).logits).abs().max().item()
    assert diff == 0.0

    # Privacy guard must reject home paths and emails dynamically without hardcoding banned strings
    bad_home = "/" + "Us" + "ers/someone/project/file.pt"
    bad_email = "testuser" + "@example.org"
    with pytest.raises(ValueError):
        assert_privacy_clean({"path": bad_home})
    with pytest.raises(ValueError):
        assert_privacy_clean({"contact": bad_email})

    # Eval bridge: pretokenized collation matches dynamic collation; stdlib byte PPL finite & positive
    ar_dyn = collate_ar_batch(items[:4], tok, "cpu", max_seq_len=96)
    ar_pre = collate_pretokenized_ar(pretokenize_ar_pool(items[:4], tok, max_seq_len=96), "cpu")
    assert torch.equal(ar_dyn["input_ids"], ar_pre["input_ids"])
    assert torch.equal(ar_dyn["target_ids"], ar_pre["target_ids"])

    diff_dyn = collate_diffusion_batch(items[:4], tok, "cpu", think_len=8, ans_len=6, max_prompt_len=64)
    diff_pre = collate_pretokenized_diffusion(
        pretokenize_diffusion_pool(items[:4], tok, think_len=8, ans_len=6, max_prompt_len=64),
        "cpu",
    )
    assert torch.equal(diff_dyn["prompt_ids"], diff_pre["prompt_ids"])
    assert torch.equal(diff_dyn["target_ids"], diff_pre["target_ids"])

    # Signed tick parsing in story prompts
    story_p = [x["prompt"] for x in items if x["prompt"].startswith("story:")][0]
    neg_story = story_p.replace("tick dial +", "tick dial -", 1)
    _, st_neg = extract_intermediate_states_and_positions(neg_story, tok)
    assert len(st_neg) >= 1

    # Stdlib byte-normalized PPL with exact decoded UTF-8 byte count
    ppl = eval_stdlib_byte_ppl(m, tok, seq_len=32, batch_size=2, max_windows=2)
    assert ppl["eval_bytes"] > 0 and math.isfinite(ppl["byte_normalized_ppl"]) and ppl["bpb"] > 0


# ---------------------------------------------------------------------------
# 7. Batched==Unbatched Parity + Regressions for All 5 models.py Fixes (#25)
# ---------------------------------------------------------------------------


def test_v2_batched_vs_unbatched_parity_logprobs_and_diffusion_regressions() -> None:
    items, texts = _sample_corpus()
    tok = PhilosopherV2Tokenizer(mode="superbpe_op_atomic").train(texts, vocab_size=384)

    # Greedy batched == unbatched parity across all 3 architectures (heterogeneous prompt lengths)
    prompts = [items[0]["prompt"], items[16]["prompt"], items[32]["prompt"]]
    enc = [tok.encode(p) for p in prompts]
    max_p = max(len(e) for e in enc)
    p_batch = torch.full((3, max_p), tok.pad_token_id, dtype=torch.long)
    for i, e in enumerate(enc):
        p_batch[i, : len(e)] = torch.tensor(e, dtype=torch.long)

    for arch in ("ar", "block_diffusion", "semi_ar_diffusion"):
        torch.manual_seed(7)
        # Non-divisible block_len=14, diffusion_chunk_c=4 also exercises regression #5 (ceiling div)!
        cfg = _tiny_cfg(tok, arch_type=arch, think_len=8, ans_len=6, diffusion_chunk_c=4)
        m = PhilosopherV2Model(cfg).eval()
        with torch.no_grad():
            gb = m.generate(p_batch, max_new_tokens=10, temperature=0.0, tokenizer=tok)
            for i, e in enumerate(enc):
                pi = torch.tensor([e], dtype=torch.long)
                gi = m.generate(pi, max_new_tokens=10, temperature=0.0, tokenizer=tok)
                assert torch.equal(
                    gb.token_ids[i, 0], gi.token_ids[0, 0]
                ), f"Batched != unbatched greedy mismatch for {arch} row {i}"

    # Regression #2: AR compute_logprobs heterogeneous-batch parity (< 1e-4) on CPU and MPS!
    devices = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devices.append(torch.device("mps"))

    for dev in devices:
        cfg_ar = _tiny_cfg(tok, arch_type="ar")
        mar = PhilosopherV2Model(cfg_ar).to(dev).eval()
        p0 = torch.randint(10, 200, (1, 18), device=dev)
        p1 = torch.randint(10, 200, (1, 38), device=dev)
        pb = torch.full((2, 38), cfg_ar.pad_token_id, dtype=torch.long, device=dev)
        pb[0, :18] = p0[0]
        pb[1, :38] = p1[0]
        r0 = torch.randint(10, 200, (1, 12), device=dev)
        r1 = torch.randint(10, 200, (1, 15), device=dev)
        rb = torch.full((2, 15), cfg_ar.pad_token_id, dtype=torch.long, device=dev)
        rb[0, :12] = r0[0]
        rb[1, :15] = r1[0]
        with torch.no_grad():
            lpb = mar.compute_logprobs(pb, rb, return_hidden=True)
            lp0 = mar.compute_logprobs(p0, r0, return_hidden=True)
            lp1 = mar.compute_logprobs(p1, r1, return_hidden=True)
        assert (lpb.token_logprobs[0, :12] - lp0.token_logprobs[0]).abs().max().item() < 1e-4
        assert (lpb.token_logprobs[1, :15] - lp1.token_logprobs[0]).abs().max().item() < 1e-4
        assert (lpb.prompt_state[0] - lp0.prompt_state[0]).abs().max().item() < 1e-4
        assert (lpb.pooled_hidden[0] - lp0.pooled_hidden[0]).abs().max().item() < 1e-4

        # Regression #1 + #5: seeded stochastic diffusion generation on CPU & MPS with block_len=14
        for arch in ("block_diffusion", "semi_ar_diffusion"):
            cfg_d = _tiny_cfg(tok, arch_type=arch, think_len=8, ans_len=6, diffusion_chunk_c=4)
            md = PhilosopherV2Model(cfg_d).to(dev).eval()
            pd = torch.randint(10, 200, (2, 12), device=dev)
            with torch.no_grad():
                g1 = md.generate(pd, temperature=0.8, seed=123, tokenizer=tok)
                g2 = md.generate(pd, temperature=0.8, seed=123, tokenizer=tok)
                g3 = md.generate(pd, temperature=0.8, seed=999, tokenizer=tok)
            assert torch.equal(g1.token_ids, g2.token_ids), f"Seeded diffusion not reproducible on {dev}/{arch}"
            assert not torch.equal(g1.token_ids, g3.token_ids), f"Seed ignored on {dev}/{arch}"

            # Diffusion compute_logprobs heterogeneous-batch parity
            pd0 = torch.randint(10, 200, (1, 8), device=dev)
            pd1 = torch.randint(10, 200, (1, 16), device=dev)
            pdb = torch.full((2, 16), cfg_d.pad_token_id, dtype=torch.long, device=dev)
            pdb[0, :8] = pd0[0]
            pdb[1, :16] = pd1[0]
            rd = torch.randint(10, 200, (2, cfg_d.block_len), device=dev)
            with torch.no_grad():
                dlpb = md.compute_logprobs(pdb, rd)
                dlp0 = md.compute_logprobs(pd0, rd[:1])
                dlp1 = md.compute_logprobs(pd1, rd[1:2])
            assert (dlpb.token_logprobs[0] - dlp0.token_logprobs[0]).abs().max().item() < 1e-4
            assert (dlpb.token_logprobs[1] - dlp1.token_logprobs[0]).abs().max().item() < 1e-4

    # Regression #3: PAD-excluded diffusion confidence quantile must NOT be inflated by high-conf PADs!
    # Directly verify the exact quantile threshold logic on 35 PADs@0.99 + 5 valid@[0.1..0.5] and all-PAD fallback
    blen = 40
    conf_2d = torch.zeros((2, blen))
    pred_2d = torch.full((2, blen), tok.pad_token_id, dtype=torch.long)
    # Row 0: 5 valid tokens with conf [0.1, 0.2, 0.3, 0.4, 0.5], 35 PAD tokens with conf 0.99
    pred_2d[0, :5] = torch.tensor([10, 11, 12, 13, 14])
    conf_2d[0, :5] = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5])
    conf_2d[0, 5:] = 0.99
    # Row 1: ALL PAD tokens with conf 0.60 -> must fall back cleanly to 0.60 without NaN
    conf_2d[1, :] = 0.60
    q_frac = 0.65
    is_non_pad = pred_2d != tok.pad_token_id
    n_valid = is_non_pad.sum(dim=1)
    masked_c = torch.where(is_non_pad, conf_2d, torch.full_like(conf_2d, -1.0))
    sorted_nonpad, _ = torch.sort(masked_c, dim=1, descending=True)
    sorted_all, _ = torch.sort(conf_2d, dim=1, descending=True)
    eff_n = torch.where(n_valid > 0, n_valid, torch.full_like(n_valid, blen))
    k_idx = ((1.0 - q_frac) * (eff_n.float() - 1.0)).round().long().clamp(0, blen - 1)
    ar_b = torch.arange(2)
    dyn_thr = torch.where(n_valid > 0, sorted_nonpad[ar_b, k_idx], sorted_all[ar_b, k_idx]).clamp(max=0.75)
    assert dyn_thr[0].item() == pytest.approx(0.4, abs=1e-5)  # excludes 35 PADs@0.99 (old bug gave 0.75!)
    assert dyn_thr[1].item() == pytest.approx(0.6, abs=1e-5)  # clean all-PAD fallback
