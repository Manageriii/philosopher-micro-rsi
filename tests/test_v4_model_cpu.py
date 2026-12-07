"""CPU Architectural, Numerical & Safety Invariant Suite for Philosopher v4.0 (`v4_model.py`).

Locks every hard Pre-MPS invariant from `docs/v40_research_and_corpus_blueprint.md`:
  1. `superbpe_op_atomic_v4`: special IDs 0..7, 23/23 formal ops, `<tool>`/`<obs>`/tool names/RPR markers, 100% roundtrip.
  2. Exact `v4_500m_moe_wreath` param budget (~501.67M total, ~67.10M 1-pass, ~88.33M R=2, <1 GB ckpt, <=6.5 GiB MPS VRAM).
  3. Wreath unlooped Prelude firewall (rejects looping Wreath by default; 3:1 hybrid cadence at every R in {1..4}).
  4. Zero dead parameters & zero dead experts across `v4_smoke` AND `v4_12m_moe_wreath_proxy` (all 96/96 experts live!).
  5. `DeltaProductBlock (n_h=2, beta<=1.98)`: WY C=32 scan vs sequential exactness, FP32 state contraction, PAD isolation.
  6. `AuxLossFreeSparseMoE`: FP32 zero-WD router, 0% PAD capacity theft, bias updates, static zero-drop `bs=1,8,16,32` parity,
     and exact `Step-0 max logit diff == 0.0` zero-shock expert expansion.
  7. `QK-Norm` + Dynamic YaRN RoPE: exact `s=1.0, m_scale=1.0` identity at `T <= L_train`, smooth `d_head // 2` ramp for `T > L_train`.
  8. `CrossLayerAttnRes` exact `Step-0 max logit diff == 0.0` + variable `R in {1..4}` support.
  9. `MoonlightBF16MuonAdamW`: RMS-matched `0.2 * sqrt(max(r, c))` scaling + FP32 zero-WD router/Wreath/norm group.
 10. `MTP (D=2)` lossless self-speculative decode (`100%` token parity, `rollback_leakage_max_diff == 0.0`) for both
     stateless SwiGLU MTP and causal-attn MTP + PromptLookup hybrid.
 11. Search-R1 `<obs>...</obs>` loss masking exactness, Bounded DFT, `ThinkingBudgetValve`, `weights_only=True` reload parity,
     and zero PII / home-path / dynamic-exec hygiene check.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from philosopher_v2.blocks import apply_rope
from philosopher_v2.v4_corpus import compute_obs_token_loss_mask
from philosopher_v2.v4_model import (
    AuxLossFreeSparseMoE,
    CrossLayerAttnRes,
    DeltaProductBlock,
    PhilosopherV4Config,
    PhilosopherV4Model,
    PhilosopherV4Tokenizer,
    ThinkingBudgetValve,
    V4_EXTRA_ATOMICS,
    apply_dynamic_yarn_rope,
    audit_v4_speculative_parity_and_rollback,
    build_superbpe_op_atomic_v4,
    build_v4_loss_mask,
    build_v4_optimizer,
    chunk_parallel_delta_product_scan,
    compute_v4_lm_loss,
    estimate_v4_memory_gb,
    greedy_decode_v4_cached,
    greedy_decode_v4_speculative,
    load_v4_checkpoint,
    measure_v4_param_counts,
    partition_v4_muon_params,
    preset_v4_12m_moe_wreath_proxy,
    preset_v4_500m_moe_wreath,
    preset_v4_smoke,
    save_v4_checkpoint,
    sequential_delta_product_scan,
    verify_v4_tokenizer_atomics,
    verify_zero_dead_parameters_v4,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def smoke_tokenizer() -> PhilosopherV4Tokenizer:
    return build_superbpe_op_atomic_v4(
        vocab_size=512,
        n_proc_per_level=6,
        include_repo_docs=False,
        seed=1234,
    )


# ---------------------------------------------------------------------------
# 1. Tokenizer `superbpe_op_atomic_v4` Invariants
# ---------------------------------------------------------------------------

def test_v4_tokenizer_atomics_roundtrip_and_reload(
    smoke_tokenizer: PhilosopherV4Tokenizer, tmp_path: Path
) -> None:
    rep = verify_v4_tokenizer_atomics(smoke_tokenizer)
    assert rep["specials_0_to_7_exact"] is True
    assert rep["core_ops_checked"] == 23
    assert rep["core_ops_100pct_atomic"] is True
    assert rep["v4_atomics_checked"] == len(V4_EXTRA_ATOMICS)
    assert rep["v4_atomics_100pct_atomic"] is True
    assert rep["all_multi_char_atomics_ok"] is True
    assert rep["roundtrip_pct"] == 100.0

    # Verify save/load bit-exact encode/decode parity
    saved = smoke_tokenizer.save(tmp_path / "tok_v4.json")
    reloaded = PhilosopherV4Tokenizer.load(saved)
    probe = (
        "py: set a=3; set b=1; tick clk +2; if clk even then swap a,b -> "
        "<think> [AUDIT] [PRESERVE] [REBUILD] [KEEP] </think> "
        "<tool> calc: 14*17 </tool> <obs> 238 </obs> "
        "<tool> search_arxiv: DeltaProduct </tool> <tool> propose_upgrade: {} </tool> "
        "<ans> 238 </ans>"
    )
    assert reloaded.encode(probe, add_bos=True, add_eos=True) == smoke_tokenizer.encode(
        probe, add_bos=True, add_eos=True
    )
    assert reloaded.decode(reloaded.encode(probe), skip_special_tokens=False) == probe


# ---------------------------------------------------------------------------
# 2. Exact `v4_500m_moe_wreath` Param, Cadence & Memory Budget
# ---------------------------------------------------------------------------

def test_v4_500m_param_budget_cadence_and_memory() -> None:
    cfg = preset_v4_500m_moe_wreath()
    counts = measure_v4_param_counts(cfg)
    mem = estimate_v4_memory_gb(cfg, micro_batch_size=4, seq_len=256)

    assert 500.5 <= counts["total_millions"] <= 502.5, f"Got {counts['total_millions']}M"
    assert 66.5 <= counts["active_1pass_millions"] <= 67.8
    assert 87.5 <= counts["active_effective_millions"] <= 89.2
    assert counts["weight_tying_verified"] is True
    assert counts["architecture"]["n_unique_blocks"] == 12
    assert counts["architecture"]["n_effective_layers"] == 16
    assert counts["architecture"]["vocab_size"] == 8192
    assert counts["architecture"]["moe_n_experts"] == 24
    assert counts["architecture"]["moe_d_shared"] == 384
    assert mem["checkpoint_disk_mb"] < 1000.0
    assert mem["est_peak_mps_train_gb"] <= 6.5
    assert mem["fits_6_5gb_target"] is True

    # Verify exact 3:1 hybrid attention cadence at EVERY R in {1, 2, 3, 4}
    model = PhilosopherV4Model(cfg)
    for R in (1, 2, 3, 4):
        sched = model.effective_schedule(core_repeats=R)
        assert len(sched) == 6 + 4 * R + 2
        attn_eff_pos = [
            pos for pos, (u_idx, _) in enumerate(sched) if model.enc_block_types[u_idx] == "attn"
        ]
        expected_attn = [3 + 4 * k for k in range(2 + R)]
        assert attn_eff_pos == expected_attn, f"R={R}: got {attn_eff_pos}, expected {expected_attn}"


def test_v4_12m_ablation_presets_match_budget() -> None:
    for arm in (
        "A0_v3_baseline",
        "A1_auxfree_qk_moonlight",
        "A2_plus_deltaproduct_nh2",
        "A3_full_v4_huginn_mtp_yarn",
        "A3_bad_loop_wreath",
    ):
        cfg = preset_v4_12m_moe_wreath_proxy(ablation_arm=arm)
        counts = measure_v4_param_counts(cfg)
        assert 11.2 <= counts["total_millions"] <= 12.8, f"{arm}: {counts['total_millions']}M"


# ---------------------------------------------------------------------------
# 3. Wreath Unlooped Prelude Firewall Invariant
# ---------------------------------------------------------------------------

def test_wreath_unlooped_prelude_firewall() -> None:
    # Default config MUST reject placing any Wreath gear inside the looped core
    with pytest.raises(ValueError, match="Wreath unlooped invariant violated"):
        PhilosopherV4Config(
            d_model=64,
            n_heads=4,
            n_prelude=2,
            n_core=3,
            n_coda=1,
            core_repeats=2,
            use_huginn_core=True,
            attn_layers=(1, 4, 5),
            wreath_clk_layers=(2,),  # Inside core [2, 5)!
            wreath_swap_layers=(3,),
            use_wreath=True,
            allow_unsafe_wreath_loop=False,
        )

    # Flagship & smoke models run every Wreath layer strictly once regardless of R
    cfg = preset_v4_smoke()
    m = PhilosopherV4Model(cfg)
    wreath_u = set(cfg.wreath_clk_layers) | set(cfg.wreath_swap_layers)
    assert all(u < cfg.n_prelude for u in wreath_u)
    for R in (1, 2, 3, 4):
        sched = m.effective_schedule(core_repeats=R)
        for u in wreath_u:
            count_u = sum(1 for (uid, _) in sched if uid == u)
            assert count_u == 1, f"Wreath layer U{u} executed {count_u} times at R={R}!"


# ---------------------------------------------------------------------------
# 4. Zero Dead Parameters & Zero Dead Experts (Smoke + 12M + Grad Checkpointing)
# ---------------------------------------------------------------------------

def test_zero_dead_parameters_smoke_and_grad_ckpt(smoke_tokenizer: PhilosopherV4Tokenizer) -> None:
    cfg = preset_v4_smoke(tokenizer=smoke_tokenizer)
    rep = verify_zero_dead_parameters_v4(cfg, batch_size=4, seq_len=32, seed=7)
    assert rep["passed"] is True, f"Dead/nonfinite params: {rep}"
    assert rep["dead_params"] == []
    assert rep["dead_experts_total"] == 0
    assert rep["weight_tying_ok"] is True

    # Gradient checkpointing equivalence (exact forward & gradient match!)
    torch.manual_seed(11)
    m_nockpt = PhilosopherV4Model(preset_v4_smoke(tokenizer=smoke_tokenizer, gradient_checkpointing=False))
    m_ckpt = PhilosopherV4Model(preset_v4_smoke(tokenizer=smoke_tokenizer, gradient_checkpointing=True))
    m_ckpt.load_state_dict(m_nockpt.state_dict(), strict=True)
    m_nockpt.train()
    m_ckpt.train()
    x = torch.randint(8, 200, (2, 24), dtype=torch.long)
    y = torch.randint(8, 200, (2, 24), dtype=torch.long)
    lw = torch.ones((2, 24), dtype=torch.float32)

    torch.manual_seed(123)
    o1 = m_nockpt(x, return_enc_hidden=True)
    l1 = compute_v4_lm_loss(o1.logits, y, lw) + 0.1 * o1.reg_loss + o1.reg_components["moe_aux"]
    l1.backward()

    torch.manual_seed(123)
    o2 = m_ckpt(x, return_enc_hidden=True)
    l2 = compute_v4_lm_loss(o2.logits, y, lw) + 0.1 * o2.reg_loss + o2.reg_components["moe_aux"]
    l2.backward()

    assert float((o1.logits - o2.logits).abs().max().item()) < 1e-5
    for (n1, p1), (_, p2) in zip(m_nockpt.named_parameters(), m_ckpt.named_parameters()):
        if p1.grad is not None and p2.grad is not None:
            assert float((p1.grad - p2.grad).abs().max().item()) < 1e-4, f"Grad mismatch at {n1}"


def test_zero_dead_parameters_12m_all_experts_live() -> None:
    cfg = preset_v4_12m_moe_wreath_proxy(
        vocab_size=512,
        ablation_arm="A3_full_v4_huginn_mtp_yarn",
        use_bf16_weights=False,
        precision="fp32",
    )
    rep = verify_zero_dead_parameters_v4(cfg, batch_size=4, seq_len=32, seed=3)
    assert rep["passed"] is True, f"12M dead/nonfinite params: {rep}"
    assert rep["dead_experts_total"] == 0


# ---------------------------------------------------------------------------
# 5. DeltaProduct (`n_h=2`, `beta<=1.98`) Contraction, WY Exactness & PAD Isolation
# ---------------------------------------------------------------------------

def test_deltaproduct_wy_c32_matches_sequential_at_beta_198() -> None:
    torch.manual_seed(99)
    B, T_real, H, dh = 2, 64, 4, 16
    nh = 2
    Tv = T_real * nh  # 128 virtual Householder steps

    # Worst-case stress: aligned keys + high beta = 1.98
    base_k = F.normalize(torch.randn(B, 1, H, dh), dim=-1)
    k = F.normalize(base_k + 0.05 * torch.randn(B, Tv, H, dh), dim=-1)
    v = torch.randn(B, Tv, H, dh)
    q = F.normalize(torch.randn(B, Tv, H, dh), dim=-1)
    alpha = torch.ones(B, Tv, H)
    alpha[:, 0::2, :] = 0.98
    beta = torch.full((B, Tv, H), 1.98)

    y_wy, S_wy = chunk_parallel_delta_product_scan(
        k, v, q, alpha, beta, chunk_size=32, precision="fp32", return_final_state=True
    )
    y_seq, S_seq = sequential_delta_product_scan(k, v, q, alpha, beta)

    assert torch.isfinite(y_wy).all() and torch.isfinite(S_wy).all()
    assert S_wy.dtype == torch.float32
    assert float((y_wy - y_seq).abs().max().item()) < 5e-4
    assert float((S_wy - S_seq).abs().max().item()) < 5e-4


def test_deltaproduct_pad_isolation() -> None:
    torch.manual_seed(5)
    blk = DeltaProductBlock(
        d_model=64,
        n_heads=4,
        mlp=AuxLossFreeSparseMoE(64, n_experts=4, top_k=2, d_exp=32, d_shared=16, weight_dtype=torch.float32),
        n_h=2,
        beta_max=1.98,
        weight_dtype=torch.float32,
    )
    blk.eval()
    x1 = torch.randn(2, 16, 64)
    x2 = x1.clone()
    pad_mask = torch.ones(2, 16, dtype=torch.bool)
    pad_mask[0, 10:] = False
    pad_mask[1, 12:] = False
    # Corrupt PAD positions arbitrarily in x2 -> real positions must remain bit-identical!
    x2[0, 10:] = 99.0
    x2[1, 12:] = -77.0

    y1, _, _ = blk(x1, pad_mask=pad_mask)
    y2, _, _ = blk(x2, pad_mask=pad_mask)
    assert float((y1[0, :10] - y2[0, :10]).abs().max().item()) == 0.0
    assert float((y1[1, :12] - y2[1, :12]).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 6. AuxLossFreeSparseMoE: PAD Masking, Bias Updates, Zero-Drop bs=1..32, Zero-Shock Expand
# ---------------------------------------------------------------------------

def test_aux_loss_free_moe_pad_safety_bias_and_zero_drop_parity(
    smoke_tokenizer: PhilosopherV4Tokenizer,
) -> None:
    torch.manual_seed(17)
    moe = AuxLossFreeSparseMoE(
        d_model=64, n_experts=24, top_k=2, d_exp=32, d_shared=16, weight_dtype=torch.float32
    )

    # Training mode: 0% PAD capacity theft even with heavy padding
    moe.train()
    x = torch.randn(4, 16, 64)
    pm = torch.ones(4, 16, dtype=torch.bool)
    pm[:, 6:] = False  # >60% PAD
    y, lb, zl = moe.forward_with_aux(x, pad_mask=pm)
    assert moe.last_pad_theft_count == 0
    assert float(zl.item()) == 0.0
    assert torch.isfinite(y).all() and torch.isfinite(lb)

    # Bias update moves under-loaded experts up and respects clamp [-0.25, +0.25]
    b_before = moe.expert_bias.clone()
    moe.update_expert_bias_(gamma=1e-3)
    assert float((moe.expert_bias - b_before).abs().max().item()) == pytest.approx(1e-3, abs=1e-6)
    moe.update_expert_bias_(gamma=0.0)
    b_cool = moe.expert_bias.clone()
    moe.update_expert_bias_(gamma=0.0)
    assert float((moe.expert_bias - b_cool).abs().max().item()) == 0.0

    # Eval mode: native static zero-drop micro-chunking (M=8) parity across bs = 1, 8, 16, 32!
    moe.eval()
    x32 = torch.randn(32, 1, 64)
    y_ref_rows = []
    for i in range(32):
        yi, _, _ = moe.forward_with_aux(x32[i : i + 1])
        assert moe.last_drop_rate == 0.0
        y_ref_rows.append(yi)
    y_bs1 = torch.cat(y_ref_rows, dim=0)

    for bs in (8, 16, 32):
        yb, _, _ = moe.forward_with_aux(x32[:bs])
        assert moe.last_drop_rate == 0.0
        assert float((yb - y_bs1[:bs]).abs().max().item()) < 1e-5

    # Full model decode parity across bs = 1, 8, 16, 32
    torch.manual_seed(21)
    m = PhilosopherV4Model(preset_v4_smoke(tokenizer=smoke_tokenizer))
    m.eval()
    base_prompts = [
        f"py: set a={i % 7}; set b={(i + 2) % 7}; set c={(i + 4) % 7}; set clk={i % 12}; tick clk +1; swap a,b ->"
        for i in range(32)
    ]
    ref_p1, ref_t1 = [], []
    for pr in base_prompts[:16]:
        p_i, t_i = greedy_decode_v4_cached(
            m, smoke_tokenizer, [pr], "cpu", max_think_tokens=6, max_ans_tokens=4, return_token_ids=True
        )
        ref_p1.extend(p_i)
        ref_t1.extend(t_i)
    for bs in (8, 16):
        pb, tb = greedy_decode_v4_cached(
            m, smoke_tokenizer, base_prompts[:bs], "cpu", max_think_tokens=6, max_ans_tokens=4, return_token_ids=True
        )
        assert tb == ref_t1[:bs], f"Zero-drop parity mismatch at bs={bs}!"
        assert pb == ref_p1[:bs]
    # Also verify bs=32 runs with 0.0 drop rate across every MoE layer
    greedy_decode_v4_cached(m, smoke_tokenizer, base_prompts, "cpu", max_think_tokens=4, max_ans_tokens=4)
    for blk in m.enc_blocks:
        if isinstance(blk.mlp, AuxLossFreeSparseMoE):
            assert blk.mlp.last_drop_rate == 0.0


@pytest.mark.parametrize("use_bf16", [False, True])
def test_variable_length_batch_parity_under_active_dynamic_yarn(
    smoke_tokenizer: PhilosopherV4Tokenizer,
    use_bf16: bool,
) -> None:
    """Locks #330 fix: variable-length prompts with T > yarn_train_len MUST match 16/16 at bs=1 vs bs=16!"""
    from philosopher_v2.ood_benchmarks import load_fixed_exam_v1

    torch.manual_seed(2026)
    cfg = preset_v4_smoke(
        tokenizer=smoke_tokenizer,
        yarn_train_len=32,  # Force active Dynamic YaRN on prompts of length 27..49 + gen!
        use_bf16_weights=use_bf16,
        precision="bf16" if use_bf16 else "fp32",
    )
    m = PhilosopherV4Model(cfg)
    m.eval()
    prompts = [it["prompt"] for it in load_fixed_exam_v1(str(REPO_ROOT))["2"][:16]]
    lens = [len(smoke_tokenizer.encode(p, add_bos=True, add_eos=False)) for p in prompts]
    assert min(lens) < max(lens) and max(lens) + 12 > cfg.yarn_train_len

    ref_toks = []
    for pr in prompts:
        _, ti = greedy_decode_v4_cached(
            m, smoke_tokenizer, [pr], "cpu", max_think_tokens=6, max_ans_tokens=4, return_token_ids=True
        )
        ref_toks.extend(ti)
    _, batch_toks = greedy_decode_v4_cached(
        m, smoke_tokenizer, prompts, "cpu", max_think_tokens=6, max_ans_tokens=4, return_token_ids=True
    )
    assert batch_toks == ref_toks, f"Variable-length YaRN parity mismatch (bf16={use_bf16})!"


def test_zero_shock_expert_expansion_exact_step0_identity(
    smoke_tokenizer: PhilosopherV4Tokenizer,
) -> None:
    torch.manual_seed(33)
    m = PhilosopherV4Model(preset_v4_smoke(tokenizer=smoke_tokenizer))
    m.eval()
    x = torch.randint(8, 200, (2, 16), dtype=torch.long)
    with torch.no_grad():
        logits_before = m(x).logits.clone()
    updated = m.expand_moe_experts_zero_shock_(n_new_experts=2)
    assert all(v == 6 for v in updated.values())
    assert m.config.moe_n_experts == 6
    with torch.no_grad():
        logits_after = m(x).logits.clone()
    assert float((logits_after - logits_before).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 7. Dynamic YaRN Identity (`T <= L_train`) & Smooth Extrapolation (`T > L_train`)
# ---------------------------------------------------------------------------

def test_dynamic_yarn_exact_identity_and_extrapolation() -> None:
    torch.manual_seed(44)
    # T <= L_train -> EXACT bitwise 0.0 diff vs native apply_rope!
    for T in (1, 16, 32, 512):
        x = torch.randn(2, 8, T, 32)
        y_std = apply_rope(x, base=10000.0, offset=0)
        y_yarn = apply_dynamic_yarn_rope(x, base=10000.0, offset=0, train_len=512, enabled=True)
        assert float((y_yarn - y_std).abs().max().item()) == 0.0

    # T > L_train -> finite smooth extrapolation with m_scale > 1.0 over exact d_head // 2 pairs
    x_long = torch.randn(1, 8, 1024, 32)
    y_std_long = apply_rope(x_long, base=10000.0, offset=0)
    y_yarn_long = apply_dynamic_yarn_rope(x_long, base=10000.0, offset=0, train_len=512, enabled=True)
    assert torch.isfinite(y_yarn_long).all()
    assert float((y_yarn_long - y_std_long).abs().max().item()) > 0.01
    # Verify exact norm scaling by m_scale = 0.1 * ln(2) + 1.0
    expected_m = 0.1 * torch.log(torch.tensor(2.0)).item() + 1.0
    norm_ratio = float((y_yarn_long.norm(dim=-1) / x_long.norm(dim=-1).clamp(min=1e-6)).mean().item())
    assert norm_ratio == pytest.approx(expected_m, rel=1e-4)


# ---------------------------------------------------------------------------
# 8. CrossLayerAttnRes Step-0 Identity & Variable-R Huginn Recurrence
# ---------------------------------------------------------------------------

def test_cross_layer_attn_res_step0_identity_and_variable_r(
    smoke_tokenizer: PhilosopherV4Tokenizer,
) -> None:
    torch.manual_seed(55)
    ar = CrossLayerAttnRes(d_model=64, n_heads=4)
    h_cur = torch.randn(2, 12, 64)
    taps = [torch.randn(2, 12, 64) for _ in range(4)]
    out = ar(h_cur, taps)
    assert float((out - h_cur).abs().max().item()) == 0.0

    # Full model with variable R in {1, 2, 3, 4} runs cleanly in forward & cached decode!
    m = PhilosopherV4Model(preset_v4_smoke(tokenizer=smoke_tokenizer))
    m.eval()
    x = torch.randint(8, 200, (2, 16), dtype=torch.long)
    for R in (1, 2, 3, 4):
        fo = m(x, core_repeats=R)
        assert fo.aux_stats["effective_core_repeats"] == R
        assert fo.aux_stats["effective_depth"] == 3 + 2 * R + 1
        assert torch.isfinite(fo.logits).all()
        pairs = greedy_decode_v4_cached(
            m, smoke_tokenizer, ["py: set a=1; set b=2; swap a,b ->"], "cpu",
            max_think_tokens=4, max_ans_tokens=4, core_repeats=R
        )
        assert len(pairs) == 1


# ---------------------------------------------------------------------------
# 9. MoonlightBF16MuonAdamW RMS Scaling & Zero-WD Router/Wreath Group
# ---------------------------------------------------------------------------

def test_moonlight_optimizer_groups_and_bf16_step(
    smoke_tokenizer: PhilosopherV4Tokenizer,
) -> None:
    torch.manual_seed(66)
    cfg = preset_v4_smoke(tokenizer=smoke_tokenizer, use_bf16_weights=True, precision="bf16")
    m = PhilosopherV4Model(cfg)
    opt = build_v4_optimizer(m, lr=1e-3, weight_decay=0.01, scale_mode="moonlight")

    # Verify EVERY MoE router, Wreath gear, embedding, and norm has weight_decay == 0.0!
    zero_wd_ids = set()
    muon_ids = set()
    for g in opt.param_groups:
        if g["use_muon"]:
            muon_ids.update(id(p) for p in g["params"])
        elif g["weight_decay"] == 0.0:
            zero_wd_ids.update(id(p) for p in g["params"])

    for name, p in m.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in ("router", "norm", "base_emb", "w_clk", "w_hh", "attn_res")):
            assert id(p) in zero_wd_ids, f"{name} MUST be in zero-WD FP32 AdamW group!"
            assert p.dtype == torch.float32, f"{name} MUST stay FP32!"
        if name.endswith((".exp_w12", ".exp_w3")):
            assert id(p) in muon_ids, f"{name} MUST be in 3D Moonlight Muon group!"

    # Run 2 training steps and verify all parameters stay finite
    m.train()
    x = torch.randint(8, 200, (2, 16), dtype=torch.long)
    y = torch.randint(8, 200, (2, 16), dtype=torch.long)
    lw = torch.ones((2, 16), dtype=torch.float32)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        out = m(x, return_enc_hidden=True)
        loss = compute_v4_lm_loss(out.logits, y, lw) + 0.3 * m.compute_mtp_loss(out.aux_stats["h_enc"], y, lw)
        loss.backward()
        opt.step()
        m.update_moe_biases(1e-3)
    for name, p in m.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite parameter after Moonlight step: {name}"


# ---------------------------------------------------------------------------
# 10. MTP (D=2) Lossless Speculative Decode & Rollback Leakage == 0.0
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mtp_block_type", ["swiglu", "attn"])
@pytest.mark.parametrize("use_prompt_lookup", [False, True])
def test_mtp_speculative_exact_parity_and_zero_rollback_leakage(
    smoke_tokenizer: PhilosopherV4Tokenizer,
    mtp_block_type: str,
    use_prompt_lookup: bool,
) -> None:
    torch.manual_seed(77)
    cfg = preset_v4_smoke(tokenizer=smoke_tokenizer, mtp_block_type=mtp_block_type)
    m = PhilosopherV4Model(cfg)
    prompts = [
        "py: set a=3; set b=1; set c=5; set clk=4; tick clk +2; swap a,b ->",
        "story: set Ava=2, Ben=4, Zoe=1, dial=3. tick dial +1. query ->",
    ]
    rep = audit_v4_speculative_parity_and_rollback(
        m,
        smoke_tokenizer,
        prompts,
        "cpu",
        max_think_tokens=8,
        max_ans_tokens=6,
        use_prompt_lookup=use_prompt_lookup,
    )
    assert rep["exact_token_seq_match_pct"] == 100.0
    assert rep["exact_ans_match_pct"] == 100.0
    assert rep["rollback_leakage_max_diff"] == 0.0
    assert rep["post_rollback_leakage_logit_diff"] == 0.0

    # Also verify cached decode matches uncached model.generate(..., temperature=0.0)
    p_seqs = [smoke_tokenizer.encode(p, add_bos=True, add_eos=False) for p in prompts]
    g_uncached = m.generate(
        p_seqs,
        tokenizer=smoke_tokenizer,
        temperature=0.0,
        max_think_tokens=8,
        max_ans_tokens=6,
        return_logprobs=False,
        return_confidence=False,
    )
    pairs_cached, _ = greedy_decode_v4_cached(
        m, smoke_tokenizer, prompts, "cpu", max_think_tokens=8, max_ans_tokens=6, return_token_ids=True
    )
    for i in range(len(prompts)):
        assert g_uncached.think_texts is not None and g_uncached.ans_texts is not None
        assert pairs_cached[i] == (g_uncached.think_texts[i][0], g_uncached.ans_texts[i][0])


# ---------------------------------------------------------------------------
# 11. Search-R1 <obs> Masking, Bounded DFT, ThinkingBudgetValve, Reload Parity, Hygiene
# ---------------------------------------------------------------------------

def test_obs_loss_masking_bounded_dft_and_budget_valve(
    smoke_tokenizer: PhilosopherV4Tokenizer,
) -> None:
    prompt = "tool_math: compute 14*17"
    resp = (
        " <think> call calc </think> <tool> calc: 14*17 </tool> "
        "<obs> {\"ok\": true, \"value\": 238} </obs> "
        "<think> verified 238 </think> <ans> 238 </ans>"
    )
    p_ids = smoke_tokenizer.encode(prompt, add_bos=True, add_eos=False)
    r_ids = smoke_tokenizer.encode(resp, add_bos=False, add_eos=True)
    full_ids = p_ids + r_ids + [smoke_tokenizer.pad_token_id] * 4

    mask_shifted = build_v4_loss_mask(
        full_ids,
        prompt_len=len(p_ids),
        obs_start_id=smoke_tokenizer.obs_start_id,
        obs_end_id=smoke_tokenizer.obs_end_id,
        pad_token_id=smoke_tokenizer.pad_token_id,
        shifted_targets=True,
    )
    targets = full_ids[1:]
    assert len(mask_shifted) == len(targets)

    # Prompt targets & PAD targets strictly 0.0
    assert float(mask_shifted[: len(p_ids) - 1].sum().item()) == 0.0
    assert float(mask_shifted[-4:].sum().item()) == 0.0

    # Exact agreement with v4_corpus.compute_obs_token_loss_mask over response span!
    ref_resp_mask = compute_obs_token_loss_mask(r_ids, smoke_tokenizer)
    resp_slice = mask_shifted[len(p_ids) - 1 : len(p_ids) - 1 + len(r_ids)].tolist()
    assert resp_slice == ref_resp_mask

    # All structural model-emitted tags MUST have weight 1.0; <obs>/<obs> body/</obs> MUST be 0.0
    obs_start_pos = targets.index(smoke_tokenizer.obs_start_id)
    obs_end_pos = targets.index(smoke_tokenizer.obs_end_id)
    assert all(mask_shifted[i].item() == 0.0 for i in range(obs_start_pos, obs_end_pos + 1))
    for must_supervise_id in (
        smoke_tokenizer.think_start_id,
        smoke_tokenizer.think_end_id,
        smoke_tokenizer.tool_start_id,
        smoke_tokenizer.tool_end_id,
        smoke_tokenizer.ans_start_id,
        smoke_tokenizer.ans_end_id,
        smoke_tokenizer.eos_token_id,
    ):
        idxs = [i for i, tid in enumerate(targets) if tid == must_supervise_id and i >= len(p_ids) - 1]
        assert idxs, f"Missing tag id {must_supervise_id}"
        assert all(mask_shifted[i].item() == 1.0 for i in idxs)

    # Bounded DFT: downweights low-p tokens with strict 0.06 floor
    logits = torch.tensor([[[0.0, 0.0, 0.0, 10.0]]], requires_grad=True)
    tgt = torch.tensor([[0]])  # very low prob token (< 0.001)
    lw = torch.tensor([[1.0]])
    loss_ce = compute_v4_lm_loss(logits, tgt, lw, use_bounded_dft=False)
    loss_dft = compute_v4_lm_loss(logits, tgt, lw, use_bounded_dft=True, dft_p_min=0.06)
    assert float(loss_dft.item()) == pytest.approx(0.06 * float(loss_ce.item()), rel=1e-4)
    loss_dft.backward()
    assert logits.grad is not None and float(logits.grad.abs().max().item()) > 0.0

    # ThinkingBudgetValve forcibly closes runaway <think> cleanly
    valve = ThinkingBudgetValve(max_think_tokens=3, enabled=True)
    st = valve.init_state(1)
    emitted = [
        valve.step_token(st, 0, tok)
        for tok in (
            smoke_tokenizer.think_start_id,
            100,
            101,
            102,  # hits limit -> forced </think>
            103,  # next token -> forced <ans>
        )
    ]
    assert emitted[3] == smoke_tokenizer.think_end_id
    assert emitted[4] == smoke_tokenizer.ans_start_id


def test_v4_checkpoint_weights_only_reload_parity_and_privacy(
    smoke_tokenizer: PhilosopherV4Tokenizer, tmp_path: Path
) -> None:
    torch.manual_seed(88)
    m = PhilosopherV4Model(preset_v4_smoke(tokenizer=smoke_tokenizer))
    m.eval()
    x = torch.randint(8, 200, (2, 16), dtype=torch.long)
    with torch.no_grad():
        logits_before = m(x).logits.clone()

    ckpt_path = save_v4_checkpoint(tmp_path / "v4_smoke.pt", m, metadata={"tag": "cpu_test"})
    m2, cfg2, meta2 = load_v4_checkpoint(ckpt_path, map_location="cpu")
    m2.eval()
    assert cfg2.preset_name == "v4_smoke"
    assert meta2["tag"] == "cpu_test"
    assert m2.base_head.weight is m2.base_emb.weight
    with torch.no_grad():
        logits_after = m2(x).logits.clone()
    assert float((logits_after - logits_before).abs().max().item()) == 0.0


def test_v4_model_zero_pii_and_zero_dynamic_exec() -> None:
    target = REPO_ROOT / "philosopher_v2" / "v4_model.py"
    txt = target.read_text(encoding="utf-8")
    u_dir = "/" + "Us" + "ers/"
    h_dir = "/" + "ho" + "me/"
    assert u_dir not in txt and h_dir not in txt
    assert re.search(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|1?\d\d?)\b", txt) is None

    banned = {"eval", "exec", "compile", "__import__"}
    tree = ast.parse(txt, filename="philosopher_v2/v4_model.py")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in banned, f"Forbidden call {node.func.id}() at line {node.lineno}"
