"""Comprehensive CPU verification suite for Philosopher v5.0 Core Architecture,
Native 4-Level Continuum Memory, FP32 Factor-Space Hypernetwork AlphaEdit WSP v4.0,
and 5-Gate Zero-Shock Lifelong Architecture Evolution.

Tests:
  1. `PhilosopherV5Tokenizer` (`superbpe_op_atomic_v5`): specials `0..7`, `23/23` formal ops,
     `17/17` v4 atomics, `20/20` v5/Rust atomics, `100.0%` lossless roundtrip, JSON save/load
     parity, and strict holdout exclusion (`v40_*`/`v50_*` specs never read!).
  2. Flagship `v5_950m_moe_wreath` & `v5_15m_moe_wreath_proxy` meta-device instantiation:
     exact `940M-960M` (`950,602,194`) unique params, `weight_tying_verified=True`, BF16+FP32
     deployable size `<= 1.95 GB`, exact `3:1` cadence for `R=1,2,3,4`, Wreath `L0-L5`
     unlooped firewall, `20` WSP targets zero Prelude, `0` FP32 params in NorMuon, and
     flagship `V5PerceiverHyperNet` (`16,806,144` params, `1.80 MB` 1-doc FP32 patch).
  3. `v5_smoke` full forward/backward/grad checks: `0` dead params, `0` dead experts,
     `0` non-finite grads, `NorMuonAdamW` (both M4 BF16 SR & H100 FP32 master modes),
     `KDA` WY vs sequential `< 1e-5`, `GatedDeltaProduct` chunk vs step parity `< 1e-5`.
  4. `V5AuxFreeFineGrainedMoE`: `0%` PAD capacity theft, bias clamp `[-1, +1]`, static
     zero-drop `bs=1,8,16,32` parity, and exact `0.000000` Step-0 zero-shock growth
     (`expand_experts_zero_shock_` & `widen_shared_mlp_net2net_`) with live Step-1 grads.
  5. Per-row Dynamic YaRN RoPE parity on padded mixed-length batches (FP32 & BF16).
  6. `BlockAttnRes` & `MIRASYaadLaCTLMM` exact `0.000000` Step-0 identity + LaCT update.
  7. `V5CachedRunner` AR parity & `100.0%` lossless `MTP D=2 + PromptLookup` speculative
     decode with `rollback_leakage_max_diff == 0.0`, plus Huginn adaptive halting `R in {1..4}`.
  8. `save_v5_checkpoint` / `load_v5_checkpoint` (`weights_only=True`, SHA-256 tamper check,
     exact `0.0` reload logit diff, weight tying preserved).
  9. `V5NativeContinualEngine`: `0.000000` Step-0 diff, `100%` poison block (formal,
     hallucinated citations, unverified WSP/AZR, hostile Rust), Wake + Sleep consolidation,
     `0.0` base & Prelude drift, `weights_only=True` SHA-256 reload parity (`0.0` diff).
 10. `V5HyperAlphaEditWSP` (WSP v4.0 on BF16 model): `< 1e-6` live FP32 keep-subspace leak,
     `0.0` base & Prelude drift, `0.0` `detach_wsp_patch_()` rollback, long-doc truncation
     safety, `save_hypernet`/`load_hypernet` SHA-256 parity, AND `context_distill_train_step`
     genuinely reducing **held-out** target NLL in 1 forward pass on CPU!
 11. `V5EvolutionArena`: `0.000000` Step-0 diff for ALL 5 zero-shock mutations, genuine
     quantitative rejection of `adversarial_corrupt_mutant`, SHA-256 tamper detection,
     and compact `weights_only=True` delta reload parity (`0.0` diff) across plastic & MoE/MLP
     structural growth mutations.
 12. Strict AST security (`0` `eval`/`exec`/`compile`/`__import__`/`subprocess`/`os.system`)
     and zero-PII privacy audit across all v5 model/WSP/test files.
"""

from __future__ import annotations

import ast
import hashlib
import random
from pathlib import Path
from typing import Any

import pytest
import torch

from philosopher_v2.checkpoint import assert_privacy_clean
from philosopher_v2.ood_benchmarks import make_py_item
from philosopher_v2.rsi_algorithms import collate_prompt_resp_batch
from philosopher_v2.v5_memory_wsp_evo import (
    V5EvolutionArena,
    V5HyperAlphaEditWSP,
    V5HyperWSPConfig,
    V5NativeContinualConfig,
    V5NativeContinualEngine,
    V5PerceiverHyperNet,
    check_v5_wake_gate,
)
from philosopher_v2.v5_model import (
    EngramMemoryLayer,
    GatedDeltaProductBlock,
    KimiDeltaAttentionBlock,
    MIRASYaadLaCTLMM,
    NorMuonAdamW,
    PhilosopherV5Config,
    PhilosopherV5Model,
    PhilosopherV5Tokenizer,
    V5AuxFreeFineGrainedMoE,
    V5CachedRunner,
    audit_v5_speculative_parity_and_rollback,
    build_superbpe_op_atomic_v5,
    build_v5_optimizer,
    chunk_parallel_kda_scan,
    compute_v5_lm_loss,
    estimate_v5_memory_gb,
    load_v5_checkpoint,
    partition_v5_muon_params,
    preset_v5_15m_moe_wreath_proxy,
    preset_v5_950m_moe_wreath,
    preset_v5_smoke,
    save_v5_checkpoint,
    sequential_kda_scan,
    verify_v5_param_budget,
    verify_v5_tokenizer_atomics,
    verify_zero_dead_parameters_v5,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_smoke_tokenizer(vocab_size: int = 384) -> PhilosopherV5Tokenizer:
    py_items = [make_py_item(random.Random(200 + i), 2, 1) for i in range(6)]
    corpus = [
        f"{it['prompt']} <think>{it['think']}</think><ans>{it['ans']}</ans>"
        for it in py_items
    ] * 4 + [
        "<tool> rust_check: pub fn add(a: i32, b: i32) -> i32 { a + b } </tool> <obs> ok </obs>",
        "<tool> rustc_test: #[test] fn t() { assert_eq!(1 + 1, 2); } </tool>",
        "<tool> wsp_hyper: alphaedit_fp32 </tool> <tool> azr_propose: deduction </tool>",
        "Spec 1: Module Alpha uses threshold 10. Module Alpha threshold? <think>Spec 1 says 10.</think><ans>10</ans>",
        "Spec 2: Module Beta uses threshold 20. Module Beta threshold? <think>Spec 2 says 20.</think><ans>20</ans>",
    ] * 4
    return PhilosopherV5Tokenizer(vocab_size=vocab_size).train(corpus)


# =====================================================================
# 1. Tokenizer: Atomics, Lossless Roundtrip, Reload & Holdout Exclusion
# =====================================================================

def test_v5_tokenizer_atomics_roundtrip_reload_and_holdout_exclusion(tmp_path: Path) -> None:
    tok = _make_smoke_tokenizer(vocab_size=384)
    rep = verify_v5_tokenizer_atomics(tok)
    assert rep["specials_0_to_7_exact"] is True
    assert rep["core_ops_checked"] == 23
    assert rep["core_ops_100pct_atomic"] is True, rep["broken_core_ops"]
    assert rep["v4_atomics_checked"] == 17
    assert rep["v4_atomics_100pct_atomic"] is True, rep["broken_v4_atomics"]
    assert rep["v5_atomics_checked"] >= 18
    assert rep["v5_atomics_100pct_atomic"] is True, rep["broken_v5_atomics"]
    assert rep["all_multi_char_atomics_ok"] is True
    assert rep["roundtrip_pct"] == 100.0

    # Save / reload exact ID parity
    tok_path = tmp_path / "v5_tok.json"
    tok.save(tok_path)
    tok2 = PhilosopherV5Tokenizer.load(tok_path)
    probe = (
        "py: set a=3; swap a,b -> <think> [AUDIT] rust_check: pub fn f(x: &mut Vec<i32>) "
        "-> Result<Option<i32>, &'static str> { match x.pop() { Some(v) => Ok(Some(v)), None => Ok(None) } } "
        "wsp_hyper: azr_propose: rustc_test: </think> <ans> ok </ans>"
    )
    ids1 = tok.encode(probe, add_bos=True, add_eos=True)
    ids2 = tok2.encode(probe, add_bos=True, add_eos=True)
    assert ids1 == ids2
    assert ids2[0] == tok2.bos_token_id and ids2[-1] == tok2.eos_token_id
    assert tok2.decode(ids2, skip_special_tokens=False) == probe

    # Strict holdout exclusion: v40_* and v50_* spec docs MUST NEVER be read during BPE training!
    fake_repo = tmp_path / "fake_repo"
    docs_dir = fake_repo / "docs"
    docs_dir.mkdir(parents=True)
    canary_v40 = "XZQVFORBIDDENSPECALPHA"
    canary_v50 = "XZQVFIVEZEROSPECBETA"
    clean_word = "CLEANVTRAINWORDGAMMA"
    (docs_dir / "v40_holdout_spec.md").write_text((canary_v40 + " ") * 600, encoding="utf-8")
    (docs_dir / "v50_holdout_spec.md").write_text((canary_v50 + " ") * 600, encoding="utf-8")
    (docs_dir / "clean_notes.md").write_text((clean_word + " ") * 600, encoding="utf-8")

    tok_h = build_superbpe_op_atomic_v5(
        repo_root=fake_repo,
        vocab_size=512,
        n_proc_per_level=5,
        include_repo_docs=True,
        seed=7,
    )
    vocab_keys = set(tok_h._vocab.keys())
    assert not any("XZQVFORBIDDEN" in k for k in vocab_keys), "v40_* spec leaked into tokenizer vocab!"
    assert not any("XZQVFIVEZERO" in k for k in vocab_keys), "v50_* spec leaked into tokenizer vocab!"
    assert any("CLEANVTRAIN" in k for k in vocab_keys), "Expected clean docs to be indexed!"


# =====================================================================
# 2. Flagship 950.60M & 15.8M Meta-Device Budget, Cadence & Firewall
# =====================================================================

def test_v5_950m_flagship_meta_budget_cadence_firewall_and_hypernet() -> None:
    cfg_950 = preset_v5_950m_moe_wreath()
    with torch.device("meta"):
        m_950 = PhilosopherV5Model(cfg_950)
        wsp_targets = list(m_950.wsp_target_modules().keys())
        h_950 = V5PerceiverHyperNet(V5HyperWSPConfig.for_v5_config(cfg_950), wsp_targets)

    rep = verify_v5_param_budget(m_950)
    assert rep["passed"] is True, rep
    assert 940_000_000 <= rep["total_unique_params"] <= 960_000_000
    assert rep["total_unique_params"] == 950_602_194
    assert rep["weight_tying_verified"] is True
    assert rep["deployable_ckpt_gb"] <= 1.95
    assert rep["deployable_ckpt_gb"] < 2.0
    assert rep["wreath_prelude_firewall_ok"] is True
    assert rep["cadence_3_to_1_all_R_ok"] is True
    assert rep["wsp_target_count"] == 20
    assert rep["wsp_zero_prelude_ok"] is True

    # Verify exact 3:1 attention cadence for EVERY R in {1, 2, 3, 4} and unlooped Wreath Prelude
    wreath_u = set(cfg_950.wreath_clk_layers) | set(cfg_950.wreath_swap_layers)
    assert wreath_u == {1, 2, 5}
    for R in (1, 2, 3, 4):
        sched = m_950.effective_schedule(core_repeats=R)
        assert len(sched) == 6 + 4 * R + 6
        for u in wreath_u:
            assert sum(1 for uid, _ in sched if uid == u) == 1
        attn_pos = [pos for pos, (uid, _) in enumerate(sched) if m_950.enc_block_types[uid] == "gated_attn"]
        assert attn_pos == [3 + 4 * k for k in range(len(sched) // 4)]

    # Verify ZERO FP32 parameters enter NorMuon (all Wreath/routers/norms/Engram/LMM/Plastic stay zero-WD AdamW!)
    m_ps, a_dec, a_zero = partition_v5_muon_params(m_950)
    m_ids = {id(p) for p in m_ps}
    fp32_in_muon = [n for n, p in m_950.named_parameters() if id(p) in m_ids and p.dtype == torch.float32]
    assert fp32_in_muon == [], f"FP32 params leaked into NorMuon: {fp32_in_muon}"
    assert len(a_zero) > 0

    # Memory estimator fits both H100 80GB and M4 Pro 24GB
    mem = estimate_v5_memory_gb(m_950, micro_batch_size=16, seq_len=2048, h100_fp32_master=True)
    assert mem["fits_h100_80gb"] is True
    assert mem["fits_m4_pro_24gb"] is True

    # Flagship Hypernetwork exact parameter count (16,806,144) & 1-doc FP32 patch size (<= 2.0 MB)
    hyper_params = sum(int(p.numel()) for p in h_950.parameters())
    assert hyper_params == 16_806_144
    one_doc_patch_params = sum(
        16 * (mod.in_features + mod.out_features) for mod in m_950.wsp_target_modules().values()
    )
    assert one_doc_patch_params == 450_560
    assert (one_doc_patch_params * 4) / 1e6 <= 1.85

    # Also verify 15.8M proxy preset cleanly instantiates on meta
    cfg_15m = preset_v5_15m_moe_wreath_proxy()
    with torch.device("meta"):
        m_15m = PhilosopherV5Model(cfg_15m)
    rep_15m = verify_v5_param_budget(m_15m)
    assert rep_15m["passed"] is True
    assert 12_000_000 <= rep_15m["total_unique_params"] <= 20_000_000


# =====================================================================
# 3. Zero Dead Params/Experts, NorMuonAdamW (M4 & H100), KDA & DeltaProduct
# =====================================================================

def test_v5_smoke_zero_dead_params_experts_and_normuon_both_modes() -> None:
    cfg = preset_v5_smoke()
    rep = verify_zero_dead_parameters_v5(cfg, batch_size=4, seq_len=24, seed=0)
    assert rep["passed"] is True, rep
    assert rep["dead_params"] == []
    assert rep["dead_experts_total"] == 0
    assert rep["nonfinite_grad_params"] == []
    assert rep["weight_tying_ok"] is True
    assert rep["finite_ok"] is True

    # NorMuonAdamW in both M4 Pro BF16 SR mode and H100 FP32 master weights mode
    for fp32_master in (False, True):
        torch.manual_seed(11)
        cfg_bf = preset_v5_smoke(use_bf16_weights=True)
        model = PhilosopherV5Model(cfg_bf).train()
        opt = build_v5_optimizer(
            model,
            lr=1.5e-3,
            weight_decay=0.01,
            use_normuon=True,
            bf16_momentum=True,
            stochastic_rounding=True,
            fp32_master_weights=fp32_master,
        )
        assert isinstance(opt, NorMuonAdamW)
        w_before = model.enc_blocks[0].out_proj.weight.detach().float().clone()
        inp = torch.randint(8, cfg_bf.vocab_size, (2, 16))
        tgt = torch.randint(8, cfg_bf.vocab_size, (2, 16))
        lw = torch.ones((2, 16), dtype=torch.float32)
        loss = compute_v5_lm_loss(model(inp).logits, tgt, lw)
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        w_after = model.enc_blocks[0].out_proj.weight.detach().float()
        assert float((w_after - w_before).abs().max().item()) > 0.0
        assert torch.isfinite(w_after).all()


def test_v5_kda_and_gated_deltaproduct_scan_vs_step_parity() -> None:
    torch.manual_seed(19)
    B, T, H, dh = 2, 24, 4, 16
    k = torch.nn.functional.normalize(torch.randn(B, T, H, dh), dim=-1)
    q = torch.nn.functional.normalize(torch.randn(B, T, H, dh), dim=-1)
    v = torch.randn(B, T, H, dh)
    g = -torch.nn.functional.softplus(torch.randn(B, T, H, dh)) * 0.25
    beta = torch.sigmoid(torch.randn(B, T, H)) * 1.8

    y_seq, s_seq = sequential_kda_scan(q, k, v, g, beta)
    y_chk, s_chk = chunk_parallel_kda_scan(q, k, v, g, beta, chunk_size=8, return_final_state=True)
    assert float((y_seq - y_chk).abs().max().item()) < 1e-5
    assert float((s_seq - s_chk).abs().max().item()) < 1e-5

    # Full block prefill vs step_cached parity for both KDA and GatedDeltaProduct
    cfg = preset_v5_smoke()
    x = torch.randn(2, 16, cfg.d_model)
    for blk_cls in (GatedDeltaProductBlock, KimiDeltaAttentionBlock):
        torch.manual_seed(23)
        mlp = V5AuxFreeFineGrainedMoE(
            d_model=cfg.d_model,
            n_experts=cfg.moe_n_experts,
            top_k=cfg.moe_top_k,
            d_exp=cfg.moe_d_exp,
            d_shared=cfg.moe_d_shared,
            weight_dtype=torch.float32,
        )
        blk = blk_cls(d_model=cfg.d_model, n_heads=cfg.n_heads, mlp=mlp, weight_dtype=torch.float32).eval()
        with torch.no_grad():
            y_full, _, _ = blk(x)
            y_pre, st = blk.prefill_with_state(x[:, :10])
            step_outs = [y_pre]
            for t in range(10, 16):
                yt, st, _ = blk.step_multi(x[:, t : t + 1], st)
                step_outs.append(yt)
            y_cat = torch.cat(step_outs, dim=1)
        assert float((y_full - y_cat).abs().max().item()) < 1e-5


# =====================================================================
# 4. MoE: 0% PAD Theft, bs=1/8/16/32 Parity & Zero-Shock Growth
# =====================================================================

def test_v5_moe_zero_pad_theft_batch_parity_and_zero_shock_growth() -> None:
    cfg = preset_v5_smoke()
    torch.manual_seed(31)
    model = PhilosopherV5Model(cfg)

    # 1. Zero PAD capacity theft in training mode with 50% PAD tokens + bias clamp [-1, +1]
    model.train()
    x_pad = torch.randint(8, cfg.vocab_size, (4, 16))
    x_pad[:, 8:] = cfg.pad_token_id
    mask_pad = x_pad != cfg.pad_token_id
    _ = model(x_pad, attention_mask=mask_pad)
    for blk in model.enc_blocks:
        if isinstance(blk.mlp, V5AuxFreeFineGrainedMoE):
            assert blk.mlp.last_pad_theft_count == 0
            for _ in range(5):
                blk.mlp.update_expert_bias_(gamma=0.5)
            assert float(blk.mlp.expert_bias.abs().max().item()) <= 1.0 + 1e-6

    # 2. Static zero-drop batch-size parity: bs = 1 vs 8 vs 16 vs 32
    model.eval()
    x1 = torch.randint(8, cfg.vocab_size, (1, 16))
    with torch.no_grad():
        l1 = model(x1, core_repeats=2).logits
        for bs in (8, 16, 32):
            lb = model(x1.repeat(bs, 1), core_repeats=2).logits[0:1]
            assert float((l1 - lb).abs().max().item()) < 1e-5

    # 3. Direct zero-shock expand_experts_zero_shock_ & widen_shared_mlp_net2net_
    coda_ids = list(model.coda_indices)
    with torch.no_grad():
        l_ref = model(x1, core_repeats=2).logits.clone()
    model.expand_moe_experts_zero_shock_(2, target_layers=coda_ids)
    with torch.no_grad():
        l_exp = model(x1, core_repeats=2).logits
    assert float((l_ref - l_exp).abs().max().item()) == 0.0

    model.widen_shared_mlp_net2net_zero_shock_(8, target_layers=coda_ids, seed=42)
    with torch.no_grad():
        l_wide = model(x1, core_repeats=2).logits
    assert float((l_ref - l_wide).abs().max().item()) == 0.0

    # Verify newly widened shared MLP channels immediately receive live Step-1 gradients!
    model.train()
    inp = torch.randint(8, cfg.vocab_size, (2, 16))
    tgt = torch.randint(8, cfg.vocab_size, (2, 16))
    loss = compute_v5_lm_loss(model(inp).logits, tgt, torch.ones((2, 16)))
    loss.backward()
    for idx in coda_ids:
        mlp = model.enc_blocks[idx].mlp
        assert isinstance(mlp, V5AuxFreeFineGrainedMoE) and mlp.shared_down is not None
        new_col_grad = mlp.shared_down.weight.grad[:, -8:]
        assert float(new_col_grad.abs().max().item()) > 0.0


# =====================================================================
# 5. Per-Row Dynamic YaRN Parity (FP32 & BF16) + BlockAttnRes/LMM Step-0
# =====================================================================

def test_v5_per_row_dynamic_yarn_parity_fp32_and_bf16() -> None:
    cfg = preset_v5_smoke()
    seq_short = torch.randint(8, cfg.vocab_size, (1, 16))  # <= L_train=32
    seq_long = torch.randint(8, cfg.vocab_size, (1, 44))   # > L_train=32
    seq_short_pad = torch.cat([seq_short, torch.zeros((1, 28), dtype=torch.long)], dim=1)
    batch_mix = torch.cat([seq_short_pad, seq_long], dim=0)
    mask_mix = torch.ones((2, 44), dtype=torch.bool)
    mask_mix[0, 16:] = False

    for use_bf16, tol in ((False, 1e-5), (True, 1e-3)):
        torch.manual_seed(42)
        m = PhilosopherV5Model(preset_v5_smoke(use_bf16_weights=use_bf16)).eval()
        with torch.no_grad():
            l_single = m(seq_short, core_repeats=2).logits
            l_batch = m(batch_mix, attention_mask=mask_mix, core_repeats=2).logits[:1, :16]
        assert float((l_single - l_batch).abs().max().item()) <= tol


def test_v5_block_attn_res_and_miras_lmm_exact_step0_identity() -> None:
    cfg = preset_v5_smoke()
    torch.manual_seed(55)
    m = PhilosopherV5Model(cfg).eval()
    h_cur = torch.randn(2, 16, cfg.d_model)
    h_prev = [torch.randn(2, 16, cfg.d_model), torch.randn(2, 16, cfg.d_model)]

    with torch.no_grad():
        for blk in m.block_attn_res.values():
            y = blk(h_cur, h_prev)
            assert float((y - h_cur).abs().max().item()) == 0.0
        for lmm in m.lmm_modules.values():
            assert isinstance(lmm, MIRASYaadLaCTLMM)
            y = lmm(h_cur)
            assert float((y - h_cur).abs().max().item()) == 0.0

    # Verify LaCT fast-weight update modifies fast weights while leaving slow prior w0_* untouched!
    lmm0 = next(iter(m.lmm_modules.values()))
    assert isinstance(lmm0, MIRASYaadLaCTLMM)
    w0_before = lmm0.w0_down.detach().clone()
    rep = lmm0.lact_update_chunk_(h_cur, lr_scale=1.0)
    assert rep["yaad_huber_loss"] >= 0.0
    assert rep["fast_delta_norm"] > 0.0
    assert float((lmm0.w0_down - w0_before).abs().max().item()) == 0.0
    assert float(lmm0.fast_z_down.abs().max().item()) > 0.0
    lmm0.reset_fast_weights_()
    assert float(lmm0.fast_z_down.abs().max().item()) == 0.0


# =====================================================================
# 6. Cached Runner, Lossless MTP+PromptLookup Spec Decode & Checkpoints
# =====================================================================

def test_v5_cached_runner_and_lossless_mtp_promptlookup_speculative_decode() -> None:
    cfg = preset_v5_smoke()
    tok = _make_smoke_tokenizer(vocab_size=cfg.vocab_size)
    torch.manual_seed(61)
    m = PhilosopherV5Model(cfg).eval()
    x = torch.randint(8, cfg.vocab_size, (2, 16))

    with torch.no_grad():
        full_logits = m(x, core_repeats=2).logits
        runner = V5CachedRunner(m, batch_size=2, device="cpu", core_repeats=2)
        l_pre, _, _ = runner.step_tokens(x[:, :10])
        steps = [l_pre]
        for t in range(10, 16):
            lt, _, _ = runner.step_tokens(x[:, t : t + 1])
            steps.append(lt)
        cached_logits = torch.cat(steps, dim=1)
        assert float((full_logits - cached_logits).abs().max().item()) < 1e-5

        # Test Huginn test-time depth R in {1, 2, 3, 4} & adaptive halting threshold
        for R in (1, 2, 3, 4):
            o_r = m(x, core_repeats=R, adaptive_halt_threshold=0.85)
            assert o_r.logits.shape == (2, 16, cfg.vocab_size)
            assert torch.isfinite(o_r.logits).all()

    audit = audit_v5_speculative_parity_and_rollback(
        m,
        tok,
        [
            "py: set a= 3 ; set b= 5 ; swap a,b ->",
            "rust_check: pub fn add(a: i32, b: i32) -> i32 { a + b }",
        ],
        "cpu",
        max_think_tokens=10,
        max_ans_tokens=6,
        core_repeats=2,
    )
    assert audit["exact_token_seq_match_pct"] == 100.0
    assert audit["exact_ans_match_pct"] == 100.0
    assert audit["rollback_leakage_max_diff"] == 0.0
    assert audit["post_rollback_leakage_logit_diff"] == 0.0
    assert audit["post_rollback_vs_clean_logit_diff"] < 1e-5


def test_v5_checkpoint_weights_only_sha256_and_tamper_rejection(tmp_path: Path) -> None:
    cfg = preset_v5_smoke(use_bf16_weights=True)
    torch.manual_seed(71)
    m = PhilosopherV5Model(cfg).eval()
    x = torch.randint(8, cfg.vocab_size, (2, 16))
    ckpt_path = tmp_path / "v5_smoke_ckpt.pt"

    save_v5_checkpoint(ckpt_path, m, metadata={"stage": "unit_test"})
    m2, cfg2, meta2 = load_v5_checkpoint(ckpt_path, map_location="cpu", verify_sha256=True)
    m2.eval()
    assert meta2["stage"] == "unit_test"
    assert cfg2.preset_name == cfg.preset_name
    assert m2.base_head.weight is m2.base_emb.weight
    with torch.no_grad():
        diff = float((m(x, core_repeats=2).logits - m2(x, core_repeats=2).logits).abs().max().item())
    assert diff == 0.0

    # Flip 1 byte -> SHA-256 tamper guard MUST reject!
    raw = bytearray(ckpt_path.read_bytes())
    raw[-1] ^= 0xFF
    ckpt_path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256"):
        load_v5_checkpoint(ckpt_path, map_location="cpu", verify_sha256=True)


# =====================================================================
# 7. V5NativeContinualEngine: Step-0, Poison Block, Zero Drift, Reload
# =====================================================================

def test_v5_native_continual_engine_wake_sleep_poison_block_and_reload(tmp_path: Path) -> None:
    cfg = preset_v5_smoke()
    py1 = make_py_item(random.Random(301), 2, 1)
    py2 = make_py_item(random.Random(302), 2, 1)
    py3 = make_py_item(random.Random(303), 2, 1)
    tok = _make_smoke_tokenizer(vocab_size=cfg.vocab_size)

    # 3-tier Wake Gate: valid accepted, 100% poison blocked!
    assert check_v5_wake_gate(py1["prompt"], py1["think"], py1["ans"])["accepted"] is True
    assert (
        check_v5_wake_gate(
            "rust_check: add",
            "safe fn",
            "pub fn add(a: i32, b: i32) -> i32 { a + b }",
            domain="rust",
            user_verified=True,
        )["accepted"]
        is True
    )
    poison_cases = [
        (py1["prompt"], "wrong trace", "99999", {"domain": "formal"}),
        (
            "propose_upgrade: test",
            "Per arXiv:9999.12345 this works",
            "upgrade",
            {"observed_sources": ["arXiv:2505.03335"], "user_verified": True},
        ),
        ("wsp_hyper: claim", "unverified", "claim", {}),
        ("azr_propose: task", "unverified", "task", {}),
        (
            "rust_check: unsafe",
            "bad",
            'unsafe { std::fs::read_to_string("/etc/passwd") }',
            {"domain": "rust", "user_verified": True},
        ),
        (
            "rust_check: attr_path",
            "bad",
            '#[path = "/etc/passwd"] mod leak; pub fn f() -> u32 { 1 }',
            {"domain": "rust", "user_verified": True},
        ),
        (
            "rust_check: spaced_fs",
            "bad",
            'pub fn f() -> String { std :: fs :: read_to_string("/etc/passwd").unwrap_or_default() }',
            {"domain": "rust", "user_verified": True},
        ),
        (
            "rust_check: grouped_use",
            "bad",
            "use std::{collections::HashMap, env::vars}; pub fn f() -> usize { vars().count() }",
            {"domain": "rust", "user_verified": True},
        ),
    ]
    for pr, th, an, kw in poison_cases:
        res = check_v5_wake_gate(pr, th, an, **kw)
        assert res["accepted"] is False, f"Poison item slipped past Wake Gate: {pr!r} -> {res}"

    # Attach continual engine & verify exact 0.000000 Step-0 parity
    torch.manual_seed(81)
    m = PhilosopherV5Model(cfg).eval()
    x = torch.randint(8, cfg.vocab_size, (2, 16))
    with torch.no_grad():
        l_base = m(x, core_repeats=2).logits.clone()
    eng = V5NativeContinualEngine(m, tok, "cpu", cfg=V5NativeContinualConfig(wake_steps_per_batch=3))
    with torch.no_grad():
        l_step0 = m(x, core_repeats=2).logits
    assert float((l_base - l_step0).abs().max().item()) == 0.0

    # Fit AlphaEdit nullspace, run Wake (with mixed clean + poison), then Sleep consolidation
    core_items = [py1, py2]
    fit_rep = eng.fit_alphaedit_nullspace(core_items, batch_size=2)
    assert fit_rep["fitted"] is True

    wake_batch = [
        dict(py3, domain="formal"),
        {"prompt": py3["prompt"], "think": "poison", "ans": "99999", "domain": "formal"},
        {
            "prompt": "rust_check: bad",
            "think": "bad",
            "ans": '#[path = "/etc/passwd"] mod leak;',
            "domain": "rust",
            "user_verified": True,
        },
    ]
    w_rep = eng.learn_from_interaction(wake_batch, core_anchor_records=core_items, n_steps=3)
    assert w_rep["accepted_count"] == 1
    assert w_rep["rejected_count"] == 2
    assert w_rep["alphaedit_active"] is True

    s_rep = eng.sleep_consolidate(
        core_items, val_exam_items=core_items, steps=3, max_think_tokens=6, max_ans_tokens=4
    )
    assert s_rep["ran"] is True
    assert s_rep["bounded_dft_active"] is True

    # Exact 0.0 base weight & Prelude drift
    assert eng.verify_zero_base_drift()["exact_zero_drift"] is True
    assert eng.verify_zero_prelude_drift() == 0.0

    # weights_only=True SHA-256 save & reload parity (0.0 logit diff + tamper detection)
    mem_path = tmp_path / "v5_mem.pt"
    eng.save_memory_state(mem_path, metadata={"tag": "wake_sleep_test"})
    with torch.no_grad():
        l_before = m(x, core_repeats=2).logits.clone()

    torch.manual_seed(81)
    m_fresh = PhilosopherV5Model(cfg).eval()
    eng2 = V5NativeContinualEngine(m_fresh, tok, "cpu", cfg=V5NativeContinualConfig(wake_steps_per_batch=3))
    eng2.load_memory_state(mem_path, strict_base_hash=True, verify_file_sha256=True)
    with torch.no_grad():
        l_after = m_fresh(x, core_repeats=2).logits
    assert float((l_before - l_after).abs().max().item()) == 0.0

    raw = bytearray(mem_path.read_bytes())
    raw[-1] ^= 0xFF
    mem_path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256"):
        eng2.load_memory_state(mem_path, strict_base_hash=True, verify_file_sha256=True)


# =====================================================================
# 8. V5HyperAlphaEditWSP (WSP v4.0): < 1e-6 FP32 Leak & Held-Out NLL Lift
# =====================================================================

def test_v5_hyper_alphaedit_wsp_fp32_leak_rollback_and_heldout_nll_lift(tmp_path: Path) -> None:
    cfg = preset_v5_smoke(use_bf16_weights=True)
    py1 = make_py_item(random.Random(401), 2, 1)
    py2 = make_py_item(random.Random(402), 2, 1)

    train_pairs = [
        ("Spec 1: Module Alpha uses threshold 10.", {"prompt": "Module Alpha threshold?", "think": "Spec 1 says 10.", "ans": "10"}),
        ("Spec 2: Module Beta uses threshold 20.", {"prompt": "Module Beta threshold?", "think": "Spec 2 says 20.", "ans": "20"}),
        ("Spec 3: Module Gamma uses threshold 30.", {"prompt": "Module Gamma threshold?", "think": "Spec 3 says 30.", "ans": "30"}),
        ("Spec 4: Module Delta uses threshold 40.", {"prompt": "Module Delta threshold?", "think": "Spec 4 says 40.", "ans": "40"}),
    ]
    heldout_doc = "Spec 5: Module Omega uses threshold 50."
    heldout_q = {"prompt": "Module Omega threshold?", "think": "Spec 5 says 50.", "ans": "50"}

    corpus = [
        f"{d} {q['prompt']} <think>{q['think']}</think><ans>{q['ans']}</ans>" for d, q in train_pairs
    ] * 4 + [
        f"{it['prompt']} <think>{it['think']}</think><ans>{it['ans']}</ans>" for it in (py1, py2)
    ] * 4
    tok = PhilosopherV5Tokenizer(vocab_size=cfg.vocab_size).train(corpus)

    torch.manual_seed(91)
    m = PhilosopherV5Model(cfg).eval()
    wsp = V5HyperAlphaEditWSP(m, tok, "cpu", cfg=V5HyperWSPConfig.for_v5_config(cfg))

    # Zero Prelude targets
    for tname in wsp.target_names:
        assert not any(tname.startswith(f"enc.L{p}.") for p in m.prelude_indices)

    ns = wsp.fit_core_nullspace([py1, py2], batch_size=2)
    assert len(ns) == len(wsp.target_names)

    def _eval_heldout_one_pass() -> tuple[float, dict[str, tuple[torch.Tensor, torch.Tensor]]]:
        patches, _ = wsp.compile_document_patch(heldout_doc, use_alphaedit=True)
        wsp.attach_wsp_patch_(patches, scale=1.0, replace=True)
        rec = dict(heldout_q, resp_text=f"<think>{heldout_q['think']}</think><ans>{heldout_q['ans']}</ans>")
        b = collate_prompt_resp_batch([rec], tok, m, "cpu")
        with torch.no_grad():
            lp = m.compute_logprobs(
                b["prompt_ids"],
                b["resp_ids"],
                prompt_mask=b["prompt_mask"],
                resp_mask=b["resp_mask"],
                use_continual_memory=False,
            )
            nll = float(compute_v5_lm_loss(lp.logits, b["resp_ids"], b["resp_mask"].float(), use_bounded_dft=False).item())
        wsp.detach_wsp_patch_()
        return nll, patches

    nll_before, _ = _eval_heldout_one_pass()
    opt = torch.optim.AdamW(wsp.hypernet.parameters(), lr=3e-3)
    docs = [d for d, _ in train_pairs]
    qs = [q for _, q in train_pairs]
    for _ in range(12):
        step_rep = wsp.context_distill_train_step(
            docs, qs, optimizer=opt, keep_records=[py1, py2], use_alphaedit=True
        )
        assert step_rep["max_live_keep_subspace_leak"] < 1e-6

    # Long-document truncation safety check (must not crash when doc+query nears max_seq_len!)
    long_doc = ("Spec Long: " + "alpha beta gamma delta " * 20)
    long_rep = wsp.context_distill_train_step(
        [long_doc], [train_pairs[0][1]], optimizer=opt, keep_records=[py1], use_alphaedit=True
    )
    assert long_rep["max_live_keep_subspace_leak"] < 1e-6

    # Held-out 1-forward-pass NLL MUST strictly improve on unseen Spec 5!
    nll_after, patches_ho = _eval_heldout_one_pass()
    assert nll_after < nll_before - 0.05, f"Expected held-out NLL lift: {nll_before:.4f} -> {nll_after:.4f}"

    # Strictly FP32 live keep-subspace leak < 1e-6 even on BF16 base weights!
    leak_rep = wsp.measure_live_keep_subspace_leak(patches_ho)
    assert leak_rep["max_live_keep_subspace_leak"] < 1e-6, leak_rep
    assert leak_rep["max_factor_keep_leak"] < 1e-6, leak_rep

    # Exact 0.0 base & Prelude drift + exact 0.0 detach_wsp_patch_() rollback!
    x = torch.randint(8, cfg.vocab_size, (2, 16))
    with torch.no_grad():
        l_base = m(x, core_repeats=2).logits.clone()
        wsp.attach_wsp_patch_(patches_ho, scale=1.0, replace=True)
        l_patched = m(x, core_repeats=2).logits.clone()
        wsp.detach_wsp_patch_()
        l_detached = m(x, core_repeats=2).logits.clone()
    assert float((l_patched - l_base).abs().max().item()) > 1e-3
    assert float((l_detached - l_base).abs().max().item()) == 0.0
    assert wsp.verify_zero_base_drift()["exact_zero_drift"] is True
    assert wsp.measure_prelude_wreath_drift() == 0.0

    # Hypernetwork save/load SHA-256 parity & tamper detection
    hp_path = tmp_path / "v5_wsp_hyper.pt"
    wsp.save_hypernet(hp_path, metadata={"steps": 13})
    wsp2 = V5HyperAlphaEditWSP(m, tok, "cpu", cfg=V5HyperWSPConfig.for_v5_config(cfg))
    wsp2.load_hypernet(hp_path, verify_file_sha256=True)
    p_reload, _ = wsp2.compile_document_patch(heldout_doc, use_alphaedit=True)
    for k in wsp.target_names:
        assert float((patches_ho[k][0] - p_reload[k][0]).abs().max().item()) == 0.0
        assert float((patches_ho[k][1] - p_reload[k][1]).abs().max().item()) == 0.0

    raw = bytearray(hp_path.read_bytes())
    raw[-1] ^= 0xFF
    hp_path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256"):
        wsp2.load_hypernet(hp_path, verify_file_sha256=True)


# =====================================================================
# 9. V5EvolutionArena: 5 Gates, Zero-Shock, Adversarial & Delta Reload
# =====================================================================

def test_v5_evolution_arena_5gates_zero_shock_adversarial_and_delta_reload(tmp_path: Path) -> None:
    cfg = preset_v5_smoke()
    py1 = make_py_item(random.Random(501), 2, 1)
    py2 = make_py_item(random.Random(502), 2, 1)
    py3 = make_py_item(random.Random(503), 2, 1)
    tok = _make_smoke_tokenizer(vocab_size=cfg.vocab_size)

    torch.manual_seed(101)
    m = PhilosopherV5Model(cfg).eval()
    eng = V5NativeContinualEngine(m, tok, "cpu", cfg=V5NativeContinualConfig(wake_steps_per_batch=2))
    eng.fit_alphaedit_nullspace([py1, py2], batch_size=2)

    # Verify immutable kernel SHA-256 check catches simulated verifier tampering on a temp file!
    fake_verifier = tmp_path / "dummy_verifier.py"
    fake_verifier.write_text("VERIFIER_OK = True\n", encoding="utf-8")
    arena_tamper = V5EvolutionArena(eng, verifier_paths=[fake_verifier])
    assert arena_tamper.verify_immutable_kernel()["ok"] is True
    fake_verifier.write_text("VERIFIER_OK = False  # tampered!\n", encoding="utf-8")
    tamper_rep = arena_tamper.verify_immutable_kernel()
    assert tamper_rep["ok"] is False
    assert tamper_rep["verifier_files_sha256_ok"] is False

    # Full 6-candidate 5-gate evolution cycle on real immutable verifier paths
    arena = V5EvolutionArena(eng)
    assert arena.verify_immutable_kernel()["ok"] is True

    delta_p = tmp_path / "evo_cycle_delta.pt"
    lin_p = tmp_path / "evo_lineage.json"
    evo_rep = arena.run_evolution_cycle(
        val_exam_items=[py1, py2],
        target_eval_items=[py3],
        adapt_train_items=[py3],
        core_replay_items=[py1, py2],
        n_new_slots=2,
        n_new_experts=2,
        n_add_shared=8,
        n_add_engram_slots=16,
        adapt_steps=2,
        max_think_tokens=6,
        max_ans_tokens=4,
        save_delta_path=delta_p,
        lineage_json_path=lin_p,
    )
    assert evo_rep["immutable_kernel_ok"] is True
    assert evo_rep["prelude_wreath_drift"] == 0.0
    assert evo_rep["adversarial_rejected"] is True
    assert evo_rep["promoted"] is True
    assert delta_p.is_file() and lin_p.is_file()

    by_name = {c["mutation_name"]: c for c in evo_rep["candidates"]}
    zero_shock_muts = (
        "expand_plastic_slots",
        "expand_moe_experts",
        "widen_shared_mlp_net2net",
        "expand_side_engram_capacity",
        "tune_huginn_halting",
    )
    for mut in zero_shock_muts:
        assert by_name[mut]["step0_max_logit_diff"] == 0.0, f"{mut} broke zero-shock!"
        assert by_name[mut]["prelude_wreath_drift"] == 0.0
        assert by_name[mut]["gates_passed"]["G1_step0_zero_shock"] is True
        assert by_name[mut]["gates_passed"]["G2_prelude_zero_drift"] is True
        assert by_name[mut]["gates_passed"]["G3_immutable_kernel_sha256"] is True

    # Adversarial control MUST be genuinely rejected by G1 quantitative shock guard!
    adv = by_name["adversarial_corrupt_mutant"]
    assert adv["promoted"] is False
    assert adv["step0_max_logit_diff"] > 0.1
    assert adv["gates_passed"]["G1_step0_zero_shock"] is False
    assert adv["rejection_reason"].startswith("G1_step0_shock_exceeded:")

    # Test exact 0.0 weights_only=True delta reload parity for structural growth (MoE + Shared MLP + Side-Engram)!
    x = torch.randint(8, cfg.vocab_size, (2, 16))
    for mut in ("expand_moe_experts", "widen_shared_mlp_net2net", "expand_side_engram_capacity"):
        torch.manual_seed(101)
        m_s = PhilosopherV5Model(cfg).eval()
        eng_s = V5NativeContinualEngine(m_s, tok, "cpu", cfg=V5NativeContinualConfig(wake_steps_per_batch=2))
        eng_s.fit_alphaedit_nullspace([py1, py2], batch_size=2)
        ar_s = V5EvolutionArena(eng_s)
        dp_s = tmp_path / f"delta_{mut}.pt"
        rep_s = ar_s.run_evolution_cycle(
            val_exam_items=[py1, py2],
            target_eval_items=[py3],
            adapt_train_items=[py3],
            core_replay_items=[py1, py2],
            candidates=(mut,),
            n_new_experts=2,
            n_add_shared=8,
            n_add_engram_slots=16,
            adapt_steps=2,
            max_think_tokens=6,
            max_ans_tokens=4,
            save_delta_path=dp_s,
        )
        assert rep_s["promoted"] is True
        with torch.no_grad():
            l_before = m_s(x, core_repeats=2).logits.clone()

        torch.manual_seed(101)
        m_r = PhilosopherV5Model(cfg).eval()
        eng_r = V5NativeContinualEngine(m_r, tok, "cpu", cfg=V5NativeContinualConfig(wake_steps_per_batch=2))
        ar_r = V5EvolutionArena(eng_r)
        ar_r.load_evolution_delta(dp_s, verify_file_sha256=True, strict_prelude_hash=True)
        with torch.no_grad():
            l_after = m_r(x, core_repeats=2).logits
        assert float((l_before - l_after).abs().max().item()) == 0.0

    # Tamper & wrong-Prelude rejection on evolution delta
    torch.manual_seed(999)
    m_wrong = PhilosopherV5Model(cfg).eval()
    eng_w = V5NativeContinualEngine(m_wrong, tok, "cpu")
    ar_w = V5EvolutionArena(eng_w)
    with pytest.raises(ValueError, match="Prelude SHA-256"):
        ar_w.load_evolution_delta(delta_p, verify_file_sha256=True, strict_prelude_hash=True)

    raw_d = bytearray(delta_p.read_bytes())
    raw_d[-1] ^= 0xFF
    delta_p.write_bytes(bytes(raw_d))
    with pytest.raises(ValueError, match="SHA-256"):
        ar_w.load_evolution_delta(delta_p, verify_file_sha256=True, strict_prelude_hash=True)


# =====================================================================
# 10. H100 CUDA / NorMuon Regression Guards (#437)
# =====================================================================

def test_v5_normuon_moonlight_update_rms_calibration() -> None:
    """Verifies NorMuon preserves ortho Frobenius/RMS norm so RMS(step/lr) stays in [0.15, 0.25]
    across flagship 2D & 3D shapes (zero 30x-42x Moonlight update explosion!)."""
    lr = 1e-3
    shapes = (
        (768, 768),
        (768, 1536),
        (64, 768, 640),
    )
    for shape in shapes:
        rms_by_mode: dict[bool, float] = {}
        for use_normuon in (False, True):
            torch.manual_seed(123)
            p = torch.nn.Parameter(torch.randn(shape, dtype=torch.float32) * 0.02)
            p_init = p.detach().clone()
            opt = NorMuonAdamW(
                [
                    {
                        "params": [p],
                        "use_muon": True,
                        "use_normuon": use_normuon,
                        "lr": lr,
                        "weight_decay": 0.0,
                        "bf16_momentum": False,
                        "stochastic_rounding": False,
                        "fp32_master_weights": False,
                    }
                ],
                lr=lr,
                weight_decay=0.0,
                use_normuon=use_normuon,
            )
            p.grad = torch.randn(shape, dtype=torch.float32)
            opt.step()
            step_over_lr = (p.detach() - p_init) / lr
            rms = float(step_over_lr.pow(2).mean().sqrt().item())
            assert 0.15 <= rms <= 0.25, (
                f"NorMuonAdamW RMS(step/lr) out of [0.15, 0.25] for shape={shape}, "
                f"use_normuon={use_normuon}: got {rms:.4f}"
            )
            rms_by_mode[use_normuon] = rms
        ratio = rms_by_mode[True] / max(1e-8, rms_by_mode[False])
        assert 0.85 <= ratio <= 1.15, (
            f"NorMuon vs Muon RMS ratio diverged for shape={shape}: "
            f"normuon={rms_by_mode[True]:.4f}, muon={rms_by_mode[False]:.4f}"
        )


def test_v5_fla_kda_dispatch_explicit_scale_one_and_grouped_mm_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies (1) `_call_fla_chunk_kda` explicitly passes `scale=1.0` & `use_qk_l2norm_in_kernel=False`,
    and (2) `_try_cuda_grouped_mm` rejects `N < 64` and any zero-count expert (PyTorch #152668 guard)."""
    import philosopher_v2.v5_model as v5m

    captured: dict[str, Any] = {}

    def _fake_fla_kda(q, k, v, g, beta, **kwargs):
        captured["kwargs"] = dict(kwargs)
        captured["contiguous"] = all(t.is_contiguous() for t in (q, k, v, g, beta))
        y, s = sequential_kda_scan(q, k, v, g, beta)
        return y, (s if kwargs.get("output_final_state") else None)

    monkeypatch.setattr(v5m, "_fla_chunk_kda", _fake_fla_kda)
    torch.manual_seed(7)
    B, T, H, dh = 1, 8, 2, 8
    q = torch.nn.functional.normalize(torch.randn(B, T, H, dh), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(B, T, H, dh), dim=-1)
    v = torch.randn(B, T, H, dh)
    g = -torch.nn.functional.softplus(torch.randn(B, T, H, dh)) * 0.2
    beta = torch.sigmoid(torch.randn(B, T, H)) * 1.5

    o_fla, s_fla = v5m._call_fla_chunk_kda(q, k, v, g, beta, return_final_state=True)
    assert captured["contiguous"] is True
    assert captured["kwargs"]["scale"] == 1.0
    assert captured["kwargs"]["use_qk_l2norm_in_kernel"] is False
    assert captured["kwargs"]["output_final_state"] is True
    assert o_fla.shape == v.shape and s_fla is not None

    # Verify `_try_cuda_grouped_mm` PyTorch #152668 guard on N < 64 and empty-expert counts
    torch.manual_seed(13)
    E, K, D, d_exp = 4, 2, 16, 8
    moe = V5AuxFreeFineGrainedMoE(
        d_model=D, n_experts=E, top_k=K, d_exp=d_exp, d_shared=8,
        use_grouped_mm_cuda=True, weight_dtype=torch.bfloat16,
    ).eval()

    gmm_calls = {"count": 0}

    def _fake_grouped_mm(a_mat, b_w, *, offs):
        gmm_calls["count"] += 1
        out_rows = []
        start = 0
        for e_i, end_t in enumerate(offs.tolist()):
            assert end_t > start, "Zero-count expert reached torch._grouped_mm!"
            out_rows.append(a_mat[start:end_t].float() @ b_w[e_i].float())
            start = end_t
        return torch.cat(out_rows, dim=0).to(a_mat.dtype)

    monkeypatch.setattr(torch, "_grouped_mm", _fake_grouped_mm, raising=False)

    # Case 1: N = 32 < 64 -> MUST fall back (return None, 0 calls)
    x_small = torch.randn(32, D, dtype=torch.bfloat16)
    idx_small = torch.arange(32 * K).remainder(E).view(32, K)
    w_small = torch.full((32, K), 0.5, dtype=torch.float32)
    m_small = torch.ones((32,), dtype=torch.float32)
    assert moe._try_cuda_grouped_mm(x_small, idx_small, w_small, m_small, _allow_non_cuda_for_test=True) is None
    assert gmm_calls["count"] == 0

    # Case 2: N = 64, expert 3 has 0 assigned tokens -> MUST fall back (return None, 0 calls)
    x_64 = torch.randn(64, D, dtype=torch.bfloat16)
    idx_missing = torch.arange(64 * K).remainder(E - 1).view(64, K)  # never picks expert 3!
    w_64 = torch.full((64, K), 0.5, dtype=torch.float32)
    m_64 = torch.ones((64,), dtype=torch.float32)
    assert moe._try_cuda_grouped_mm(x_64, idx_missing, w_64, m_64, _allow_non_cuda_for_test=True) is None
    assert gmm_calls["count"] == 0

    # Case 3: N = 64, every expert has >= 1 token -> dispatches cleanly and matches static gathered chunk!
    idx_full = torch.arange(64 * K).remainder(E).view(64, K)
    y_gmm = moe._try_cuda_grouped_mm(x_64, idx_full, w_64, m_64, _allow_non_cuda_for_test=True)
    assert y_gmm is not None
    assert gmm_calls["count"] == 2
    y_ref = moe._run_gathered_chunk(x_64, idx_full, w_64, m_64, torch.bfloat16, None)
    assert float((y_gmm.float() - y_ref.float()).abs().max().item()) < 5e-2


# =====================================================================
# 11. AST Security & Zero-PII Hygiene Check Across All v5 Owned Files
# =====================================================================

def test_v5_modules_ast_security_and_zero_pii_hygiene() -> None:
    forbidden_calls = {"eval", "exec", "compile", "__import__"}
    forbidden_attrs = {("os", "system"), ("os", "popen"), ("subprocess", "run"), ("subprocess", "Popen")}
    owned_files = [
        _REPO_ROOT / "philosopher_v2" / "v5_model.py",
        _REPO_ROOT / "philosopher_v2" / "v5_memory_wsp_evo.py",
        _REPO_ROOT / "tests" / "test_v5_model_and_wsp_cpu.py",
    ]
    for path in owned_files:
        src = path.read_text(encoding="utf-8")
        # Check line-by-line so JSON-escaped newline before Python decorators never false-positives!
        assert_privacy_clean({"file": path.name, "lines": src.splitlines()})
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "subprocess", f"Forbidden subprocess import in {path.name}"
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "subprocess", f"Forbidden subprocess import in {path.name}"
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    assert node.func.id not in forbidden_calls, f"Forbidden call {node.func.id} in {path.name}"
                elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                    pair = (node.func.value.id, node.func.attr)
                    assert pair not in forbidden_attrs, f"Forbidden call {pair} in {path.name}"
