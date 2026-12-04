"""Adversarial Curated Corpora & Exp4c v1-vs-v2 Regression Suite (CPU-only, zero hardcoded paths)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from exp4_rsi_showdown import build_preset_config, resolve_tokenizer_for_checkpoint
from exp4c_v1_vs_v2_curated_rsi import (
    V1BrainExternalAdapter,
    _apply_safe_loop_override,
    train_v1_better_rsi_curated,
    train_v1_fixed_data_control,
    train_v2_curated_fixed_control,
    train_v2_curated_rsi,
)
from philosopher_v2.checkpoint import assert_privacy_clean, save_checkpoint
from philosopher_v2.curated_data import (
    CURATED_ENV_VAR,
    audit_curated_zero_leakage,
    deduplicate_ai_think_exam,
    load_curated_splits,
    make_synthetic_curated_smoke_bundle,
    resolve_curated_dir,
    tokenizer_agnostic_concept_overlap,
)
from philosopher_v2.models import PhilosopherV2Model
from philosopher_v2.ood_benchmarks import build_val_exam_v2, load_fixed_exam_v1
from philosopher_v2.tokenizers import PhilosopherV2Tokenizer


_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_curated_loader_zero_leakage_filtering_cluster_split_and_privacy(tmp_path: Path) -> None:
    fx = load_fixed_exam_v1(str(_REPO_ROOT))
    assert len(fx["ai_think"]) == 80
    u38 = deduplicate_ai_think_exam(fx["ai_think"])
    assert len(u38) == 38

    # Construct synthetic external curated dir with intentional exact leaks, near-dup leaks,
    # internal duplicates, and clean multi-cluster samples.
    exam_p0 = fx["ai_think"][0]["prompt"]
    exam_near = exam_p0 + " extra"
    ai_rows = [
        {"prompt": exam_p0, "think": "exact leak", "ans": "x", "domain": "ai_think"},
        {"prompt": exam_near, "think": "near leak", "ans": "x", "domain": "ai_think"},
        {"prompt": "think: Unique alpha concept one about wreath orbit stability ->", "think": "orbit stability", "ans": "ok", "domain": "ai_think"},
        {"prompt": "think: Unique alpha concept one about wreath orbit stability ->", "think": "internal dup", "ans": "ok", "domain": "ai_think"},
    ]
    for i in range(18):
        ai_rows.append(
            {
                "prompt": f"think: Distinct topic_{i} analyzing gradient_{i} variance_{i} schedule_{i} token_{i} ->",
                "think": f"topic_{i} gradient_{i} variance_{i}",
                "ans": f"ans_{i}",
                "domain": "ai_think",
            }
        )

    ver_rows = [
        {"prompt": fx["1"][0]["prompt"], "think": "leak", "ans": fx["1"][0]["ans"], "domain": "ai_verifiable"},
    ]
    for i in range(16):
        ver_rows.append(
            {
                "prompt": f"reason: Independent constraint_{i} budget_{i} latency_{i} node_{i} graph_{i} ->",
                "think": f"check constraint_{i}",
                "ans": json.dumps({"idx": i}),
                "domain": "ai_verifiable",
            }
        )

    (tmp_path / "ai_reasoning_think.jsonl").write_text("\n".join(json.dumps(r) for r in ai_rows) + "\n", encoding="utf-8")
    (tmp_path / "verifiable_frontier.jsonl").write_text("\n".join(json.dumps(r) for r in ver_rows) + "\n", encoding="utf-8")

    bundle = load_curated_splits(tmp_path, repo_root=str(_REPO_ROOT), n_test_ai=4, n_test_verifiable=4)
    assert bundle is not None
    assert bundle.stats["ai_reasoning_think"]["filtered_exact_exam"] >= 1
    assert bundle.stats["ai_reasoning_think"]["filtered_near_exam"] >= 1
    assert bundle.stats["ai_reasoning_think"]["filtered_internal_dup"] >= 1
    assert bundle.stats["verifiable_frontier"]["filtered_exact_exam"] >= 1

    # Stats must contain ZERO filesystem paths (privacy guard)
    assert_privacy_clean(bundle.stats)
    assert str(tmp_path) not in json.dumps(bundle.stats)

    audit = audit_curated_zero_leakage(bundle, repo_root=str(_REPO_ROOT))
    assert audit["clean"] is True
    assert audit["train_vs_exam_exact"] == 0 and audit["train_vs_exam_near"] == 0
    assert audit["test_vs_exam_exact"] == 0 and audit["test_vs_exam_near"] == 0
    assert audit["train_vs_test_exact"] == 0 and audit["train_vs_test_near"] == 0

    # Tokenizer-agnostic concept overlap invariants
    ov_perf = tokenizer_agnostic_concept_overlap("recursive weight sharing stabilizes depth", "recursive weight sharing stabilizes depth")
    ov_zero = tokenizer_agnostic_concept_overlap("completely unrelated tokens", "recursive weight sharing stabilizes depth")
    assert ov_perf["f1_pct"] == pytest.approx(100.0)
    assert ov_zero["f1_pct"] == pytest.approx(0.0)

    # Missing dir raises when required=True and returns None when required=False
    missing = tmp_path / "nonexistent_dir"
    assert resolve_curated_dir(missing, required=False) is None
    with pytest.raises(FileNotFoundError):
        resolve_curated_dir(missing, required=True)

    # If user exported PHILOSOPHER_CURATED_DIR in env, independently assert zero leakage on real external corpora too
    if os.environ.get(CURATED_ENV_VAR, "").strip():
        real_bundle = load_curated_splits(None, repo_root=str(_REPO_ROOT), required=False)
        if real_bundle is not None:
            real_audit = audit_curated_zero_leakage(real_bundle, repo_root=str(_REPO_ROOT))
            assert real_audit["clean"] is True
            assert_privacy_clean(real_bundle.stats)


def test_exp4c_looped_presets_safe_override_and_checkpoint_tokenizer_matching(tmp_path: Path) -> None:
    tok = PhilosopherV2Tokenizer(mode="superbpe_op_atomic")
    sample_texts = [
        "py: set a= 2 ; set b= 5 ; set c= 1 ; set clk= 4 ; if clk even then swap a,b -> <think> clk=4 even a=5 b=2 c=1 </think> <ans> 5,2,1,4 </ans>",
        "story: set Ava= 1 , set Ben= 2 , set Zoe= 3 , set dial= 4. tick dial +1. query -> <think> dial=5 Ava=1 Ben=2 Zoe=3 </think> <ans> 1,2,3,5 </ans>",
    ] * 6
    tok.train(sample_texts, vocab_size=384)

    # Regression #1: exp1-matched looped presets + safe override NEVER drop attention out of range!
    for preset_name, exp_unique, exp_layers in (
        ("ar_1_5m_looped_2x4", 2, 8),
        ("ar_1_5m_looped_2x6", 2, 12),
        ("ar_1_5m_wreath_looped_3x2", 3, 6),
    ):
        cfg = build_preset_config(preset_name, tok, smoke=False)
        assert cfg.n_unique_blocks == exp_unique and cfg.n_layers == exp_layers
        m = PhilosopherV2Model(cfg)
        assert "attn" in m.enc_block_types, f"{preset_name} missing attn block: {m.enc_block_types}"
        assert 1_100_000 <= m.count_parameters() <= 2_100_000

    base_ar = build_preset_config("ar_1_5m", tok, smoke=False)
    ov_cfg = _apply_safe_loop_override(base_ar, n_unique_blocks=2, loop_repeats=4)
    assert ov_cfg.n_unique_blocks == 2 and ov_cfg.n_layers == 8
    assert all(0 <= idx < 2 for idx in ov_cfg.attn_layers)
    assert all(0 <= idx < 2 for idx in ov_cfg.wreath_clk_layers)
    assert all(0 <= idx < 2 for idx in ov_cfg.wreath_swap_layers)
    ov_m = PhilosopherV2Model(ov_cfg)
    assert "attn" in ov_m.enc_block_types

    # Regression #2: resolve_tokenizer_for_checkpoint auto-discovers checkpoint's exact saved tokenizer
    ckpt_dir = tmp_path / "phase1_ckpt"
    ckpt_dir.mkdir()
    saved_tok_p = ckpt_dir / "v2_tokenizer_superbpe_op_atomic.json"
    tok.save(saved_tok_p)
    smoke_cfg = build_preset_config("ar_1_5m", tok, smoke=True)
    smoke_m = PhilosopherV2Model(smoke_cfg)
    ckpt_p = ckpt_dir / "seed42.pt"
    save_checkpoint(ckpt_p, smoke_m, smoke_cfg, metadata={"seed": 42, "tokenizer_path": str(saved_tok_p)})

    fallback_p = tmp_path / "other" / "fresh_tok.json"
    resolved = resolve_tokenizer_for_checkpoint(ckpt_p, "", "superbpe_op_atomic", fallback_p, [])
    assert resolved.vocab_size == tok.vocab_size
    assert not fallback_p.exists(), "Should have reused checkpoint's tokenizer rather than training a fresh one!"


def test_exp4c_atomic_v1_adapter_and_strict_4arm_step_and_curated_exposure_parity() -> None:
    dev = torch.device("cpu")
    curated = make_synthetic_curated_smoke_bundle(seed=42)
    val_v2 = build_val_exam_v2(n_per_level=4, repo_root=str(_REPO_ROOT))
    boot = val_v2["1"][:4] + val_v2["2"][:4]

    # Regression #4a: V1BrainExternalAdapter atomic snapshot restores BOTH weights AND flags together
    adapter = V1BrainExternalAdapter(dev, snap_clk=False, snap_swap=False)
    snap = adapter.snapshot_atomic()
    with torch.no_grad():
        for p in adapter.brain.parameters():
            p.add_(0.25)
    adapter.flags["snap_clk"] = True
    adapter.flags["snap_swap"] = True
    adapter.restore_atomic(snap)
    assert adapter.flags["snap_clk"] is False and adapter.flags["snap_swap"] is False
    for k, prev in snap["state_dict"].items():
        assert torch.equal(prev, adapter.brain.state_dict()[k].cpu())

    # Regression #4b: Exact deterministic total_grad_steps AND curated_grad_steps across ALL 4 trained arms
    _, info_v1_fix = train_v1_fixed_data_control(
        adapter, boot, curated, seed=42, n_sessions=2, steps_per_session=5, batch_size=2, lr=1e-4, curated_step_frac=0.40
    )
    _, info_v1_rsi = train_v1_better_rsi_curated(
        adapter, boot, curated, val_v2, seed=42, n_sessions=2, steps_per_session=5,
        n_challenges=4, k_rollouts=2, batch_size=2, lr=1e-4, curated_step_frac=0.40,
    )

    tok = PhilosopherV2Tokenizer(mode="superbpe_op_atomic").train(
        [r["prompt"] + " " + r["think"] + " " + r["ans"] for r in boot + curated.all_train], vocab_size=384
    )
    v2_cfg = build_preset_config("ar_1_5m", tok, smoke=True)
    v2_start = PhilosopherV2Model(v2_cfg).to(dev)

    _, info_v2_fix = train_v2_curated_fixed_control(
        v2_start, tok, boot, curated, seed=42, n_sessions=2, steps_per_session=5,
        batch_size=2, lr=5e-4, optimizer_name="muon", curated_step_frac=0.40,
    )
    _, info_v2_rsi = train_v2_curated_rsi(
        v2_start, tok, boot, curated, val_v2, seed=42, n_sessions=2, steps_per_session=5,
        n_challenges=4, k_rollouts=2, batch_size=2, lr=5e-4, optimizer_name="muon",
        v2_rsi_alg="A3_grpo_rloo", curated_step_frac=0.40, max_think_tokens=8, max_ans_tokens=6,
    )

    # All 4 trained arms MUST match bit-for-bit on total_grad_steps=10 and curated_grad_steps=4!
    for name, info in (
        ("v1_fixed", info_v1_fix),
        ("v1_rsi", info_v1_rsi),
        ("v2_fixed", info_v2_fix),
        ("v2_rsi", info_v2_rsi),
    ):
        assert info["total_grad_steps"] == 10, f"{name} total_grad_steps={info['total_grad_steps']}"
        assert info["curated_grad_steps"] == 4, f"{name} curated_grad_steps={info['curated_grad_steps']}"
