"""Strictly CPU-only verification tests for 10M-50M scaling presets and Exp6 harness.

Covers:
  1. Exact unique parameter counts, weight tying, zero unaccounted params, and
     Muon/AdamW partitioning across all 7 presets in ``philosopher_v2/scale_presets.py``.
  2. Memory model sanity & Bug-#3 regression (``static_train_pure_bf16_gb`` respects
     ``optimizer='adamw'`` vs ``optimizer='muon'``).
  3. Full-scale CPU zero-dead-parameter gradient audit across all flagship presets
     (1.5M, 12M Dense, 12M Looped 2x4, 12M Wreath CRT, 25M BF16, 50M BF16).
  4. Strict autoregressive causality (zero future leakage), real past token mixing,
     and CRT-clock lock-metric readout on ``ar_12m_wreath_crt``.
  5. Exp6 regressions (Bugs #1-#2: ``max_seq_len=1024`` curated pretokenization/replay,
     eval token caps ``m_th>=28``, ``cur_ai_th>=224``, ``cur_ver_th>=256``, ``cur_ver_an>=84``,
     zero contradictory-abstain val/test overlap) + fast CPU end-to-end smoke of Part 6B
     (step parity, zero backbone drift, privacy-clean JSON/sidecars, ``weights_only=True`` reload).
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from philosopher_v2.checkpoint import assert_privacy_clean, load_model_from_checkpoint
from philosopher_v2.models import PhilosopherV2Model
from philosopher_v2.ood_benchmarks import build_adversarial_stress_v2, normalize_prompt
from philosopher_v2.scale_presets import (
    ALL_SCALE_PRESETS,
    FLAGSHIP_SCALE_PRESETS,
    build_scale_config,
    estimate_memory_gb,
    measure_param_counts,
    recommended_lr_for_preset,
    verify_zero_dead_parameters,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_all_scale_presets_exact_params_tying_and_muon_partition() -> None:
    expected_ranges = {
        "ar_1_5m_deltanet": (1_450_000, 1_550_000),
        "ar_12m_deltanet": (11_940_000, 12_060_000),
        "ar_12m_looped": (11_940_000, 12_060_000),
        "ar_12m_looped_3x4": (11_940_000, 12_060_000),
        "ar_12m_wreath_crt": (11_940_000, 12_060_000),
        "ar_25m_deltanet": (24_500_000, 25_500_000),
        "ar_50m_deltanet": (49_000_000, 50_500_000),
    }
    assert set(ALL_SCALE_PRESETS) == set(expected_ranges.keys())

    for name in ALL_SCALE_PRESETS:
        cfg = build_scale_config(name, vocab_size=1024)
        assert cfg.arch_type == "ar"
        assert cfg.max_seq_len == 1024
        assert cfg.tie_embeddings is True
        assert cfg.enable_probes is True
        assert cfg.enable_confidence_head is True
        assert cfg.conf_detach_backbone is True
        if "25m" in name or "50m" in name:
            assert cfg.precision == "bf16"
        else:
            assert cfg.precision == "fp32"
        assert recommended_lr_for_preset(name) > 0.0

        model = PhilosopherV2Model(cfg)
        info = measure_param_counts(model)
        lo, hi = expected_ranges[name]
        assert lo <= info["total_unique_params"] <= hi, (
            f"{name}: {info['total_unique_params']} outside [{lo}, {hi}]"
        )
        assert info["weight_tying_verified"] is True
        assert info["other_params"] == 0
        assert info["muon_2d_params"] + info["adamw_other_params"] == info["trainable_unique_params"]
        assert info["muon_2d_params"] > 0 and info["adamw_other_params"] > 0
        del model


def test_memory_estimator_muon_vs_adamw_and_24gb_headroom() -> None:
    for name, bs in (
        ("ar_12m_deltanet", 32),
        ("ar_25m_deltanet", 24),
        ("ar_50m_deltanet", 16),
    ):
        cfg = build_scale_config(name, vocab_size=1024)
        m_muon = estimate_memory_gb(cfg, batch_size=bs, seq_len=192, optimizer="muon")
        m_adam = estimate_memory_gb(cfg, batch_size=bs, seq_len=192, optimizer="adamw")

        for d in (m_muon, m_adam):
            for k, v in d.items():
                if isinstance(v, float):
                    assert math.isfinite(v) and v >= 0.0, f"Invalid {k}={v} on {name}"

        # Regression for Bug #3: AdamW stores 2 moments on 2D matrices vs Muon's 1 momentum buffer
        assert m_adam["static_train_fp32_gb"] > m_muon["static_train_fp32_gb"]
        assert m_adam["static_train_pure_bf16_gb"] > m_muon["static_train_pure_bf16_gb"]
        assert m_muon["static_train_bf16_mixed_gb"] < m_muon["static_train_fp32_gb"]
        assert m_muon["fits_m4_pro_24gb_bf16_mixed"] is True


def test_flagship_presets_zero_dead_params_cpu() -> None:
    for name in ("ar_1_5m_deltanet", *FLAGSHIP_SCALE_PRESETS):
        cfg = build_scale_config(name, vocab_size=1024)
        audit = verify_zero_dead_parameters(cfg, batch_size=2, seq_len=16, seed=0)
        assert audit["passed"] is True, f"{name} failed zero-dead-param audit: {audit}"
        assert audit["dead_backbone_params"] == []
        assert audit["dead_all_params"] == []
        assert audit["nonfinite_grad_params"] == []
        assert audit["weight_tying_ok"] is True
        assert audit["finite_ok"] is True


def test_scale_presets_strict_causality_token_mixing_and_crt_lock_readout() -> None:
    import exp6_scale_10m_50m as exp6

    torch.manual_seed(0)
    for name in ("ar_12m_deltanet", "ar_12m_looped", "ar_12m_wreath_crt", "ar_25m_deltanet"):
        cfg = build_scale_config(name, vocab_size=512, smoke=True)
        model = PhilosopherV2Model(cfg).eval()
        x = torch.randint(8, 200, (1, 16))
        with torch.no_grad():
            y_base = model(x).logits[0, 5].clone()
            x_fut = x.clone()
            x_fut[0, 6:] = (x_fut[0, 6:] + 13) % 180 + 8
            y_fut = model(x_fut).logits[0, 5].clone()
            x_past = x.clone()
            x_past[0, 2] = (x_past[0, 2] + 7) % 180 + 8
            y_past = model(x_past).logits[0, 5].clone()

        assert float((y_base - y_fut).abs().max().item()) == 0.0, f"{name} leaked future tokens!"
        assert float((y_base - y_past).abs().max().item()) > 1e-4, f"{name} failed past token mixing!"

        if name == "ar_12m_wreath_crt":
            fake_pretok = [
                {
                    "seq_b": x[0].tolist(),
                    "seq_m": None,
                    "w": [1.0] * 16,
                    "tp": [],
                    "ts": [],
                    "n_tokens": 16,
                    "n_bytes": 16,
                }
            ]
            lm = exp6.measure_wreath_lock_metrics(model, fake_pretok, "cpu", n_samples=1)
            assert lm["crt_valley_mean"] is not None
            assert lm["swap_neg_mean"] is not None
            assert isinstance(lm["snap_clk_ready"], bool)
            assert isinstance(lm["snap_box_ready"], bool)


def test_exp6_curated_caps_disjoint_adv_and_cpu_smoke_end_to_end(tmp_path: Path) -> None:
    # 1. Regression checks for Bugs #1 & #2 in exp6_scale_10m_50m.py
    src = (REPO_ROOT / "exp6_scale_10m_50m.py").read_text(encoding="utf-8")
    assert "max_seq_len=1024" in src, "Curated pretokenize/collate must use max_seq_len=1024 (zero <ans> loss)"
    assert re.search(r"m_th\s*=\s*10\s+if\s+smoke\s+else\s+28", src), "Part 6A m_th must be 28 for ood_4op"
    assert re.search(r"cur_ai_th\s*=\s*\d+\s+if\s+smoke\s+else\s+256", src), "cur_ai_th must be >=256"
    assert re.search(r"cur_ver_th\s*=\s*\d+\s+if\s+smoke\s+else\s+288", src), "cur_ver_th must be >=288"
    assert re.search(r"cur_ver_an\s*=\s*\d+\s+if\s+smoke\s+else\s+84", src), "cur_ver_an must be >=84"

    # 2. Zero overlap between Part 6B val_adv_cal (seed=8889) and test adv_suite (seed=20263)
    val_adv = build_adversarial_stress_v2(seed=8889, n_per_probe=30, trace_tier="tier1")[
        "contradictory_abstain"
    ]
    test_adv = build_adversarial_stress_v2(seed=20263, n_per_probe=60, trace_tier="tier1")[
        "contradictory_abstain"
    ]
    assert not (
        {normalize_prompt(it["prompt"]) for it in val_adv}
        & {normalize_prompt(it["prompt"]) for it in test_adv}
    )

    # 3. End-to-end CPU smoke of Part 6B (2 arms) into gitignored tmp_path
    ckpt_dir = tmp_path / "exp6_smoke_ckpts"
    out_json = tmp_path / "exp6_smoke_out.json"
    # Use a repo-relative ckpt_dir under checkpoints_v2/ so privacy check sees relative paths only
    rel_ckpt = f"checkpoints_v2/_pytest_exp6_tmp_{tmp_path.name}"
    abs_ckpt = REPO_ROOT / rel_ckpt
    try:
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "exp6_scale_10m_50m.py"),
                "--smoke",
                "--device",
                "cpu",
                "--part",
                "rsi",
                "--rsi-arms",
                "C0_fixed_data,A2_goldilocks_sft",
                "--ckpt-dir",
                rel_ckpt,
                "--out",
                str(out_json),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert proc.returncode == 0, f"exp6 smoke failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

        data = json.loads(out_json.read_text(encoding="utf-8"))
        assert_privacy_clean(out_json.read_text(encoding="utf-8"))
        for jp in sorted(abs_ckpt.rglob("*.json")):
            assert_privacy_clean(jp.read_text(encoding="utf-8"))

        # Check exact step parity, zero leakage, and zero backbone drift
        s42 = data["part6b_saturated_12m_rsi"]["per_seed"]["42"]
        c0 = s42["arms"]["C0_fixed_data"]
        a2 = s42["arms"]["A2_goldilocks_sft"]
        assert c0["proc_grad_steps"] == a2["proc_grad_steps"] == 4
        assert c0["curated_grad_steps"] == a2["curated_grad_steps"] == 2
        assert c0["total_grad_steps"] == a2["total_grad_steps"] == 6
        assert c0["leakage_clean"] is True and a2["leakage_clean"] is True
        assert s42["reliability"]["control_C0"]["calibration_fit"]["backbone_max_drift"] == 0.0
        assert s42["reliability"]["best_val_rsi"]["calibration_fit"]["backbone_max_drift"] == 0.0

        # Safe weights_only=True checkpoint reload check
        m_re, cfg_re, _ = load_model_from_checkpoint(
            REPO_ROOT / a2["checkpoint_rel"], map_location="cpu"
        )
        assert m_re.count_parameters() > 0 and cfg_re.arch_type == "ar"
    finally:
        if abs_ckpt.exists():
            import shutil

            shutil.rmtree(abs_ckpt)
