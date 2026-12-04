"""Adversarial Integrity Suite for Experiment 1 (`results/exp1_param_efficiency.json`)."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from philosopher_v2.checkpoint import assert_privacy_clean
from philosopher_v2.rsi_algorithms import paired_rsi_vs_control_stats


_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXP1_JSON = _REPO_ROOT / "results" / "exp1_param_efficiency.json"


def _check_finite(obj: object, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_finite(v, f"{path}[{i}]")


def test_exp1_results_schema_completeness_and_statistical_invariants() -> None:
    assert _EXP1_JSON.exists(), "Missing results/exp1_param_efficiency.json"
    data = json.loads(_EXP1_JSON.read_text(encoding="utf-8"))
    assert data["smoke"] is False
    assert data["zero_leakage_verified"] is True
    assert_privacy_clean(data)
    _check_finite(data)

    # Part 1A: 8 param-matched (~1.52M) variants x 3 seeds = 24 runs, ~1.5M actual consumed tokens each
    p1a = data["part1a"]
    expected_1a = {
        "V0_v1_repro",
        "V1_fix_enc_mixing",
        "V2_tied_lean_proj",
        "V3_no_engram",
        "V4_dense_swiglu",
        "V5_no_specialist",
        "V6_prenorm_res",
        "V7_clean_minimal",
    }
    assert set(p1a.keys()) == expected_1a
    for vname, vd in p1a.items():
        runs = list(vd["per_seed"].values())
        assert sorted(int(r["seed"]) for r in runs) == [42, 123, 2026], f"{vname} seeds mismatch"
        assert all(1_450_000 <= r["param_count"] <= 1_600_000 for r in runs)
        assert all(1_490_000 <= r["train"]["consumed_tokens"] <= 1_510_000 for r in runs)
        m_avg = statistics.mean(r["avg_L1_L3_exact"] for r in runs)
        assert abs(vd["aggregate"]["avg_L1_L3_exact"]["mean"] - m_avg) < 0.05

    # Part 1A verified headline facts: Dense SwiGLU (V4) leads overall; V7 leads L3
    assert p1a["V4_dense_swiglu"]["aggregate"]["avg_L1_L3_exact"]["mean"] > p1a["V0_v1_repro"]["aggregate"]["avg_L1_L3_exact"]["mean"] + 2.0
    assert p1a["V7_clean_minimal"]["aggregate"]["L3_exact"]["mean"] > p1a["V0_v1_repro"]["aggregate"]["L3_exact"]["mean"] + 3.0

    # Part 1B: 3 scales x 3 topologies x 5 seeds = 45 runs, strictly ~1.0M tokens, zero Wreath confound
    p1b = data["part1b"]
    expected_1b = {
        f"{sc}_{tp}"
        for sc in ("0.5M", "1.5M", "3.0M")
        for tp in ("unshared_4L", "looped_2x4", "looped_2x6")
    }
    assert set(p1b.keys()) == expected_1b
    seeds5 = [42, 123, 777, 999, 2026]
    by_name: dict[str, dict[int, dict]] = {}
    for vname, vd in p1b.items():
        runs = list(vd["per_seed"].values())
        assert sorted(int(r["seed"]) for r in runs) == seeds5
        assert all(995_000 <= r["train"]["consumed_tokens"] <= 1_010_000 for r in runs)
        m_avg = statistics.mean(r["avg_L1_L3_exact"] for r in runs)
        assert abs(vd["aggregate"]["avg_L1_L3_exact"]["mean"] - m_avg) < 0.05
        by_name[vname] = {int(r["seed"]): r for r in runs}

    # Paired 5-seed significance: looped depth beats unshared at EVERY scale (5/5 seed wins, p < 0.03)
    for a, b, max_p in (
        ("1.5M_looped_2x4", "1.5M_unshared_4L", 0.001),
        ("1.5M_looped_2x4", "3.0M_unshared_4L", 0.001),
        ("0.5M_looped_2x6", "1.5M_unshared_4L", 0.03),
        ("0.5M_looped_2x6", "3.0M_unshared_4L", 0.03),
        ("3.0M_looped_2x6", "3.0M_unshared_4L", 0.005),
    ):
        va = [by_name[a][s]["avg_L1_L3_exact"] for s in seeds5]
        vb = [by_name[b][s]["avg_L1_L3_exact"] for s in seeds5]
        st = paired_rsi_vs_control_stats(va, vb)
        assert st["seed_wins"] == "5/5"
        assert st["beats_control_rigorously"] is True
        assert st["p_value_two_sided"] < max_p

    # Precision check: FP8_sim has zero degradation vs FP32 on all 3 1.5M topologies
    pc = data["precision_check"]
    for topo in ("1.5M_looped_2x4", "1.5M_looped_2x6", "1.5M_unshared_4L"):
        assert pc[topo]["fp8_sim"] >= pc[topo]["fp32"] - 1e-6
