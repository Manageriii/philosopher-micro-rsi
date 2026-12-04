"""Adversarial Integrity Suite for Experiment 3 (`results/exp3_wreath_and_decoding.json`)."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from philosopher_v2.checkpoint import assert_privacy_clean
from philosopher_v2.rsi_algorithms import paired_rsi_vs_control_stats


_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXP3_JSON = _REPO_ROOT / "results" / "exp3_wreath_and_decoding.json"


def _check_finite(obj: object, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_finite(v, f"{path}[{i}]")


def test_exp3_results_schema_40_runs_ablations_latency_and_paired_stats() -> None:
    assert _EXP3_JSON.exists(), "Missing results/exp3_wreath_and_decoding.json"
    data = json.loads(_EXP3_JSON.read_text(encoding="utf-8"))
    assert data["smoke"] is False
    assert data["zero_leakage_verified"] is True
    assert_privacy_clean(data)
    _check_finite(data)

    expected_variants = {
        "M1_ar_deltanet",
        "M2_ar_wreath_v12",
        "M2b_ar_wreath_looped_3x2",
        "M3_ar_wreath_v12_2pass",
        "M3b_ar_wreath_v12_2stage",
        "M4_diff_4pass_wreath_v12",
        "M5_semi_ar_wreath_v12",
        "M6_ar_wreath_v12_crt",
    }
    variants = data["variants"]
    assert set(variants.keys()) == expected_variants

    seeds5 = [42, 123, 777, 999, 2026]
    all_v: dict[str, dict[int, dict]] = {}
    total_runs = 0
    for vname, vd in variants.items():
        # Verify both MPS latency (per-seed) and CPU latency (variant-level) recorded
        assert "latency_cpu" in vd and "batch_1" in vd["latency_cpu"] and "batch_32" in vd["latency_cpu"]
        assert vd["latency_cpu"]["batch_32"]["ms_per_prompt"] > 0.0

        runs = list(vd["per_seed"].values())
        total_runs += len(runs)
        assert sorted(int(r["seed"]) for r in runs) == seeds5
        for r in runs:
            assert 1_450_000 <= r["param_count"] <= 1_550_000
            assert 1_495_000 <= r["train"]["consumed_tokens"] <= 1_510_000
            assert set(r["long_horizon"].keys()) >= {"py_16op", "story_16op", "py_32op", "story_32op", "py_64op", "story_64op"}
            assert set(r["ablations_L2"].keys()) >= {
                "snapped",
                "unsnapped",
                "disabled",
                "tracker_causal_gap_pp",
                "think_corrupt_mask",
                "think_corrupt_shuffle",
                "think_corrupt_zero",
                "think_causal_drop_mask_pp",
                "fp8_sim_c4",
            }
            assert r["latency"]["batch_32"]["ms_per_prompt"] > 0.0
        m_avg = statistics.mean(r["avg_L1_L3_exact"] for r in runs)
        assert abs(vd["aggregate"]["avg_L1_L3_exact"]["mean"] - m_avg) < 0.06
        all_v[vname] = {int(r["seed"]): r for r in runs}
    assert total_runs == 40

    # Paired 5-seed headline invariants:
    h16 = lambda r: 0.5 * (r["long_horizon"]["py_16op"] + r["long_horizon"]["story_16op"])

    # 1. Wreath v1.2 (M3b, M6, M3) significantly beats M1_ar_deltanet on 16-op extrapolation (p < 0.05)
    for w_name, max_p in (
        ("M3b_ar_wreath_v12_2stage", 0.005),
        ("M6_ar_wreath_v12_crt", 0.04),
        ("M3_ar_wreath_v12_2pass", 0.05),
    ):
        st = paired_rsi_vs_control_stats(
            [h16(all_v[w_name][s]) for s in seeds5],
            [h16(all_v["M1_ar_deltanet"][s]) for s in seeds5],
        )
        assert st["diff"]["mean"] > 4.0 and st["p_value_two_sided"] < max_p

    # 2. Structural <think> faithfulness: AR (M1, M6) dramatically exceeds diffusion (M4, M5) on think_drop (5/5 wins, p < 0.001)
    for ar_name in ("M1_ar_deltanet", "M6_ar_wreath_v12_crt"):
        for diff_name in ("M4_diff_4pass_wreath_v12", "M5_semi_ar_wreath_v12"):
            st = paired_rsi_vs_control_stats(
                [all_v[ar_name][s]["ablations_L2"]["think_causal_drop_mask_pp"] for s in seeds5],
                [all_v[diff_name][s]["ablations_L2"]["think_causal_drop_mask_pp"] for s in seeds5],
            )
            assert st["seed_wins"] == "5/5" and st["diff"]["mean"] > 20.0 and st["p_value_two_sided"] < 0.001

    # 3. Genuine tracker reliance across all Wreath variants (mean tracker_causal_gap_pp > 2.0 pp) vs 0.0 on M1_ar_deltanet
    assert statistics.mean(all_v["M1_ar_deltanet"][s]["ablations_L2"]["tracker_causal_gap_pp"] for s in seeds5) == 0.0
    for w_name in ("M2_ar_wreath_v12", "M2b_ar_wreath_looped_3x2", "M3_ar_wreath_v12_2pass", "M3b_ar_wreath_v12_2stage", "M6_ar_wreath_v12_crt"):
        assert statistics.mean(all_v[w_name][s]["ablations_L2"]["tracker_causal_gap_pp"] for s in seeds5) > 2.0

    # 4. Honest negative: M2_ar_wreath_v12 beats naive looped M2b_ar_wreath_looped_3x2 (5/5 wins, p < 0.05)
    st_neg = paired_rsi_vs_control_stats(
        [all_v["M2_ar_wreath_v12"][s]["avg_L1_L3_exact"] for s in seeds5],
        [all_v["M2b_ar_wreath_looped_3x2"][s]["avg_L1_L3_exact"] for s in seeds5],
    )
    assert st_neg["seed_wins"] == "5/5" and st_neg["p_value_two_sided"] < 0.05
