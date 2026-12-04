"""Adversarial Integrity Suite for Experiment 2 (`results/exp2_token_efficiency.json`)."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from philosopher_v2.checkpoint import assert_privacy_clean
from philosopher_v2.rsi_algorithms import paired_rsi_vs_control_stats


_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXP2_JSON = _REPO_ROOT / "results" / "exp2_token_efficiency.json"


def _check_finite(obj: object, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_finite(v, f"{path}[{i}]")


def test_exp2_results_schema_70_runs_privacy_curated_leakage_and_paired_stats() -> None:
    assert _EXP2_JSON.exists(), "Missing results/exp2_token_efficiency.json"
    data = json.loads(_EXP2_JSON.read_text(encoding="utf-8"))
    assert data["smoke"] is False
    assert data["zero_leakage_verified"] is True
    assert data["topology"] == "looped_2x4"
    assert data["milestones"] == [50000, 150000, 500000, 1500000]
    assert_privacy_clean(data)
    _check_finite(data)

    # Curated bridge leakage & privacy invariants (zero paths, clean=True)
    cb = data["curated_bridge"]
    assert cb is not None and cb["leakage_audit"]["clean"] is True
    assert cb["leakage_audit"]["train_vs_exam_exact"] == 0
    assert cb["leakage_audit"]["train_vs_exam_near"] == 0
    assert cb["leakage_audit"]["test_vs_exam_exact"] == 0
    assert cb["leakage_audit"]["train_vs_test_exact"] == 0
    assert cb["stats"]["source_mode"] == "external_local_curated_readonly"

    expected_axes = {
        "2a": {"tok_philosopher_v1", "tok_superbpe_op_atomic", "tok_bpe", "tok_byte"},
        "2b": {"sup_ans_only", "sup_think_plus_ans", "sup_intermediate_state", "sup_self_distill"},
        "2c": {"opt_adamw", "opt_muon", "opt_muon_reg_mix", "opt_muon_curated_mix"},
        "2d": {"samp_uniform", "samp_goldilocks"},
    }
    axes = data["axes"]
    assert set(axes.keys()) == set(expected_axes.keys())
    seeds5 = [42, 123, 777, 999, 2026]
    ms_set = {str(m) for m in data["milestones"]}

    all_vars: dict[tuple[str, str], dict[int, dict]] = {}
    total_runs = 0
    for ax, expected_vs in expected_axes.items():
        assert set(axes[ax].keys()) == expected_vs
        for vname, vd in axes[ax].items():
            runs = list(vd["per_seed"].values())
            total_runs += len(runs)
            assert sorted(int(r["seed"]) for r in runs) == seeds5
            for r in runs:
                assert set(r["curve"].keys()) == ms_set
                fin = r["curve"]["1500000"]
                assert 1_495_000 <= fin["actual_tokens"] <= 1_510_000
                assert fin["cumulative_bytes"] > 0 and fin["examples_seen"] > 0
            m_avg = statistics.mean(r["final_avg_L1_L3_exact"] for r in runs)
            assert abs(vd["aggregate"]["final_avg_L1_L3_exact"]["mean"] - m_avg) < 0.06
            all_vars[(ax, vname)] = {int(r["seed"]): r for r in runs}
    assert total_runs == 70

    # Paired 5-seed statistical significance checks across all 4 axes
    def _paired(k1: tuple[str, str], k2: tuple[str, str]) -> dict:
        va = [all_vars[k1][s]["final_avg_L1_L3_exact"] for s in seeds5]
        vb = [all_vars[k2][s]["final_avg_L1_L3_exact"] for s in seeds5]
        return paired_rsi_vs_control_stats(va, vb)

    # 2a: superbpe_op_atomic beats bpe (5/5 wins, p < 0.01); byte is 0.0%
    st_2a = _paired(("2a", "tok_superbpe_op_atomic"), ("2a", "tok_bpe"))
    assert st_2a["seed_wins"] == "5/5" and st_2a["p_value_two_sided"] < 0.01
    assert all(all_vars[("2a", "tok_byte")][s]["final_avg_L1_L3_exact"] == 0.0 for s in seeds5)

    # 2b: think+ans beats ans_only (5/5, p < 0.01); intermediate_state beats think+ans (5/5, p < 0.001)
    st_2b_ta = _paired(("2b", "sup_think_plus_ans"), ("2b", "sup_ans_only"))
    st_2b_is = _paired(("2b", "sup_intermediate_state"), ("2b", "sup_think_plus_ans"))
    assert st_2b_ta["seed_wins"] == "5/5" and st_2b_ta["p_value_two_sided"] < 0.01
    assert st_2b_is["seed_wins"] == "5/5" and st_2b_is["p_value_two_sided"] < 0.001

    # 2c: muon and muon_curated_mix both beat adamw (5/5, p < 0.01)
    st_2c_m = _paired(("2c", "opt_muon"), ("2c", "opt_adamw"))
    st_2c_mc = _paired(("2c", "opt_muon_curated_mix"), ("2c", "opt_adamw"))
    assert st_2c_m["seed_wins"] == "5/5" and st_2c_m["p_value_two_sided"] < 0.01
    assert st_2c_mc["seed_wins"] == "5/5" and st_2c_mc["p_value_two_sided"] < 0.01

    # 2d: goldilocks speedup multiplier matches linear interpolation
    gs = data["goldilocks_speedup"]
    u_fin = statistics.mean(all_vars[("2d", "samp_uniform")][s]["final_avg_L1_L3_exact"] for s in seeds5)
    g_500 = statistics.mean(all_vars[("2d", "samp_goldilocks")][s]["curve"]["500000"]["avg_L1_L3_exact"] for s in seeds5)
    g_1500 = statistics.mean(all_vars[("2d", "samp_goldilocks")][s]["curve"]["1500000"]["avg_L1_L3_exact"] for s in seeds5)
    interp_tok = 500_000 + (u_fin - g_500) / (g_1500 - g_500) * 1_000_000
    assert abs(gs["token_speedup_multiplier"] - (1_500_000 / interp_tok)) < 0.005
