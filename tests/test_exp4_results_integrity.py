"""Independent verification of Phase 2 Experiment 4 (`results/exp4_rsi_showdown.json`).

Enforces:
  - Privacy cleanliness across the main results JSON and all 35 checkpoint sidecars.
  - Zero NaN/Inf values anywhere in the artifact.
  - Exact 5-seed × 6-arm inventory (30 runs + 5 B0_s), 1,494,497 params, exact 800
    matched gradient steps across every arm, 8 sessions, and `leakage_clean == True`.
  - Exact recomputation of 5-seed means/stds/min/max, paired two-sided Student-t
    tests vs compute-matched `C0_fixed_data`, rollback counts, `<think>` faithfulness,
    and all 11 3-seed anti-collapse/anti-forgetting ablations.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from philosopher_v2.checkpoint import assert_privacy_clean
from philosopher_v2.rsi_algorithms import paired_rsi_vs_control_stats

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP4_JSON = REPO_ROOT / "results" / "exp4_rsi_showdown.json"
EXP4_CKPT_DIR = REPO_ROOT / "checkpoints_v2" / "exp4"

EXPECTED_SEEDS = ("42", "123", "777", "999", "2026")
EXPECTED_ARMS = (
    "C0_fixed_data",
    "A1_sft_v1",
    "A1_sft_proc",
    "A2_goldilocks_sft",
    "A3_grpo_rloo",
    "A4_simpo_dpo",
)
EXPECTED_ABLATIONS = (
    "filter_outcome_only",
    "filter_process_strict",
    "replay_0pct",
    "replay_25pct",
    "replay_50pct",
    "stab_ewc",
    "stab_kl",
    "stab_none",
    "stab_val_rollback",
    "temp_adaptive",
    "temp_fixed",
)


def _assert_all_finite(obj: object, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")


def test_exp4_results_integrity_parity_and_stats() -> None:
    assert EXP4_JSON.exists(), "results/exp4_rsi_showdown.json must exist"
    raw = EXP4_JSON.read_text(encoding="utf-8")
    assert_privacy_clean(raw)
    data = json.loads(raw)
    _assert_all_finite(data)

    # Sidecar privacy & checkpoint inventory (5 birth + 30 arm = 35 checkpoints)
    assert EXP4_CKPT_DIR.is_dir()
    pt_files = sorted(EXP4_CKPT_DIR.glob("*.pt"))
    json_files = sorted(EXP4_CKPT_DIR.glob("*.json"))
    assert len(pt_files) >= 35
    assert len(json_files) >= 35
    for jp in json_files:
        assert_privacy_clean(jp.read_text(encoding="utf-8"))

    per_seed = data["per_seed"]
    assert tuple(sorted(per_seed.keys(), key=int)) == EXPECTED_SEEDS

    for s in EXPECTED_SEEDS:
        sr = per_seed[s]
        assert sr["birth_info"]["param_count"] == 1_494_497
        assert (EXP4_CKPT_DIR / f"birth_seed{s}.pt").exists()
        assert set(sr["arms"].keys()) == set(EXPECTED_ARMS)
        for arm in EXPECTED_ARMS:
            ar = sr["arms"][arm]
            assert ar["total_grad_steps"] == 800, f"Step parity violation s={s} {arm}"
            assert ar["leakage_clean"] is True
            assert len(ar["history"]) == 8
            assert (REPO_ROOT / ar["checkpoint_rel"]).exists()

    # Exact recomputation of 5-seed aggregates
    key_metrics = (
        "L1_strict_exact",
        "L2_strict_exact",
        "L3_strict_exact",
        "ood_2op_strict",
        "ood_3op_strict",
        "py_16op_strict",
        "story_16op_strict",
    )
    for mk in key_metrics:
        b_vals = [float(per_seed[s]["birth_eval"]["headline"][mk]) for s in EXPECTED_SEEDS]
        b_stored = data["aggregated"]["birth"][mk]
        assert abs(b_stored["mean"] - (sum(b_vals) / len(b_vals))) < 1e-3
        assert abs(b_stored["std"] - statistics.stdev(b_vals)) < 1e-3

        for arm in EXPECTED_ARMS:
            vals = [float(per_seed[s]["arms"][arm]["final_eval"]["headline"][mk]) for s in EXPECTED_SEEDS]
            stored = data["aggregated"]["arms"][arm][mk]
            assert abs(stored["mean"] - (sum(vals) / len(vals))) < 1e-3
            assert abs(stored["std"] - statistics.stdev(vals)) < 1e-3
            assert abs(stored["min"] - min(vals)) < 1e-3
            assert abs(stored["max"] - max(vals)) < 1e-3

    # Exact recomputation of paired 5-seed t-tests vs C0_fixed_data (honest 0/5 falsification bar)
    pvc = data["paired_vs_C0"]
    for arm in EXPECTED_ARMS[1:]:
        for mk, stored in pvc[arm].items():
            r_vals = [float(per_seed[s]["arms"][arm]["final_eval"]["headline"][mk]) for s in EXPECTED_SEEDS]
            c_vals = [
                float(per_seed[s]["arms"]["C0_fixed_data"]["final_eval"]["headline"][mk])
                for s in EXPECTED_SEEDS
            ]
            calc = paired_rsi_vs_control_stats(r_vals, c_vals)
            assert abs(calc["paired_t"] - stored["paired_t"]) < 1e-3
            assert abs(calc["p_value_two_sided"] - stored["p_value_two_sided"]) < 1e-5
            assert calc["seed_wins"] == stored["seed_wins"]
            assert calc["beats_control_rigorously"] == stored["beats_control_rigorously"]
            assert stored["beats_control_rigorously"] is False

    # Rollback & <think> faithfulness facts
    for arm in ("A2_goldilocks_sft", "A3_grpo_rloo", "A4_simpo_dpo"):
        rbs = sum(
            1 for s in EXPECTED_SEEDS for h in per_seed[s]["arms"][arm]["history"] if h.get("rolled_back")
        )
        assert rbs == 0
        f_vals = [
            h["think_faithfulness_among_ans_ok_pct"]
            for s in EXPECTED_SEEDS
            for h in per_seed[s]["arms"][arm]["history"]
            if h.get("think_faithfulness_among_ans_ok_pct", 0.0) > 0
        ]
        assert sum(f_vals) / len(f_vals) >= 95.0

    # All 11 3-seed anti-collapse/anti-forgetting ablations
    abls = data["ablations"]
    base_arm = abls["base_arm"]
    assert base_arm == "A4_simpo_dpo"
    assert abls["seeds"] == [42, 123, 2026]
    a4_abls = abls["by_arm"][base_arm]
    assert set(a4_abls.keys()) == set(EXPECTED_ABLATIONS)
    for k in EXPECTED_ABLATIONS:
        assert abls[k] == a4_abls[k]
        assert a4_abls[k]["L1_strict_exact"]["n"] == 3

    # Replay monotonicity: 0% replay suffers severe forgetting vs 50% / base 40%
    assert a4_abls["replay_0pct"]["L1_strict_exact"]["mean"] < a4_abls["replay_25pct"]["L1_strict_exact"]["mean"]
    assert a4_abls["replay_25pct"]["L1_strict_exact"]["mean"] < a4_abls["replay_50pct"]["L1_strict_exact"]["mean"]

    # Base-arm 3-seed reuse exactness
    for base_k in ("stab_kl", "temp_adaptive", "filter_process_strict"):
        for mk in ("L1_strict_exact", "L2_strict_exact", "L3_strict_exact", "ood_2op_strict"):
            vals3 = [float(per_seed[str(s)]["arms"][base_arm]["final_eval"]["headline"][mk]) for s in abls["seeds"]]
            assert abs(a4_abls[base_k][mk]["mean"] - (sum(vals3) / 3.0)) < 1e-3


def test_exp4_wreath_crt_check_integrity() -> None:
    wreath_json = REPO_ROOT / "results" / "exp4_wreath_crt_check.json"
    wreath_ckpt_dir = REPO_ROOT / "checkpoints_v2" / "exp4_wreath_crt"
    assert wreath_json.exists(), "results/exp4_wreath_crt_check.json must exist"
    raw = wreath_json.read_text(encoding="utf-8")
    assert_privacy_clean(raw)
    data = json.loads(raw)
    _assert_all_finite(data)

    assert wreath_ckpt_dir.is_dir()
    assert len(list(wreath_ckpt_dir.glob("*.pt"))) >= 8
    for jp in sorted(wreath_ckpt_dir.glob("*.json")):
        assert_privacy_clean(jp.read_text(encoding="utf-8"))

    per_seed = data["per_seed"]
    w_seeds = ("42", "123")
    w_arms = ("C0_fixed_data", "A2_goldilocks_sft", "A4_simpo_dpo")
    assert tuple(sorted(per_seed.keys(), key=int)) == w_seeds

    for s in w_seeds:
        sr = per_seed[s]
        assert sr["birth_info"]["param_count"] == 1_495_225
        assert (wreath_ckpt_dir / f"birth_seed{s}.pt").exists()
        assert set(sr["arms"].keys()) == set(w_arms)
        for arm in w_arms:
            ar = sr["arms"][arm]
            assert ar["total_grad_steps"] == 400
            assert ar["leakage_clean"] is True
            assert (REPO_ROOT / ar["checkpoint_rel"]).exists()

    for mk in ("L1_strict_exact", "L2_strict_exact", "L3_strict_exact", "ood_2op_strict", "py_16op_strict"):
        for arm in w_arms:
            vals = [float(per_seed[s]["arms"][arm]["final_eval"]["headline"][mk]) for s in w_seeds]
            st = data["aggregated"]["arms"][arm][mk]
            assert abs(st["mean"] - (sum(vals) / len(vals))) < 1e-3
            assert abs(st["std"] - statistics.stdev(vals)) < 1e-3

    for arm in ("A2_goldilocks_sft", "A4_simpo_dpo"):
        for mk, st in data["paired_vs_C0"][arm].items():
            rv = [float(per_seed[s]["arms"][arm]["final_eval"]["headline"][mk]) for s in w_seeds]
            cv = [float(per_seed[s]["arms"]["C0_fixed_data"]["final_eval"]["headline"][mk]) for s in w_seeds]
            calc = paired_rsi_vs_control_stats(rv, cv)
            assert abs(calc["paired_t"] - st["paired_t"]) < 1e-3
            assert abs(calc["p_value_two_sided"] - st["p_value_two_sided"]) < 1e-5

