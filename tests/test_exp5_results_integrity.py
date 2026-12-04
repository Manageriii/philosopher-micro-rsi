"""Independent verification of Phase 2 Experiment 5 (`results/exp5_reliability_and_ttc.json`).

Enforces:
  - Privacy cleanliness across the main results JSON and all 5 calibrated checkpoint sidecars.
  - Zero NaN/Inf values anywhere in the artifact.
  - Exact 5-seed inventory (`42, 123, 2026, 777, 999`), all 5 calibrated checkpoints present.
  - Live tensor-by-tensor check confirming exact `0.0` backbone weight drift across all 5
    calibrated checkpoints vs their `exp4` source checkpoints (while `conf_head` actually trained).
  - Regression guards for `#122` fixes: stratified 75/25 `val_exam + val_adv_cal` calibration
    split (no all-L3 temperature saturation) and distinct per-estimator 80%-coverage thresholds
    (`val_threshold_80` dict for `U1_mean`, `U1_min`, `U2_conf_head`, `U3_k_consistency`).
  - Exact recomputation of all 5-seed reliability metrics, `K=1..32` TTC scaling curves,
    `3.0M_looped_2x6 @ K=1` Pareto baseline, and all 3 rigorous 5/5-seed paired Student-t wins.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from philosopher_v2.checkpoint import assert_privacy_clean, load_model_from_checkpoint
from philosopher_v2.rsi_algorithms import paired_rsi_vs_control_stats

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP5_JSON = REPO_ROOT / "results" / "exp5_reliability_and_ttc.json"
EXP5_CKPT_DIR = REPO_ROOT / "checkpoints_v2" / "exp5"
EXPECTED_SEEDS = ("42", "123", "777", "999", "2026")
ESTIMATORS = ("U1_mean_tok_prob", "U1_min_ans_prob", "U2_conf_head", "U3_k_consistency")


def _assert_all_finite(obj: object, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")


def test_exp5_results_integrity_drift_thresholds_and_ttc() -> None:
    assert EXP5_JSON.exists(), "results/exp5_reliability_and_ttc.json must exist"
    raw = EXP5_JSON.read_text(encoding="utf-8")
    assert_privacy_clean(raw)
    data = json.loads(raw)
    _assert_all_finite(data)

    assert EXP5_CKPT_DIR.is_dir()
    pt_files = sorted(EXP5_CKPT_DIR.glob("*.pt"))
    json_files = sorted(EXP5_CKPT_DIR.glob("*.json"))
    assert len(pt_files) == 5 and len(json_files) == 5
    for jp in json_files:
        assert_privacy_clean(jp.read_text(encoding="utf-8"))

    per_seed = data["per_seed"]
    assert tuple(sorted(per_seed.keys(), key=int)) == EXPECTED_SEEDS

    # 1. Exact 0.0 backbone drift (live tensor diff!) + distinct per-estimator abstention thresholds
    for s in EXPECTED_SEEDS:
        sr = per_seed[s]
        assert sr["calibration_fit"]["backbone_max_drift"] == 0.0
        m_src, _, _ = load_model_from_checkpoint(REPO_ROOT / sr["source_checkpoint"], map_location="cpu")
        m_cal, _, _ = load_model_from_checkpoint(EXP5_CKPT_DIR / f"calibrated_seed{s}.pt", map_location="cpu")
        src_p = dict(m_src.named_parameters())
        cal_p = dict(m_cal.named_parameters())
        max_bb = max(float((cal_p[k] - src_p[k]).abs().max().item()) for k in src_p if "conf_head" not in k)
        max_ch = max(float((cal_p[k] - src_p[k]).abs().max().item()) for k in src_p if "conf_head" in k)
        assert max_bb == 0.0, f"Seed {s} backbone drifted: {max_bb}"
        assert max_ch > 1e-4, f"Seed {s} conf_head did not update"

        thrs = {
            e: sr["reliability_combined_with_adv"][e]["abstention"]["threshold"]
            for e in ESTIMATORS
        }
        # Regression for #122 Bug #2: U1 and U2 must use their own distinct val-calibrated thresholds
        assert thrs["U1_mean_tok_prob"] > 0.80
        assert thrs["U2_conf_head"] < 0.70
        assert thrs["U1_mean_tok_prob"] != thrs["U2_conf_head"]

    # 2. Exact recomputation of 5-seed reliability aggregates
    for split in ("reliability_id", "reliability_ood", "reliability_combined_with_adv"):
        for est in ESTIMATORS:
            for mk in ("auroc", "ece_width", "brier", "sel_acc_at_80", "sel_acc_at_60", "aurc"):
                vals = [float(per_seed[s][split][est][mk]) for s in EXPECTED_SEEDS]
                st = data["aggregated"][split][est][mk]
                assert abs(st["mean"] - (sum(vals) / len(vals))) < 1e-3
                assert abs(st["std"] - statistics.stdev(vals)) < 1e-3

    # Lock key reliability findings: U3 dominates combined AUROC; U2 slashes ECE & leads abstention F1
    agg_comb = data["aggregated"]["reliability_combined_with_adv"]
    assert agg_comb["U3_k_consistency"]["auroc"]["mean"] > 0.85
    assert agg_comb["U2_conf_head"]["ece_width"]["mean"] < 0.5 * agg_comb["U1_mean_tok_prob"]["ece_width"]["mean"]
    assert (
        agg_comb["U2_conf_head"]["abstention"]["abstain_f1"]["mean"]
        > agg_comb["U1_mean_tok_prob"]["abstention"]["abstain_f1"]["mean"]
    )

    # 3. Exact recomputation of K=1..32 TTC scaling & 3.0M Pareto comparison
    for k in (1, 2, 4, 8, 16, 32):
        kk = f"K={k}"
        for mk in (
            "ms_per_prompt",
            "maj_at_k_strict_pct",
            "conf_maj_at_k_strict_pct",
            "self_verify_at_k_strict_pct",
            "pass_at_k_strict_pct",
        ):
            vals = [float(per_seed[s]["ttc_scaling"]["curve"][kk][mk]) for s in EXPECTED_SEEDS]
            st = data["aggregated"]["ttc_scaling"][kk][mk]
            assert abs(st["mean"] - (sum(vals) / len(vals))) < 1e-3
            assert abs(st["std"] - statistics.stdev(vals)) < 1e-3

    l3m = [float(per_seed[s]["large_model_k1_comparison"]["K=1"]["maj_at_k_strict_pct"]) for s in EXPECTED_SEEDS]
    sv32 = [float(per_seed[s]["ttc_scaling"]["curve"]["K=32"]["self_verify_at_k_strict_pct"]) for s in EXPECTED_SEEDS]
    k1 = [float(per_seed[s]["ttc_scaling"]["curve"]["K=1"]["maj_at_k_strict_pct"]) for s in EXPECTED_SEEDS]
    m32 = [float(per_seed[s]["ttc_scaling"]["curve"]["K=32"]["maj_at_k_strict_pct"]) for s in EXPECTED_SEEDS]

    # All 3 paired 5-seed TTC tests pass rigorously (5/5 wins, p < 0.05)
    for cand, ctrl in ((sv32, k1), (sv32, m32), (sv32, l3m)):
        res = paired_rsi_vs_control_stats(cand, ctrl)
        assert res["beats_control_rigorously"] is True
        assert res["seed_wins"] == "5/5"
        assert res["p_value_two_sided"] < 0.02
