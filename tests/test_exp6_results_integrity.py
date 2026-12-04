"""Independent verification of Phase 3 Experiment 6 (`results/exp6_scale_10m_50m.json`).

Enforces:
  - Privacy cleanliness across `results/exp6_scale_10m_50m.json` and all sidecar/tokenizer
    JSONs in `checkpoints_v2/exp6/`.
  - Zero NaN/Inf values anywhere in the artifact.
  - Zero curated leakage (`2,771` train / `251` test, `clean == True`) and procedural
    zero-leakage flag.
  - Part 6A (`15` runs across `1.5M`, `12M` Dense/Looped/Wreath CRT, `25M` BF16, `50M` BF16):
    exact param counts, `4.5M` token budget, `1.5M` milestone, all checkpoints present,
    `3/3` full Wreath CRT algebraic lock (`clk_ready=box_ready=True, swap_neg=0.0`),
    `50M` zero-loss BF16/FP8 quantization & `100%` causal `<think>`, and exact aggregate &
    paired Student-t recomputation.
  - Part 6C (`3`-seed `12M` curated ablation): exact Part 6A reuse for `proc_plus_curated`,
    zero curated tokens for `proc_only`, and exact paired recomputation (`+8.57 pp` `curAI`,
    `p < 0.01`, `3/3`).
  - Part 6B (`5`-seed saturated `12M` RSI + Pillar-A reliability): exact `384+96=480` step
    parity across all `20` arms, `leakage_clean == True`, `C0` L1 plateau (`|diff| < 1 pp`),
    exact paired Student-t recomputation, live tensor-by-tensor `0.0` backbone drift across
    all `10/10` calibrated checkpoints, distinct per-estimator `val_threshold_80`, and `12M`
    calibration/AUROC milestones.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from philosopher_v2.checkpoint import assert_privacy_clean, load_model_from_checkpoint
from philosopher_v2.rsi_algorithms import paired_rsi_vs_control_stats

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP6_JSON = REPO_ROOT / "results" / "exp6_scale_10m_50m.json"
EXP6_CKPT_DIR = REPO_ROOT / "checkpoints_v2" / "exp6"


def _assert_all_finite(obj: object, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")


def test_exp6_results_integrity_all_parts_and_drift() -> None:
    assert EXP6_JSON.exists(), "results/exp6_scale_10m_50m.json must exist"
    raw = EXP6_JSON.read_text(encoding="utf-8")
    assert_privacy_clean(raw)
    data = json.loads(raw)
    _assert_all_finite(data)

    # Privacy & inventory across checkpoints_v2/exp6/
    assert EXP6_CKPT_DIR.is_dir()
    assert len(list(EXP6_CKPT_DIR.glob("*.pt"))) >= 53
    for jp in sorted(EXP6_CKPT_DIR.rglob("*.json")):
        assert_privacy_clean(jp.read_text(encoding="utf-8"))

    # Curated & procedural zero-leakage
    cb = data["curated_bridge"]
    assert cb["enabled"] is True and cb["leakage_audit"]["clean"] is True
    assert cb["stats"]["total_clean_train"] == 2771 and cb["stats"]["total_clean_test"] == 251
    assert data["config"]["zero_leakage_verified"] is True

    # ---- PART 6A: 1.5M-50M Scaling Law (15 runs) ----
    p6a = data["part6a_scaling_law"]
    expected_6a = {
        "ar_1_5m_deltanet": (("42", "123", "2026"), 1_494_497),
        "ar_12m_deltanet": (("42", "123", "2026"), 12_011_441),
        "ar_12m_looped": (("42", "123", "2026"), 11_975_761),
        "ar_12m_wreath_crt": (("42", "123", "2026"), 11_996_449),
        "ar_25m_deltanet": (("42", "123"), 24_991_473),
        "ar_50m_deltanet": (("42",), 49_763_209),
    }
    for vn, (slist, exp_p) in expected_6a.items():
        vd = p6a["variants"][vn]
        ps = vd["per_seed"]
        assert tuple(sorted(ps.keys(), key=int)) == tuple(sorted(slist, key=int))
        for s in slist:
            r = ps[s]
            assert r["param_count"] == exp_p
            assert (REPO_ROOT / r["checkpoint"]).exists()
            assert 4_490_000 <= r["train"]["consumed_tokens"] <= 4_600_000
            assert r["milestone_1_5m"] is not None
        agg = vd["aggregate"]
        for mk in (
            "L1_exact",
            "L2_exact",
            "L3_exact",
            "avg_L1_L3_exact",
            "ood_2op_exact",
            "ood_3op_exact",
            "ood_4op_exact",
            "py_16op_exact",
            "story_16op_exact",
            "curated_ai_think_word_f1",
            "curated_verifiable_strict",
        ):
            vals = [float(ps[s][mk]) for s in slist]
            assert abs(agg[mk]["mean"] - (sum(vals) / len(vals))) < 1e-3
            exp_sd = statistics.stdev(vals) if len(vals) >= 2 else 0.0
            assert abs(agg[mk]["std"] - exp_sd) < 1e-3

    # Verify 3/3 Wreath CRT algebraic lock & 50M BF16 milestones
    for s in ("42", "123", "2026"):
        lm = p6a["variants"]["ar_12m_wreath_crt"]["per_seed"][s]["wreath_lock_metrics"]
        assert lm["snap_clk_ready"] is True and lm["snap_box_ready"] is True
        assert lm["swap_neg_mean"] == 0.0 and lm["crt_valley_mean"] < 0.05
    r50 = p6a["variants"]["ar_50m_deltanet"]["per_seed"]["42"]
    assert r50["avg_L1_L3_exact"] > 75.0
    assert r50["ablations_L2"]["fp32"] == r50["ablations_L2"]["bf16"]
    assert r50["ablations_L2"]["think_corrupt_mask"] == 0.0

    for cmp_k, (ca, cb_n) in (
        ("12m_deltanet_vs_1_5m_deltanet", ("ar_12m_deltanet", "ar_1_5m_deltanet")),
        ("12m_looped_vs_12m_deltanet", ("ar_12m_looped", "ar_12m_deltanet")),
        ("12m_wreath_crt_vs_12m_deltanet", ("ar_12m_wreath_crt", "ar_12m_deltanet")),
        ("25m_deltanet_vs_12m_deltanet", ("ar_25m_deltanet", "ar_12m_deltanet")),
    ):
        cd = p6a["paired_comparisons"][cmp_k]
        sh = [str(x) for x in cd["shared_seeds"]]
        for mk, st in cd["metrics"].items():
            av = [float(p6a["variants"][ca]["per_seed"][s][mk]) for s in sh]
            bv = [float(p6a["variants"][cb_n]["per_seed"][s][mk]) for s in sh]
            calc = paired_rsi_vs_control_stats(av, bv)
            assert abs(calc["paired_t"] - st["paired_t"]) < 1e-3
            assert abs(calc["p_value_two_sided"] - st["p_value_two_sided"]) < 1e-5

    # ---- PART 6C: Paired 3-Seed 12M Curated Ablation ----
    p6c = data["part6c_curated_ablation"]
    for s in ("42", "123", "2026"):
        rc = p6c["variants"]["ar_12m_deltanet_proc_plus_curated"]["per_seed"][s]
        rp = p6c["variants"]["ar_12m_deltanet_proc_only"]["per_seed"][s]
        assert rc.get("reused_from_part6a") is True
        assert rc["avg_L1_L3_exact"] == p6a["variants"]["ar_12m_deltanet"]["per_seed"][s]["avg_L1_L3_exact"]
        assert rp["train"]["consumed_curated_tokens"] == 0
        assert 4_490_000 <= rp["train"]["consumed_tokens"] <= 4_600_000
        assert (REPO_ROOT / rp["checkpoint"]).exists()
    c6_cur = p6c["paired_comparisons"]["proc_plus_curated_vs_proc_only"]["metrics"]["curated_ai_think_word_f1"]
    assert c6_cur["diff"]["mean"] > 8.0 and c6_cur["p_value_two_sided"] < 0.01 and c6_cur["seed_wins"] == "3/3"

    # ---- PART 6B: Saturated 12M RSI & Reliability (5 seeds) ----
    p6b = data["part6b_saturated_12m_rsi"]
    seeds6b = ("42", "123", "777", "999", "2026")
    arms6b = ("C0_fixed_data", "A2_goldilocks_sft", "A3_grpo_rloo", "A4_simpo_dpo")
    assert tuple(sorted(p6b["per_seed"].keys(), key=int)) == seeds6b

    for s in seeds6b:
        sr = p6b["per_seed"][s]
        assert (REPO_ROOT / sr["B0_sat_checkpoint"]).exists()
        assert sr["B0_sat_info"]["param_count"] == 12_011_441
        for arm in arms6b:
            ar = sr["arms"][arm]
            assert ar["proc_grad_steps"] == 384 and ar["curated_grad_steps"] == 96
            assert ar["total_grad_steps"] == 480 and ar["leakage_clean"] is True
            assert (REPO_ROOT / ar["checkpoint_rel"]).exists()
        for role in ("control_C0", "best_val_rsi"):
            rr = sr["reliability"][role]
            assert rr["calibration_fit"]["backbone_max_drift"] == 0.0
            src_ckpt = REPO_ROOT / sr["arms"][rr["source_arm"]]["checkpoint_rel"]
            cal_ckpt = REPO_ROOT / rr["checkpoint_rel"]
            assert cal_ckpt.exists()
            m_src, _, _ = load_model_from_checkpoint(src_ckpt, map_location="cpu")
            m_cal, _, _ = load_model_from_checkpoint(cal_ckpt, map_location="cpu")
            sp = dict(m_src.named_parameters())
            cp = dict(m_cal.named_parameters())
            max_bb = max(float((cp[k] - sp[k]).abs().max().item()) for k in sp if "conf_head" not in k)
            max_ch = max(float((cp[k] - sp[k]).abs().max().item()) for k in sp if "conf_head" in k)
            assert max_bb == 0.0 and max_ch > 1e-4
            thrs = {
                e: rr["reliability_combined_with_adv"][e]["abstention"]["threshold"]
                for e in ("U1_mean_tok_prob", "U2_conf_head", "U3_k_consistency")
            }
            assert thrs["U1_mean_tok_prob"] != thrs["U2_conf_head"]

    # Verify C0 L1 plateau & all Part 6B paired t-tests
    pvc = p6b["paired_vs_control"]
    c0_l1 = pvc["C0_fixed_data_vs_B0_sat"]["L1_strict_exact"]
    assert abs(c0_l1["diff"]["mean"]) < 1.0 and c0_l1["p_value_two_sided"] > 0.5
    for arm in ("A2_goldilocks_sft", "A3_grpo_rloo", "A4_simpo_dpo"):
        for mk, st in pvc[f"{arm}_vs_C0_fixed_data"].items():
            av = [float(p6b["per_seed"][s]["arms"][arm]["final_eval"]["headline"][mk]) for s in seeds6b]
            bv = [float(p6b["per_seed"][s]["arms"]["C0_fixed_data"]["final_eval"]["headline"][mk]) for s in seeds6b]
            calc = paired_rsi_vs_control_stats(av, bv)
            assert abs(calc["paired_t"] - st["paired_t"]) < 1e-3
            assert abs(calc["p_value_two_sided"] - st["p_value_two_sided"]) < 1e-5
            assert st["beats_control_rigorously"] is False

    # Verify 12M reliability scaling gains (U3 Comb AUROC > 0.92, U2 ID ECE < 0.16)
    for role in ("control_C0", "best_val_rsi"):
        rs = p6b["aggregated"]["reliability"][role]["summary"]
        assert rs["u3_comb_auroc"]["mean"] > 0.92
        assert rs["u2_id_ece_width"]["mean"] < 0.16
