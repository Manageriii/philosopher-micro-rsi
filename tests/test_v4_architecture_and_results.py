"""Phase 3 Integrity & Results Lock Suite for Philosopher v4.0 (`exp12`–`exp16`).

Independently locks every verified numerical, statistical (`scipy.stats.ttest_rel`),
security, zero-leakage, Prelude Wreath freeze (`0.0` drift), `weights_only=True`
reload parity, and disk-budget invariant across:
  - `results/exp12_v4_architecture_and_pretrain.json`
  - `results/exp13_v4_rsi_and_wsp.json`
  - `results/exp14_v4_continual_memory_and_evo.json`
  - `results/exp15_v4_tools_research_and_abstention.json`
  - `results/exp16_v4_specialist_posttrain_and_wsp_calib.json`

Runs cleanly on CPU in both local workspaces (with `checkpoints_v2/` present) and
fresh git clones (where gitignored `checkpoints_v2/` `.pt` files are absent).
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

import pytest
import torch
from scipy import stats

from philosopher_v2.checkpoint import assert_privacy_clean

_REPO_ROOT = Path(__file__).resolve().parents[1]
_RESULTS_DIR = _REPO_ROOT / "results"
_CKPTS_V2_DIR = _REPO_ROOT / "checkpoints_v2"

_V4_RESULT_FILES = (
    "exp12_v4_architecture_and_pretrain.json",
    "exp13_v4_rsi_and_wsp.json",
    "exp14_v4_continual_memory_and_evo.json",
    "exp15_v4_tools_research_and_abstention.json",
    "exp16_v4_specialist_posttrain_and_wsp_calib.json",
)


def _load_json_strict(path: Path) -> Any:
    def _reject(val: str) -> Any:
        raise ValueError(f"Non-standard JSON constant {val!r} in {path}")

    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh, parse_constant=_reject)


def _assert_all_finite(obj: Any, loc: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{loc}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{loc}[{i}]")
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        assert math.isfinite(float(obj)), f"Non-finite number at {loc}: {obj!r}"


def _assert_paired_ttest_match(
    va: list[float],
    vb: list[float],
    reported: dict[str, Any],
    *,
    label: str,
    mean_key: str = "mean_diff",
    p_key: str = "p_two_sided",
) -> None:
    assert len(va) == len(vb) >= 2
    diffs = [x - y for x, y in zip(va, vb)]
    md = sum(diffs) / float(len(diffs))
    sd = statistics.stdev(diffs)
    assert abs(md - float(reported[mean_key])) <= 0.011, f"{label} mean_diff mismatch"
    if sd > 1e-12:
        res = stats.ttest_rel(va, vb)
        assert abs(float(res.statistic) - float(reported["t_stat"])) <= 0.011, f"{label} t_stat mismatch"
        assert abs(float(res.pvalue) - float(reported[p_key])) <= 0.002, f"{label} p_value mismatch"


def test_v4_results_jsons_strict_finite_and_privacy_clean() -> None:
    for fname in _V4_RESULT_FILES:
        path = _RESULTS_DIR / fname
        assert path.is_file(), f"Missing v4.0 result artifact: {fname}"
        data = _load_json_strict(path)
        _assert_all_finite(data, fname)
        assert_privacy_clean(data)

    for exp_sub in ("exp12", "exp13", "exp14", "exp15", "exp16"):
        sub_dir = _CKPTS_V2_DIR / exp_sub
        if sub_dir.is_dir():
            for jf in sorted(sub_dir.glob("*.json")):
                sidecar = _load_json_strict(jf)
                _assert_all_finite(sidecar, f"{exp_sub}/{jf.name}")
                assert_privacy_clean(sidecar)


def test_exp12_part_diag_and_12a_scipy_stats_integrity() -> None:
    data = _load_json_strict(_RESULTS_DIR / "exp12_v4_architecture_and_pretrain.json")
    assert data["experiment"] == "exp12_v4_architecture_and_pretrain"
    assert data["smoke"] is False

    # Part diag: exact param counts, tokenizer atomicity, 5-axis zero-leakage
    diag = data["part_diag"]
    pc500 = diag["v4_500m_param_counts"]
    assert pc500["total_unique_params"] == 501669354
    assert pc500["active_1pass_params"] == 67097066
    assert pc500["active_effective_params"] == 88334522
    assert pc500["weight_tying_verified"] is True

    tok_a = diag["tokenizer_audit"]
    assert tok_a["vocab_size"] == 8192
    assert tok_a["roundtrip_pct"] == 100.0
    assert tok_a["core_ops_100pct_atomic"] is True
    assert tok_a["v4_atomics_100pct_atomic"] is True

    zl = diag["zero_leakage_audit"]
    assert zl["clean"] is True
    for key in (
        "exact_prompt_overlaps",
        "normalized_prompt_overlaps",
        "ood_induce_class_leaks",
        "near_dup_word_hits",
        "near_dup_3gram_hits",
        "holdout_paper_leaks",
        "eval_entity_leaks",
        "numeric_signature_leaks",
    ):
        assert zl[key] == 0, f"exp12 zero-leakage violated on {key}"

    # Part 12A: 5 arms x 3 seeds = 15 runs, exact scipy.stats.ttest_rel verification
    p12a = data["part_12a_ablation12m"]
    arms = p12a["arms"]
    expected_arms = (
        "A0_v3_baseline",
        "A1_auxfree_qk_moonlight",
        "A2_plus_deltaproduct_nh2",
        "A3_full_v4_huginn_mtp_yarn",
        "A3_bad_loop_wreath",
    )
    assert set(arms.keys()) == set(expected_arms)
    skeys = sorted(arms["A0_v3_baseline"]["seeds"].keys(), key=int)
    assert len(skeys) == 3

    for aname in expected_arms:
        seeds = arms[aname]["seeds"]
        avgs = [float(seeds[s]["avg_L1_L3_exact"]) for s in skeys]
        for s in skeys:
            sd = seeds[s]
            c_avg = (float(sd["L1_exact"]) + float(sd["L2_exact"]) + float(sd["L3_exact"])) / 3.0
            assert abs(c_avg - float(sd["avg_L1_L3_exact"])) <= 0.011
        summ = arms[aname]["summary"]
        assert abs(sum(avgs) / 3.0 - float(summ["avg_L1_L3_mean"])) <= 0.011
        assert abs(statistics.stdev(avgs) - float(summ["avg_L1_L3_std"])) <= 0.011

    ptests = p12a["paired_tests"]
    pair_spec = (
        ("A1_vs_A0_avg_L1_L3", "A1_auxfree_qk_moonlight", "A0_v3_baseline"),
        ("A2_vs_A1_avg_L1_L3", "A2_plus_deltaproduct_nh2", "A1_auxfree_qk_moonlight"),
        ("A3_vs_A0_avg_L1_L3", "A3_full_v4_huginn_mtp_yarn", "A0_v3_baseline"),
        ("A3_vs_A3_bad_loop_wreath", "A3_full_v4_huginn_mtp_yarn", "A3_bad_loop_wreath"),
    )
    for label, a_arm, b_arm in pair_spec:
        va = [float(arms[a_arm]["seeds"][s]["avg_L1_L3_exact"]) for s in skeys]
        vb = [float(arms[b_arm]["seeds"][s]["avg_L1_L3_exact"]) for s in skeys]
        _assert_paired_ttest_match(va, vb, ptests[label], label=label, mean_key="mean_delta", p_key="p_value")

    # Independent check: A2 vs A0 significant (p < 0.01, 3/3 seeds)
    va2 = [float(arms["A2_plus_deltaproduct_nh2"]["seeds"][s]["avg_L1_L3_exact"]) for s in skeys]
    va0 = [float(arms["A0_v3_baseline"]["seeds"][s]["avg_L1_L3_exact"]) for s in skeys]
    res_a2_a0 = stats.ttest_rel(va2, va0)
    assert float(res_a2_a0.pvalue) < 0.01
    assert all(x > y for x, y in zip(va2, va0))
    # Honest guard: A3 vs A0 is 2 wins + 1 tie (not 3 wins)
    assert ptests["A3_vs_A0_avg_L1_L3"]["wins"] == 2


def test_exp12_part_12b_flagship_500m_invariants() -> None:
    data = _load_json_strict(_RESULTS_DIR / "exp12_v4_architecture_and_pretrain.json")
    p12b = data["part_12b_flagship500m"]
    assert p12b["completed"] is True
    assert p12b["checkpoint_size_mb"] < 1024.0

    tr = p12b["train"]
    assert sum(tr["pillar_tokens"].values()) == tr["consumed_tokens"] >= 8_000_000
    assert abs(sum(tr["pillar_shares"].values()) - 1.0) <= 0.002
    assert tr["moe_pad_theft_total"] == 0
    assert tr["memory_telemetry"]["mps_driver_allocated_gb"] <= 6.5

    ev = p12b["eval"]
    assert ev["L1_exact"] == 82.22
    assert ev["L2_exact"] == 70.0
    assert ev["L3_exact"] == 38.89
    assert abs((ev["L1_exact"] + ev["L2_exact"] + ev["L3_exact"]) / 3.0 - ev["avg_L1_L3_exact"]) <= 0.011
    assert ev["avg_L1_L3_exact"] == 63.7

    # Huginn R1 -> R2 test-time depth scaling gain
    ht = ev["huginn_test_time_depth"]
    assert ht["R2"]["L2_exact"] > ht["R1"]["L2_exact"]
    assert ht["R2"]["L3_exact"] > ht["R1"]["L3_exact"]

    # Causal <think>, Wreath lock, zero-drop batch parity, MTP parity, reload parity
    abl = ev["ablations_L2"]
    assert abl["think_causal_drop_mask_pp"] >= 60.0
    assert abl["think_corrupt_shuffle"] == 0.0
    assert ev["health"]["wreath"]["snap_clk_ready"] is True
    assert ev["health"]["wreath"]["snap_box_ready"] is True
    assert ev["health"]["moe"]["pad_theft_total"] == 0
    assert ev["health"]["moe"]["mean_drop_rate"] == 0.0

    zd = ev["zero_drop_batch_parity"]
    assert zd["bs1_exact"] == zd["bs16_exact"] == zd["bs32_exact"] == 75.0
    assert zd["max_delta_pp"] == 0.0

    mtp = ev["mtp_speculative_audit"]
    assert mtp["exact_token_seq_match_pct"] == 100.0
    assert mtp["rollback_leakage_max_diff"] == 0.0
    mtp_pl = ev["mtp_prompt_lookup_audit"]
    assert mtp_pl["exact_token_seq_match_pct"] == 100.0
    assert mtp_pl["rollback_leakage_max_diff"] == 0.0
    assert mtp_pl["wall_clock_speedup_x"] > 1.25

    rp = p12b["reload_parity"]
    assert rp["weights_only_true"] is True
    assert rp["delta_pp"] == 0.0


def test_exp13_rsi_and_wsp_scipy_stats_and_invariants() -> None:
    data = _load_json_strict(_RESULTS_DIR / "exp13_v4_rsi_and_wsp.json")
    assert data["experiment"] == "exp13_v4_rsi_and_wsp"
    assert data["smoke"] is False
    seeds = [str(s) for s in data["seeds"]]
    assert len(seeds) == 3

    # Part 13A
    p13a = data["part_13a_rsi_ontology_dag"]
    arm_13a = {
        "R0": "R0_C0_fixed_data",
        "R1": "R1_stepping_stone_sft",
        "R2": "R2_v4_ontology_dag_bounded_dft_rsi",
    }
    for aname in arm_13a.values():
        avgs = [float(p13a["arms"][aname]["seeds"][s]["avg_L1_L3"]) for s in seeds]
        summ = p13a["arms"][aname]["summary"]
        assert abs(sum(avgs) / 3.0 - float(summ["avg_L1_L3_mean"])) <= 0.011
        assert abs(statistics.stdev(avgs) - float(summ["avg_L1_L3_std"])) <= 0.011
    for label, pt in p13a["paired_tests"].items():
        parts = label.split("_")
        a_s, b_s = parts[0], parts[2]
        mk = "_".join(parts[3:])
        va = [float(p13a["arms"][arm_13a[a_s]]["seeds"][s][mk]) for s in seeds]
        vb = [float(p13a["arms"][arm_13a[b_s]]["seeds"][s][mk]) for s in seeds]
        _assert_paired_ttest_match(va, vb, pt, label=label)

    r2_s = p13a["arms"]["R2_v4_ontology_dag_bounded_dft_rsi"]["summary"]
    r1_s = p13a["arms"]["R1_stepping_stone_sft"]["summary"]
    r0_s = p13a["arms"]["R0_C0_fixed_data"]["summary"]
    assert r2_s["avg_L1_L3_mean"] > r1_s["avg_L1_L3_mean"]
    assert r2_s["ood_avg_mean"] > r0_s["ood_avg_mean"]
    assert r2_s["l1_forgetting_pp_mean"] < 0.0  # L1 improved (negative forgetting)

    # Part 13B
    p13b = data["part_13b_targeted_wsp_alphaedit"]
    arm_13b = {
        "W0": "W0_base",
        "W1": "W1_random_diag",
        "W2": "W2_shuffled_delta",
        "W3": "W3_naive_grad_kstep",
        "W4": "W4_v4_alphaedit_wsp",
    }
    w4_s = p13b["arms"]["W4_v4_alphaedit_wsp"]["summary"]
    w3_s = p13b["arms"]["W3_naive_grad_kstep"]["summary"]
    w1_s = p13b["arms"]["W1_random_diag"]["summary"]
    assert w4_s["keep_forgetting_pp_mean"] == 0.0
    assert w4_s["keep_nll_drift_mean"] == 0.0
    assert w4_s["mean_keep_subspace_leak_ratio"] == 0.0
    assert w4_s["prelude_wreath_max_drift"] == 0.0
    assert w1_s["mean_keep_subspace_leak_ratio"] > 0.1  # genuinely measured non-zero
    assert w3_s["mean_keep_subspace_leak_ratio"] > 0.1  # genuinely measured non-zero
    for aname in arm_13b.values():
        for s in seeds:
            assert p13b["arms"][aname]["seeds"][s]["rollback_max_diff"] == 0.0
    for label, pt in p13b["paired_tests"].items():
        parts = label.split("_")
        a_s, b_s = parts[0], parts[2]
        mk = "_".join(parts[3:])
        va = [float(p13b["arms"][arm_13b[a_s]]["seeds"][s][mk]) for s in seeds]
        vb = [float(p13b["arms"][arm_13b[b_s]]["seeds"][s][mk]) for s in seeds]
        _assert_paired_ttest_match(va, vb, pt, label=label)
    assert p13b["paired_tests"]["W4_vs_W3_delta_target_nll_mean"]["p_two_sided"] < 0.05


def test_exp14_continual_memory_and_evo_invariants() -> None:
    data = _load_json_strict(_RESULTS_DIR / "exp14_v4_continual_memory_and_evo.json")
    assert data["experiment"] == "exp14_v4_continual_memory_and_evo"
    assert data["smoke"] is False
    seeds = [str(s) for s in data["seeds"]]
    assert len(seeds) == 3

    p14a = data["part_14a_continual_memory"]
    assert p14a["step0_max_logit_diff"] == 0.0
    arm_14a = {
        "M0": "M0_frozen_base",
        "M1": "M1_naive_online_sgd",
        "M2": "M2_titans_lmm_only",
        "M3": "M3_plastic_experts_lora",
        "M4": "M4_v4_alphaedit_wake_sleep",
        "M5": "M5_unverified_poison_control",
    }
    for aname in arm_14a.values():
        adata = p14a["arms"][aname]
        for s in seeds:
            sr = adata["seeds"][s]
            am = sr["acc_matrix"]
            assert len(am) == 6 and all(len(row) == 6 for row in am)
            assert abs(sum(am[-1]) / 6.0 - float(sr["mean_final_session_pct"])) <= 0.011
            bwt = sum(am[-1][j] - am[j][j] for j in range(5)) / 5.0
            assert abs(bwt - float(sr["bwt_pp"])) <= 0.011
            stab = float(sr["fixed_exam_exact_pct"]) - float(p14a["base_fixed_exam_exact_pct"])
            assert abs(stab - float(sr["fixed_exam_stability_delta_pp"])) <= 0.011

    m4 = p14a["arms"]["M4_v4_alphaedit_wake_sleep"]
    m3 = p14a["arms"]["M3_plastic_experts_lora"]
    m5 = p14a["arms"]["M5_unverified_poison_control"]
    assert m4["summary"]["all_seeds_zero_base_drift"] is True
    assert m4["summary"]["poison_rejection_pct_mean"] == 100.0
    assert m5["summary"]["poison_rejection_pct_mean"] == 0.0
    assert m4["summary"]["mean_final_session_pct"] > m3["summary"]["mean_final_session_pct"]
    assert m4["summary"]["fixed_exam_stability_delta_pp_mean"] > m3["summary"]["fixed_exam_stability_delta_pp_mean"]
    for s in seeds:
        rp = m4["seeds"][s]["reload_parity"]
        assert rp["weights_only_true"] is True
        assert rp["base_hash_verified"] is True
        assert rp["file_size_mb"] <= 50.0
        assert rp["fixed_exam_delta_pp"] == 0.0
        assert rp["s1_delta_pp"] == 0.0

    for label, pt in p14a["paired_tests"].items():
        parts = label.split("_")
        a_s, b_s = parts[0], parts[2]
        mk = "_".join(parts[3:])
        va = [float(p14a["arms"][arm_14a[a_s]]["seeds"][s][mk]) for s in seeds]
        vb = [float(p14a["arms"][arm_14a[b_s]]["seeds"][s][mk]) for s in seeds]
        _assert_paired_ttest_match(va, vb, pt, label=label)

    # Part 14B Evolution Arena
    p14b = data["part_14b_architecture_evolution_arena"]
    assert p14b["completed"] is True
    assert p14b["generation"] == "gen_1"
    assert p14b["promoted"] is True
    assert p14b["prelude_wreath_drift"] == 0.0
    assert p14b["adversarial_corrupt_mutant_rejected"] is True
    s0 = p14b["step0_audit_by_mutation"]
    for mut in ("expand_plastic_slots", "expand_moe_experts", "widen_shared_mlp_net2net"):
        assert s0[mut]["step0_max_logit_diff"] == 0.0
    assert s0["adversarial_corrupt_mutant"]["promoted"] is False
    assert s0["adversarial_corrupt_mutant"]["rejection_reason"].startswith("step0_shock_exceeded:")
    assert p14b["delta_info"]["delta_size_mb"] <= 50.0
    assert p14b["reload_parity"]["weights_only_true"] is True
    assert p14b["reload_parity"]["target_delta_pp"] == 0.0
    assert p14b["reload_parity"]["val_delta_pp"] == 0.0


def test_exp15_tools_research_and_cascaded_abstention_invariants() -> None:
    e12 = _load_json_strict(_RESULTS_DIR / "exp12_v4_architecture_and_pretrain.json")
    data = _load_json_strict(_RESULTS_DIR / "exp15_v4_tools_research_and_abstention.json")
    assert data["experiment"] == "exp15_v4_tools_research_and_abstention"
    assert data["smoke"] is False
    assert data["curated_loaded"] is True

    p15a = data["part_15a_tool_calling_lift"]
    assert p15a["completed"] is True
    assert p15a["security_audit"]["hostile_block_rate_pct"] == 100.0
    assert p15a["security_audit"]["benign_sanity_ok"] is True
    assert p15a["verifiable_formal_probe"]["raw_mental_strict_exact_pct"] == 62.5
    # Core fixed_exam_v1 must agree identically with exp12
    fe15 = p15a["fixed_exam_v1"]
    ev12 = e12["part_12b_flagship500m"]["eval"]
    assert fe15["L1_ans_exact_pct"] == ev12["L1_exact"]
    assert fe15["L2_ans_exact_pct"] == ev12["L2_exact"]
    assert fe15["L3_ans_exact_pct"] == ev12["L3_exact"]

    p15b = data["part_15b_autonomous_research"]
    assert p15b["completed"] is True
    cg = p15b["citation_guard_audit"]
    assert cg["hallucinated_citation_rejected"] is True
    assert cg["missing_rollback_guard_rejected"] is True
    assert cg["grounded_observed_proposal_accepted"] is True
    lt = p15b["live_internet_research_trace"]
    assert lt["live_network_reached"] is True
    assert lt["arxiv_mode"] == "live"
    assert lt["openalex_mode"] == "live"
    assert lt["grounded_proposal_accepted"] is True
    assert lt["citations_grounded"] is True
    assert lt["hallucinated_citation_blocked"] is True

    p15c = data["part_15c_cascaded_abstention"]
    assert p15c["completed"] is True
    cal = p15c["calibration"]
    assert cal["ece_after"] < cal["ece_before"]
    summ = p15c["summary"]
    assert summ["contradiction_hallucination_under_2pct"] is True
    assert summ["contradiction_hallucination_by_arm_pct"]["Unified_Cascaded_3Stage"] == 0.0
    assert summ["stage3_rescued_true_assert_count"] >= 1
    assert (
        summ["true_assert_strict_exact_by_arm_pct"]["Unified_Cascaded_3Stage"]
        > summ["true_assert_strict_exact_by_arm_pct"]["raw"]
    )
    assert (
        summ["fixed_exam_strict_exact_by_arm_pct"]["Unified_Cascaded_3Stage"]
        > summ["fixed_exam_strict_exact_by_arm_pct"]["raw"]
    )


def test_exp16_specialist_posttrain_and_wsp_v3_invariants() -> None:
    data = _load_json_strict(_RESULTS_DIR / "exp16_v4_specialist_posttrain_and_wsp_calib.json")
    assert data["experiment"] == "exp16_v4_specialist_posttrain_and_wsp_calib"
    assert data["smoke"] is False
    seeds = [str(s) for s in data["seeds"]]
    assert len(seeds) == 3

    p16a = data["part_16a_specialist_posttrain"]
    assert p16a["completed"] is True
    assert p16a["zero_leakage_audit"]["both_clean"] is True
    tr = p16a["train"]
    assert tr["obs_mask_audit"]["obs_unmasked_leaks"] == 0
    assert tr["exact_zero_prelude_wreath_drift"] is True
    assert tr["prelude_wreath_max_drift"] == 0.0
    assert tr["core_coda_max_delta"] > 0.0
    assert p16a["reload_parity"]["exact_delta_pp"] == 0.0
    assert p16a["reload_parity"]["weights_only_safe"] is True
    assert p16a["specialist_checkpoint_mb"] < 1024.0

    bef = p16a["before_base"]
    aft = p16a["after_specialist"]
    assert aft["tool_math_json_test"]["valid_tool_call_pct"] > bef["tool_math_json_test"]["valid_tool_call_pct"]
    assert aft["tool_math_json_test"]["valid_tool_call_pct"] == 90.0
    assert aft["internet_research_test"]["query_relevance_pct"] > bef["internet_research_test"]["query_relevance_pct"]
    assert aft["rust_basics_and_rsi_test"]["total_tool_calls"] > bef["rust_basics_and_rsi_test"]["total_tool_calls"]
    assert aft["fixed_exam_v1"]["L1_strict_exact_pct"] > bef["fixed_exam_v1"]["L1_strict_exact_pct"]

    p16b = data["part_16b_calibrated_alphaedit_wsp_v3"]
    assert p16b["completed"] is True
    arm_16b = {
        "W0": "W0_base",
        "W1": "W1_random_diag",
        "W2": "W2_shuffled_delta",
        "W3": "W3_naive_grad_kstep",
        "W4": "W4_calibrated_alphaedit_wsp",
    }
    w4 = p16b["arms"]["W4_calibrated_alphaedit_wsp"]["summary"]
    w3 = p16b["arms"]["W3_naive_grad_kstep"]["summary"]
    assert w4["mean_keep_subspace_leak_ratio"] == 0.0
    assert w4["mean_live_bf16_leak_ratio"] < 0.03
    assert w3["mean_live_bf16_leak_ratio"] > 0.50
    for aname in arm_16b.values():
        assert p16b["arms"][aname]["summary"]["prelude_wreath_max_drift"] == 0.0
        for s in seeds:
            assert p16b["arms"][aname]["seeds"][s]["rollback_max_diff"] == 0.0
    for label, pt in p16b["paired_tests"].items():
        parts = label.split("_")
        a_s, b_s = parts[0], parts[2]
        mk = "_".join(parts[3:])
        va = [float(p16b["arms"][arm_16b[a_s]]["seeds"][s][mk]) for s in seeds]
        vb = [float(p16b["arms"][arm_16b[b_s]]["seeds"][s][mk]) for s in seeds]
        _assert_paired_ttest_match(va, vb, pt, label=label, p_key="p_value")


def test_v4_local_checkpoints_weights_only_disk_budget_and_bit_exact_prelude_freeze() -> None:
    """Validates gitignored local v4.0 checkpoints when present (no-op in clean git clones)."""
    v4_dirs = [_CKPTS_V2_DIR / d for d in ("exp12", "exp13", "exp14", "exp15", "exp16")]
    existing = [d for d in v4_dirs if d.is_dir()]
    if not existing:
        return

    # Combined v4.0 disk budget <= 6.0 GiB
    tot_bytes = sum(p.stat().st_size for d in existing for p in d.rglob("*") if p.is_file())
    assert tot_bytes / float(1024**3) <= 6.0, f"v4.0 checkpoint disk exceeded 6.0 GiB: {tot_bytes}"

    # Verify all compact exp14 Path A & Evo delta checkpoints <= 50 MB and finite via weights_only=True
    exp14_dir = _CKPTS_V2_DIR / "exp14"
    if exp14_dir.is_dir():
        for pt in sorted(exp14_dir.glob("*.pt")):
            assert pt.stat().st_size / float(1024**2) <= 50.0, f"{pt.name} exceeded 50 MB"
            raw = torch.load(pt, map_location="cpu", weights_only=True)
            assert isinstance(raw, dict)
            msd = raw.get("memory_state_dict", {})
            for k, v in msd.items():
                if isinstance(v, torch.Tensor):
                    assert torch.isfinite(v.float()).all(), f"Non-finite {k} in {pt.name}"

    # Verify bit-exact 0.0 Prelude L0-L5 Wreath & base_emb freeze between exp12 and exp16 checkpoints
    c12 = _CKPTS_V2_DIR / "exp12" / "v4_500m_moe_wreath_best.pt"
    c16 = _CKPTS_V2_DIR / "exp16" / "v4_500m_specialist_best.pt"
    if c12.is_file() and c16.is_file():
        assert c12.stat().st_size / float(1024**2) < 1024.0
        assert c16.stat().st_size / float(1024**2) < 1024.0
        r12 = torch.load(c12, map_location="cpu", weights_only=True)
        r16 = torch.load(c16, map_location="cpu", weights_only=True)
        sd12 = r12.get("state_dict", r12.get("model_state_dict", r12))
        sd16 = r16.get("state_dict", r16.get("model_state_dict", r16))
        assert set(sd12.keys()) == set(sd16.keys())
        core_changed = False
        for k in sd12:
            if not isinstance(sd12[k], torch.Tensor):
                continue
            assert torch.isfinite(sd12[k].float()).all(), f"Non-finite {k} in exp12 ckpt"
            assert torch.isfinite(sd16[k].float()).all(), f"Non-finite {k} in exp16 ckpt"
            diff = float((sd16[k].float() - sd12[k].float()).abs().max().item())
            if any(k.startswith(f"enc_blocks.{i}.") for i in range(6)) or k in ("base_emb.weight", "base_head.weight"):
                assert diff == 0.0, f"Frozen Prelude/Emb tensor {k} drifted by {diff}"
            elif any(k.startswith(f"enc_blocks.{i}.") for i in range(6, 12)) and diff > 0.0:
                core_changed = True
        assert core_changed, "Expected Core/Coda tensors L6-L11 to update in exp16 specialist checkpoint"
