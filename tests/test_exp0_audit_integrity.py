"""Phase 0 Audit Integrity Suite: verifies exp0_audit.py and results/exp0_baseline_audit.json."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

import exp0_audit


_REPO_ROOT = Path(__file__).resolve().parents[1]
_AUDIT_JSON_PATH = _REPO_ROOT / "results" / "exp0_baseline_audit.json"
_EXPECTED_BRAIN_SHA256 = "89ff83c1b6c836cba3458cb759e004321409c3da0699d3fa3d275c55214ab1a5"


def _load_strict(path: Path) -> Any:
    def _reject(val: str) -> Any:
        raise ValueError(f"Non-standard JSON constant {val!r}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject)


def _assert_finite(obj: Any, loc: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite(v, f"{loc}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_finite(v, f"{loc}[{i}]")
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        assert math.isfinite(float(obj)), f"Non-finite number at {loc}: {obj!r}"


def test_exp0_baseline_audit_json_schema_and_key_facts() -> None:
    assert _AUDIT_JSON_PATH.is_file(), "Missing results/exp0_baseline_audit.json"
    audit = _load_strict(_AUDIT_JSON_PATH)
    _assert_finite(audit)

    expected_top = {
        "meta",
        "environment_and_repo",
        "model_architecture_audit",
        "baseline_reproduction",
        "leakage_audit",
        "defect_and_gradient_audit",
        "causal_ablations",
        "headline_summary",
    }
    assert expected_top.issubset(set(audit.keys()))

    # Checkpoint SHA256 and param count
    assert (
        audit["environment_and_repo"]["artifact_sha256"]["checkpoints/brain.pt"]["sha256"]
        == _EXPECTED_BRAIN_SHA256
    )
    arch = audit["model_architecture_audit"]
    assert arch["total_params"] == 1_521_659
    assert arch["weight_tying_enabled"] is False
    assert sum(v["params"] for v in arch["logical_group_breakdown"].values()) == 1_521_659

    # Baseline reproduction & rollback flag desync (Bug #6) + prose parity (Bug #7)
    br = audit["baseline_reproduction"]
    assert br["instrumented_wrapper_max_abs_diff"] < 1e-6
    assert br["scoreboard_from_rsi_state"]["S10_elitist_rollback_triggered"] is True
    for k, delta in br["delta_pre_rollback_s9_flags_vs_s10_logged"].items():
        assert abs(delta) < 1e-5, f"Pre-rollback S9 flags did not reproduce {k}: delta={delta}"
    assert br["delta_saved_s10_flags_vs_s10_logged"]["L3_exact_pp"] == pytest.approx(100.0 / 90.0, abs=1e-3)

    cpu_par = br["batched_vs_unbatched_parity"]["cpu"]
    assert cpu_par["L1"]["exact_parity"] is True
    assert cpu_par["L2"]["exact_parity"] is True
    assert cpu_par["L3"]["exact_parity"] is True
    assert cpu_par["ai_think_prose_mode"]["exact_parity"] is False
    assert cpu_par["ai_think_prose_mode"]["token_mismatch_rows"] == 48

    # Leakage & functional-equivalence overlap audit
    la = audit["leakage_audit"]
    for sp in ("L1", "L2", "L3", "ai_think"):
        assert la["exam_vs_vault_overlap"][sp]["exact_prompt_match_count"] == 0
        assert la["exam_vs_vault_overlap"][sp]["normalized_prompt_match_count"] == 0
    assert la["fixed_exam_integrity"]["within_exam_duplicate_prompts"]["ai_think"] == 42

    l2_ind = la["exam_vs_vault_overlap"]["L2"]["induce_overlap"]
    l3_ind = la["exam_vs_vault_overlap"]["L3"]["induce_overlap"]
    assert l2_ind["func_class_in_bootstrap_L1_count"] == 7
    assert l2_ind["func_class_in_self_play_unique_count"] == 21
    assert l2_ind["func_class_in_self_play_any_consistent_count"] == 24
    assert l3_ind["func_class_in_bootstrap_L1_count"] == 4
    assert l3_ind["func_class_in_self_play_unique_count"] == 8

    # Gradient-flow & mixing defects
    ga = audit["defect_and_gradient_audit"]["encoder_and_gradients"]
    assert ga["encoder_layers_1_to_19_mixing"]["zero_token_mixing_confirmed"] is True
    assert ga["encoder_layers_1_to_19_mixing"]["end_to_end_receptive_field_from_raw_emb"]["max_grad_norm_for_lag_ge_4"] == 0.0
    assert ga["layer20_h_deep_isolation"]["layer20_gears_depend_on_h_deep"] is False
    assert ga["layer20_h_deep_isolation"]["algebraic_mode_h_deep_prefix_tokens_zero_grad"] is True

    # Reward-hacking audit & causal ablations
    sp_traces = audit["defect_and_gradient_audit"]["winning_traces_reward_hacking"]["self_play_winning_traces"]
    assert sp_traces["total_self_play_traces"] == 623
    assert sp_traces["ans_verified_correct_count"] == 623
    assert sp_traces["think_invalid_count"] == 220

    hs = audit["headline_summary"]
    assert hs["think_attn_blocked_passes_1_3_only_L1_delta_pp"] == pytest.approx(0.0, abs=1e-6)
    assert hs["think_attn_blocked_pass0_only_L1_delta_pp"] == pytest.approx(-32.222, abs=1e-2)
    assert hs["both_gears_zeroed_L1_delta_pp"] == pytest.approx(-40.0, abs=1e-6)
    assert hs["snapped_both_L1_delta_pp"] == pytest.approx(-27.778, abs=1e-2)


def test_exp0_verify_think_trace_non_vacuous_on_induce() -> None:
    """Regression test for verifier catch #14: verify_think_trace must reject bad induce answers."""
    prompt = "induce: [1,2,3] -> [3,2,1] ; [4,5,6] -> [6,5,4] ; [0,1,2] ->"
    good = exp0_audit.verify_think_trace("induce", prompt, "rule reverse -> 2,1,0", "2,1,0", level=1)
    bad_ans = exp0_audit.verify_think_trace("induce", prompt, "rule reverse -> 2,1,0", "99,99,99", level=1)
    bad_think = exp0_audit.verify_think_trace("induce", prompt, "rule swap01 -> 1,0,2", "2,1,0", level=1)

    assert good["ans_ok"] is True and good["think_valid"] is True
    assert bad_ans["ans_ok"] is False and bad_ans["think_valid"] is False
    assert bad_think["ans_ok"] is True and bad_think["think_valid"] is False
