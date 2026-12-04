"""Independent verification of Phase 2 Experiment 4c (`results/exp4c_v1_vs_v2_curated_rsi.json`).

Enforces:
  - Privacy cleanliness across the main results JSON and all 25 checkpoint sidecars
    (zero leaked local paths or external curated directory paths).
  - Untouched v1.0 `checkpoints/brain.pt` SHA-256 immutability.
  - Curated dataset zero-leakage (`clean == True`, `2,771` train / `251` test,
    `0` exact & `0` near-duplicate leaks vs `fixed_exam.json` and train/test).
  - Exact 5-seed inventory (`42, 123, 2026, 777, 999`), exact `600` matched grad steps
    (`240` curated + `360` procedural/RSI) across all 4 trained arms × 5 seeds, and
    all 25 checkpoints present in `checkpoints_v2/exp4c/`.
  - Exact recomputation of all 5-seed aggregates and all 4 paired Student-t matrices.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path

from philosopher_v2.checkpoint import assert_privacy_clean
from philosopher_v2.rsi_algorithms import paired_rsi_vs_control_stats

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP4C_JSON = REPO_ROOT / "results" / "exp4c_v1_vs_v2_curated_rsi.json"
EXP4C_CKPT_DIR = REPO_ROOT / "checkpoints_v2" / "exp4c"
BRAIN_SHA256 = "89ff83c1b6c836cba3458cb759e004321409c3da0699d3fa3d275c55214ab1a5"
EXPECTED_SEEDS = ("42", "123", "777", "999", "2026")
ARMS = (
    "v1_0_fixed_data_control",
    "v1_0_better_rsi_curated",
    "v2_0_curated_fixed_control",
    "v2_0_curated_rsi",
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


def test_exp4c_results_integrity_parity_and_stats() -> None:
    assert EXP4C_JSON.exists(), "results/exp4c_v1_vs_v2_curated_rsi.json must exist"
    raw = EXP4C_JSON.read_text(encoding="utf-8")
    assert_privacy_clean(raw)
    data = json.loads(raw)
    _assert_all_finite(data)

    # Untouched v1.0 brain.pt immutability
    actual_sha = hashlib.sha256((REPO_ROOT / "checkpoints" / "brain.pt").read_bytes()).hexdigest()
    assert actual_sha == BRAIN_SHA256
    assert data["integrity_checks"]["brain_pt_sha256"] == BRAIN_SHA256
    assert data["integrity_checks"]["brain_pt_sha256_unchanged"] is True

    # Checkpoint & sidecar privacy + inventory (25 .pt + 25 .json)
    assert EXP4C_CKPT_DIR.is_dir()
    pt_files = sorted(EXP4C_CKPT_DIR.glob("*.pt"))
    json_files = sorted(EXP4C_CKPT_DIR.glob("*.json"))
    assert len(pt_files) >= 25
    assert len(json_files) >= 25
    for jp in json_files:
        assert_privacy_clean(jp.read_text(encoding="utf-8"))

    # Curated zero-leakage audit
    cs = data["curated_stats"]
    assert cs["total_clean_train"] == 2771
    assert cs["total_clean_test"] == 251
    la = cs["leakage_audit"]
    assert la["clean"] is True
    assert la["train_vs_exam_exact"] == 0 and la["train_vs_exam_near"] == 0
    assert la["train_vs_test_exact"] == 0 and la["train_vs_test_near"] == 0

    # Exact 5-seed inventory & 600-step (240 curated + 360 proc/RSI) parity
    per_seed = data["per_seed"]
    assert tuple(sorted(per_seed.keys(), key=int)) == EXPECTED_SEEDS
    for s in EXPECTED_SEEDS:
        assert (EXP4C_CKPT_DIR / f"v2_0_birth_seed{s}.pt").exists()
        for arm in ARMS:
            ar = per_seed[s][arm]
            ti = ar["train_info"]
            assert ti["total_grad_steps"] == 600
            assert ti["curated_grad_steps"] == 240
            assert ti["total_grad_steps"] - ti["curated_grad_steps"] == 360
            assert (REPO_ROOT / ar["checkpoint_rel"]).exists()

    # Exact recomputation of 5-seed aggregates
    for arm in ARMS:
        arm_keys = sorted(per_seed["42"][arm]["eval"]["headline"].keys())
        for mk in arm_keys:
            vals = [float(per_seed[s][arm]["eval"]["headline"][mk]) for s in EXPECTED_SEEDS]
            st = data["aggregated"][arm][mk]
            assert abs(st["mean"] - (sum(vals) / len(vals))) < 1e-3
            assert abs(st["std"] - statistics.stdev(vals)) < 1e-3

    # Exact recomputation of all 4 paired 5-seed Student-t comparisons
    pairs_map = {
        "v1_better_rsi_vs_v1_fixed": ("v1_0_better_rsi_curated", "v1_0_fixed_data_control"),
        "v2_rsi_vs_v2_fixed": ("v2_0_curated_rsi", "v2_0_curated_fixed_control"),
        "v2_rsi_vs_v1_better_rsi": ("v2_0_curated_rsi", "v1_0_better_rsi_curated"),
        "v2_fixed_vs_v1_fixed": ("v2_0_curated_fixed_control", "v1_0_fixed_data_control"),
    }
    for pname, (cand, ctrl) in pairs_map.items():
        for mk, st in data["paired_comparisons"][pname].items():
            rv = [float(per_seed[s][cand]["eval"]["headline"][mk]) for s in EXPECTED_SEEDS]
            cv = [float(per_seed[s][ctrl]["eval"]["headline"][mk]) for s in EXPECTED_SEEDS]
            calc = paired_rsi_vs_control_stats(rv, cv)
            assert abs(calc["paired_t"] - st["paired_t"]) < 1e-3
            assert abs(calc["p_value_two_sided"] - st["p_value_two_sided"]) < 1e-5
            assert calc["seed_wins"] == st["seed_wins"]
            assert calc["beats_control_rigorously"] == st["beats_control_rigorously"]

    # Lock key empirical findings:
    # 1) v2_rsi rigorously beats v1_better_rsi 5/5 on L1_strict, L3_strict, and ai_think_38_word_f1
    v2_vs_v1 = data["paired_comparisons"]["v2_rsi_vs_v1_better_rsi"]
    assert v2_vs_v1["L1_strict_exact"]["beats_control_rigorously"] is True
    assert v2_vs_v1["L3_strict_exact"]["beats_control_rigorously"] is True
    assert v2_vs_v1["ai_think_38_word_f1"]["beats_control_rigorously"] is True
    # 2) External RSI on v1.0 does not rigorously beat v1_fixed on L1/L2/L3
    v1_cmp = data["paired_comparisons"]["v1_better_rsi_vs_v1_fixed"]
    assert v1_cmp["L1_strict_exact"]["beats_control_rigorously"] is False
    assert v1_cmp["L2_strict_exact"]["beats_control_rigorously"] is False
    assert v1_cmp["L3_strict_exact"]["beats_control_rigorously"] is False
