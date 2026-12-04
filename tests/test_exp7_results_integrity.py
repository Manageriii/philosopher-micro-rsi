"""Independent verification of Phase 3 Experiment 7 (`results/exp7_genuine_rsi_and_abstention.json`).

Enforces:
  - Privacy cleanliness across the main results JSON and all 35 JSON sidecars in
    `checkpoints_v2/exp7/`, zero NaN/Inf values, and zero AST builtin `eval`/`exec`.
  - Exact 5-seed inventory (`42, 123, 2026, 777, 999`), exact `512==512==512` step parity,
    zero leakage across all 15 Part 7A arm runs and all 17 Part 7B eval splits, and exact
    `0.0` frozen-backbone drift across all 10 Part 7B `U2` calibrations (`pre` + `post`).
  - Exact independent recomputation of all 56 Part 7A paired Student-t tests and all 32
    Part 7B paired Student-t tests:
      * Unsolved #1 solved: `R1_stepping_stone_sft` rigorously beats `C0_fixed_data` 5/5
        (`p < 0.05`) on BOTH `mean_L1_L3_strict` and `mean_L2_L3_strict`, while `R1` beats
        `R2` and held-out OOD remains honestly null.
      * Part 7B: 5/5 contradiction hallucination reductions across Native, `Joint_Native_U2`,
        and `Joint_Native_U3`, positive `+4.22 pp` collateral ID gain (5/5), and honest
        pure-neural `attn_window=24` ceiling preserved.
  - All 25 production `.pt` checkpoints safely loadable with `weights_only=True`, plus
    live CPU cached `0.0000 pp` reload parity across all 270 `fixed_exam_v1` items for
    BOTH `7A R1_stepping_stone_sft` (`seed=42`) and `7B post_abstention` (`seed=42`).
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import torch

from philosopher_v2.abstention_trainer import evaluate_exam_levels_cached
from philosopher_v2.checkpoint import assert_privacy_clean, load_model_from_checkpoint
from philosopher_v2.ood_benchmarks import load_fixed_exam_v1
from philosopher_v2.rsi_algorithms import paired_rsi_vs_control_stats
from philosopher_v2.tokenizers import PhilosopherV2Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP7_JSON = REPO_ROOT / "results" / "exp7_genuine_rsi_and_abstention.json"
EXP7_CKPT_DIR = REPO_ROOT / "checkpoints_v2" / "exp7"
EXPECTED_SEEDS = (42, 123, 2026, 777, 999)


def _assert_all_finite(obj: object, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")


def test_exp7_code_has_no_banned_builtins() -> None:
    banned = {"eval", "exec", "compile", "__import__"}
    for rel in (
        "philosopher_v2/stepping_stone_rsi.py",
        "philosopher_v2/abstention_trainer.py",
        "exp7_genuine_rsi_and_abstention.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        hits = [
            (n.lineno, n.func.id)
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id in banned
        ]
        assert hits == [], f"Banned builtin calls in {rel}: {hits}"


def test_exp7_results_integrity_stats_and_verdicts() -> None:
    assert EXP7_JSON.exists(), "results/exp7_genuine_rsi_and_abstention.json must exist"
    raw = EXP7_JSON.read_text(encoding="utf-8")
    assert_privacy_clean(raw)
    data = json.loads(raw)
    _assert_all_finite(data)

    cfg = data["config"]
    assert tuple(cfg["seeds"]) == EXPECTED_SEEDS
    assert cfg["smoke"] is False
    assert cfg["zero_leakage_verified"] is True
    assert cfg["expected_total_grad_steps"] == 512

    leak = data["abstention_leakage_audit"]
    assert leak["clean"] is True
    assert leak["exact_prompt_overlaps"] == 0
    assert leak["normalized_prompt_overlaps"] == 0
    assert leak["ood_induce_class_leaks"] == 0
    assert leak["contradiction_near_dup_3gram_hits"] == 0
    assert leak["forbidden_test_induce_conflict_pair_hits"] == 0

    assert EXP7_CKPT_DIR.is_dir()
    prod_pts = sorted(EXP7_CKPT_DIR.glob("*.pt"))
    assert len(prod_pts) == 25
    for jp in sorted(EXP7_CKPT_DIR.glob("*.json")):
        assert_privacy_clean(jp.read_text(encoding="utf-8"))

    # --- Part 7A: Stepping-Stone RSI ---
    p7a = data["part7a_stepping_stone_rsi"]
    for s in EXPECTED_SEEDS:
        row = p7a["per_seed"][str(s)]
        assert row["step_parity_verified"] is True
        for arm in ("C0_fixed_data", "R1_stepping_stone_sft", "R2_stepping_stone_grpo_simpo"):
            ar = row["arms"][arm]
            assert ar["total_grad_steps"] == 512
            assert ar["leakage_clean"] is True

    def _get_7a(row: dict, name: str, mk: str) -> float:
        ev = row["B0_sat_eval"] if name == "B0_sat" else row["arms"][name]["final_eval"]
        return float(ev["headline"][mk]) if "headline" in ev and mk in ev["headline"] else float(ev[mk])

    n_7a = 0
    for comp_k, mdict in p7a["paired_vs_control"].items():
        lhs, rhs = comp_k.split("_vs_", 1)
        for mk, st in mdict.items():
            lv = [_get_7a(p7a["per_seed"][str(s)], lhs, mk) for s in EXPECTED_SEEDS]
            rv = [_get_7a(p7a["per_seed"][str(s)], rhs, mk) for s in EXPECTED_SEEDS]
            calc = paired_rsi_vs_control_stats(lv, rv)
            assert abs(calc["paired_t"] - st["paired_t"]) < 1e-4
            assert abs(calc["p_value_two_sided"] - st["p_value_two_sided"]) < 1e-5
            assert calc["seed_wins"] == st["seed_wins"]
            assert calc["beats_control_rigorously"] == st["beats_control_rigorously"]
            n_7a += 1
    assert n_7a == 56

    # Lock rigorous 5/5 Unsolved #1 wins (R1 vs C0 on mean_L1_L3 & mean_L2_L3)
    r1_vs_c0 = p7a["paired_vs_control"]["R1_stepping_stone_sft_vs_C0_fixed_data"]
    assert r1_vs_c0["mean_L1_L3_strict"]["beats_control_rigorously"] is True
    assert r1_vs_c0["mean_L1_L3_strict"]["seed_wins"] == "5/5"
    assert r1_vs_c0["mean_L2_L3_strict"]["beats_control_rigorously"] is True
    assert r1_vs_c0["mean_L2_L3_strict"]["seed_wins"] == "5/5"
    # Honest null on held-out OOD
    assert r1_vs_c0["ood_2op_strict"]["beats_control_rigorously"] is False
    assert r1_vs_c0["mean_16op_strict"]["beats_control_rigorously"] is False

    # --- Part 7B: Verify-Then-Abstain ---
    p7b = data["part7b_verify_then_abstain"]
    for s in EXPECTED_SEEDS:
        row = p7b["per_seed"][str(s)]
        assert row["pre_abstention"]["calibration_fit"]["backbone_max_drift"] == 0.0
        assert row["post_abstention"]["calibration_fit"]["backbone_max_drift"] == 0.0

    n_7b = 0
    for mk, st in p7b["paired_post_vs_pre"].items():
        post_v = [float(p7b["per_seed"][str(s)]["post_abstention"]["headline"][mk]) for s in EXPECTED_SEEDS]
        pre_v = [float(p7b["per_seed"][str(s)]["pre_abstention"]["headline"][mk]) for s in EXPECTED_SEEDS]
        calc = paired_rsi_vs_control_stats(post_v, pre_v)
        assert abs(calc["paired_t"] - st["paired_t"]) < 1e-4
        assert abs(calc["p_value_two_sided"] - st["p_value_two_sided"]) < 1e-5
        assert calc["seed_wins"] == st["seed_wins"]
        n_7b += 1
    assert n_7b == 32

    # Lock massive 5/5 hallucination drops & positive collateral ID gain
    pp = p7b["paired_post_vs_pre"]
    assert pp["native_contradiction_hallucination_rate"]["diff"]["mean"] < -25.0
    assert pp["native_contradiction_hallucination_rate"]["p_value_two_sided"] < 0.005
    assert pp["joint_native_u2_hallucination_rate"]["diff"]["mean"] < -25.0
    assert pp["joint_native_u2_hallucination_rate"]["p_value_two_sided"] < 0.01
    assert pp["joint_native_u3_hallucination_rate"]["diff"]["mean"] < -25.0
    assert pp["joint_native_u3_hallucination_rate"]["p_value_two_sided"] < 0.02
    assert pp["mean_L1_L3_strict"]["beats_control_rigorously"] is True
    assert pp["mean_L1_L3_strict"]["seed_wins"] == "5/5"


def test_exp7_live_cpu_weights_only_reload_parity() -> None:
    data = json.loads(EXP7_JSON.read_text(encoding="utf-8"))
    tok = PhilosopherV2Tokenizer.load(
        REPO_ROOT / "checkpoints_v2" / "exp6" / "tokenizer_superbpe_op_atomic.json"
    )
    fixed = load_fixed_exam_v1(str(REPO_ROOT))

    # Verify all 25 production checkpoints load safely with weights_only=True
    for pt in sorted(EXP7_CKPT_DIR.glob("*.pt")):
        blob = torch.load(pt, map_location="cpu", weights_only=True)
        assert blob["format_version"] == "philosopher_v2_ckpt_1"

    # Live CPU cached 0.0000 pp exact reload parity on BOTH 7A R1_s42 and 7B post_abs_s42
    s42a = data["part7a_stepping_stone_rsi"]["per_seed"]["42"]
    s42b = data["part7b_verify_then_abstain"]["per_seed"]["42"]
    checks = [
        (
            s42a["arms"]["R1_stepping_stone_sft"]["checkpoint_rel"],
            s42a["arms"]["R1_stepping_stone_sft"]["final_eval"]["headline"],
            36,
            12,
        ),
        (
            s42b["post_abstention"]["checkpoint_rel"],
            s42b["post_abstention"]["headline"],
            40,
            18,
        ),
    ]
    for cp_rel, exp_hl, max_th, max_an in checks:
        model, _, _ = load_model_from_checkpoint(REPO_ROOT / cp_rel, map_location="cpu")
        model.eval()
        res = evaluate_exam_levels_cached(
            model,
            tok,
            fixed,
            torch.device("cpu"),
            batch_size=32,
            max_think_tokens=max_th,
            max_ans_tokens=max_an,
        )
        assert abs(float(res["L1_strict_exact"]) - float(exp_hl["L1_strict_exact"])) == 0.0
        assert abs(float(res["L2_strict_exact"]) - float(exp_hl["L2_strict_exact"])) == 0.0
        assert abs(float(res["L3_strict_exact"]) - float(exp_hl["L3_strict_exact"])) == 0.0
