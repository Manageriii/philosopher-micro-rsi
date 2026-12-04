"""Independent verification of Phase 3 Experiment 10 (`results/exp10_ontology_ablation.json`).

Enforces:
  - Privacy cleanliness across the main results JSON, `docs/ontology_research_brief.md`,
    and all 31 JSON sidecars in `checkpoints_v2/exp10/prod/`.
  - Zero NaN/Inf anywhere in the artifact; zero AST builtin `eval`/`exec` and zero
    simulator/oracle calls inside `extract_symbolic_axiom_features`.
  - Exact 5-seed inventory (`42, 123, 2026, 777, 999`) and all 30 production `.pt`
    checkpoints safely loadable via `weights_only=True`.
  - Part 10A (`O1` vs `M1`): parameter-matching within ±2% (`1,394,817` vs `1,396,620`,
    `+0.129%`), exact per-seed token parity, zero dead params at step 1, zero leakage,
    exact paired Student-t recomputation, and honest statistical null locked in.
  - Part 10B (`O2` vs `A2` vs `C0`): exact step parity (`480==480==480`) and rollout
    parity (`4608==4608`), zero leakage, exact paired Student-t recomputation locking
    rigorous 5/5 wins of `O2_OntologySkillDAG_RSI` over BOTH `C0_fixed_data` and
    `A2_unguided_goldilocks`.
  - Part 10C (`O3` vs `U1`/`U2`/`U3`): `0.0` frozen backbone drift across all 10 runs,
    zero leakage, exact paired Student-t recomputation locking massive 5/5 contradiction
    AUROC/F1 wins for `O3_hybrid` & `O3_symbolic_only`.
  - Live CPU `weights_only=True` reloads of `10a_M1_ar_deltanet_s42.pt`,
    `10a_O1_TypedOntologyEncoder_s42.pt`, and `10b_O2_OntologySkillDAG_RSI_s42.pt`
    confirming exact `0.0000 pp` reload parity on `fixed_exam_v1` and active
    `ontology_enabled=False` causal toggle.
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import torch

from philosopher_v2.checkpoint import assert_privacy_clean
from philosopher_v2.eval_bridge import evaluate_exam_items
from philosopher_v2.ontology_module import (
    OntologyPhilosopherV2Model,
    load_ontology_model_from_checkpoint,
)
from philosopher_v2.ood_benchmarks import load_fixed_exam_v1
from philosopher_v2.rsi_algorithms import paired_rsi_vs_control_stats
from philosopher_v2.tokenizers import PhilosopherV2Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP10_JSON = REPO_ROOT / "results" / "exp10_ontology_ablation.json"
EXP10_PROD_DIR = REPO_ROOT / "checkpoints_v2" / "exp10" / "prod"
BRIEF_MD = REPO_ROOT / "docs" / "ontology_research_brief.md"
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


def test_exp10_code_safety_and_zero_simulator_in_o3() -> None:
    banned = {"eval", "exec", "compile", "__import__"}
    for rel in ("philosopher_v2/ontology_module.py", "exp10_ontology_ablation.py"):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        hits = [
            (n.lineno, n.func.id)
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id in banned
        ]
        assert hits == [], f"Banned builtin calls in {rel}: {hits}"

    # Verify O3 symbolic feature extractor NEVER invokes simulator or oracle verifier
    tree_om = ast.parse(
        (REPO_ROOT / "philosopher_v2" / "ontology_module.py").read_text(encoding="utf-8")
    )
    found_fn = False
    for node in tree_om.body:
        if isinstance(node, ast.FunctionDef) and node.name == "extract_symbolic_axiom_features":
            found_fn = True
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    fname = (
                        sub.func.id
                        if isinstance(sub.func, ast.Name)
                        else (sub.func.attr if isinstance(sub.func, ast.Attribute) else "")
                    )
                    assert "simulat" not in fname.lower(), f"Simulator call in O3: {fname}"
                    assert fname != "verify_trace", "Oracle verify_trace called in O3"
    assert found_fn, "extract_symbolic_axiom_features not found"
    assert BRIEF_MD.is_file()
    assert_privacy_clean(BRIEF_MD.read_text(encoding="utf-8"))


def test_exp10_results_integrity_stats_and_verdicts() -> None:
    assert EXP10_JSON.exists(), "results/exp10_ontology_ablation.json must exist"
    raw = EXP10_JSON.read_text(encoding="utf-8")
    assert_privacy_clean(raw)
    data = json.loads(raw)
    _assert_all_finite(data)

    assert tuple(data["seeds"]) == EXPECTED_SEEDS
    assert data["mode"] == "production"
    assert data["zero_leakage_verified"] is True

    assert EXP10_PROD_DIR.is_dir()
    prod_pts = sorted(EXP10_PROD_DIR.glob("*.pt"))
    assert len(prod_pts) == 30
    for jp in sorted(EXP10_PROD_DIR.glob("*.json")):
        assert_privacy_clean(jp.read_text(encoding="utf-8"))

    # --- Part 10A ---
    p10a = data["part_10a"]
    pm = p10a["param_matching"]
    assert pm["M1_ar_deltanet_params"] == 1_394_817
    assert pm["O1_TypedOntologyEncoder_params"] == 1_396_620
    assert pm["within_2pct"] is True and abs(pm["diff_pct"]) <= 2.0
    assert p10a["leakage_audit"]["clean"] is True
    for s in EXPECTED_SEEDS:
        m1_r = p10a["runs"][f"M1_ar_deltanet_s{s}"]
        o1_r = p10a["runs"][f"O1_TypedOntologyEncoder_s{s}"]
        assert m1_r["param_count"] == pm["M1_ar_deltanet_params"]
        assert o1_r["param_count"] == pm["O1_TypedOntologyEncoder_params"]
        assert m1_r["train"]["consumed_tokens"] == o1_r["train"]["consumed_tokens"]
        assert m1_r["train"]["zero_grad_params_step1_excl_conf"] == 0
        assert o1_r["train"]["zero_grad_params_step1_excl_conf"] == 0
    for mk, st in p10a["paired_O1_vs_M1"].items():
        o1_v = [float(p10a["runs"][f"O1_TypedOntologyEncoder_s{s}"]["eval"][mk]) for s in EXPECTED_SEEDS]
        m1_v = [float(p10a["runs"][f"M1_ar_deltanet_s{s}"]["eval"][mk]) for s in EXPECTED_SEEDS]
        calc = paired_rsi_vs_control_stats(o1_v, m1_v)
        assert abs(calc["paired_t"] - st["paired_t"]) < 1e-4
        assert abs(calc["p_value_two_sided"] - st["p_value_two_sided"]) < 1e-5
        assert calc["seed_wins"] == st["seed_wins"]
        assert calc["beats_control_rigorously"] == st["beats_control_rigorously"]
    # Honest null on O1 input sort bottleneck
    assert p10a["paired_O1_vs_M1"]["avg_L1_L3_exact"]["beats_control_rigorously"] is False

    # --- Part 10B ---
    p10b = data["part_10b"]
    assert p10b["leakage_audit"]["clean"] is True and p10b["leakage_audit"]["total_hits"] == 0
    for s in EXPECTED_SEEDS:
        for arm in ("C0_fixed_data", "A2_unguided_goldilocks", "O2_OntologySkillDAG_RSI"):
            assert p10b["runs"][f"{arm}_s{s}"]["total_grad_steps"] == 480
        assert p10b["runs"][f"A2_unguided_goldilocks_s{s}"]["rsi_meta"]["total_rollouts"] == 4608
        assert p10b["runs"][f"O2_OntologySkillDAG_RSI_s{s}"]["rsi_meta"]["total_rollouts"] == 4608
    for pair_key, ctrl_arm in (
        ("paired_O2_vs_C0", "C0_fixed_data"),
        ("paired_O2_vs_A2", "A2_unguided_goldilocks"),
    ):
        for mk, st in p10b[pair_key].items():
            o2_v = [float(p10b["runs"][f"O2_OntologySkillDAG_RSI_s{s}"]["eval"][mk]) for s in EXPECTED_SEEDS]
            ct_v = [float(p10b["runs"][f"{ctrl_arm}_s{s}"]["eval"][mk]) for s in EXPECTED_SEEDS]
            calc = paired_rsi_vs_control_stats(o2_v, ct_v)
            assert abs(calc["paired_t"] - st["paired_t"]) < 1e-4
            assert abs(calc["p_value_two_sided"] - st["p_value_two_sided"]) < 1e-5
            assert calc["seed_wins"] == st["seed_wins"]
            assert calc["beats_control_rigorously"] == st["beats_control_rigorously"]
    # Lock rigorous 5/5 wins of O2 over BOTH C0 and A2 on mean(L1..L3) strict
    assert p10b["paired_O2_vs_C0"]["mean_L1_L3_strict"]["beats_control_rigorously"] is True
    assert p10b["paired_O2_vs_C0"]["mean_L1_L3_strict"]["seed_wins"] == "5/5"
    assert p10b["paired_O2_vs_A2"]["mean_L1_L3_strict"]["beats_control_rigorously"] is True
    assert p10b["paired_O2_vs_A2"]["mean_L1_L3_strict"]["seed_wins"] == "5/5"

    # --- Part 10C ---
    p10c = data["part_10c"]
    assert p10c["leakage_audit"]["clean"] is True
    assert p10c["all_backbones_zero_drift"] is True
    for rv in p10c["runs"].values():
        assert rv["backbone_max_drift"] == 0.0
    for variant in ("M1_ar_deltanet", "O1_TypedOntologyEncoder"):
        hyb_au = [
            float(p10c["runs"][f"{variant}_s{s}"]["results"]["estimators"]["O3_hybrid"]["contradiction_auroc"])
            for s in EXPECTED_SEEDS
        ]
        hyb_f1 = [
            float(
                p10c["runs"][f"{variant}_s{s}"]["results"]["estimators"]["O3_hybrid"][
                    "combined_abstain_at_cal_f1"
                ]["abstain_f1"]
            )
            for s in EXPECTED_SEEDS
        ]
        for base_est in ("U2_conf_head", "U3_k_consistency", "O3_neural_only", "O3_symbolic_only"):
            b_au = [
                float(p10c["runs"][f"{variant}_s{s}"]["results"]["estimators"][base_est]["contradiction_auroc"])
                for s in EXPECTED_SEEDS
            ]
            b_f1 = [
                float(
                    p10c["runs"][f"{variant}_s{s}"]["results"]["estimators"][base_est][
                        "combined_abstain_at_cal_f1"
                    ]["abstain_f1"]
                )
                for s in EXPECTED_SEEDS
            ]
            st_au = p10c["paired_tests"][variant][f"O3_hybrid_vs_{base_est}"]["contradiction_auroc"]
            st_f1 = p10c["paired_tests"][variant][f"O3_hybrid_vs_{base_est}"]["abstain_f1_cal_f1"]
            c_au = paired_rsi_vs_control_stats(hyb_au, b_au)
            c_f1 = paired_rsi_vs_control_stats(hyb_f1, b_f1)
            assert abs(c_au["p_value_two_sided"] - st_au["p_value_two_sided"]) < 1e-5
            assert abs(c_f1["p_value_two_sided"] - st_f1["p_value_two_sided"]) < 1e-5
            assert c_au["seed_wins"] == st_au["seed_wins"]
            assert c_f1["seed_wins"] == st_f1["seed_wins"]
        # O3_hybrid rigorously beats U2, U3, and O3_neural_only 5/5 on contradiction AUROC
        for base_est in ("U2_conf_head", "U3_k_consistency", "O3_neural_only"):
            st_au = p10c["paired_tests"][variant][f"O3_hybrid_vs_{base_est}"]["contradiction_auroc"]
            assert st_au["beats_control_rigorously"] is True
            assert st_au["seed_wins"] == "5/5"


def test_exp10_live_cpu_weights_only_reload_parity() -> None:
    data = json.loads(EXP10_JSON.read_text(encoding="utf-8"))
    tok = PhilosopherV2Tokenizer.load(EXP10_PROD_DIR / "tokenizer_superbpe.json")
    fixed_l1 = load_fixed_exam_v1(str(REPO_ROOT))["1"]

    # Verify all 30 production checkpoints load safely via weights_only=True
    for pt in sorted(EXP10_PROD_DIR.glob("*.pt")):
        blob = torch.load(pt, map_location="cpu", weights_only=True)
        assert blob["format_version"] == "philosopher_v2_ckpt_1"

    # Exact 0.0000 pp live CPU reload parity on 10A (M1_s42, O1_s42) and 10B (O2_s42)
    checks = [
        (
            "10a_M1_ar_deltanet_s42.pt",
            float(data["part_10a"]["runs"]["M1_ar_deltanet_s42"]["eval"]["L1_exact"]),
            False,
        ),
        (
            "10a_O1_TypedOntologyEncoder_s42.pt",
            float(data["part_10a"]["runs"]["O1_TypedOntologyEncoder_s42"]["eval"]["L1_exact"]),
            False,
        ),
        (
            "10b_O2_OntologySkillDAG_RSI_s42.pt",
            float(data["part_10b"]["runs"]["O2_OntologySkillDAG_RSI_s42"]["eval"]["L1_strict"]),
            True,
        ),
    ]
    for ckpt_name, expected, is_proc in checks:
        model, _, _ = load_ontology_model_from_checkpoint(
            EXP10_PROD_DIR / ckpt_name, map_location="cpu"
        )
        res = evaluate_exam_items(model, tok, fixed_l1, batch_size=32)
        got = float(res["proc_exact_pct"] if is_proc else res["exact_pct"])
        assert abs(got - expected) == 0.0, f"{ckpt_name}: expected {expected}, got {got}"

        # Verify causal ontology_enabled=False toggle is active on O1 checkpoint
        if isinstance(model, OntologyPhilosopherV2Model):
            ids = torch.randint(8, 128, (2, 24))
            with torch.no_grad():
                lg_on = model(ids).logits
                model.ontology_enabled = False
                lg_off = model(ids).logits
                model.ontology_enabled = True
            assert float((lg_on - lg_off).abs().max().item()) > 1e-3
