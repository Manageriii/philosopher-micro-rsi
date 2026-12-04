"""Independent verification of Phase 3 Experiment 8 (`results/exp8_targeted_wsp_v2.json`).

Enforces:
  - Privacy cleanliness across the main results JSON and all 10 WSP v2 checkpoint sidecars.
  - Zero NaN/Inf values anywhere in the artifact and zero AST builtin eval/exec in WSP v2 code.
  - Exact 5-seed inventory (`42, 123, 777, 999, 2026`) across BOTH `1.5m` (`1,494,497` base /
    `710,809` WSP) and `12m` (`12,011,441` base / `2,052,193` WSP), plus top-level schema mirror.
  - Zero permanent backbone drift (`0.0`), zero leakage (`clean=True`), `100.0%` cross-skill
    `B_shuffled_delta` donor rate, and Frobenius norm bounds across all 10 runs.
  - Exact independent recomputation of all 5-seed ID & OOD aggregates and all paired Student-t
    falsification tests across both scales and regimes (`16/16` rigorous target NLL wins, honest
    ID success and honest OOD discrete-flip ceiling).
  - Live CPU `weights_only=True` reload of BOTH `wsp_v2_1.5m_seed42.pt` and `wsp_v2_12m_seed42.pt`
    confirming exact param counts, zero gold-trace access (`gold_poison_diff == 0.0`), finite
    bounded LoRA edits, functional vs in-place delta equivalence, and exact `0.0` backbone drift.
"""

from __future__ import annotations

import ast
import json
import math
import statistics
from pathlib import Path

import torch

from philosopher_v2.checkpoint import assert_privacy_clean, load_model_from_checkpoint
from philosopher_v2.ood_benchmarks import build_val_exam_v2
from philosopher_v2.process_verifier import verify_trace
from philosopher_v2.rsi_algorithms import (
    collate_prompt_resp_batch,
    compute_sft_loss,
    paired_rsi_vs_control_stats,
)
from philosopher_v2.tokenizers import PhilosopherV2Tokenizer
from philosopher_v2.wsp_v2 import (
    TargetedWeightSpaceProgrammer,
    WSPv2Config,
    format_aligned_response_text,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP8_JSON = REPO_ROOT / "results" / "exp8_targeted_wsp_v2.json"
EXP8_CKPT_DIR = REPO_ROOT / "checkpoints_v2" / "exp8"
EXPECTED_SEEDS = ("42", "123", "777", "999", "2026")
ARMS = (
    "C0_untouched",
    "B_grad_kstep",
    "B_random_diag",
    "B_shuffled_delta",
    "WSP_v2_Targeted",
    "WSP_v2_2Round",
)
EXPECTED_PARAMS = {
    "1.5m": (1_494_497, 710_809, 8),
    "12m": (12_011_441, 2_052_193, 16),
}


def _assert_all_finite(obj: object, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")


def test_exp8_code_has_no_banned_builtins() -> None:
    banned = {"eval", "exec", "compile", "__import__"}
    for rel in ("philosopher_v2/wsp_v2.py", "exp8_targeted_wsp_v2.py"):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        hits = [
            (n.lineno, n.func.id)
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id in banned
        ]
        assert hits == [], f"Banned builtin calls in {rel}: {hits}"


def test_exp8_results_integrity_stats_and_verdicts() -> None:
    assert EXP8_JSON.exists(), "results/exp8_targeted_wsp_v2.json must exist"
    raw = EXP8_JSON.read_text(encoding="utf-8")
    assert_privacy_clean(raw)
    data = json.loads(raw)
    _assert_all_finite(data)

    assert EXP8_CKPT_DIR.is_dir()
    for jp in sorted(EXP8_CKPT_DIR.glob("wsp_v2_*.json")):
        assert_privacy_clean(jp.read_text(encoding="utf-8"))

    # Top-level schema mirrors 1.5m scale identically
    assert data["per_seed"] == data["scales"]["1.5m"]["per_seed"]
    assert data["aggregated"] == data["scales"]["1.5m"]["aggregated"]
    assert data["paired_falsification_tests"] == data["scales"]["1.5m"]["paired_falsification_tests"]
    assert data["verdict"] == data["scales"]["1.5m"]["verdict"]

    max_edit_norm = float(data["config"]["max_edit_norm"])
    assert max_edit_norm == 1.25

    for scale in ("1.5m", "12m"):
        sb = data["scales"][scale]
        per_seed = sb["per_seed"]
        assert tuple(sorted(per_seed.keys(), key=int)) == EXPECTED_SEEDS
        exp_base_p, exp_wsp_p, _ = EXPECTED_PARAMS[scale]

        for s in EXPECTED_SEEDS:
            sr = per_seed[s]
            assert sr["base_param_count"] == exp_base_p
            assert sr["wsp_param_count"] == exp_wsp_p
            assert sr["base_weight_max_drift"] == 0.0
            assert sr["leakage_audit"]["clean"] is True
            assert (EXP8_CKPT_DIR / f"wsp_v2_{scale}_seed{s}.pt").exists()
            assert (EXP8_CKPT_DIR / f"wsp_v2_{scale}_seed{s}.json").exists()

            for reg in ("id_recovery", "ood_meta_generalization"):
                rb = sr[reg]
                assert rb["n_episodes"] == 16
                assert rb["shuffled_cross_skill_rate_pct"] == 100.0
                assert rb["arms"]["C0_untouched"]["target_strict_exact_pct"] == 0.0
                for arm in ARMS:
                    assert rb["arms"][arm]["mean_layer_frob_norm"] <= max_edit_norm + 1e-4

        pft = sb["paired_falsification_tests"]
        for reg in ("id_recovery", "ood_meta_generalization"):
            # Verify 5-seed means & stds
            for sk in ("diagnosis_acc_pct", "wsp_edit_ms", "grad_kstep_ms"):
                vals = [float(per_seed[s][reg][sk]) for s in EXPECTED_SEEDS]
                st = sb["aggregated"][reg][sk]
                assert abs(st["mean"] - (sum(vals) / len(vals))) < 1e-2
                assert abs(st["std"] - statistics.stdev(vals)) < 1e-2

            # Diagnosis substantially beats 12.5% 8-class chance; 1-round faster than 3-step AdamW
            assert sb["aggregated"][reg]["diagnosis_acc_pct"]["mean"] > 45.0
            assert (
                sb["aggregated"][reg]["grad_kstep_ms"]["mean"]
                / sb["aggregated"][reg]["wsp_edit_ms"]["mean"]
                > 1.4
            )

            for arm in ARMS:
                for mk in (
                    "target_strict_exact_pct",
                    "target_nll_gain_vs_C0",
                    "keep_strict_exact_pct",
                    "keep_forgetting_pp_vs_C0",
                    "mean_layer_frob_norm",
                ):
                    vals = [float(per_seed[s][reg]["arms"][arm][mk]) for s in EXPECTED_SEEDS]
                    st = sb["aggregated"][reg]["arms"][arm][mk]
                    assert abs(st["mean"] - (sum(vals) / len(vals))) < 1e-3
                    assert abs(st["std"] - statistics.stdev(vals)) < 1e-3

            # Exact paired Student-t recomputation across all arms & controls
            for focal in ("WSP_v2_Targeted", "WSP_v2_2Round"):
                ctrls = ("C0_untouched", "B_grad_kstep", "B_random_diag", "B_shuffled_delta")
                if focal == "WSP_v2_2Round":
                    ctrls = ctrls + ("WSP_v2_Targeted",)
                for ctrl in ctrls:
                    key = f"{focal}_vs_{ctrl}"
                    for subk, mk in (
                        ("target_nll_gain", "target_nll_gain_vs_C0"),
                        ("target_strict_exact", "target_strict_exact_pct"),
                        ("keep_strict_exact", "keep_strict_exact_pct"),
                    ):
                        r_v = [float(per_seed[s][reg]["arms"][focal][mk]) for s in EXPECTED_SEEDS]
                        c_v = [float(per_seed[s][reg]["arms"][ctrl][mk]) for s in EXPECTED_SEEDS]
                        calc = paired_rsi_vs_control_stats(r_v, c_v)
                        st = pft[reg][key][subk]
                        assert abs(calc["paired_t"] - st["paired_t"]) < 1e-4
                        assert abs(calc["p_value_two_sided"] - st["p_value_two_sided"]) < 1e-5
                        assert abs(calc["diff"]["mean"] - st["diff"]["mean"]) < 1e-4
                        assert calc["seed_wins"] == st["seed_wins"]
                        assert calc["beats_control_rigorously"] == st["beats_control_rigorously"]

            # Lock all 16/16 rigorous target NLL wins (WSP_v2_Targeted vs all 4 controls)
            for ctrl in ("C0_untouched", "B_grad_kstep", "B_random_diag", "B_shuffled_delta"):
                st_nll = pft[reg][f"WSP_v2_Targeted_vs_{ctrl}"]["target_nll_gain"]
                assert st_nll["beats_control_rigorously"] is True
                assert st_nll["seed_wins"] == "5/5"

        # Lock honest ID success & honest OOD discrete flip ceiling
        assert sb["verdict"]["id_recovery"]["overall_targeted_wsp_success"] is True
        assert sb["verdict"]["id_recovery"]["positive_greedy_flips_all_seeds"] is True
        assert sb["verdict"]["id_recovery"]["less_forgetting_than_grad_kstep"] is True
        assert sb["verdict"]["ood_meta_generalization"]["overall_targeted_wsp_success"] is False


def test_exp8_live_cpu_weights_only_reload_and_invariants() -> None:
    val_exam = build_val_exam_v2(n_per_level=6, trace_tier="tier1", repo_root=str(REPO_ROOT))
    data = json.loads(EXP8_JSON.read_text(encoding="utf-8"))

    # Verify all 10 checkpoint payloads load safely with weights_only=True
    for scale in ("1.5m", "12m"):
        exp_base_p, exp_wsp_p, exp_layers = EXPECTED_PARAMS[scale]
        for s in EXPECTED_SEEDS:
            ckpt = torch.load(
                EXP8_CKPT_DIR / f"wsp_v2_{scale}_seed{s}.pt",
                map_location="cpu",
                weights_only=True,
            )
            assert ckpt["format_version"] == "philosopher_v2_ckpt_1"
            assert ckpt["metadata"]["base_params"] == exp_base_p
            assert ckpt["metadata"]["wsp_params"] == exp_wsp_p
            assert ckpt["metadata"]["wsp_params"] == data["scales"][scale]["per_seed"][s]["wsp_param_count"]

        # Deep live CPU execution check on seed 42 for BOTH 1.5m and 12m
        src_bp = (
            REPO_ROOT / "checkpoints_v2" / "exp4" / "birth_seed42.pt"
            if scale == "1.5m"
            else REPO_ROOT / "checkpoints_v2" / "exp6" / "rsi_B0_sat_seed42.pt"
        )
        tok_p = (
            REPO_ROOT / "checkpoints_v2" / "exp3" / "tokenizer_superbpe_op_atomic.json"
            if scale == "1.5m"
            else REPO_ROOT / "checkpoints_v2" / "exp6" / "tokenizer_superbpe_op_atomic.json"
        )
        base_m, _, _ = load_model_from_checkpoint(src_bp, map_location="cpu")
        base_m.eval()
        snap = {k: v.detach().clone() for k, v in base_m.state_dict().items()}

        ckpt42 = torch.load(
            EXP8_CKPT_DIR / f"wsp_v2_{scale}_seed42.pt",
            map_location="cpu",
            weights_only=True,
        )
        wsp_cfg = WSPv2Config(**ckpt42["config"]["wsp_v2_config"])
        wsp = TargetedWeightSpaceProgrammer(base_m, wsp_cfg).to("cpu")
        wsp.load_state_dict(ckpt42["state_dict"], strict=True)
        wsp.eval()
        assert wsp.count_parameters() == exp_wsp_p

        tok = PhilosopherV2Tokenizer.load(tok_p)
        errs_poison = []
        errs_clean = []
        vrs = []
        eval_recs = []
        for it in val_exam["2"][:3]:
            vr = verify_trace(it["prompt"], "bad think", "999", known_gold=None, mode="process_strict")
            vrs.append(vr)
            base_rec = {
                "prompt": it["prompt"],
                "think": "bad think",
                "ans": "999",
                "resp_text": format_aligned_response_text("bad think", "999"),
            }
            errs_clean.append(base_rec)
            errs_poison.append({**base_rec, "gold_think": "SECRET_POISON", "gold_ans": "SECRET_POISON"})
            eval_recs.append(
                {
                    "prompt": it["prompt"],
                    "think": it["think"],
                    "ans": it["ans"],
                    "resp_text": format_aligned_response_text(it["think"], it["ans"]),
                }
            )

        with torch.no_grad():
            d_clean, _ = wsp.synthesize_edit(base_m, errs_clean, vrs, tok, torch.device("cpu"))
            d_poison, _ = wsp.synthesize_edit(base_m, errs_poison, vrs, tok, torch.device("cpu"))
            assert len(d_clean) == exp_layers

            # 1. Exact zero gold-trace leakage at synthesis time
            gold_diff = max(
                max(
                    float((d_clean[k][0] - d_poison[k][0]).abs().max().item()),
                    float((d_clean[k][1] - d_poison[k][1]).abs().max().item()),
                )
                for k in d_clean
            )
            assert gold_diff == 0.0

            # 2. Finite patches strictly within max_edit_norm
            for _, (dA, dB) in d_clean.items():
                dw = dB @ dA
                assert torch.isfinite(dw).all()
                assert float(dw.norm().item()) <= wsp_cfg.max_edit_norm + 1e-4

            # 3. Functional vs in-place fast_deltas equivalence + exact 0.0 revert drift
            ev_b = collate_prompt_resp_batch(eval_recs, tok, base_m, torch.device("cpu"))
            l_func, _ = compute_sft_loss(base_m, ev_b, reg_loss_weight=0.0, fast_deltas=d_clean)
            base_m.apply_fast_deltas_(d_clean, alpha=1.0)
            l_inp, _ = compute_sft_loss(base_m, ev_b, reg_loss_weight=0.0, fast_deltas=None)
            base_m.revert_fast_deltas_()
            assert abs(float(l_func.item()) - float(l_inp.item())) < 1e-5

            drift = max(
                float((v - snap[k]).abs().max().item()) for k, v in base_m.state_dict().items()
            )
            assert drift == 0.0
