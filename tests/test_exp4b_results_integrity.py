"""Independent verification of Phase 2 Experiment 4b (`results/exp4b_wsp_meta_rsi.json`).

Enforces:
  - Privacy cleanliness across the main results JSON and all 5 WSP checkpoint sidecars.
  - Zero NaN/Inf values anywhere in the artifact.
  - Exact 5-seed inventory (`42, 123, 2026, 777, 999`), exact `312,336` WSP params
    (`20.90%` overhead on `1,494,497` frozen backbone), and all 5 `.pt`/`.json` files.
  - Exact recomputation of 5-seed ID & OOD means/stds and all 16 paired falsification
    Student-t tests (`WSP_MetaRSI` vs `C0_untouched`, `B_grad_kstep`, `B_random_diag`,
    `B_shuffled_delta`).
  - Live CPU `weights_only=True` reload of `wsp_programmer_seed42.pt` confirming exact
    parameter count, finite synthesized LoRA edits within `max_edit_norm`, and `0.0`
    permanent backbone drift after `apply_fast_deltas_` + `revert_fast_deltas_`.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import torch

from philosopher_v2.checkpoint import assert_privacy_clean, load_model_from_checkpoint
from philosopher_v2.ood_benchmarks import build_val_exam_v2
from philosopher_v2.process_verifier import verify_trace
from philosopher_v2.rsi_algorithms import paired_rsi_vs_control_stats
from philosopher_v2.tokenizers import PhilosopherV2Tokenizer
from philosopher_v2.weight_space_prog import WSPConfig, WeightSpaceProgrammer

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP4B_JSON = REPO_ROOT / "results" / "exp4b_wsp_meta_rsi.json"
EXP4B_CKPT_DIR = REPO_ROOT / "checkpoints_v2" / "exp4b"
EXPECTED_SEEDS = ("42", "123", "777", "999", "2026")
ARMS = ("C0_untouched", "B_grad_kstep", "B_random_diag", "B_shuffled_delta", "WSP_MetaRSI")


def _assert_all_finite(obj: object, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")


def test_exp4b_results_integrity_stats_and_cpu_reload() -> None:
    assert EXP4B_JSON.exists(), "results/exp4b_wsp_meta_rsi.json must exist"
    raw = EXP4B_JSON.read_text(encoding="utf-8")
    assert_privacy_clean(raw)
    data = json.loads(raw)
    _assert_all_finite(data)

    assert EXP4B_CKPT_DIR.is_dir()
    for jp in sorted(EXP4B_CKPT_DIR.glob("*.json")):
        assert_privacy_clean(jp.read_text(encoding="utf-8"))

    per_seed = data["per_seed"]
    assert tuple(sorted(per_seed.keys(), key=int)) == EXPECTED_SEEDS

    for s in EXPECTED_SEEDS:
        sr = per_seed[s]
        assert sr["base_param_count"] == 1_494_497
        assert sr["wsp_param_count"] == 312_336
        assert abs(sr["wsp_overhead_pct"] - 20.9) <= 0.02
        assert (EXP4B_CKPT_DIR / f"wsp_programmer_seed{s}.pt").exists()
        assert (EXP4B_CKPT_DIR / f"wsp_programmer_seed{s}.json").exists()

    # Exact recomputation of 5-seed ID & OOD aggregates and paired falsification tests
    pft = data["paired_falsification_tests"]
    for split in ("id_recovery", "ood_meta_generalization"):
        for sk in ("diagnosis_acc_pct", "wsp_edit_ms", "grad_kstep_ms"):
            vals = [float(per_seed[s][split][sk]) for s in EXPECTED_SEEDS]
            st = data["aggregated"][split][sk]
            assert abs(st["mean"] - (sum(vals) / len(vals))) < 1e-3
            assert abs(st["std"] - statistics.stdev(vals)) < 1e-3
        # Diagnosis accuracy beats 12.5% 8-class chance substantially on both ID and OOD
        assert data["aggregated"][split]["diagnosis_acc_pct"]["mean"] > 40.0
        # WSP single-pass edit is >2.5x faster than 3-step gradient baseline
        assert (
            data["aggregated"][split]["grad_kstep_ms"]["mean"]
            / data["aggregated"][split]["wsp_edit_ms"]["mean"]
            > 2.5
        )

        for arm in ARMS:
            for mk in (
                "target_strict_exact_pct",
                "target_nll_gain_vs_C0",
                "keep_strict_exact_pct",
                "keep_forgetting_nll_vs_C0",
            ):
                vals = [float(per_seed[s][split]["arms"][arm][mk]) for s in EXPECTED_SEEDS]
                st = data["aggregated"][split]["arms"][arm][mk]
                assert abs(st["mean"] - (sum(vals) / len(vals))) < 1e-3
                assert abs(st["std"] - statistics.stdev(vals)) < 1e-3

        for ctrl in ("C0_untouched", "B_grad_kstep", "B_random_diag", "B_shuffled_delta"):
            key = f"WSP_vs_{ctrl}"
            for subk, mk in (
                ("target_nll_gain", "target_nll_gain_vs_C0"),
                ("target_strict_exact", "target_strict_exact_pct"),
            ):
                r_v = [float(per_seed[s][split]["arms"]["WSP_MetaRSI"][mk]) for s in EXPECTED_SEEDS]
                c_v = [float(per_seed[s][split]["arms"][ctrl][mk]) for s in EXPECTED_SEEDS]
                calc = paired_rsi_vs_control_stats(r_v, c_v)
                st = pft[split][key][subk]
                assert abs(calc["paired_t"] - st["paired_t"]) < 1e-3
                assert abs(calc["p_value_two_sided"] - st["p_value_two_sided"]) < 1e-5
                assert calc["seed_wins"] == st["seed_wins"]
                assert calc["beats_control_rigorously"] == st["beats_control_rigorously"]

        # Honest falsification findings locked in:
        # 1) WSP rigorously improves target NLL over C0_untouched (5/5, p < 0.005)
        assert pft[split]["WSP_vs_C0_untouched"]["target_nll_gain"]["beats_control_rigorously"] is True
        # 2) WSP does NOT rigorously beat B_random_diag or B_shuffled_delta
        assert pft[split]["WSP_vs_B_random_diag"]["target_nll_gain"]["beats_control_rigorously"] is False
        assert pft[split]["WSP_vs_B_shuffled_delta"]["target_nll_gain"]["beats_control_rigorously"] is False

    # Live CPU weights_only=True reload + edit synthesis + zero permanent drift check
    base_m, _, _ = load_model_from_checkpoint(
        REPO_ROOT / "checkpoints_v2" / "exp4" / "birth_seed42.pt", map_location="cpu"
    )
    base_m.eval()
    snap = {k: v.detach().clone() for k, v in base_m.state_dict().items()}
    ckpt = torch.load(
        EXP4B_CKPT_DIR / "wsp_programmer_seed42.pt", map_location="cpu", weights_only=True
    )
    wsp_cfg = WSPConfig(**ckpt["config"]["wsp_config"])
    wsp = WeightSpaceProgrammer(base_m, wsp_cfg).to("cpu")
    wsp.load_state_dict(ckpt["state_dict"])
    wsp.eval()
    assert wsp.count_parameters() == 312_336

    tok = PhilosopherV2Tokenizer.load(
        REPO_ROOT / "checkpoints_v2" / "exp3" / "tokenizer_superbpe_op_atomic.json"
    )
    val_exam = build_val_exam_v2(n_per_level=6, trace_tier="tier1", repo_root=str(REPO_ROOT))
    errs = []
    vrs = []
    for it in val_exam["2"][:3]:
        vr = verify_trace(it["prompt"], "bad think", "999", known_gold=it["ans"], mode="process_strict")
        errs.append(
            {
                "prompt": it["prompt"],
                "think": "bad think",
                "ans": "999",
                "gold_think": it["think"],
                "gold_ans": it["ans"],
            }
        )
        vrs.append(vr)
    with torch.no_grad():
        deltas, _ = wsp.synthesize_edit(base_m, errs, vrs, tok, torch.device("cpu"))
        assert len(deltas) == 8
        for _, (dA, dB) in deltas.items():
            dw = dB @ dA
            assert torch.isfinite(dw).all()
            assert float(dw.norm().item()) <= wsp_cfg.max_edit_norm + 1e-4
        base_m.apply_fast_deltas_(deltas, alpha=1.0)
        base_m.revert_fast_deltas_()
        drift = max(float((v - snap[k]).abs().max().item()) for k, v in base_m.state_dict().items())
        assert drift == 0.0
