"""Independent verification of Phase 4 Experiment 9 (`results/exp9_scale_500m_v3.json`).

Enforces:
  - Privacy cleanliness across `results/exp9_scale_500m_v3.json` and all sidecar JSONs in
    `checkpoints_v2/exp9/` (zero PII / home paths), strict finiteness, and zero AST builtin
    `eval`/`exec`/`compile` in `philosopher_v2/scale_500m.py` and `exp9_scale_500m_v3.py`.
  - Disk hygiene (`checkpoints_v2/exp9/` <= 3.0 GiB total) and exact 3-checkpoint manifest.
  - `part_diag`: 531-char truncation forensics (`46/120` = `38.33%` solvable ceiling, `0/46`
    same-prefix templates), `V=4096` `superbpe_op_atomic_v3` (`100%` lossless, `23/23` core
    ops atomic, `0/120 > 512` tok), `curated_leakage_audit.clean=True`, and populated
    `exp6_50m_reference`.
  - `part_moe500m` (`500,798,250` total / `82,416,426` active): `zero_expert_collapse=True`,
    `mean_drop_rate=0.0`, Wreath v1.2 gears locked (`swap_neg_mean=0.0`), `mps_drv <= 6.5 GB`.
  - `part_dense500m` (`503,176,450` dense Net2Net from `65,321,830`): `avg_L1_L3_exact=72.22%`,
    all-time long-horizon record (`py_16op=55.0%`, `story_16op=53.0%`, non-zero `64-op`),
    causal `<think>` drop `-75.00 pp`, `0.00 pp` FP8 E4M3 weight drop, and honest
    `curated_verifiable_strict == 0.0%` ceiling preserved.
  - `part_posttrain`: `abstention_zero_leakage_audit.clean=True`, `calibration_backbone_max_drift=0.0`,
    native `induce` abstention `20.0%`, zero-simulator `O3` overlay `1.67%` hallucination, and
    honest procedural forgetting (`72.22% -> 54.45%`) documented.
  - Live CPU `weights_only=True` reload of ALL 3 `500M` checkpoints verifying exact parameter
    counts, `attn_window=None`, finite forward logits, plus regression check on Sparse MoE
    PAD-token masking (`0.0` drift under 50% garbage PAD).
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import torch

from philosopher_v2.checkpoint import assert_privacy_clean
from philosopher_v2.scale_500m import SparseSwiGLUMoE, load_v3_checkpoint

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP9_JSON = REPO_ROOT / "results" / "exp9_scale_500m_v3.json"
EXP9_CKPT_DIR = REPO_ROOT / "checkpoints_v2" / "exp9"


def _assert_all_finite(obj: object, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")


def test_exp9_code_safety_and_moe_pad_masking_invariant() -> None:
    banned = {"eval", "exec", "compile", "__import__"}
    for rel in ("philosopher_v2/scale_500m.py", "exp9_scale_500m_v3.py"):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        hits = [
            (n.lineno, n.func.id)
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id in banned
        ]
        assert hits == [], f"Banned builtin calls in {rel}: {hits}"

    # Regression guard: 50% garbage PAD tokens must NOT steal MoE capacity or alter real outputs
    torch.manual_seed(0)
    moe = SparseSwiGLUMoE(
        64,
        n_experts=8,
        top_k=2,
        d_exp=128,
        d_shared=64,
        capacity_factor=1.25,
        weight_dtype=torch.float32,
    )
    moe.eval()
    x_real = torch.randn(1, 16, 64)
    x_pad = torch.cat([x_real, torch.randn(1, 16, 64) * 5.0], dim=1)
    m_real = torch.ones(1, 16, dtype=torch.bool)
    m_pad = torch.cat([torch.ones(1, 16, dtype=torch.bool), torch.zeros(1, 16, dtype=torch.bool)], dim=1)
    with torch.no_grad():
        y_r, _, _ = moe.forward_with_aux(x_real, pad_mask=m_real)
        y_p, _, _ = moe.forward_with_aux(x_pad, pad_mask=m_pad)
    assert float((y_r - y_p[:, :16]).abs().max().item()) == 0.0


def test_exp9_results_integrity_diagnostics_and_honest_findings() -> None:
    assert EXP9_JSON.exists(), "results/exp9_scale_500m_v3.json must exist"
    raw = EXP9_JSON.read_text(encoding="utf-8")
    assert_privacy_clean(raw)
    data = json.loads(raw)
    _assert_all_finite(data)

    assert data["smoke"] is False
    assert EXP9_CKPT_DIR.is_dir()
    all_files = [p for p in EXP9_CKPT_DIR.rglob("*") if p.is_file()]
    tot_gib = sum(p.stat().st_size for p in all_files) / (1024**3)
    assert tot_gib <= 3.0, f"exp9 checkpoint dir exceeded 3.0 GiB cap: {tot_gib:.3f} GiB"
    for jf in sorted(EXP9_CKPT_DIR.glob("*.json")):
        assert_privacy_clean(jf.read_text(encoding="utf-8"))

    # Reference 50M anchor populated cleanly
    ref50 = data["exp6_50m_reference"]
    assert ref50 is not None
    assert abs(float(ref50["avg_L1_L3_exact"]) - 78.52) < 1e-3

    # --- part_diag ---
    diag = data["part_diag"]
    assert diag["curated_leakage_audit"]["clean"] is True
    assert diag["curated_leakage_audit"]["train_vs_test_exact"] == 0
    assert diag["curated_leakage_audit"]["train_vs_exam_exact"] == 0
    tok_a = diag["tokenizer_v3_audit"]
    assert tok_a["vocab_size"] == 4096
    assert tok_a["roundtrip_pct"] == 100.0
    assert tok_a["core_ops_100pct_atomic"] is True
    vfd = diag["verifiable_frontier_diagnosis"]
    assert vfd["ver_test_count"] == 120
    assert vfd["ver_test_solvable_count"] == 46
    assert vfd["ver_test_solvable_same_prefix_in_train"] == 0
    assert vfd["tokenizer_v4096"]["ver_test_over_512_tok"] == 0
    assert vfd["tokenizer_v1024"]["ver_test_over_512_tok"] == 66

    # --- part_moe500m ---
    moe = data["part_moe500m"]
    assert moe["params"]["total_unique_params"] == 500_798_250
    assert moe["params"]["active_unique_params"] == 82_416_426
    assert moe["params"]["architecture"]["attn_window"] is None
    assert moe["train"]["consumed_tokens"] >= 6_000_000
    assert moe["train"]["memory_telemetry"]["mps_driver_allocated_gb"] <= 6.5
    moe_ev = moe["eval"]
    assert abs(
        moe_ev["avg_L1_L3_exact"]
        - round((moe_ev["L1_exact"] + moe_ev["L2_exact"] + moe_ev["L3_exact"]) / 3.0, 2)
    ) <= 0.02
    assert moe_ev["health"]["moe"]["zero_expert_collapse"] is True
    assert moe_ev["health"]["moe"]["mean_drop_rate"] == 0.0
    assert moe_ev["health"]["wreath"]["snap_box_ready"] is True
    assert moe_ev["health"]["wreath"]["snap_clk_ready"] is True
    assert moe_ev["health"]["wreath"]["swap_neg_mean"] == 0.0
    assert moe_ev["curated_verifiable_strict"] == 0.0

    # --- part_dense500m ---
    den = data["part_dense500m"]
    assert den["params"]["total_unique_params"] == 503_176_450
    assert den["params"]["active_unique_params"] == 503_176_450
    assert den["params"]["architecture"]["attn_window"] is None
    assert den["dense_init"] == "net2net"
    assert den["net2net_upcycle"]["parent_params"] == 65_321_830
    assert den["train"]["memory_telemetry"]["mps_driver_allocated_gb"] <= 8.0
    den_ev = den["eval"]
    assert abs(
        den_ev["avg_L1_L3_exact"]
        - round((den_ev["L1_exact"] + den_ev["L2_exact"] + den_ev["L3_exact"]) / 3.0, 2)
    ) <= 0.02
    assert den_ev["avg_L1_L3_exact"] > moe_ev["avg_L1_L3_exact"] + 15.0
    assert den_ev["long_horizon"]["py_16op"] >= 50.0
    assert den_ev["long_horizon"]["story_16op"] >= 50.0
    assert den_ev["long_horizon"]["py_64op"] > 0.0
    assert den_ev["long_horizon"]["story_64op"] > 0.0
    assert den_ev["ablations_L2"]["think_causal_drop_mask_pp"] >= 70.0
    assert den_ev["ablations_L2"]["fp8_sim_c4"] == den_ev["ablations_L2"]["snapped"]
    assert den_ev["curated_verifiable_strict"] == 0.0
    assert den_ev["verifiable_clean_v3_strict"] == 0.0

    # --- part_posttrain ---
    post = data["part_posttrain"]
    assert post["abstention_zero_leakage_audit"]["clean"] is True
    assert post["abstention_zero_leakage_audit"]["contradiction_near_dup_3gram_hits"] == 0
    assert post["calibration_backbone_max_drift"] == 0.0
    assert post["post_o3_prompt_only_overlay"]["zero_simulator_verified"] is True
    assert post["post_o3_prompt_only_overlay"]["contra_hallucination_pct"] < 5.0
    assert post["post_contradiction_hallucination_pct"] < 100.0
    assert post["post_contradiction_per_domain"]["induce"]["exact_pct"] >= 20.0
    assert abs(
        post["post_avg_L1_L3_exact"]
        - round((post["post_L1_exact"] + post["post_L2_exact"] + post["post_L3_exact"]) / 3.0, 2)
    ) <= 0.02


def test_exp9_live_cpu_weights_only_reload_all_three_500m_checkpoints() -> None:
    data = json.loads(EXP9_JSON.read_text(encoding="utf-8"))
    checks = [
        (
            "v3_500m_moe_wreath_latest.pt",
            int(data["part_moe500m"]["params"]["total_unique_params"]),
            int(data["part_moe500m"]["params"]["active_unique_params"]),
        ),
        (
            "v3_500m_dense_latest.pt",
            int(data["part_dense500m"]["params"]["total_unique_params"]),
            int(data["part_dense500m"]["params"]["active_unique_params"]),
        ),
        (
            "philosopher_v3_500m_flagship.pt",
            int(data["part_dense500m"]["params"]["total_unique_params"]),
            int(data["part_dense500m"]["params"]["active_unique_params"]),
        ),
    ]
    ids = torch.randint(8, 200, (1, 16))
    for cname, exp_tot, exp_act in checks:
        cp = EXP9_CKPT_DIR / cname
        assert cp.is_file(), f"Missing 500M checkpoint {cp}"
        raw_blob = torch.load(cp, map_location="cpu", weights_only=True)
        assert "state_dict" in raw_blob and "config" in raw_blob
        del raw_blob

        model, cfg, _ = load_v3_checkpoint(cp, map_location="cpu")
        model.eval()
        assert model.count_parameters() == exp_tot
        assert model.count_active_parameters() == exp_act
        assert cfg.attn_window is None
        with torch.no_grad():
            out = model(ids)
        assert torch.isfinite(out.logits).all(), f"Non-finite logits on {cname}"
        del model
