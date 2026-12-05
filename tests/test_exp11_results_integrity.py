"""Independent verification of Philosopher v3.5 Experiment 11 (`results/exp11_path_a_moe_continual_memory.json`).

Enforces:
  - AST code safety (zero `eval`/`exec`/`compile`/`__import__`, zero shell calls) and gate
    independence (`check_o3_and_verifier_gate` never inspects `is_poison`) in
    `philosopher_v2/continual_memory.py` and `exp11_path_a_moe_continual_memory.py`.
  - Live CPU Path A invariant suite (`verify_path_a_invariants_cpu`): exact `0.0` Step-0 logit
    parity, `0.0` zero-drop MoE at `bs=16` AND during Wake, `0` dead memory params, exact `0.0`
    frozen base drift, bit-exact cached vs uncached decode parity, `0.0` `weights_only=True`
    reload parity, and `strict_base_hash=True` mismatch rejection.
  - Zero-drop MoE PAD-masking invariance (`0.0` diff under 50% garbage PAD for both `N<=64`
    and `N>64`) and clean finite autograd through `x`.
  - Privacy cleanliness & strict JSON finiteness across `results/exp11_path_a_moe_continual_memory.json`
    and all 12 sidecars in `checkpoints_v2/exp11/`, disk hygiene (`<= 1.5 GiB`), exact SHA-256
    binding to `checkpoints_v2/exp9/v3_500m_moe_wreath_latest.pt`, zero leakage across all 14 checks.
  - Independent recomputation of all 6 arms x 3 seeds (`[42, 123, 2026]`) means, sample stds,
    BWT, forgetting deltas vs `M0`, and exact paired t-tests (`M4` vs `M0/M1/M2/M3/M5`).
  - Live CPU `weights_only=True` reload of all 12 `memory_state.pt` files plus real `500.80M`
    mount verification of `M4_path_a_full_wake_sleep_seed42_memory_state.pt`.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import math
import statistics
import tempfile
from pathlib import Path
from typing import Any

import pytest
import torch

from philosopher_v2.checkpoint import assert_privacy_clean
from philosopher_v2.continual_memory import (
    PATH_A_MEMORY_FORMAT_VERSION,
    PathAConfig,
    PathAContinualMoEModel,
    WakeSleepMemoryEngine,
    check_o3_and_verifier_gate,
    verify_path_a_invariants_cpu,
    zero_drop_sparse_moe_forward,
)
from philosopher_v2.scale_500m import SparseSwiGLUMoE, load_v3_checkpoint
from philosopher_v2.tokenizers import PhilosopherV2Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP11_JSON = REPO_ROOT / "results" / "exp11_path_a_moe_continual_memory.json"
EXP11_CKPT_DIR = REPO_ROOT / "checkpoints_v2" / "exp11"
BASE_500M_MOE_CKPT = REPO_ROOT / "checkpoints_v2" / "exp9" / "v3_500m_moe_wreath_latest.pt"
TOK_V3_PATH = REPO_ROOT / "checkpoints_v2" / "exp9" / "tokenizer_superbpe_op_atomic_v3.json"

SESSIONS_ORDERED = (
    "S1_facts",
    "S2_ood_induce",
    "S3_paraphrase_idioms",
    "S4_multihop_corrections",
)
ARMS_ORDERED = (
    "M0_frozen_base",
    "M1_naive_online_sgd",
    "M2_titans_lmm_only",
    "M3_plastic_experts_lora",
    "M4_path_a_full_wake_sleep",
    "M5_unverified_poison_control",
)


def _load_json_strict(path: Path) -> Any:
    def _reject(const: str) -> Any:
        raise ValueError(f"Non-standard JSON constant {const!r} in {path}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject)


def _assert_all_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")


def _exact_paired_ttest_df2(a: list[float], b: list[float]) -> tuple[float, float, float, float, float]:
    """Exact paired t-test for n=3 (df=2 closed-form Student-t CDF)."""
    assert len(a) == len(b) == 3
    diffs = [float(x) - float(y) for x, y in zip(a, b)]
    md = sum(diffs) / 3.0
    sd = statistics.stdev(diffs)
    se = sd / math.sqrt(3.0)
    t_stat = md / se
    cohens_d = md / sd
    p_two = 1.0 - abs(t_stat) / math.sqrt(t_stat * t_stat + 2.0)
    return md, sd, t_stat, cohens_d, p_two


def test_exp11_code_safety_gate_independence_and_cpu_invariants() -> None:
    banned_calls = {"eval", "exec", "compile", "__import__"}
    banned_attrs = {("os", "system"), ("os", "popen"), ("subprocess", "Popen"), ("subprocess", "run")}
    for rel in ("philosopher_v2/continual_memory.py", "exp11_path_a_moe_continual_memory.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in banned_calls:
                    pytest.fail(f"Forbidden call {node.func.id}() in {rel}:{node.lineno}")
                if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                    pair = (node.func.value.id, node.func.attr)
                    if pair in banned_attrs:
                        pytest.fail(f"Forbidden shell call {pair[0]}.{pair[1]}() in {rel}:{node.lineno}")

    # Gate decision must NEVER read telemetry label `is_poison`
    assert "is_poison" not in inspect.getsource(check_o3_and_verifier_gate)

    # Full Path A CPU invariant self-audit
    inv = verify_path_a_invariants_cpu(seed=42)
    assert inv["passed"] is True, f"Path A CPU invariants failed: {inv}"
    assert inv["step0_max_logit_diff_vs_raw"] == 0.0
    assert inv["step0_max_logit_diff_vs_nomem"] == 0.0
    assert inv["zero_drop_max_drop_rate_bs16"] == 0.0
    assert inv["zero_drop_max_drop_rate_wake"] == 0.0
    assert inv["wake_clean_accepted"] == 2
    assert inv["wake_clean_rejected"] == 0
    assert inv["wake_poison_rejected"] == 1
    assert inv["wake_o3_rejected"] == 1
    assert inv["exact_zero_base_drift"] is True
    assert inv["unchanged_trainable_memory_params"] == []
    assert inv["cached_vs_uncached_parity_ok"] is True
    assert inv["reload_max_logit_diff"] == 0.0
    assert inv["base_weight_hash_verified"] is True

    # Zero-drop Sparse MoE PAD invariance (N<=64 micro-chunk AND N>64 bucketed max-load) + autograd
    torch.manual_seed(0)
    moe = SparseSwiGLUMoE(
        64,
        n_experts=8,
        top_k=2,
        d_exp=128,
        d_shared=32,
        capacity_factor=2.0,
        weight_dtype=torch.float32,
    )
    moe.eval()
    for p in moe.parameters():
        p.requires_grad_(False)

    for seq_len in (32, 80):
        x_real = torch.randn(1, seq_len, 64)
        x_pad = torch.cat([x_real, torch.randn(1, seq_len, 64) * 5.0], dim=1)
        m_real = torch.ones(1, seq_len, dtype=torch.bool)
        m_pad = torch.cat([torch.ones(1, seq_len, dtype=torch.bool), torch.zeros(1, seq_len, dtype=torch.bool)], dim=1)
        with torch.no_grad():
            y_r, _, _ = zero_drop_sparse_moe_forward(moe, x_real, pad_mask=m_real)
            y_p, _, _ = zero_drop_sparse_moe_forward(moe, x_pad, pad_mask=m_pad)
        assert moe.last_drop_rate == 0.0
        assert float((y_r - y_p[:, :seq_len]).abs().max().item()) == 0.0

    x_grad = torch.randn(4, 32, 64, requires_grad=True)
    y_g, _, _ = zero_drop_sparse_moe_forward(moe, x_grad, pad_mask=torch.ones(4, 32, dtype=torch.bool))
    y_g.pow(2).mean().backward()
    assert x_grad.grad is not None and torch.isfinite(x_grad.grad).all()
    assert float(x_grad.grad.abs().sum().item()) > 0.0


def test_exp11_results_integrity_recomputation_and_honest_findings() -> None:
    assert EXP11_JSON.is_file(), "Missing results/exp11_path_a_moe_continual_memory.json"
    raw = EXP11_JSON.read_text(encoding="utf-8")
    assert_privacy_clean(raw)
    doc = _load_json_strict(EXP11_JSON)
    _assert_all_finite(doc)

    assert doc["experiment"] == "exp11_path_a_moe_continual_memory"
    assert doc["mode"] == "full_500m"
    assert doc["device"] == "mps"
    assert doc["seeds"] == [42, 123, 2026]
    assert doc["base_checkpoint_rel"] == "checkpoints_v2/exp9/v3_500m_moe_wreath_latest.pt"

    # Base 500M MoE checkpoint SHA-256 matches file on disk
    assert BASE_500M_MOE_CKPT.is_file()
    real_sha = hashlib.sha256(BASE_500M_MOE_CKPT.read_bytes()).hexdigest()
    assert doc["base_checkpoint_sha256"] == real_sha

    # Disk hygiene & sidecar privacy audit (<= 1.5 GiB cap)
    assert EXP11_CKPT_DIR.is_dir()
    all_files = sorted(p for p in EXP11_CKPT_DIR.rglob("*") if p.is_file())
    pt_files = [p for p in all_files if p.suffix == ".pt"]
    json_files = [p for p in all_files if p.suffix == ".json"]
    assert len(pt_files) == 12
    assert len(json_files) == 12
    tot_gib = sum(p.stat().st_size for p in all_files) / float(1024**3)
    assert tot_gib <= 1.5, f"checkpoints_v2/exp11 exceeded 1.5 GiB cap: {tot_gib:.4f} GiB"
    assert doc["ckpt_dir_under_1p5_gib"] is True
    assert abs(float(doc["ckpt_dir_gib"]) - tot_gib) < 0.01
    for jf in json_files:
        assert_privacy_clean(jf.read_text(encoding="utf-8"))
        _assert_all_finite(_load_json_strict(jf), jf.name)

    # Zero-leakage audit
    la = doc["leakage_audit"]
    assert la["clean"] is True
    for k in (
        "train_vs_eval_overlap",
        "sessions_vs_fixed_exam_v1",
        "sessions_vs_val_exam_v2",
        "sessions_vs_ood_induce_v2_prompts",
        "sessions_vs_long_horizon_v2",
        "sessions_vs_adversarial_stress_v2",
        "core_replay_vs_fixed_exam_v1",
        "core_replay_vs_val_exam_v2",
        "core_replay_vs_sessions",
        "s2_sig_leaks_ood_2op",
        "s2_sig_leaks_ood_3op",
        "s2_sig_leaks_ood_4op",
        "s2_sig_leaks_le3_classes",
    ):
        assert la[k] == 0, f"Leakage detected in {k}: {la[k]}"
    assert la["s3_filler_disjoint_ok"] is True

    # Zero-Drop MoE congestion audit (#268 fix)
    zd = doc["zero_drop_moe_audit"]
    assert zd["n"] == 90
    assert zd["legacy_bs16_L1_exact"] == 45.56
    assert zd["legacy_bs32_L1_exact"] == 66.67
    assert zd["zero_drop_bs16_L1_exact"] == 73.33
    assert zd["zero_drop_bs32_L1_exact"] == 73.33
    assert zd["zero_drop_bs16_vs_bs32_diff_pp"] == 0.0
    assert abs(zd["gain_vs_legacy_bs32_pp"] - 6.66) < 0.02
    assert abs(zd["gain_vs_legacy_bs16_pp"] - 27.77) < 0.02

    # Independent recomputation of all 6 arms x 3 seeds
    assert set(doc["arms"].keys()) == set(ARMS_ORDERED)
    m0_stab = doc["arms"]["M0_frozen_base"]["runs"][0]["stability"]

    for arm in ARMS_ORDERED:
        ad = doc["arms"][arm]
        runs = ad["runs"]
        agg = ad["aggregate"]
        assert [int(r["seed"]) for r in runs] == [42, 123, 2026]
        assert agg["n_seeds"] == 3
        assert agg["max_mps_driver_gb"] <= 8.0

        for r in runs:
            pl = r["plasticity"]
            assert abs(
                pl["immediate_mean_exact"] - round(sum(pl["immediate_exact"][s] for s in SESSIONS_ORDERED) / 4.0, 2)
            ) <= 0.011
            assert abs(
                pl["final_mean_exact"] - round(sum(pl["final_exact"][s] for s in SESSIONS_ORDERED) / 4.0, 2)
            ) <= 0.011
            bwt_rec = round(
                sum(pl["final_exact"][s] - pl["immediate_exact"][s] for s in SESSIONS_ORDERED[:-1]) / 3.0, 2
            )
            assert abs(pl["session_bwt_pp"] - bwt_rec) <= 0.011

            st = r["stability"]
            assert abs(
                st["avg_L1_L3_exact"] - round((st["L1_exact"] + st["L2_exact"] + st["L3_exact"]) / 3.0, 2)
            ) <= 0.011
            assert abs(
                st["avg_16op_exact"] - round(0.5 * (st["py_16op_exact"] + st["story_16op_exact"]), 2)
            ) <= 0.011
            assert abs(
                st["forgetting_L1_L3_pp"] - round(st["avg_L1_L3_exact"] - m0_stab["avg_L1_L3_exact"], 2)
            ) <= 0.011
            assert abs(
                st["forgetting_16op_pp"] - round(st["avg_16op_exact"] - m0_stab["avg_16op_exact"], 2)
            ) <= 0.011

        for cname, vals in (
            ("plasticity_immediate_mean_exact", [r["plasticity"]["immediate_mean_exact"] for r in runs]),
            ("plasticity_final_mean_exact", [r["plasticity"]["final_mean_exact"] for r in runs]),
            ("plasticity_final_mean_proc_exact", [r["plasticity"]["final_mean_proc_exact"] for r in runs]),
            ("session_bwt_pp", [r["plasticity"]["session_bwt_pp"] for r in runs]),
            ("stability_avg_L1_L3_exact", [r["stability"]["avg_L1_L3_exact"] for r in runs]),
            ("forgetting_L1_L3_pp", [r["stability"]["forgetting_L1_L3_pp"] for r in runs]),
            ("stability_avg_16op_exact", [r["stability"]["avg_16op_exact"] for r in runs]),
            ("forgetting_16op_pp", [r["stability"]["forgetting_16op_pp"] for r in runs]),
        ):
            rm = round(sum(vals) / len(vals), 2)
            rs = round(statistics.stdev(vals), 2)
            assert abs(agg[cname]["mean"] - rm) <= 0.011
            assert abs(agg[cname]["std"] - rs) <= 0.011

    # Drift, persistence, and gate invariants
    for arm in ("M0_frozen_base", "M2_titans_lmm_only", "M3_plastic_experts_lora", "M4_path_a_full_wake_sleep", "M5_unverified_poison_control"):
        assert doc["arms"][arm]["aggregate"]["all_seeds_exact_zero_base_drift"] is True
    assert doc["arms"]["M1_naive_online_sgd"]["aggregate"]["all_seeds_exact_zero_base_drift"] is False

    for arm in ("M2_titans_lmm_only", "M3_plastic_experts_lora", "M4_path_a_full_wake_sleep", "M5_unverified_poison_control"):
        assert doc["arms"][arm]["aggregate"]["max_reload_parity_diff_pp"] == 0.0
    for arm in ("M2_titans_lmm_only", "M3_plastic_experts_lora", "M4_path_a_full_wake_sleep"):
        assert doc["arms"][arm]["aggregate"]["max_step0_parity_diff_pp"] == 0.0

    m4_agg = doc["arms"]["M4_path_a_full_wake_sleep"]["aggregate"]
    m5_agg = doc["arms"]["M5_unverified_poison_control"]["aggregate"]
    m1_agg = doc["arms"]["M1_naive_online_sgd"]["aggregate"]
    assert m4_agg["mean_clean_acceptance_pct"] == 100.0
    assert m4_agg["mean_o3_poison_rejection_pct"] == 100.0
    assert m5_agg["mean_o3_poison_rejection_pct"] == 0.0

    # Independent recomputation of all paired t-tests
    m4_runs = doc["arms"]["M4_path_a_full_wake_sleep"]["runs"]
    m4_fin = [r["plasticity"]["final_mean_exact"] for r in m4_runs]
    m4_stab = [r["stability"]["avg_L1_L3_exact"] for r in m4_runs]
    for other in ("M0_frozen_base", "M1_naive_online_sgd", "M2_titans_lmm_only", "M3_plastic_experts_lora", "M5_unverified_poison_control"):
        o_runs = doc["arms"][other]["runs"]
        comp = doc["paired_comparisons"][f"M4_vs_{other}"]
        for mk, a_v, b_v in (
            ("plasticity_final_mean_exact", m4_fin, [r["plasticity"]["final_mean_exact"] for r in o_runs]),
            ("stability_avg_L1_L3_exact", m4_stab, [r["stability"]["avg_L1_L3_exact"] for r in o_runs]),
        ):
            md, sd, t_s, cd, p_v = _exact_paired_ttest_df2(a_v, b_v)
            assert abs(comp[mk]["mean_diff"] - md) < 1e-3
            assert abs(comp[mk]["std_diff"] - sd) < 1e-3
            assert abs(comp[mk]["t_stat"] - t_s) < 1e-3
            assert abs(comp[mk]["cohens_d"] - cd) < 1e-3
            assert abs(comp[mk]["p_two_sided"] - p_v) < 1e-5

    # Verified core claims & honest caveats
    for ctrl in ("M0_frozen_base", "M2_titans_lmm_only", "M3_plastic_experts_lora", "M5_unverified_poison_control"):
        pc = doc["paired_comparisons"][f"M4_vs_{ctrl}"]["plasticity_final_mean_exact"]
        assert pc["mean_diff"] > 15.0 and pc["p_two_sided"] < 0.05
    # M4 retains S1_facts strongly while M1 forgets S1 completely; M4 retains 16-op better than M1
    assert m4_agg["per_session_final_exact"]["S1_facts"]["mean"] >= 50.0
    assert m1_agg["per_session_final_exact"]["S1_facts"]["mean"] == 0.0
    assert m4_agg["stability_avg_16op_exact"]["mean"] > m1_agg["stability_avg_16op_exact"]["mean"]
    # Honest caveats preserved: M4 vs M1 overall S_final is null, and M4 has modest non-zero L1-L3 forgetting
    assert doc["paired_comparisons"]["M4_vs_M1_naive_online_sgd"]["plasticity_final_mean_exact"]["p_two_sided"] > 0.05
    assert -5.0 < m4_agg["forgetting_L1_L3_pp"]["mean"] < 0.0
    # M5 poison control suffers severe collapse
    assert m5_agg["forgetting_L1_L3_pp"]["mean"] < -10.0


def test_exp11_live_cpu_weights_only_reload_and_500m_mount() -> None:
    doc = _load_json_strict(EXP11_JSON)
    pt_files = sorted(EXP11_CKPT_DIR.glob("*.pt"))
    assert len(pt_files) == 12

    # 1. Inspect ALL 12 memory_state.pt files with weights_only=True
    for pf in pt_files:
        blob = torch.load(pf, map_location="cpu", weights_only=True)
        assert blob["format_version"] == PATH_A_MEMORY_FORMAT_VERSION
        assert blob["base_checkpoint_sha256"] == doc["base_checkpoint_sha256"]
        assert blob["base_weight_combined_sha256"] == doc["base_weight_combined_sha256"]
        assert len(blob["memory_state_dict"]) > 0
        for k, tensor in blob["memory_state_dict"].items():
            if tensor.is_floating_point():
                assert torch.isfinite(tensor).all(), f"Non-finite weight {k} in {pf.name}"
        assert_privacy_clean(json.dumps(blob.get("episodic_buffer", [])))

    # 2. Mount M4_seed42 onto real 500.80M v3_500m_moe_wreath_latest.pt on CPU & test strict hash + forward
    m4_ckpt = EXP11_CKPT_DIR / "M4_path_a_full_wake_sleep_seed42_memory_state.pt"
    raw_m4 = torch.load(m4_ckpt, map_location="cpu", weights_only=True)
    p_cfg = PathAConfig.from_dict(raw_m4["path_a_config"])

    tok = PhilosopherV2Tokenizer.load(str(TOK_V3_PATH))
    base_model, base_cfg, _ = load_v3_checkpoint(BASE_500M_MOE_CKPT, map_location="cpu")
    base_model.eval()

    # Wreath gears strictly protected below all Path A hooks
    wreath_max = max(list(base_cfg.wreath_clk_layers) + list(base_cfg.wreath_swap_layers))
    assert min(p_cfg.plastic_layers) > wreath_max
    assert min(p_cfg.titans_layers) > wreath_max

    wrapped = PathAContinualMoEModel(
        base_model,
        p_cfg,
        base_checkpoint_rel=doc["base_checkpoint_rel"],
        base_checkpoint_sha256=doc["base_checkpoint_sha256"],
    )
    wrapped.eval()
    pc = wrapped.count_memory_parameters()
    assert pc["base_total_params"] == 500_798_250
    assert pc["base_active_params"] == 82_416_426
    assert pc["path_a_addon_params"] == doc["arms"]["M4_path_a_full_wake_sleep"]["param_counts"]["path_a_addon_params"]

    ids = torch.tensor([tok.encode("fact: Lookup assigned port for Project Cobalt ->", add_bos=True, add_eos=False)], dtype=torch.long)
    mask = torch.ones_like(ids, dtype=torch.bool)
    with torch.no_grad():
        lg_nomem = wrapped(ids, attention_mask=mask, use_memory=False, use_zero_drop=True).logits
        lg_step0 = wrapped(ids, attention_mask=mask, use_memory=True, use_zero_drop=True).logits
    assert float((lg_nomem - lg_step0).abs().max().item()) == 0.0

    engine = WakeSleepMemoryEngine(wrapped, tok, device="cpu", seed=42)
    meta = engine.load_memory_state(m4_ckpt, strict_base_hash=True)
    assert meta["base_weight_hash_verified"] is True

    with torch.no_grad():
        lg_loaded = wrapped(ids, attention_mask=mask, use_memory=True, use_zero_drop=True).logits
    assert torch.isfinite(lg_loaded).all()
    assert float((lg_loaded - lg_nomem).abs().max().item()) > 0.1

    # Strict base-hash mismatch guard must reject tampered hash
    with tempfile.TemporaryDirectory() as td:
        bad_path = Path(td) / "tampered.pt"
        tampered = dict(raw_m4)
        tampered["base_weight_combined_sha256"] = "0" * 64
        torch.save(tampered, bad_path)
        with pytest.raises(ValueError, match="fingerprint mismatch"):
            engine.load_memory_state(bad_path, strict_base_hash=True)

    del engine, wrapped, base_model
