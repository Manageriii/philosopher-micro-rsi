"""Philosopher v5.0 Experiment 17 Results Integrity, Statistical & Hardware Audit Suite.

Locks every measured invariant in ``results/exp17_v5_local_verification.json``:
  1. Strict RFC-8259 finite JSON (``allow_nan=False``), zero PII/home paths, ``all_gates_passed``.
  2. Part 17A (``v5_950m_moe_wreath`` real ``950,602,194``-param flagship on M4 Pro MPS):
     exact parameter count & meta-device cross-check, ``< 2.0 GB`` deployable checkpoint,
     ``0.00000000`` ``weights_only=True`` SHA-256 reload parity, temp-file cleanup, ``<= 5.0 GiB``
     ``B=1`` eval VRAM, ``0.0`` drop ``bs=1/8/16`` parity (``100%`` argmax + FP32 ``<= 1e-5``),
     exact ``3:1`` cadence across ``R=1..4``, live FP32 ``V5HyperAlphaEditWSP`` ``< 1e-6`` leak
     and ``0.0`` rollback, and exact ``0.0`` Step-0 across all 5 Evolution mutations.
  3. Part 17B Stages 1–3 (``v5_15m_moe_wreath_proxy``): zero leakage, ``0`` Search-R1 ``<obs>``
     leaks, ``100%`` bit-exact 50% ``StreamCursorState`` resume, ``0/192`` dead experts,
     ``100%`` MTP ``D=2`` + PromptLookup parity, exact ``0.0`` Prelude param & buffer drift,
     real ``val_exam_v2`` NLL, and live ``rustc`` RLVR (``100%`` benign & hostile block).
  4. Part 17B Stage 4 (3-seed ``[42, 123, 2026]`` ``V5HyperAlphaEditWSP``): independent
     ``scipy.stats.ttest_rel`` recomputation across all 8 seed-level tests, ``< 1e-6`` live
     FP32 leak, ``0.00 pp`` keep forgetting, ``0`` train/eval entity overlap & decontamination.
  5. Part 17B Stage 5: 4-level continual memory (``100%`` poison block incl. Rust, ``0.0`` reload
     parity), 5-gate ``V5EvolutionArena`` (``gen_1`` + genuine adversarial rejection + ``0.0``
     delta reload), and live MPS ``philosopher_chat.py --v5-ckpt`` verification.
  6. Disk cap (``checkpoints_v2/exp17/ <= 1.2 GiB``), sidecar JSON privacy, and Colab Cell 9
     ``philosopher_chat.py`` CLI flag compatibility.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from scipy import stats

import exp17_v5_local_verification as exp17
import philosopher_chat
from philosopher_v2.checkpoint import assert_privacy_clean
from philosopher_v2.v5_data_stream import V5DecontaminationFilter
from philosopher_v2.v5_model import (
    PhilosopherV5Model,
    preset_v5_950m_moe_wreath,
    verify_v5_param_budget,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP17_JSON = REPO_ROOT / "results" / "exp17_v5_local_verification.json"
EXP17_CKPT_DIR = REPO_ROOT / "checkpoints_v2" / "exp17"
COLAB_NOTEBOOK = REPO_ROOT / "notebooks" / "Philosopher_v5_950M_Colab_H100.ipynb"


def _load_json_strict(path: Path) -> Any:
    def _reject(val: str) -> Any:
        raise ValueError(f"Non-standard JSON constant {val!r} in {path.name}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject)


def _assert_all_finite(obj: Any, where: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{where}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{where}[{i}]")
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        assert math.isfinite(float(obj)), f"Non-finite number at {where}: {obj!r}"


@pytest.fixture(scope="module")
def exp17_data() -> dict[str, Any]:
    assert EXP17_JSON.is_file(), f"Missing {EXP17_JSON}"
    data = _load_json_strict(EXP17_JSON)
    assert isinstance(data, dict)
    return data


def test_exp17_json_strict_finite_privacy_clean_and_all_gates_passed(
    exp17_data: dict[str, Any],
) -> None:
    _assert_all_finite(exp17_data, "exp17_v5_local_verification.json")
    assert_privacy_clean(exp17_data)
    assert exp17_data["experiment"] == "exp17_v5_local_verification"
    assert exp17_data["smoke"] is False
    assert exp17_data["all_gates_passed"] is True
    assert exp17_data["total_elapsed_s"] > 0.0


def test_exp17_part17a_flagship_950m_param_budget_parity_wsp_and_evo(
    exp17_data: dict[str, Any],
) -> None:
    p17a = exp17_data["part_17a_flagship_950m_hardware_proof"]
    assert p17a["completed"] is True
    assert p17a["passed"] is True
    assert p17a["mode"] == "real_950m_live"

    # Cross-check exact flagship param count directly on meta device
    with torch.device("meta"):
        m_meta = PhilosopherV5Model(preset_v5_950m_moe_wreath())
        meta_budget = verify_v5_param_budget(m_meta)
    assert meta_budget["total_unique_params"] == 950_602_194

    spec = p17a["flagship_950m_spec_check"]
    live_b = p17a["live_model_budget"]
    assert spec["total_unique_params"] == 950_602_194
    assert live_b["total_unique_params"] == 950_602_194
    assert spec["weight_tying_verified"] is True
    assert live_b["weight_tying_verified"] is True
    assert spec["cadence_3_to_1_all_R_ok"] is True
    assert spec["wreath_prelude_firewall_ok"] is True
    assert spec["deployable_ckpt_gb"] < 2.0
    assert abs(float(spec["active_r2_millions"]) - 179.5475) < 0.05

    cp = p17a["checkpoint_parity"]
    assert cp["weights_only_true"] is True
    assert cp["sha256_verified"] is True
    assert cp["size_under_2gb"] is True
    assert cp["saved_file_gb"] < 2.0
    assert cp["reload_max_logit_diff"] == 0.0
    assert cp["weight_tying_preserved"] is True
    assert cp["temp_file_cleaned_up"] is True

    assert p17a["mps_b1_vram_under_5gib"] is True
    if "mps_current_allocated_gb" in p17a["eval_b1_memory"]:
        assert float(p17a["eval_b1_memory"]["mps_current_allocated_gb"]) <= 5.0

    bsp = p17a["batch_size_zero_drop_parity"]
    assert bsp["passed"] is True
    assert bsp["bs1_drop_rate"] == 0.0
    assert bsp["bs8_drop_rate"] == 0.0
    assert bsp["bs16_drop_rate"] == 0.0
    assert bsp["bs8_argmax_match_pct"] == 100.0
    assert bsp["bs16_argmax_match_pct"] == 100.0
    assert bsp["fp32_bs8_argmax_match_pct"] == 100.0
    assert bsp["fp32_bs16_argmax_match_pct"] == 100.0
    assert bsp["fp32_bs8_max_logit_diff"] <= 1e-5
    assert bsp["fp32_bs16_max_logit_diff"] <= 1e-5

    expected_attn = {
        "R1": [3, 7, 11, 15],
        "R2": [3, 7, 11, 15, 19],
        "R3": [3, 7, 11, 15, 19, 23],
        "R4": [3, 7, 11, 15, 19, 23, 27],
    }
    for rk, exp_pos in expected_attn.items():
        rc = p17a["cadence_3_to_1_by_R"][rk]
        assert rc["cadence_3_to_1_ok"] is True
        assert rc["logits_finite"] is True
        assert rc["attn_positions"] == exp_pos

    wsp = p17a["wsp_hyper_live_fp32"]
    assert wsp["all_factors_fp32"] is True
    assert wsp["leak_under_1e6"] is True
    assert wsp["max_live_keep_subspace_leak"] < 1e-6
    assert wsp["max_factor_keep_leak"] < 1e-6
    assert wsp["active_patch_nonzero_logit_delta"] > 0.5
    assert wsp["detach_rollback_max_logit_diff"] == 0.0
    assert wsp["prelude_wreath_drift"] == 0.0
    assert wsp["exact_zero_base_drift"] is True

    assert p17a["all_5_evolution_zero_shock_ok"] is True
    evo5 = p17a["evolution_step0_all_5_mutations"]
    assert len(evo5) == 5
    for mut_name, info in evo5.items():
        assert info["step0_max_logit_diff"] == 0.0, f"{mut_name} step-0 shock > 0"
        assert info["prelude_wreath_drift"] == 0.0, f"{mut_name} prelude drift > 0"


def test_exp17_part17b_stages_1_2_3_pretrain_midtrain_and_rustc_rlvr(
    exp17_data: dict[str, Any],
) -> None:
    p17b = exp17_data["part_17b_proxy_5stage_e2e"]
    assert p17b["all_5_stages_passed"] is True

    tok_a = p17b["tokenizer_audit"]
    assert tok_a["vocab_size"] == 8192
    assert tok_a["roundtrip_pct"] == 100.0
    assert tok_a["specials_0_to_7_exact"] is True
    assert tok_a["all_multi_char_atomics_ok"] is True

    # Stage 1: WSD Pretrain + 50% Interrupt/Resume + Wreath + MoE + MTP
    s1 = p17b["stage_1_wsd_pretrain_and_resume"]
    assert s1["completed"] is True and s1["passed"] is True
    assert 15_000_000 <= s1["param_count"] <= 16_500_000
    assert s1["tokens_trained"] >= 600_000
    assert s1["final_ce_loss"] < s1["first_ce_loss"] - 5.0
    assert s1["zero_leakage_audit"]["clean"] is True
    assert s1["zero_leakage_audit"]["ngram_8_hits"] == 0
    assert s1["obs_mask_audit"]["obs_unmasked_leaks"] == 0
    assert s1["obs_mask_audit"]["batch_obs_unmasked_leaks"] == 0
    assert s1["obs_mask_audit"]["batch_obs_masked_tokens"] > 10_000

    cur = s1["interrupt_resume_cursor_parity"]
    assert cur["exact_cursor_bit_parity"] is True
    for k in (
        "input_ids_bit_exact",
        "target_ids_bit_exact",
        "loss_mask_bit_exact",
        "doc_ids_bit_exact",
        "stream_ids_bit_exact",
    ):
        assert cur[k] is True

    moe = s1["wreath_and_moe_diagnostics"]["moe"]
    wreath = s1["wreath_and_moe_diagnostics"]["wreath"]
    assert moe["dead_experts"] == 0
    assert moe["pad_theft_total"] == 0
    assert moe["mean_drop_rate"] == 0.0
    assert wreath["snap_clk_ready"] is True
    assert wreath["snap_box_ready"] is True
    assert wreath["swap_neg_mean"] == 0.0

    mtp = s1["mtp_d2_promptlookup_audit"]
    assert mtp["exact_token_seq_match_pct"] == 100.0
    assert mtp["exact_ans_match_pct"] == 100.0
    assert mtp["rollback_leakage_max_diff"] == 0.0
    assert mtp["post_rollback_leakage_logit_diff"] == 0.0

    # Stage 2: Bounded-DFT Mid-Train with Bit-Frozen Prelude
    s2 = p17b["stage_2_bounded_dft_midtrain"]
    assert s2["completed"] is True and s2["passed"] is True
    assert s2["bounded_dft_p_min"] == 0.06
    assert s2["exact_zero_prelude_wreath_drift"] is True
    assert s2["prelude_wreath_max_drift"] == 0.0
    assert s2["prelude_buffer_max_drift"] == 0.0
    assert s2["core_coda_max_delta"] > 0.0
    assert s2["obs_unmasked_leaks"] == 0
    assert s2["obs_masked_tokens"] > 10_000
    assert s2["pre_val_exam_nll"] > 0.0 and s2["post_val_exam_nll"] > 0.0

    # Stage 3: GSPO-Dr + AZR-Rust-Formal Live rustc RLVR
    s3 = p17b["stage_3_gspo_dr_azr_rlvr"]
    assert s3["completed"] is True and s3["passed"] is True
    assert s3["exact_zero_prelude_wreath_drift"] is True
    assert s3["prelude_wreath_max_drift"] == 0.0
    assert s3["prelude_buffer_max_drift"] == 0.0
    assert s3["obs_mask_leaks"] == 0
    assert s3["post_rlvr_eval"]["eval_gold_nll"] < s3["pre_rlvr_eval"]["eval_gold_nll"] - 0.1
    ra = s3["rustc_security_audit"]
    assert ra["benign_gold_pass_pct"] == 100.0
    assert ra["hostile_block_pct"] == 100.0
    assert ra["hostile_blocked_preflight"] == ra["hostile_total"] >= 5
    assert s3["total_rustc_invocations"] >= 1


def test_exp17_part17b_stage4_hyper_wsp_3seed_scipy_ttest_and_zero_entity_overlap(
    exp17_data: dict[str, Any],
) -> None:
    s4 = exp17_data["part_17b_proxy_5stage_e2e"]["stage_4_v5_hyper_wsp_benchmark"]
    assert s4["completed"] is True and s4["passed"] is True
    assert s4["seeds"] == [42, 123, 2026]
    assert s4["n_heldout_unseen_docs"] == 16
    assert set(s4["arms"].keys()) == set(exp17.WSP_ARMS)

    w0 = s4["arms"]["W0_base"]["mean"]
    w1 = s4["arms"]["W1_random_lora"]["mean"]
    w2 = s4["arms"]["W2_wrong_doc_shuffled"]["mean"]
    w3 = s4["arms"]["W3_naive_grad_kstep"]["mean"]
    w4 = s4["arms"]["W4_v5_hyper_alphaedit_wsp"]["mean"]

    # Breakthrough FP32 Hypernetwork AlphaEdit WSP invariants
    assert w4["target_exact_pct"] >= 60.0
    assert w4["delta_target_exact_pp"] >= 45.0
    assert w4["delta_target_nll"] <= -0.5
    assert w4["max_live_keep_subspace_leak"] < 1e-6
    assert w4["keep_forgetting_pp"] == 0.0
    assert w4["prelude_wreath_max_drift"] == 0.0
    assert w4["rollback_max_diff"] == 0.0

    # Controls behave honestly: unprojected W1/W3 leak strongly; W2 wrong-doc does not beat base exact
    assert w1["mean_live_keep_subspace_leak"] > 0.30
    assert w3["mean_live_keep_subspace_leak"] > 0.30
    assert w2["target_exact_pct"] <= w0["target_exact_pct"]

    # Independently recompute all 8 seed-level paired t-tests via scipy.stats.ttest_rel
    seed_keys = [str(s) for s in s4["seeds"]]
    w4_s_nll = [s4["arms"]["W4_v5_hyper_alphaedit_wsp"]["seeds"][sk]["target_nll"] for sk in seed_keys]
    w4_s_ex = [s4["arms"]["W4_v5_hyper_alphaedit_wsp"]["seeds"][sk]["target_exact_pct"] for sk in seed_keys]

    for other in ("W0_base", "W1_random_lora", "W2_wrong_doc_shuffled", "W3_naive_grad_kstep"):
        ot_nll = [s4["arms"][other]["seeds"][sk]["target_nll"] for sk in seed_keys]
        ot_ex = [s4["arms"][other]["seeds"][sk]["target_exact_pct"] for sk in seed_keys]

        t_nll = stats.ttest_rel(ot_nll, w4_s_nll)
        t_ex = stats.ttest_rel(w4_s_ex, ot_ex)

        rep_nll = s4["paired_ttest_seed_level"][f"W4_vs_{other}_nll_drop"]
        rep_ex = s4["paired_ttest_seed_level"][f"W4_vs_{other}_exact_lift_pp"]
        assert rep_nll["n"] == 3 and rep_nll["wins"] == 3
        assert rep_ex["n"] == 3 and rep_ex["wins"] == 3
        assert abs(float(t_nll.statistic) - float(rep_nll["t_stat"])) < 1e-3
        assert abs(float(t_nll.pvalue) - float(rep_nll["p_value"])) < 1e-5
        assert abs(float(t_ex.statistic) - float(rep_ex["t_stat"])) < 1e-3
        assert abs(float(t_ex.pvalue) - float(rep_ex["p_value"])) < 1e-5

        # Episode-level paired t-tests (n=48 = 3 seeds * 16 unseen docs): p < 1e-4 vs all 4 baselines
        ep_nll = s4["paired_ttest_episode_level"][f"W4_vs_{other}_nll_drop"]
        ep_ex = s4["paired_ttest_episode_level"][f"W4_vs_{other}_exact_lift"]
        assert ep_nll["n"] == 48 and ep_nll["p_value"] < 1e-4 and ep_nll["t_stat"] > 5.0
        assert ep_ex["n"] == 48 and ep_ex["p_value"] < 1e-4 and ep_ex["t_stat"] > 5.0

    # Zero train/eval entity overlap + decontamination check on all Stage 4 synthetic documents
    dynamic_train = set(exp17._WSP_TRAIN_ENTITIES) | {f"TrainUnit{i:03d}" for i in range(152)}
    heldout = set(exp17._WSP_HELDOUT_ENTITIES)
    assert len(dynamic_train & heldout) == 0

    train_pairs, eval_pairs = exp17._build_wsp_train_and_heldout_sets(smoke=False, seed=42)
    decontam = V5DecontaminationFilter(repo_root=REPO_ROOT)
    for doc, q in train_pairs + eval_pairs:
        ok, why = decontam.is_clean_text(f"{doc} {q['prompt']} {q['ans']}")
        assert ok, f"Stage 4 WSP doc failed decontamination: {why}"


def test_exp17_part17b_stage5_continual_memory_evo_and_chat_cli(
    exp17_data: dict[str, Any],
) -> None:
    s5 = exp17_data["part_17b_proxy_5stage_e2e"]["stage_5_continual_evo_and_chat"]
    assert s5["completed"] is True and s5["passed"] is True

    cm = s5["continual_memory_4level"]
    assert cm["step0_max_logit_diff"] == 0.0
    assert cm["poison_rejection_pct"] == 100.0
    assert cm["poison_rejected_count"] == cm["poison_input_count"] == 5
    assert cm["rust_rejected_count"] >= 3
    assert cm["exact_zero_base_drift"] is True
    assert cm["prelude_wreath_drift"] == 0.0
    assert cm["reload_base_hash_verified"] is True
    assert cm["reload_max_logit_diff"] == 0.0
    assert cm["reload_exact_delta_pp"] == 0.0
    assert cm["sleep_ran"] is True
    assert cm["sleep_bounded_dft_active"] is True

    evo = s5["evolution_arena_5gate"]
    assert evo["generation"] == "gen_1"
    assert evo["promoted"] is True
    assert evo["immutable_kernel_ok"] is True
    assert evo["prelude_wreath_drift"] == 0.0
    assert evo["all_5_zero_shock_step0_exact"] is True
    assert all(v == 0.0 for v in evo["step0_by_mutation"].values())
    adv = evo["adversarial_corrupt_mutant"]
    assert adv["genuinely_rejected"] is True
    assert adv["promoted"] is False
    assert adv["step0_max_logit_diff"] > 1.0
    assert evo["delta_reload_max_logit_diff"] == 0.0

    chat = s5["live_v5_chat_cli_check"]
    assert chat["passed"] is True
    assert chat["n_turns"] == 15
    assert chat["wsp_hyper_attach_live_leak"] < 1e-6
    assert chat["wsp_hyper_detach_rollback_diff"] == 0.0
    assert chat["rustc_clean_ok"] is True
    assert chat["rustc_unsafe_blocked_preflight"] is True
    assert chat["azr_tasks_executed"] >= 2
    assert chat["memory_save_load_ok"] is True


def test_exp17_disk_budget_cap_and_colab_cli_parity(exp17_data: dict[str, Any]) -> None:
    assert exp17_data["disk_end"]["exp17_ckpt_dir_gb"] <= exp17.MAX_EXP17_CKPT_GIB
    assert exp17_data["disk_end"]["disk_free_gb"] >= exp17.MIN_FREE_DISK_GIB
    assert exp17_data["part_17a_flagship_950m_hardware_proof"]["disk_after_17a"]["exp17_ckpt_dir_gb"] == 0.0

    if EXP17_CKPT_DIR.is_dir():
        total_bytes = sum(p.stat().st_size for p in EXP17_CKPT_DIR.rglob("*") if p.is_file())
        assert (total_bytes / float(1024**3)) <= exp17.MAX_EXP17_CKPT_GIB
        assert not (EXP17_CKPT_DIR / "_tmp_17a_parity_ckpt.pt").exists()
        for jf in sorted(EXP17_CKPT_DIR.glob("*.json")):
            obj = _load_json_strict(jf)
            _assert_all_finite(obj, jf.name)
            assert_privacy_clean(obj)

    # Cross-check Colab Cell 9 philosopher_chat.py launch flags parse cleanly
    assert COLAB_NOTEBOOK.is_file()
    nb = _load_json_strict(COLAB_NOTEBOOK)
    last_code = ["".join(c["source"]) for c in nb["cells"] if c.get("cell_type") == "code"][-1]
    for flag in ("--v5-ckpt", "--tokenizer", "--wsp-hypernet", "--device"):
        assert flag in last_code, f"Colab Cell 9 missing expected flag {flag!r}"
    parsed = philosopher_chat.parse_args(
        [
            "--v5-ckpt",
            "checkpoints_v2/v5_h100/v5/v5_rlvr_deploy_latest.pt",
            "--tokenizer",
            "checkpoints_v2/v5_h100/v5/tokenizer_v5.json",
            "--wsp-hypernet",
            "checkpoints_v2/v5_h100/v5/v5_wsp_hypernet.pt",
            "--device",
            "mps",
        ]
    )
    assert parsed.device == "mps"
    assert parsed.v5_ckpt.endswith("v5_rlvr_deploy_latest.pt")
    assert parsed.wsp_hypernet.endswith("v5_wsp_hypernet.pt")
