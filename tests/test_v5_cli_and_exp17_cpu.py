"""CPU Verification Suite for Upgraded Philosopher v5.0 CLI & Experiment 17.

Covers:
  1. ``philosopher_chat.py`` on ``--v5-smoke`` (all new v5 commands: ``/wsp-hyper`` +
     ``/wsp-hyper detach``, ``/rustc`` clean + hostile pre-flight block, ``/azr`` across
     formal/rust/tool, ``/teach``, ``/sleep``, ``/evolve``, ``/memory stats|save|load|rollback``).
  2. ``philosopher_chat.py`` loading a real saved ``PhilosopherV5Model`` checkpoint via
     ``--v5-ckpt`` + ``--wsp-hypernet`` AND auto-detecting ``model_family == "philosopher_v5"``
     when passed via ``--v4-ckpt``.
  3. 100% backward compatibility on ``--smoke`` (``v4_smoke``) plus graceful v4 guard on
     v5-only ``/wsp-hyper`` command.
  4. ``exp17_v5_local_verification.py --smoke --device cpu`` end-to-end across Part 17A
     and ALL 5 stages of Part 17B, plus ``--resume`` fast idempotence.
  5. Static AST security (ZERO ``eval``/``exec``/``compile``/``__import__``/``subprocess``)
     and zero-PII/home-path hygiene.
"""

from __future__ import annotations

import ast
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any

import pytest
import torch

import exp17_v5_local_verification as exp17
import philosopher_chat
from philosopher_v2.checkpoint import assert_privacy_clean
from philosopher_v2.ood_benchmarks import make_py_item
from philosopher_v2.v5_memory_wsp_evo import V5HyperAlphaEditWSP, V5HyperWSPConfig
from philosopher_v2.v5_model import (
    PhilosopherV5Model,
    PhilosopherV5Tokenizer,
    preset_v5_smoke,
    save_v5_checkpoint,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_json_strict(path: Path) -> Any:
    def _reject(val: str) -> Any:
        raise ValueError(f"Non-standard JSON constant {val!r} in {path.name}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject)


def _assert_all_finite(obj: Any, loc: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{loc}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{loc}[{i}]")
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        assert math.isfinite(float(obj)), f"Non-finite number at {loc}: {obj!r}"


# =====================================================================
# 1. philosopher_chat.py on --v5-smoke (All New & Existing Commands)
# =====================================================================

def test_philosopher_chat_v5_smoke_all_commands_and_wsp_hyper_rollback(tmp_path: Path) -> None:
    mem_file = tmp_path / "v5_cli_memory.pt"
    transcript_file = tmp_path / "v5_cli_transcript.json"

    script_lines = [
        "/help",
        "/ask py: set a= 1 ; set b= 2 ; set c= 3 ; set clk= 0 ; swap a,b ->",
        "/tool calc: (19 * 7) + 5",
        "/tool rust_check: pub fn safe_add(a: u32, b: u32) -> Option<u32> { a.checked_add(b) }",
        "/tool rust_check: fn bad_rsi() { unsafe { let _x = 1; } }",
        "/wsp-hyper Spec: Service VegaNode uses target code 107.",
        "/wsp-hyper detach",
        "/rustc pub fn safe_mul(a: u32, b: u32) -> Option<u32> { a.checked_mul(b) }",
        "/rustc pub fn bad_unsafe(p: *const u8) -> u8 { unsafe { *p } }",
        '/rustc pub fn bad_spaced_fs() -> String { std :: fs :: read_to_string("/etc/passwd").unwrap_or_default() }',
        "/azr formal",
        "/azr rust",
        "/azr tool",
        "/teach fact: What keeps Wreath gears exact? || Unlooped Prelude L0-L5 keeps gears exact. || Unlooped Prelude L0-L5",
        "/sleep",
        "/evolve expand_plastic_slots",
        "/evolve adversarial_corrupt_mutant",
        "/memory stats",
        f"/memory save {mem_file}",
        "/memory rollback",
        f"/memory load {mem_file}",
        "/quit",
    ]

    turns = philosopher_chat.main(
        [
            "--v5-smoke",
            "--offline",
            "--device",
            "cpu",
            "--quiet",
            "--script",
            " ;; ".join(script_lines),
            "--transcript-json",
            str(transcript_file),
        ]
    )
    assert isinstance(turns, list) and len(turns) == len(script_lines)
    assert mem_file.is_file()
    assert transcript_file.is_file()

    transcript = _load_json_strict(transcript_file)
    _assert_all_finite(transcript)
    assert_privacy_clean(transcript)
    assert transcript["backend"] == "v5_smoke"

    # /help lists new v5 commands
    help_t = turns[0]
    assert "/wsp-hyper" in help_t["message"]
    assert "/rustc" in help_t["message"]
    assert "/azr" in help_t["message"]

    # /wsp-hyper attach (< 1e-6 leak, 0.0 Prelude drift, 0.0 base drift) & detach (exact 0.0 diff)
    wsp_turns = [t for t in turns if t.get("command") == "/wsp-hyper"]
    assert len(wsp_turns) == 2
    assert wsp_turns[0]["ok"] is True and wsp_turns[0]["action"] == "attach"
    assert wsp_turns[0]["max_live_keep_subspace_leak"] < 1e-6
    assert wsp_turns[0]["max_factor_keep_leak"] < 1e-6
    assert wsp_turns[0]["prelude_wreath_drift"] == 0.0
    assert wsp_turns[0]["exact_zero_base_drift"] is True
    assert wsp_turns[0]["all_factors_fp32"] is True

    assert wsp_turns[1]["ok"] is True and wsp_turns[1]["action"] == "detach"
    assert wsp_turns[1]["rollback_max_logit_diff"] == 0.0
    assert wsp_turns[1]["prelude_wreath_drift"] == 0.0
    assert wsp_turns[1]["exact_zero_base_drift"] is True

    # /rustc clean pass + hostile pre-flight blocks (rustc NEVER invoked on unsafe code!)
    rustc_turns = [t for t in turns if t.get("command") == "/rustc"]
    assert len(rustc_turns) == 3
    assert rustc_turns[0]["ok"] is True
    assert rustc_turns[0]["rustc_result"]["rsi_safe"] is True
    assert rustc_turns[1]["ok"] is False
    assert rustc_turns[1]["rustc_result"]["rsi_safe"] is False
    assert rustc_turns[1]["rustc_result"]["rustc_invoked"] is False
    assert rustc_turns[2]["ok"] is False
    assert rustc_turns[2]["rustc_result"]["rsi_safe"] is False
    assert rustc_turns[2]["rustc_result"]["rustc_invoked"] is False

    # /azr across all 3 domains
    azr_turns = [t for t in turns if t.get("command") == "/azr"]
    assert len(azr_turns) == 3
    assert all(t["ok"] is True for t in azr_turns)
    assert {t["domain"] for t in azr_turns} >= {"formal", "rust"}

    # /evolve zero-shock promotion & genuine rejection of adversarial_corrupt_mutant
    evo_turns = [t for t in turns if t.get("command") == "/evolve"]
    assert len(evo_turns) == 2
    assert evo_turns[0]["evolution_report"]["prelude_wreath_drift"] == 0.0
    assert evo_turns[0]["evolution_report"]["immutable_kernel_ok"] is True
    assert evo_turns[1]["evolution_report"]["adversarial_rejected"] is True
    assert evo_turns[1]["evolution_report"]["promoted"] is False

    # /memory stats / save / rollback / load
    mem_stats = [t for t in turns if t.get("command") == "/memory stats"][0]
    assert mem_stats["base_drift"]["exact_zero_drift"] is True
    assert mem_stats["prelude_drift"] == 0.0
    mem_load = [t for t in turns if t.get("command") == "/memory load"][0]
    assert mem_load["ok"] is True
    assert mem_load["load_info"]["base_weight_hash_verified"] is True


# =====================================================================
# 2. philosopher_chat.py --v5-ckpt, --wsp-hypernet & Auto-Detection
# =====================================================================

def test_philosopher_chat_v5_ckpt_wsp_hypernet_and_autodetect(tmp_path: Path) -> None:
    torch.manual_seed(77)
    tok = PhilosopherV5Tokenizer(vocab_size=512)
    tok.train(
        [
            "Spec: Service VegaNode uses target code 107. fact: What is the target code for Service VegaNode? -> <think> spec recall 107 </think> <ans> 107 </ans>",
            "py: set a= 2 ; set b= 5 ; swap a,b -> <think> a=5 b=2 </think> <ans> 5,2 </ans>",
        ]
        * 4,
        vocab_size=512,
    )
    tok_path = tmp_path / "tokenizer_v5.json"
    tok.save(tok_path)

    cfg = preset_v5_smoke(tokenizer=tok, precision="fp32", use_bf16_weights=False)
    model = PhilosopherV5Model(cfg).eval()
    ckpt_path = tmp_path / "v5_smoke_saved.pt"
    save_v5_checkpoint(ckpt_path, model, metadata={"model_family": "philosopher_v5", "test": True})

    # Train a lightweight V5HyperAlphaEditWSP hypernetwork a few steps so B_m != 0!
    wsp = V5HyperAlphaEditWSP(model, tok, "cpu", cfg=V5HyperWSPConfig.for_v5_config(cfg))
    keep = [make_py_item(random.Random(700 + i), 2, 1) for i in range(2)]
    wsp.fit_core_nullspace(keep, batch_size=2)
    opt = torch.optim.AdamW(wsp.hypernet.parameters(), lr=3e-3)
    for _ in range(4):
        wsp.context_distill_train_step(
            ["Spec: Service VegaNode uses target code 107."],
            [{"prompt": "fact: What is the target code for Service VegaNode? ->", "think": "spec recall 107", "ans": "107"}],
            optimizer=opt,
            keep_records=keep,
            use_alphaedit=True,
        )
    hp_path = tmp_path / "v5_wsp_hyper.pt"
    wsp.save_hypernet(hp_path, metadata={"steps": 4})

    # A. Explicit --v5-ckpt + --wsp-hypernet
    turns_v5 = philosopher_chat.main(
        [
            "--v5-ckpt",
            str(ckpt_path),
            "--wsp-hypernet",
            str(hp_path),
            "--device",
            "cpu",
            "--offline",
            "--quiet",
            "--script",
            "/wsp-hyper Spec: Service VegaNode uses target code 107. ;; /wsp-hyper detach ;; /memory stats ;; /quit",
        ]
    )
    assert turns_v5[0]["ok"] is True
    assert turns_v5[0]["max_live_keep_subspace_leak"] < 1e-6
    assert turns_v5[1]["ok"] is True
    assert turns_v5[1]["rollback_max_logit_diff"] == 0.0
    assert turns_v5[2]["ok"] is True

    # B. Auto-detection when a v5 checkpoint is passed via --v4-ckpt!
    sess_auto = philosopher_chat.PhilosopherChatSession(
        device="cpu",
        v4_ckpt=ckpt_path,
        offline=True,
    )
    assert sess_auto.is_v5 is True
    assert sess_auto.backend_kind == "v5:v5_smoke"
    assert sess_auto.wsp_hyper is not None


# =====================================================================
# 3. philosopher_chat.py v4 Backward Compatibility & Graceful Guard
# =====================================================================

def test_philosopher_chat_v4_smoke_backward_compat_and_v5_only_guard(tmp_path: Path) -> None:
    mem_file = tmp_path / "v4_compat_mem.pt"
    turns = philosopher_chat.main(
        [
            "--smoke",
            "--offline",
            "--device",
            "cpu",
            "--quiet",
            "--script",
            " ;; ".join(
                [
                    "/wsp-hyper Spec: v5 only check",
                    "/rustc pub fn ok_fn(x: i32) -> i32 { x + 1 }",
                    "/rustc fn bad_fn() { unsafe { } }",
                    "/teach fact: v4 compat? || yes || yes",
                    "/sleep",
                    "/wsp fact: v4 wsp? || ok",
                    "/evolve expand_plastic_slots",
                    "/memory stats",
                    f"/memory save {mem_file}",
                    "/memory rollback",
                    f"/memory load {mem_file}",
                    "/quit",
                ]
            ),
        ]
    )
    # /wsp-hyper gracefully informs v4 users that --v5-ckpt is required!
    wsp_h = turns[0]
    assert wsp_h["command"] == "/wsp-hyper"
    assert wsp_h["ok"] is False
    assert "--v5-ckpt" in wsp_h["message"]

    # /rustc works cleanly on v4 too (clean PASS, unsafe pre-flight blocked)
    assert turns[1]["command"] == "/rustc" and turns[1]["ok"] is True
    assert turns[2]["command"] == "/rustc" and turns[2]["ok"] is False
    assert turns[2]["rustc_result"]["rustc_invoked"] is False

    # Existing v4 commands remain 100% functional
    assert mem_file.is_file()
    assert any(t.get("command") == "/memory load" and t.get("ok") is True for t in turns)


# =====================================================================
# 4. exp17_v5_local_verification.py --smoke --device cpu End-to-End & --resume
# =====================================================================

def test_exp17_smoke_cpu_end_to_end_and_resume(tmp_path: Path) -> None:
    out_json = tmp_path / "exp17_smoke.json"
    ckpt_dir = tmp_path / "exp17_ckpts"

    res = exp17.main(
        [
            "--smoke",
            "--device",
            "cpu",
            "--out",
            str(out_json),
            "--ckpt-dir",
            str(ckpt_dir),
        ]
    )
    assert out_json.is_file()
    data = _load_json_strict(out_json)
    _assert_all_finite(data)
    assert_privacy_clean(data)
    assert data["all_gates_passed"] is True
    assert res["all_gates_passed"] is True

    # Part 17A assertions
    p17a = data["part_17a_flagship_950m_hardware_proof"]
    assert p17a["passed"] is True
    assert p17a["flagship_950m_spec_check"]["total_unique_params"] == 950_602_194
    assert p17a["flagship_950m_spec_check"]["weight_tying_verified"] is True
    assert p17a["flagship_950m_spec_check"]["deployable_ckpt_gb"] < 2.0
    assert p17a["checkpoint_parity"]["reload_max_logit_diff"] == 0.0
    assert p17a["checkpoint_parity"]["temp_file_cleaned_up"] is True
    assert p17a["batch_size_zero_drop_parity"]["passed"] is True
    assert p17a["batch_size_zero_drop_parity"]["fp32_bs8_max_logit_diff"] <= 1e-4
    assert p17a["batch_size_zero_drop_parity"]["fp32_bs16_max_logit_diff"] <= 1e-4
    for r_k in ("R1", "R2", "R3", "R4"):
        assert p17a["cadence_3_to_1_by_R"][r_k]["cadence_3_to_1_ok"] is True
        assert p17a["cadence_3_to_1_by_R"][r_k]["logits_finite"] is True
    assert p17a["wsp_hyper_live_fp32"]["leak_under_1e6"] is True
    assert p17a["wsp_hyper_live_fp32"]["detach_rollback_max_logit_diff"] == 0.0
    assert p17a["wsp_hyper_live_fp32"]["prelude_wreath_drift"] == 0.0
    assert p17a["all_5_evolution_zero_shock_ok"] is True

    # Part 17B Stage 1..5 assertions
    p17b = data["part_17b_proxy_5stage_e2e"]
    assert p17b["all_5_stages_passed"] is True

    s1 = p17b["stage_1_wsd_pretrain_and_resume"]
    assert s1["passed"] is True
    assert s1["zero_leakage_audit"]["clean"] is True
    assert s1["obs_mask_audit"]["obs_unmasked_leaks"] == 0
    assert s1["obs_mask_audit"]["obs_masked_tokens"] > 0
    assert s1["obs_mask_audit"]["batch_obs_unmasked_leaks"] == 0
    assert s1["interrupt_resume_cursor_parity"]["exact_cursor_bit_parity"] is True
    assert s1["wreath_and_moe_diagnostics"]["moe"]["dead_experts"] == 0
    assert s1["mtp_d2_promptlookup_audit"]["exact_token_seq_match_pct"] == 100.0
    assert s1["mtp_d2_promptlookup_audit"]["rollback_leakage_max_diff"] == 0.0

    s2 = p17b["stage_2_bounded_dft_midtrain"]
    assert s2["passed"] is True
    assert s2["pre_val_exam_nll"] > 0.0
    assert s2["post_val_exam_nll"] > 0.0
    assert s2["exact_zero_prelude_wreath_drift"] is True
    assert s2["prelude_buffer_max_drift"] == 0.0
    assert s2["core_coda_max_delta"] > 0.0
    assert s2["obs_unmasked_leaks"] == 0

    s3 = p17b["stage_3_gspo_dr_azr_rlvr"]
    assert s3["passed"] is True
    assert s3["exact_zero_prelude_wreath_drift"] is True
    assert s3["prelude_buffer_max_drift"] == 0.0
    assert s3["obs_mask_leaks"] == 0
    assert s3["rustc_security_audit"]["hostile_block_pct"] == 100.0
    assert s3["rustc_security_audit"]["benign_gold_pass_pct"] == 100.0

    s4 = p17b["stage_4_v5_hyper_wsp_benchmark"]
    assert s4["passed"] is True
    assert set(s4["arms"].keys()) == set(exp17.WSP_ARMS)
    w4 = s4["arms"]["W4_v5_hyper_alphaedit_wsp"]["mean"]
    w1 = s4["arms"]["W1_random_lora"]["mean"]
    w3 = s4["arms"]["W3_naive_grad_kstep"]["mean"]
    assert w4["max_live_keep_subspace_leak"] < 1e-6
    assert w4["prelude_wreath_max_drift"] == 0.0
    assert w4["rollback_max_diff"] == 0.0
    assert w4["delta_target_nll"] < -0.05
    assert w1["mean_live_keep_subspace_leak"] > 0.05
    assert w3["mean_live_keep_subspace_leak"] > 0.05
    assert "W4_vs_W0_base_nll_drop" in s4["paired_ttest_episode_level"]

    s5 = p17b["stage_5_continual_evo_and_chat"]
    assert s5["passed"] is True
    assert s5["continual_memory_4level"]["poison_rejection_pct"] == 100.0
    assert s5["continual_memory_4level"]["rust_rejected_count"] >= 3
    assert s5["continual_memory_4level"]["exact_zero_base_drift"] is True
    assert s5["continual_memory_4level"]["reload_max_logit_diff"] == 0.0
    assert s5["continual_memory_4level"]["reload_exact_delta_pp"] == 0.0
    assert s5["evolution_arena_5gate"]["all_5_zero_shock_step0_exact"] is True
    assert s5["evolution_arena_5gate"]["adversarial_corrupt_mutant"]["genuinely_rejected"] is True
    assert s5["evolution_arena_5gate"]["delta_reload_max_logit_diff"] == 0.0
    assert s5["live_v5_chat_cli_check"]["passed"] is True

    # Verify --resume skips completed stages cleanly and stays idempotent
    t_res0 = time.perf_counter()
    res_resume = exp17.main(
        [
            "--smoke",
            "--resume",
            "--device",
            "cpu",
            "--out",
            str(out_json),
            "--ckpt-dir",
            str(ckpt_dir),
        ]
    )
    assert res_resume["all_gates_passed"] is True
    assert (time.perf_counter() - t_res0) < 10.0


# =====================================================================
# 5. AST Security (ZERO eval/exec/compile/subprocess) & Zero-PII Hygiene
# =====================================================================

def test_v5_cli_and_exp17_ast_security_and_zero_pii() -> None:
    code_files = (
        REPO_ROOT / "philosopher_chat.py",
        REPO_ROOT / "exp17_v5_local_verification.py",
    )
    all_files = code_files + (REPO_ROOT / "tests" / "test_v5_cli_and_exp17_cpu.py",)
    banned_calls = {"eval", "exec", "compile", "__import__"}
    banned_attrs = {("os", "system"), ("os", "popen"), ("subprocess", "Popen"), ("subprocess", "run")}

    for p in code_files:
        src = p.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=p.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "subprocess", f"Forbidden subprocess import in {p.name}:{node.lineno}"
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "subprocess", f"Forbidden subprocess import in {p.name}:{node.lineno}"
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in banned_calls:
                    pytest.fail(f"Forbidden dynamic call {node.func.id}() in {p.name}:{node.lineno}")
                if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                    pair = (node.func.value.id, node.func.attr)
                    if pair in banned_attrs:
                        pytest.fail(f"Forbidden shell call {pair[0]}.{pair[1]}() in {p.name}:{node.lineno}")

    u_dir = "/" + "Us" + "ers/"
    h_dir = "/" + "ho" + "me/"
    w_dir = "C:" + "\\" + "Us" + "ers" + "\\"
    ipv4_re = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|1?\d\d?)\b")
    for p in all_files:
        txt = p.read_text(encoding="utf-8")
        assert u_dir not in txt, f"Home path literal found in {p.name}"
        assert h_dir not in txt, f"Home path literal found in {p.name}"
        assert w_dir not in txt, f"Windows home path literal found in {p.name}"
        assert ipv4_re.search(txt) is None, f"IPv4 literal found in {p.name}"


# =====================================================================
# 6. QA Regression: BF16 Optimizer Reload Bit-Exactness & Stage 3 Master Weights
# =====================================================================

def test_qa_regression_bf16_optimizer_reload_exact_and_rlvr_fp32_master_no_underflow() -> None:
    """Verifies bit-exact FP32 optimizer state reload on BF16 weights and zero BF16 RLVR underflow."""
    from philosopher_v2.v5_model import (
        PhilosopherV5Model,
        build_v5_optimizer,
        preset_v5_smoke,
    )

    torch.manual_seed(42)
    cfg = preset_v5_smoke(precision="bf16", use_bf16_weights=True)
    m = PhilosopherV5Model(cfg)
    opt1 = build_v5_optimizer(
        m,
        lr=1.5e-3,
        muon_lr=1.8e-3,
        weight_decay=0.01,
        use_normuon=True,
        bf16_momentum=True,
        stochastic_rounding=True,
        fp32_master_weights=False,
    )
    x = torch.randint(0, cfg.vocab_size, (2, 12), dtype=torch.long)
    out = m(x, use_continual_memory=False)
    out.logits.float().pow(2).mean().backward()
    opt1.step()
    opt1.zero_grad(set_to_none=True)

    saved_sd = {
        "state": {
            sid: {
                k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v)
                for k, v in st.items()
            }
            for sid, st in opt1.state_dict()["state"].items()
        },
        "param_groups": opt1.state_dict()["param_groups"],
    }

    opt2 = build_v5_optimizer(
        m,
        lr=1.5e-3,
        muon_lr=1.8e-3,
        weight_decay=0.01,
        use_normuon=True,
        bf16_momentum=True,
        stochastic_rounding=True,
        fp32_master_weights=False,
    )
    exp17._load_optimizer_state_preserve_dtypes(opt2, saved_sd, "cpu")

    checked_fp32 = 0
    for sg, cg in zip(saved_sd["param_groups"], opt2.param_groups):
        for sid, param in zip(sg["params"], cg["params"]):
            if sid not in saved_sd["state"]:
                continue
            for k, orig_v in saved_sd["state"][sid].items():
                if isinstance(orig_v, torch.Tensor):
                    got_v = opt2.state[param][k]
                    assert got_v.dtype == orig_v.dtype, f"Dtype corrupted for {k}: {got_v.dtype} vs {orig_v.dtype}"
                    max_err = float((got_v.float() - orig_v.float()).abs().max().item())
                    assert max_err == 0.0, f"Bit-exact FP32 reload failed for {k}: err={max_err}"
                    if orig_v.dtype == torch.float32:
                        checked_fp32 += 1
    assert checked_fp32 > 0

    # Verify Stage 3 RLVR optimizer config (build_v5_optimizer with fp32_master_weights=True, wd=0.0)
    # moves BF16 weights cleanly at lr=3e-4 without BF16 ULP underflow!
    exp17._freeze_prelude_(m)
    opt_rlvr = build_v5_optimizer(
        m,
        lr=3e-4,
        muon_lr=3e-4,
        weight_decay=0.0,
        use_normuon=True,
        bf16_momentum=False,
        stochastic_rounding=False,
        fp32_master_weights=True,
    )
    # Confirm frozen Prelude params are excluded from RLVR optimizer
    opt_param_ids = {id(p) for pg in opt_rlvr.param_groups for p in pg["params"]}
    for idx in m.prelude_indices:
        for p in m.enc_blocks[idx].parameters():
            assert id(p) not in opt_param_ids
    # Check both an AdamW-group BF16 param and a NorMuon-group 2D BF16 param
    adamw_p = next(
        p for pg in opt_rlvr.param_groups if not pg.get("use_muon", False)
        for p in pg["params"] if p.dtype == torch.bfloat16
    )
    muon_p = next(
        p for pg in opt_rlvr.param_groups if pg.get("use_muon", False)
        for p in pg["params"] if p.dtype == torch.bfloat16
    )
    with torch.no_grad():
        adamw_p.fill_(0.2)
        muon_p.fill_(0.2)
    w_adamw_before = adamw_p.detach().float().clone()
    w_muon_before = muon_p.detach().float().clone()
    g_muon = torch.randn_like(muon_p) * 0.01
    for _ in range(20):
        opt_rlvr.zero_grad(set_to_none=True)
        adamw_p.grad = torch.full_like(adamw_p, 0.01)
        muon_p.grad = g_muon.clone()
        opt_rlvr.step()
    adamw_move = float((w_adamw_before - adamw_p.detach().float()).abs().mean().item())
    muon_move = float((w_muon_before - muon_p.detach().float()).abs().mean().item())
    assert opt_rlvr.state[adamw_p]["fp32_master"].dtype == torch.float32
    assert opt_rlvr.state[muon_p]["fp32_master"].dtype == torch.float32
    assert adamw_move > 0.004, f"BF16 RLVR AdamW update underflowed: adamw_move={adamw_move}"
    assert muon_move > 0.0005, f"BF16 RLVR NorMuon update underflowed: muon_move={muon_move}"

