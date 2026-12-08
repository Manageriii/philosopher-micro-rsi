"""CPU Verification Suite for Philosopher v5.0 H100 Trainer, RLVR/WSP/Evolve Post-Trainer,
and Turnkey Google Colab H100 80 GB Notebook.

Covers:
  1. Static AST security & hygiene gates: ZERO eval/exec/compile/__import__/subprocess in
     ``v5_train_h100.py`` and ``v5_rlvr_and_wsp_train.py``, zero hardcoded tokens/PII/home paths.
  2. ``v5_train_h100.py`` mathematical & engineering primitives:
       - Checkpointed chunked FP32 LM CE & MTP loss bit-level parity (standard CE + Bounded DFT),
       - BF16 ``NorMuonAdamW`` ``fp32_master_weights=True`` dtype preservation across reload,
       - WSD learning-rate schedule (Warmup -> Stable -> Decay) & ``--min-free-gib`` disk guard,
       - End-to-end ``--smoke`` Stage 1 Pretrain + interrupt + ``--resume`` exact-cursor & weight
         bit-parity (plus Google Drive mirror & mocked HF Hub ``HF_HUB_DISABLE_XET=1`` fallback),
       - End-to-end ``--smoke`` Stage 2 Bounded-DFT Mid-Train with ``--freeze-prelude`` verifying
         exact ``0.0`` Prelude Wreath drift while post-Prelude weights update.
  3. ``v5_rlvr_and_wsp_train.py`` all 3 post-training stages:
       - Stage 3 ``--stage rlvr --smoke`` (with live ``rustc`` when available, DAPO Clip-Higher
         ``eps_high=0.28``, ``0`` Search-R1 ``<obs>`` leaks, exact ``0.0`` Prelude Wreath drift,
         ``val_exam_v2`` rollback guard verification, and ``--resume`` continuation),
       - Stage 4 ``--stage wsp --smoke`` (``U_keep`` on ``fixed_exam``-disjoint core anchors,
         ``V5PerceiverHyperNet`` Context Distillation, ``< 1e-6`` live FP32 keep-subspace leak,
         strictly held-out 1-forward-pass NLL drop, ``0.0`` detach rollback, SHA-256 reload),
       - Stage 5 ``--stage evolve --smoke`` (5-Gate ``V5EvolutionArena``, ``0.000000`` Step-0 diff,
         ``0.0`` Prelude Wreath drift, immutable verifier SHA-256 lock, genuine quantitative
         rejection of ``adversarial_corrupt_mutant``, ``0.0`` delta reload parity).
  4. ``notebooks/Philosopher_v5_950M_Colab_H100.ipynb`` structural, AST, secret, & hygiene audit.
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import shutil
from pathlib import Path
from typing import Any

import pytest
import torch

import v5_rlvr_and_wsp_train as posttrain_mod
import v5_train_h100 as train_mod
from philosopher_v2.v5_data_stream import StreamCursorState
from philosopher_v2.v5_model import (
    PhilosopherV5Model,
    build_v5_optimizer,
    compute_v5_lm_loss,
    load_v5_checkpoint,
    preset_v5_smoke,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = REPO_ROOT / "v5_train_h100.py"
POSTTRAIN_SCRIPT = REPO_ROOT / "v5_rlvr_and_wsp_train.py"
COLAB_NOTEBOOK = REPO_ROOT / "notebooks" / "Philosopher_v5_950M_Colab_H100.ipynb"


def _load_json_strict(path: Path) -> Any:
    def _reject_const(val: str) -> Any:
        raise ValueError(f"Non-standard JSON constant {val!r} in {path}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_const)


def _assert_all_finite(obj: Any, where: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{where}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{where}[{i}]")
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        assert math.isfinite(float(obj)), f"Non-finite number at {where}: {obj!r}"


def _privacy_regexes() -> dict[str, re.Pattern[str]]:
    u_dir = "/" + "Us" + "ers/"
    h_dir = "/" + "ho" + "me/"
    w_dir = "C:" + "\\" + "Us" + "ers" + "\\"
    hf_tok = "h" + "f_" + "[A-Za-z0-9]{20,}"
    oai_tok = "s" + "k-" + "[A-Za-z0-9]{20,}"
    gh_tok = "g" + "hp_" + "[A-Za-z0-9]{20,}"
    domains = "|".join(
        [
            "gm" + "ail\\.com",
            "ya" + "hoo\\.com",
            "ic" + "loud\\.com",
            "pro" + "ton\\.me",
            "pro" + "tonmail\\.com",
        ]
    )
    return {
        "home_path": re.compile(re.escape(u_dir) + "|" + re.escape(h_dir) + "|" + re.escape(w_dir)),
        "secret_token": re.compile(rf"(?:{hf_tok}|{oai_tok}|{gh_tok})"),
        "personal_email": re.compile(rf"[A-Za-z0-9._%+-]+@(?:{domains})", re.IGNORECASE),
        "ipv4": re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|1?\d\d?)\b"),
    }


# =====================================================================
# 1. Static AST Security & Hygiene Audits
# =====================================================================

def test_training_scripts_zero_forbidden_ast_calls_and_subprocess() -> None:
    banned_calls = {"eval", "exec", "compile", "__import__"}
    banned_attrs = {("os", "system"), ("os", "popen"), ("subprocess", "run"), ("subprocess", "Popen")}
    for script in (TRAIN_SCRIPT, POSTTRAIN_SCRIPT):
        assert script.is_file(), f"Missing {script.name}"
        src = script.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=script.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "subprocess", f"Forbidden import subprocess in {script.name}:{node.lineno}"
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "subprocess", f"Forbidden from subprocess in {script.name}:{node.lineno}"
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in banned_calls:
                    pytest.fail(f"Forbidden dynamic call {node.func.id}() in {script.name}:{node.lineno}")
                if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                    pair = (node.func.value.id, node.func.attr)
                    if pair in banned_attrs:
                        pytest.fail(f"Forbidden shell call {pair[0]}.{pair[1]}() in {script.name}:{node.lineno}")


def test_deliverables_zero_hardcoded_secrets_or_pii() -> None:
    pats = _privacy_regexes()
    for fpath in (TRAIN_SCRIPT, POSTTRAIN_SCRIPT, COLAB_NOTEBOOK):
        assert fpath.is_file(), f"Missing {fpath}"
        txt = fpath.read_text(encoding="utf-8")
        for label, pat in pats.items():
            assert pat.search(txt) is None, f"Found {label} pattern in {fpath.name}"


# =====================================================================
# 2. v5_train_h100.py Unit & Exact-Cursor Resume Bit-Parity Tests
# =====================================================================

@pytest.mark.parametrize("use_bounded_dft", [False, True])
def test_chunked_lm_and_mtp_loss_exact_parity_with_dense_ce(use_bounded_dft: bool) -> None:
    torch.manual_seed(123)
    cfg = preset_v5_smoke()
    m_dense = PhilosopherV5Model(cfg)
    m_chunk = PhilosopherV5Model(cfg)
    m_chunk.load_state_dict(m_dense.state_dict(), strict=True)
    if cfg.tie_embeddings:
        m_chunk.base_head.weight = m_chunk.base_emb.weight

    B, T = 2, 24
    in_ids = torch.randint(8, 256, (B, T), dtype=torch.long)
    tgt_ids = torch.randint(8, 256, (B, T), dtype=torch.long)
    l_mask = torch.ones((B, T), dtype=torch.float32)
    l_mask[:, :3] = 0.0
    a_mask = torch.ones((B, T), dtype=torch.bool)

    m_dense.train()
    m_chunk.train()

    # Dense reference forward + backward (matched forward RNG seed for exact parity!)
    torch.manual_seed(777)
    out_d = m_dense(in_ids, attention_mask=a_mask, return_hidden=True, return_enc_hidden=True)
    p1_d = compute_v5_lm_loss(out_d.logits, tgt_ids, l_mask, use_bounded_dft=use_bounded_dft, dft_p_min=0.06)
    mtp_d = m_dense.compute_mtp_loss(
        out_d.aux_stats["h_enc"], tgt_ids, l_mask, attention_mask=a_mask, use_bounded_dft=use_bounded_dft, dft_p_min=0.06
    )
    loss_d = p1_d + cfg.mtp_loss_weight * mtp_d
    loss_d.backward()

    # Checkpointed chunked forward (chunk_tokens=7 forces multiple uneven chunks!) + backward
    torch.manual_seed(777)
    with train_mod._skip_full_lm_head(m_chunk):
        out_c = m_chunk(in_ids, attention_mask=a_mask, return_hidden=True, return_enc_hidden=True)
    assert out_c.logits.numel() == 0, "_skip_full_lm_head must avoid full [B, T, V] allocation"
    p1_c = train_mod.compute_chunked_lm_loss(
        out_c.hidden,
        m_chunk.base_head.weight,
        tgt_ids,
        l_mask,
        chunk_tokens=7,
        use_bounded_dft=use_bounded_dft,
        dft_p_min=0.06,
        use_checkpoint=True,
    )
    mtp_c = train_mod.compute_chunked_mtp_loss(
        m_chunk,
        out_c.aux_stats["h_enc"],
        tgt_ids,
        l_mask,
        attention_mask=a_mask,
        chunk_tokens=7,
        use_bounded_dft=use_bounded_dft,
        dft_p_min=0.06,
        use_checkpoint=True,
    )
    loss_c = p1_c + cfg.mtp_loss_weight * mtp_c
    loss_c.backward()

    assert abs(float(p1_d.item()) - float(p1_c.item())) < 1e-5
    assert abs(float(mtp_d.item()) - float(mtp_c.item())) < 1e-5
    max_grad_diff = 0.0
    for (n1, p1), (n2, p2) in zip(m_dense.named_parameters(), m_chunk.named_parameters()):
        assert n1 == n2
        if p1.grad is not None and p2.grad is not None:
            max_grad_diff = max(max_grad_diff, float((p1.grad.float() - p2.grad.float()).abs().max().item()))
    assert max_grad_diff < 1e-5, f"Chunked vs dense grad mismatch: {max_grad_diff}"


def test_bf16_normuon_fp32_master_weights_preserved_across_state_reload() -> None:
    torch.manual_seed(7)
    cfg = preset_v5_smoke(precision="bf16", use_bf16_weights=True)
    model = PhilosopherV5Model(cfg)
    opt1 = build_v5_optimizer(
        model,
        lr=1.5e-3,
        fp32_master_weights=True,
        bf16_momentum=False,
        stochastic_rounding=False,
    )
    x = torch.randint(8, 256, (2, 16))
    y = torch.randint(8, 256, (2, 16))
    out = model(x)
    loss = compute_v5_lm_loss(out.logits, y, torch.ones_like(y, dtype=torch.float32))
    loss.backward()
    opt1.step()

    saved_sd = train_mod.serialize_optimizer_state_cpu(opt1)
    opt2 = build_v5_optimizer(
        model,
        lr=1.5e-3,
        fp32_master_weights=True,
        bf16_momentum=False,
        stochastic_rounding=False,
    )
    train_mod.load_optimizer_state_preserve_dtypes(opt2, saved_sd, device="cpu")

    n_fp32_masters = 0
    n_fp32_row_vars = 0
    for p, st in opt2.state.items():
        if "fp32_master" in st:
            assert st["fp32_master"].dtype == torch.float32, "fp32_master was truncated to BF16!"
            n_fp32_masters += 1
        if "row_var" in st:
            assert st["row_var"].dtype == torch.float32, "NorMuon row_var was truncated to BF16!"
            n_fp32_row_vars += 1
        if "exp_avg" in st:
            assert st["exp_avg"].dtype == torch.float32
            assert st["exp_avg_sq"].dtype == torch.float32
    assert n_fp32_masters > 0 and n_fp32_row_vars > 0


def test_wsd_schedule_and_disk_guard(tmp_path: Path) -> None:
    lr_w1, ph_w1 = train_mod.compute_wsd_lr(
        1, total_steps=100, warmup_steps=10, decay_start_step=80, lr_max=1e-3, lr_min=1e-4
    )
    lr_st, ph_st = train_mod.compute_wsd_lr(
        50, total_steps=100, warmup_steps=10, decay_start_step=80, lr_max=1e-3, lr_min=1e-4
    )
    lr_d1, ph_d1 = train_mod.compute_wsd_lr(
        90, total_steps=100, warmup_steps=10, decay_start_step=80, lr_max=1e-3, lr_min=1e-4
    )
    lr_d2, ph_d2 = train_mod.compute_wsd_lr(
        100, total_steps=100, warmup_steps=10, decay_start_step=80, lr_max=1e-3, lr_min=1e-4
    )
    assert ph_w1 == "warmup" and lr_w1 < lr_st
    assert ph_st == "stable" and abs(lr_st - 1e-3) < 1e-12
    assert ph_d1 == "decay" and lr_d2 < lr_d1 < lr_st
    assert ph_d2 == "decay" and abs(lr_d2 - 1e-4) < 1e-9

    with pytest.raises(RuntimeError, match="Disk guard triggered"):
        train_mod.check_disk_free_gib(tmp_path, min_free_gib=1e9)


def test_all_three_v5_presets_wire_cleanly_meta_device() -> None:
    from philosopher_v2.v5_model import measure_v5_param_counts

    with torch.device("meta"):
        cfg_950 = train_mod.build_v5_preset_config("v5_950m_moe_wreath", tokenizer=None)
        m_950 = PhilosopherV5Model(cfg_950)
        c_950 = measure_v5_param_counts(m_950)
        assert c_950["total_unique_params"] == 950_602_194

        cfg_15 = train_mod.build_v5_preset_config("v5_15m_moe_wreath_proxy", tokenizer=None)
        m_15 = PhilosopherV5Model(cfg_15)
        c_15 = measure_v5_param_counts(m_15)
        assert 15_000_000 <= c_15["total_unique_params"] <= 16_500_000

        cfg_sm = train_mod.build_v5_preset_config("v5_smoke", tokenizer=None)
        m_sm = PhilosopherV5Model(cfg_sm)
        c_sm = measure_v5_param_counts(m_sm)
        assert 400_000 <= c_sm["total_unique_params"] <= 700_000


def test_v5_train_h100_tier3_hf_hub_resume_exact_cursor(tmp_path: Path) -> None:
    parser = train_mod.build_arg_parser()
    src_dir = tmp_path / "src_run"
    hf_remote_store = tmp_path / "hf_remote"
    hf_remote_store.mkdir(parents=True, exist_ok=True)
    recover_dir = tmp_path / "recover_from_hf"

    class _MockHFApi:
        def __init__(self, token: str | None = None) -> None:
            self.token = token

        def upload_file(self, **kwargs: Any) -> None:
            assert os.environ.get("HF_HUB_DISABLE_XET") == "1"
            dst = hf_remote_store / str(kwargs["path_in_repo"])
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(kwargs["path_or_fileobj"]), dst)

    def _mock_hf_download(repo_id: str, filename: str, repo_type: str = "model", token: str | None = None) -> str:
        assert os.environ.get("HF_HUB_DISABLE_XET") == "1"
        p = hf_remote_store / filename
        if not p.is_file():
            raise FileNotFoundError(filename)
        return str(p)

    args_1 = parser.parse_args(
        [
            "--smoke",
            "--device", "cpu",
            "--stage", "pretrain",
            "--out-dir", str(src_dir),
            "--hf-repo", "Manageriii/philosopher-micro-rsi",
            "--hf-subdir", "v5/stage1",
            "--hf-blocking-final",
            "--total-steps", "2",
            "--min-free-gib", "0.05",
            "--seed", "42",
            "--no-signal-handlers",
            "--quiet",
        ]
    )
    sum_1 = train_mod.run_v5_training(args_1, hf_api_factory=_MockHFApi)
    assert sum_1["final_step"] == 2

    # Resume into a brand-new empty directory strictly from Tier-3 HF Hub (deploy weights + cursor JSON only!)
    args_2 = parser.parse_args(
        [
            "--smoke",
            "--device", "cpu",
            "--stage", "pretrain",
            "--out-dir", str(recover_dir),
            "--hf-repo", "Manageriii/philosopher-micro-rsi",
            "--hf-subdir", "v5/stage1",
            "--resume",
            "--total-steps", "3",
            "--min-free-gib", "0.05",
            "--seed", "42",
            "--no-signal-handlers",
            "--quiet",
        ]
    )
    sum_2 = train_mod.run_v5_training(args_2, hf_api_factory=_MockHFApi, hf_download_fn=_mock_hf_download)
    assert sum_2["resumed"] is True
    assert sum_2["resume_source"] == "hf_repo"
    assert sum_2["resumed_from_step"] == 2
    assert sum_2["final_step"] == 3
    assert sum_2["steps_completed_this_run"] == 1
    assert sum_2["tokens_seen"] > sum_1["tokens_seen"]


def test_v5_train_h100_smoke_pretrain_interrupt_resume_bit_parity_and_midtrain(tmp_path: Path) -> None:
    parser = train_mod.build_arg_parser()
    uninterrupted_dir = tmp_path / "uninterrupted"
    resumed_dir = tmp_path / "resumed"
    drive_mirror_dir = tmp_path / "drive_mirror"
    midtrain_dir = tmp_path / "midtrain"

    # 1. Uninterrupted 4-step smoke pretrain
    args_full = parser.parse_args(
        [
            "--smoke",
            "--device", "cpu",
            "--stage", "pretrain",
            "--out-dir", str(uninterrupted_dir),
            "--total-steps", "4",
            "--warmup-steps", "1",
            "--decay-start-step", "3",
            "--save-every-steps", "2",
            "--chunked-ce",
            "--ce-chunk-tokens", "16",
            "--min-free-gib", "0.05",
            "--seed", "42",
            "--stream-seed", "20268",
            "--no-signal-handlers",
            "--quiet",
        ]
    )
    sum_full = train_mod.run_v5_training(args_full)
    assert sum_full["final_step"] == 4
    assert sum_full["hf_hub_disable_xet"] is True
    assert sum_full["chunked_ce_enabled"] is True

    # Validate strict finite JSON & telemetry keys
    sum_json = _load_json_strict(uninterrupted_dir / train_mod.SUMMARY_JSON_NAME)
    _assert_all_finite(sum_json)
    lm = sum_json["last_step_metrics"]
    for req_k in (
        "step", "tokens_seen", "loss", "p1", "mtp", "dead_experts",
        "moe_cv", "crt_valley", "swap_valley", "tok_per_s", "mfu_pct",
        "peak_vram_gib", "ssd_free_gib",
    ):
        assert req_k in lm, f"Missing telemetry key {req_k!r}"

    # 2. Interrupted run: steps 1..2 with Drive mirror + mocked HF upload
    uploaded_remote_paths: list[str] = []

    class _FakeHFApi:
        def __init__(self, token: str | None = None) -> None:
            self.token = token

        def upload_file(self, **kwargs: Any) -> None:
            assert os.environ.get("HF_HUB_DISABLE_XET") == "1"
            uploaded_remote_paths.append(str(kwargs["path_in_repo"]))

    args_part1 = parser.parse_args(
        [
            "--smoke",
            "--device", "cpu",
            "--stage", "pretrain",
            "--out-dir", str(resumed_dir),
            "--drive-dir", str(drive_mirror_dir),
            "--hf-repo", "Manageriii/philosopher-micro-rsi",
            "--hf-subdir", "v5",
            "--hf-blocking-final",
            "--total-steps", "2",
            "--warmup-steps", "1",
            "--decay-start-step", "3",
            "--save-every-steps", "2",
            "--chunked-ce",
            "--ce-chunk-tokens", "16",
            "--min-free-gib", "0.05",
            "--seed", "42",
            "--stream-seed", "20268",
            "--no-signal-handlers",
            "--quiet",
        ]
    )
    # Wait: total_steps must match uninterrupted WSD decay_start_step=3, total_steps=4!
    # We simulate an interrupt after step 2 by running with total_steps=4? Even cleaner:
    # WSD lr at steps 1 and 2 depends ONLY on warmup_steps=1 and decay_start_step=3 (step <= 3 is stable!),
    # so steps 1..2 have identical LR whether total_steps=2 or 4!
    sum_p1 = train_mod.run_v5_training(args_part1, hf_api_factory=_FakeHFApi)
    assert sum_p1["final_step"] == 2
    assert any(p.endswith("v5_deploy_latest.pt") for p in uploaded_remote_paths)
    assert any(p.endswith("stream_cursor_latest.json") for p in uploaded_remote_paths)
    assert (drive_mirror_dir / train_mod.DEPLOY_LATEST_NAME).is_file()
    assert (drive_mirror_dir / train_mod.CURSOR_LATEST_NAME).is_file()

    # Wipe local resumed_dir completely to PROVE Tier-2 Drive auto-recovery works cleanly!
    shutil.rmtree(resumed_dir)
    assert not resumed_dir.exists()

    # 3. Resume from Drive mirror -> steps 3..4
    args_part2 = parser.parse_args(
        [
            "--smoke",
            "--device", "cpu",
            "--stage", "pretrain",
            "--out-dir", str(resumed_dir),
            "--drive-dir", str(drive_mirror_dir),
            "--resume",
            "--total-steps", "4",
            "--warmup-steps", "1",
            "--decay-start-step", "3",
            "--save-every-steps", "2",
            "--chunked-ce",
            "--ce-chunk-tokens", "16",
            "--min-free-gib", "0.05",
            "--seed", "42",
            "--stream-seed", "20268",
            "--no-signal-handlers",
            "--quiet",
        ]
    )
    sum_p2 = train_mod.run_v5_training(args_part2)
    assert sum_p2["resumed"] is True
    assert sum_p2["resume_source"] == "drive_dir"
    assert sum_p2["resumed_from_step"] == 2
    assert sum_p2["final_step"] == 4
    assert sum_p2["tokens_seen"] == sum_full["tokens_seen"]

    # Verify EXACT bit-identical StreamCursorState AND exact model weight parity!
    cur_full = StreamCursorState.load_json(uninterrupted_dir / train_mod.CURSOR_LATEST_NAME)
    cur_res = StreamCursorState.load_json(resumed_dir / train_mod.CURSOR_LATEST_NAME)
    assert cur_full.to_dict() == cur_res.to_dict(), "Resumed stream cursor diverged from uninterrupted run!"

    m_full, _, _ = load_v5_checkpoint(uninterrupted_dir / train_mod.DEPLOY_LATEST_NAME, map_location="cpu", verify_sha256=True)
    m_res, _, _ = load_v5_checkpoint(resumed_dir / train_mod.DEPLOY_LATEST_NAME, map_location="cpu", verify_sha256=True)
    max_w_diff = max(
        float((p1.float() - p2.float()).abs().max().item())
        for p1, p2 in zip(m_full.parameters(), m_res.parameters())
    )
    assert max_w_diff <= 1e-6, f"Resumed weights diverged from uninterrupted run: max_diff={max_w_diff}"

    # 4. Stage 2 Bounded-DFT Mid-Train with --freeze-prelude initialized from Stage 1 deploy checkpoint
    args_mid = parser.parse_args(
        [
            "--smoke",
            "--device", "cpu",
            "--stage", "midtrain",
            "--init-ckpt", str(resumed_dir / train_mod.DEPLOY_LATEST_NAME),
            "--tokenizer", str(resumed_dir / train_mod.TOKENIZER_NAME),
            "--out-dir", str(midtrain_dir),
            "--total-steps", "2",
            "--seq-len", "32",
            "--dft-p-min", "0.06",
            "--freeze-prelude",
            "--chunked-ce",
            "--ce-chunk-tokens", "16",
            "--min-free-gib", "0.05",
            "--seed", "99",
            "--no-signal-handlers",
            "--quiet",
        ]
    )
    sum_mid = train_mod.run_v5_training(args_mid)
    assert sum_mid["stage"] == "midtrain"
    assert sum_mid["use_bounded_dft"] is True
    assert sum_mid["dft_p_min"] == 0.06
    assert sum_mid["freeze_prelude"] is True
    assert sum_mid["exact_zero_prelude_wreath_drift"] is True
    assert sum_mid["prelude_wreath_drift"] == 0.0
    assert sum_mid["final_step"] == 2

    # Confirm post-Prelude weights actually updated while Prelude weights stayed bit-exact 0.0!
    m_mid, _, _ = load_v5_checkpoint(midtrain_dir / train_mod.DEPLOY_LATEST_NAME, map_location="cpu", verify_sha256=True)
    coda_idx = m_mid.coda_indices[0]
    coda_diff = max(
        float((p1.float() - p2.float()).abs().max().item())
        for p1, p2 in zip(m_res.enc_blocks[coda_idx].parameters(), m_mid.enc_blocks[coda_idx].parameters())
    )
    assert coda_diff > 0.0, "Post-Prelude Coda weights did not update during Stage 2 midtrain!"


# =====================================================================
# 3. v5_rlvr_and_wsp_train.py Stages 3, 4 & 5 Smoke Tests
# =====================================================================

def test_v5_rlvr_smoke_prelude_zero_drift_rustc_and_rollback(tmp_path: Path) -> None:
    parser = posttrain_mod.build_arg_parser()
    rlvr_dir = tmp_path / "rlvr_smoke"
    drive_dir = tmp_path / "rlvr_drive"
    has_rustc = shutil.which("rustc") is not None

    args = parser.parse_args(
        [
            "--stage", "rlvr",
            "--smoke",
            "--device", "cpu",
            "--out-dir", str(rlvr_dir),
            "--drive-dir", str(drive_dir),
            "--rlvr-steps", "2",
            "--prompts-per-step", "3",
            "--group-size", "2",
            "--eps-low", "0.20",
            "--eps-high", "0.28",
            "--use-rustc",
            "--guided-cold-start",
            "--save-every-steps", "1",
            "--min-free-gib", "0.05",
            "--seed", "42",
            "--quiet",
        ]
    )
    rep = posttrain_mod.run_v5_posttrain(args)
    assert rep["stage"] == "rlvr"
    assert rep["exact_zero_prelude_wreath_drift"] is True
    assert rep["prelude_wreath_drift"] == 0.0
    assert rep["gspo_dr_config"]["eps_high"] == 0.28
    assert rep["obs_mask_leaks_total"] == 0
    assert rep["hf_hub_disable_xet"] is True
    if has_rustc:
        assert rep["rustc_invocations"] >= 1, "Expected live rustc invocation when rustc is installed!"
    assert (rlvr_dir / posttrain_mod.RLVR_DEPLOY_NAME).is_file()
    assert (drive_dir / posttrain_mod.RLVR_DEPLOY_NAME).is_file()
    _assert_all_finite(_load_json_strict(rlvr_dir / posttrain_mod.RLVR_SUMMARY_NAME))

    # Test resume continuation (step 2 -> step 3)
    args_res = parser.parse_args(
        [
            "--stage", "rlvr",
            "--smoke",
            "--device", "cpu",
            "--out-dir", str(rlvr_dir),
            "--rlvr-steps", "3",
            "--prompts-per-step", "3",
            "--group-size", "2",
            "--use-rustc",
            "--guided-cold-start",
            "--resume",
            "--min-free-gib", "0.05",
            "--seed", "42",
            "--quiet",
        ]
    )
    rep_res = posttrain_mod.run_v5_posttrain(args_res)
    assert rep_res["resumed"] is True
    assert rep_res["start_step"] == 2
    assert rep_res["final_step"] == 3
    assert rep_res["exact_zero_prelude_wreath_drift"] is True

    # Explicitly unit-test val_exam_v2 rollback trigger
    m_rb, _, _ = load_v5_checkpoint(rlvr_dir / posttrain_mod.RLVR_DEPLOY_NAME, map_location="cpu", verify_sha256=True)
    snap = m_rb.snapshot_weights()
    with torch.no_grad():
        m_rb.base_emb.weight.add_(5.0)
    rolled, reg_pp = posttrain_mod.apply_val_rollback_if_regressed(
        m_rb, snap, pre_val_exact_pct=80.0, post_val_exact_pct=78.0, max_val_regression_pp=0.5
    )
    assert rolled is True and reg_pp == 2.0
    assert float((m_rb.base_emb.weight.cpu() - snap["base_emb.weight"]).abs().max().item()) == 0.0


def test_v5_wsp_smoke_live_leak_below_1e6_and_holdout_nll_drop(tmp_path: Path) -> None:
    parser = posttrain_mod.build_arg_parser()
    wsp_dir = tmp_path / "wsp_smoke"
    drive_dir = tmp_path / "wsp_drive"

    args = parser.parse_args(
        [
            "--stage", "wsp",
            "--smoke",
            "--device", "cpu",
            "--out-dir", str(wsp_dir),
            "--drive-dir", str(drive_dir),
            "--wsp-steps", "16",
            "--wsp-batch-size", "4",
            "--wsp-lr", "4e-3",
            "--min-free-gib", "0.05",
            "--seed", "42",
            "--quiet",
        ]
    )
    rep = posttrain_mod.run_v5_posttrain(args)
    assert rep["stage"] == "wsp"
    assert rep["all_factors_fp32"] is True
    assert rep["keep_subspace_leak_below_1e6"] is True
    assert rep["max_live_keep_subspace_leak"] < 1e-6
    assert rep["holdout_nll_drop"] > 0.0, f"Expected held-out 1-forward-pass NLL drop > 0, got {rep}"
    assert rep["zero_base_drift"] is True
    assert rep["exact_zero_prelude_wreath_drift"] is True
    assert rep["detach_rollback_max_logit_diff"] == 0.0
    assert rep["reload_patch_max_diff"] <= 1e-6
    assert (wsp_dir / posttrain_mod.WSP_HYPERNET_NAME).is_file()
    assert (wsp_dir / posttrain_mod.WSP_HYPERNET_NAME).with_suffix(".json").is_file()
    assert (drive_dir / posttrain_mod.WSP_HYPERNET_NAME).is_file()
    _assert_all_finite(_load_json_strict(wsp_dir / posttrain_mod.WSP_SUMMARY_NAME))


def test_v5_evolve_smoke_zero_shock_and_adversarial_rejection(tmp_path: Path) -> None:
    parser = posttrain_mod.build_arg_parser()
    evo_dir = tmp_path / "evo_smoke"

    args = parser.parse_args(
        [
            "--stage", "evolve",
            "--smoke",
            "--device", "cpu",
            "--out-dir", str(evo_dir),
            "--evolve-adapt-steps", "3",
            "--min-free-gib", "0.05",
            "--seed", "42",
            "--quiet",
        ]
    )
    rep = posttrain_mod.run_v5_posttrain(args)
    assert rep["stage"] == "evolve"
    assert rep["zero_shock_max_step0_diff"] <= 1e-6
    assert rep["exact_zero_prelude_wreath_drift"] is True
    assert rep["prelude_wreath_drift"] == 0.0
    assert rep["immutable_kernel_ok"] is True
    assert rep["adversarial_rejected"] is True
    assert "G1_step0_shock_exceeded" in rep["adversarial_rejection_reason"]
    assert rep["delta_reload_max_logit_diff"] == 0.0
    assert (evo_dir / posttrain_mod.EVO_DELTA_NAME).is_file()
    assert (evo_dir / posttrain_mod.EVO_LINEAGE_NAME).is_file()
    _assert_all_finite(_load_json_strict(evo_dir / posttrain_mod.EVO_SUMMARY_NAME))


# =====================================================================
# 4. Colab H100 Turnkey Notebook Structural, AST & Security Audit
# =====================================================================

def test_colab_h100_notebook_valid_nbformat4_ast_and_zero_secrets() -> None:
    assert COLAB_NOTEBOOK.is_file(), f"Missing notebook: {COLAB_NOTEBOOK}"
    nb = _load_json_strict(COLAB_NOTEBOOK)
    _assert_all_finite(nb, "Philosopher_v5_950M_Colab_H100.ipynb")

    assert nb.get("nbformat") == 4
    assert isinstance(nb.get("cells"), list) and len(nb["cells"]) >= 10

    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    md_cells = [c for c in nb["cells"] if c.get("cell_type") == "markdown"]
    assert len(code_cells) == 9, f"Expected 9 code cells, got {len(code_cells)}"
    assert len(md_cells) >= 9

    all_code_parts: list[str] = []
    banned_calls = {"eval", "exec", "compile", "__import__"}
    for idx, cell in enumerate(code_cells, start=1):
        src_list = cell.get("source", [])
        assert isinstance(src_list, list) and len(src_list) > 0
        raw_src = "".join(src_list)
        all_code_parts.append(raw_src)

        # Strip single-line `!` and `%` IPython magics cleanly and verify ast.parse!
        cleaned_lines = [
            ("# " + ln if ln.lstrip().startswith(("!", "%")) else ln) for ln in src_list
        ]
        tree = ast.parse("".join(cleaned_lines), filename=f"colab_cell_{idx}.py")
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in banned_calls, (
                    f"Forbidden call {node.func.id}() in notebook code cell {idx}"
                )

    combined = "\n".join(all_code_parts)
    for required_snippet in (
        "HF_HUB_DISABLE_XET",
        'userdata.get("HF_TOKEN")',
        "https://github.com/Manageriii/philosopher-micro-rsi.git",
        "v5_950m_moe_wreath",
        "10h_2.5B",
        "25h_6B",
        "50h_12B",
        "100h_24B",
        "rustc",
        "audit_v5_zero_leakage",
        "v5_train_h100",
        "v5_rlvr_and_wsp_train",
        "--use-rustc",
        "--save-every-mins",
        "_resolve_artifact",
        "tokenizer_drive",
        "preview_live_streams",
        "--strict-streaming",
        "--prefetch-batches",
        "--moe-seq-aux-weight",
        "v5_benchmark_eval",
        "H100 80GB VERIFIED",
        "philosopher_chat.py",
        "--v5-ckpt",
    ):
        assert required_snippet in combined, f"Notebook missing required workflow element: {required_snippet!r}"


# =====================================================================
# 5. QA Regression Tests (#1 RLVR Resume, #2 Tokenizer Recovery,
#    #3 Prelude expert_bias Freeze, #4 WSP Periodic & Tier-3 HF Resume)
# =====================================================================

def test_qa1_rlvr_resume_preserves_rlvr_weights_when_ckpt_also_passed(tmp_path: Path) -> None:
    from philosopher_v2.v5_model import save_v5_checkpoint

    tr_parser = train_mod.build_arg_parser()
    st2_dir = tmp_path / "stage2"
    train_mod.run_v5_training(
        tr_parser.parse_args(
            [
                "--smoke", "--device", "cpu", "--stage", "pretrain",
                "--out-dir", str(st2_dir), "--total-steps", "1",
                "--min-free-gib", "0.05", "--seed", "11", "--no-signal-handlers", "--quiet",
            ]
        )
    )
    stage2_ckpt = st2_dir / train_mod.DEPLOY_LATEST_NAME
    tok_path = st2_dir / train_mod.TOKENIZER_NAME

    rl_parser = posttrain_mod.build_arg_parser()
    rlvr_dir = tmp_path / "stage3_rlvr"
    rep1 = posttrain_mod.run_v5_posttrain(
        rl_parser.parse_args(
            [
                "--stage", "rlvr", "--smoke", "--device", "cpu",
                "--ckpt", str(stage2_ckpt), "--tokenizer", str(tok_path),
                "--out-dir", str(rlvr_dir), "--rlvr-steps", "1",
                "--prompts-per-step", "2", "--group-size", "2",
                "--guided-cold-start", "--save-every-steps", "1",
                "--min-free-gib", "0.05", "--seed", "11", "--quiet",
            ]
        )
    )
    assert rep1["final_step"] == 1

    # Perturb Stage 3 deploy checkpoint's coda norm1.weight to 7.77 (matching QA #1 repro!)
    rlvr_deploy = rlvr_dir / posttrain_mod.RLVR_DEPLOY_NAME
    m_rl, _, meta_rl = load_v5_checkpoint(rlvr_deploy, map_location="cpu", verify_sha256=True)
    coda_idx = m_rl.coda_indices[0]
    with torch.no_grad():
        m_rl.enc_blocks[coda_idx].norm1.weight.fill_(7.77)
    save_v5_checkpoint(rlvr_deploy, m_rl, metadata=meta_rl)

    # Resume with BOTH --resume AND --ckpt stage2_deploy.pt (exact Colab Cell 7 invocation!)
    rep2 = posttrain_mod.run_v5_posttrain(
        rl_parser.parse_args(
            [
                "--stage", "rlvr", "--smoke", "--device", "cpu",
                "--ckpt", str(stage2_ckpt), "--tokenizer", str(tok_path),
                "--out-dir", str(rlvr_dir), "--resume", "--rlvr-steps", "2",
                "--prompts-per-step", "2", "--group-size", "2",
                "--rlvr-lr", "1e-6", "--guided-cold-start", "--save-every-steps", "1",
                "--min-free-gib", "0.05", "--seed", "11", "--quiet",
            ]
        )
    )
    assert rep2["resumed"] is True
    assert rep2["start_step"] == 1
    assert rep2["ckpt_source"] == posttrain_mod.RLVR_DEPLOY_NAME

    m_after, _, _ = load_v5_checkpoint(rlvr_deploy, map_location="cpu", verify_sha256=True)
    mean_norm_w = float(m_after.enc_blocks[coda_idx].norm1.weight.float().mean().item())
    assert mean_norm_w > 7.0, f"RLVR --resume reset weights to Stage 2 --ckpt! mean_norm_w={mean_norm_w}"


def test_qa2_disconnect_missing_tokenizer_recovers_exact_sha256_from_drive(tmp_path: Path) -> None:
    from philosopher_v2.v5_model import compute_v5_file_sha256

    work_dir = tmp_path / "v5_work"
    drive_root = tmp_path / "drive_root"
    s1_out = work_dir / "stage1"
    s1_drive = drive_root / "stage1"
    tok_local = work_dir / train_mod.TOKENIZER_NAME

    parser = train_mod.build_arg_parser()
    train_mod.run_v5_training(
        parser.parse_args(
            [
                "--smoke", "--device", "cpu", "--stage", "pretrain",
                "--tokenizer", str(tok_local),
                "--out-dir", str(s1_out), "--drive-dir", str(s1_drive),
                "--total-steps", "1", "--save-every-steps", "1",
                "--min-free-gib", "0.05", "--seed", "77", "--no-signal-handlers", "--quiet",
            ]
        )
    )
    assert tok_local.is_file()
    orig_sha = compute_v5_file_sha256(tok_local)

    # Simulate full Colab disconnect wiping /content/v5_work (both out_dir AND tokenizer_local!)
    shutil.rmtree(work_dir)
    assert not work_dir.exists()

    # Resume passing the wiped --tokenizer path + --drive-dir + --resume
    sum_res = train_mod.run_v5_training(
        parser.parse_args(
            [
                "--smoke", "--device", "cpu", "--stage", "pretrain",
                "--tokenizer", str(tok_local),
                "--out-dir", str(s1_out), "--drive-dir", str(s1_drive),
                "--resume", "--total-steps", "2", "--save-every-steps", "1",
                "--min-free-gib", "0.05", "--seed", "999", "--no-signal-handlers", "--quiet",
            ]
        )
    )
    assert sum_res["resumed"] is True
    assert tok_local.is_file(), "Expected wiped tokenizer_local path to be restored from Drive!"
    assert compute_v5_file_sha256(tok_local) == orig_sha, "Silent tokenizer rebuild detected on resume!"
    assert compute_v5_file_sha256(s1_out / train_mod.TOKENIZER_NAME) == orig_sha

    # Also verify v5_rlvr_and_wsp_train._load_v5_model_and_tokenizer recovers exact tokenizer when wiped!
    wiped_tok = tmp_path / "wiped_dir" / train_mod.TOKENIZER_NAME
    rl_parser = posttrain_mod.build_arg_parser()
    rl_args = rl_parser.parse_args(
        [
            "--stage", "rlvr", "--smoke", "--device", "cpu",
            "--tokenizer", str(wiped_tok),
            "--out-dir", str(tmp_path / "rl_out"),
            "--drive-dir", str(s1_drive),
            "--seed", "999",
        ]
    )
    _, _, recovered_tok_p, _ = posttrain_mod._load_v5_model_and_tokenizer(
        rl_args,
        out_dir=tmp_path / "rl_out",
        drive_dir=s1_drive,
        device="cpu",
        preferred_ckpt_names=(train_mod.DEPLOY_LATEST_NAME,),
    )
    assert compute_v5_file_sha256(recovered_tok_p) == orig_sha


def test_qa3_freeze_prelude_zero_expert_bias_buffer_drift(tmp_path: Path) -> None:
    from philosopher_v2.v5_model import V5AuxFreeFineGrainedMoE

    parser = train_mod.build_arg_parser()
    s1_dir = tmp_path / "s1"
    s2_dir = tmp_path / "s2"
    train_mod.run_v5_training(
        parser.parse_args(
            [
                "--smoke", "--device", "cpu", "--stage", "pretrain",
                "--out-dir", str(s1_dir), "--total-steps", "1",
                "--min-free-gib", "0.05", "--seed", "42", "--no-signal-handlers", "--quiet",
            ]
        )
    )
    m_before, _, _ = load_v5_checkpoint(s1_dir / train_mod.DEPLOY_LATEST_NAME, map_location="cpu", verify_sha256=True)
    pre_biases_before = {
        idx: m_before.enc_blocks[idx].mlp.expert_bias.detach().clone()
        for idx in m_before.prelude_indices
        if isinstance(m_before.enc_blocks[idx].mlp, V5AuxFreeFineGrainedMoE)
    }
    coda_biases_before = {
        idx: m_before.enc_blocks[idx].mlp.expert_bias.detach().clone()
        for idx in m_before.coda_indices
        if isinstance(m_before.enc_blocks[idx].mlp, V5AuxFreeFineGrainedMoE)
    }
    assert len(pre_biases_before) > 0 and len(coda_biases_before) > 0

    # Run 3-step midtrain with --freeze-prelude (all steps in stable/warmup so gamma > 0!)
    sum_mid = train_mod.run_v5_training(
        parser.parse_args(
            [
                "--smoke", "--device", "cpu", "--stage", "midtrain",
                "--init-ckpt", str(s1_dir / train_mod.DEPLOY_LATEST_NAME),
                "--tokenizer", str(s1_dir / train_mod.TOKENIZER_NAME),
                "--out-dir", str(s2_dir),
                "--total-steps", "3", "--warmup-steps", "1", "--decay-start-step", "10",
                "--freeze-prelude", "--dft-p-min", "0.06",
                "--min-free-gib", "0.05", "--seed", "42", "--no-signal-handlers", "--quiet",
            ]
        )
    )
    assert sum_mid["exact_zero_prelude_wreath_drift"] is True
    assert sum_mid["prelude_wreath_drift"] == 0.0

    m_after, _, _ = load_v5_checkpoint(s2_dir / train_mod.DEPLOY_LATEST_NAME, map_location="cpu", verify_sha256=True)
    for idx, b0 in pre_biases_before.items():
        b1 = m_after.enc_blocks[idx].mlp.expert_bias.detach()
        assert float((b1 - b0).abs().max().item()) == 0.0, (
            f"Prelude L{idx} expert_bias drifted under --freeze-prelude!"
        )
    coda_bias_drift = max(
        float((m_after.enc_blocks[idx].mlp.expert_bias.detach() - b0).abs().max().item())
        for idx, b0 in coda_biases_before.items()
    )
    assert coda_bias_drift > 0.0, "Post-Prelude Coda expert_bias should still update during midtrain!"


def test_qa4_wsp_periodic_mirror_and_tier3_hf_resume(tmp_path: Path) -> None:
    parser = posttrain_mod.build_arg_parser()
    wsp_dir1 = tmp_path / "wsp_run1"
    wsp_drive = tmp_path / "wsp_drive"
    hf_remote = tmp_path / "hf_remote"
    hf_remote.mkdir(parents=True, exist_ok=True)
    uploaded_msgs: list[str] = []

    class _MockHFApi:
        def __init__(self, token: str | None = None) -> None:
            self.token = token

        def upload_file(self, **kwargs: Any) -> None:
            assert os.environ.get("HF_HUB_DISABLE_XET") == "1"
            uploaded_msgs.append(str(kwargs.get("commit_message", "")))
            dst = hf_remote / str(kwargs["path_in_repo"])
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(kwargs["path_or_fileobj"]), dst)

    def _mock_hf_dl(repo_id: str, filename: str, repo_type: str = "model", token: str | None = None) -> str:
        p = hf_remote / filename
        if not p.is_file():
            raise FileNotFoundError(filename)
        return str(p)

    # Run 2 WSP steps with --save-every-steps 1 -> verifies mid-run step=1 save+Drive+HF mirror!
    rep1 = posttrain_mod.run_v5_posttrain(
        parser.parse_args(
            [
                "--stage", "wsp", "--smoke", "--device", "cpu",
                "--out-dir", str(wsp_dir1), "--drive-dir", str(wsp_drive),
                "--hf-repo", "Manageriii/philosopher-micro-rsi", "--hf-subdir", "v5/stage4_wsp",
                "--wsp-steps", "2", "--wsp-batch-size", "2", "--save-every-steps", "1",
                "--min-free-gib", "0.05", "--seed", "42", "--quiet",
            ]
        ),
        hf_api_factory=_MockHFApi,
    )
    assert rep1["steps"] == 2
    assert any("step=1" in msg for msg in uploaded_msgs), f"Expected mid-run step=1 HF upload: {uploaded_msgs}"
    assert (wsp_drive / posttrain_mod.WSP_TRAIN_STATE_NAME).is_file()

    # Resume into a brand-new empty directory strictly from Tier-3 HF Hub (no local, no Drive!)
    wsp_dir2 = tmp_path / "wsp_recover_hf"
    rep2 = posttrain_mod.run_v5_posttrain(
        parser.parse_args(
            [
                "--stage", "wsp", "--smoke", "--device", "cpu",
                "--out-dir", str(wsp_dir2),
                "--hf-repo", "Manageriii/philosopher-micro-rsi", "--hf-subdir", "v5/stage4_wsp",
                "--resume", "--wsp-steps", "4", "--wsp-batch-size", "2",
                "--min-free-gib", "0.05", "--seed", "42", "--quiet",
            ]
        ),
        hf_api_factory=_MockHFApi,
        hf_download_fn=_mock_hf_dl,
    )
    assert rep2["resumed"] is True
    assert rep2["resume_source"] == "hf_repo"
    assert rep2["start_step"] == 2
    assert rep2["steps"] == 4


# =====================================================================
# 6. H100 Preflight Optimality, Background Prefetch Determinism &
#    Standard ~1B Benchmark Evaluator Tests
# =====================================================================

def test_h100_zero_centered_bias_smooth_gamma_and_compile_safe_grouped_mm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from philosopher_v2.v5_model import PhilosopherV5Config, V5AuxFreeFineGrainedMoE

    # 1. Default moe_seq_aux_weight == 0.02 (exp17 #455 breakthrough)
    assert PhilosopherV5Config().moe_seq_aux_weight == 0.02
    assert preset_v5_smoke().moe_seq_aux_weight == 0.02

    # 2. Smooth WSD bias gamma: 0.006 -> 0.002 -> 0.0
    assert train_mod.compute_moe_bias_gamma(1, total_steps=100, decay_start_step=80) == 0.006
    assert train_mod.compute_moe_bias_gamma(40, total_steps=100, decay_start_step=80) == 0.006
    assert train_mod.compute_moe_bias_gamma(60, total_steps=100, decay_start_step=80) == 0.002
    assert train_mod.compute_moe_bias_gamma(81, total_steps=100, decay_start_step=80) == 0.0

    # 3. Zero-centered expert_bias in update_moe_biases & update_moe_biases_respecting_freeze
    torch.manual_seed(9)
    cfg = preset_v5_smoke()
    model = PhilosopherV5Model(cfg)
    x = torch.randint(8, cfg.vocab_size, (2, 24))
    _ = model(x)
    for _ in range(5):
        model.update_moe_biases(gamma=0.05, recenter=True)
    for blk in model.enc_blocks:
        if isinstance(blk.mlp, V5AuxFreeFineGrainedMoE):
            b = blk.mlp.expert_bias
            assert abs(float(b.mean().item())) < 1e-6, f"expert_bias not zero-centered: mean={b.mean().item()}"
            assert float(b.abs().max().item()) <= 1.0 + 1e-6

    # 4. _try_cuda_grouped_mm MUST return None (no .item() syncs) when torch.compiler.is_compiling() is True
    moe = V5AuxFreeFineGrainedMoE(
        d_model=16, n_experts=4, top_k=2, d_exp=8, d_shared=8,
        use_grouped_mm_cuda=True, weight_dtype=torch.bfloat16,
    ).eval()
    gmm_calls = {"count": 0}
    monkeypatch.setattr(torch, "_grouped_mm", lambda *a, **kw: gmm_calls.__setitem__("count", gmm_calls["count"] + 1), raising=False)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    x64 = torch.randn(64, 16, dtype=torch.bfloat16)
    idx64 = torch.arange(128).remainder(4).view(64, 2)
    w64 = torch.full((64, 2), 0.5, dtype=torch.float32)
    m64 = torch.ones((64,), dtype=torch.float32)
    assert moe._try_cuda_grouped_mm(x64, idx64, w64, m64, _allow_non_cuda_for_test=True) is None
    assert gmm_calls["count"] == 0


def test_background_prefetch_exact_cursor_bit_parity_and_health_check(tmp_path: Path) -> None:
    parser = train_mod.build_arg_parser()
    sync_dir = tmp_path / "sync_uninterrupted"
    pref_dir = tmp_path / "prefetch_resumed"

    # 1. Uninterrupted 4-step run with prefetch_batches=0 (single-threaded reference)
    sum_sync = train_mod.run_v5_training(
        parser.parse_args(
            [
                "--smoke", "--device", "cpu", "--stage", "pretrain",
                "--out-dir", str(sync_dir),
                "--total-steps", "4", "--warmup-steps", "1", "--decay-start-step", "3",
                "--prefetch-batches", "0", "--save-every-steps", "2",
                "--min-free-gib", "0.05", "--seed", "42", "--stream-seed", "20268",
                "--no-signal-handlers", "--quiet",
            ]
        )
    )

    # 2. Interrupted 2+2 run with background CPU prefetch thread (queue=4)!
    train_mod.run_v5_training(
        parser.parse_args(
            [
                "--smoke", "--device", "cpu", "--stage", "pretrain",
                "--out-dir", str(pref_dir),
                "--total-steps", "2", "--warmup-steps", "1", "--decay-start-step", "3",
                "--prefetch-batches", "4", "--save-every-steps", "2",
                "--min-free-gib", "0.05", "--seed", "42", "--stream-seed", "20268",
                "--no-signal-handlers", "--quiet",
            ]
        )
    )
    sum_pref = train_mod.run_v5_training(
        parser.parse_args(
            [
                "--smoke", "--device", "cpu", "--stage", "pretrain",
                "--out-dir", str(pref_dir), "--resume",
                "--total-steps", "4", "--warmup-steps", "1", "--decay-start-step", "3",
                "--prefetch-batches", "4", "--save-every-steps", "2",
                "--min-free-gib", "0.05", "--seed", "42", "--stream-seed", "20268",
                "--no-signal-handlers", "--quiet",
            ]
        )
    )
    assert sum_pref["resumed"] is True
    assert sum_pref["prefetch_batches"] == 4
    assert sum_pref["moe_seq_aux_weight"] == 0.02
    assert len(sum_pref["health_checks"]) >= 1

    # Exact bit-identical cursor state AND model weights between sync uninterrupted & prefetched resume!
    cur_sync = StreamCursorState.load_json(sync_dir / train_mod.CURSOR_LATEST_NAME)
    cur_pref = StreamCursorState.load_json(pref_dir / train_mod.CURSOR_LATEST_NAME)
    assert cur_sync.to_dict() == cur_pref.to_dict(), "Background prefetcher shifted resumed stream cursor!"

    m_sync, _, _ = load_v5_checkpoint(sync_dir / train_mod.DEPLOY_LATEST_NAME, map_location="cpu", verify_sha256=True)
    m_pref, _, _ = load_v5_checkpoint(pref_dir / train_mod.DEPLOY_LATEST_NAME, map_location="cpu", verify_sha256=True)
    max_diff = max(
        float((p1.float() - p2.float()).abs().max().item())
        for p1, p2 in zip(m_sync.parameters(), m_pref.parameters())
    )
    assert max_diff <= 1e-6, f"Prefetched resumed weights diverged from sync reference: {max_diff}"

    # 3. Verify health check flags dead experts, high CV, low H100 tok/s, and high grad_norm cleanly
    hc_bad = train_mod.evaluate_training_health_check(
        {
            "step": 5, "loss": 99.0, "grad_norm": 80.0, "dead_experts": 12,
            "moe_cv": 2.4, "moe_pad_theft": 1, "tok_per_s": 500.0, "mfu_pct": 1.2, "ssd_free_gib": 2.0,
        },
        hw={"device_type": "cuda", "peak_tflops_bf16": 989.0},
        preset="v5_950m_moe_wreath",
        min_free_gib=5.0,
        loss_ema=3.0,
    )
    assert hc_bad["healthy"] is False
    assert any("dead_experts" in a for a in hc_bad["alerts"])
    assert any("moe_load_cv_high" in a for a in hc_bad["alerts"])
    assert any("low_cuda_throughput" in a for a in hc_bad["alerts"])
    assert any("low_mfu" in a for a in hc_bad["alerts"])


def test_v5_benchmark_eval_ast_security_zero_pii_and_offline_smoke(tmp_path: Path) -> None:
    import scripts.v5_benchmark_eval as bench_mod

    bench_script = REPO_ROOT / "scripts" / "v5_benchmark_eval.py"
    assert bench_script.is_file()
    src = bench_script.read_text(encoding="utf-8")

    # 1. Zero eval/exec/compile/__import__/subprocess & zero PII/secrets
    tree = ast.parse(src, filename=bench_script.name)
    banned_calls = {"eval", "exec", "compile", "__import__"}
    banned_attrs = {("os", "system"), ("os", "popen"), ("subprocess", "run"), ("subprocess", "Popen")}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "subprocess"
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "subprocess"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                assert node.func.id not in banned_calls
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                assert (node.func.value.id, node.func.attr) not in banned_attrs
    for label, pat in _privacy_regexes().items():
        assert pat.search(src) is None, f"Found {label} in v5_benchmark_eval.py"

    # 2. End-to-end offline CPU smoke run + strict finite JSON + comparison table
    out_json = tmp_path / "bench_smoke.json"
    b_parser = bench_mod.build_arg_parser()
    rep = bench_mod.run_v5_benchmark_eval(
        b_parser.parse_args(
            [
                "--smoke", "--offline", "--device", "cpu",
                "--out-json", str(out_json), "--quiet",
            ]
        )
    )
    assert out_json.is_file()
    loaded = _load_json_strict(out_json)
    _assert_all_finite(loaded, "v5_benchmark_eval.json")
    for k in ("arc_easy", "piqa", "hellaswag", "gsm8k"):
        assert k in loaded["standard_benchmarks"]
        assert loaded["standard_benchmarks"][k]["source"] == "offline_fixture"
    fr = loaded["philosopher_frontier"]
    assert fr["mtp_speculative"]["exact_token_seq_match_pct"] == 100.0
    assert fr["mtp_speculative"]["rollback_leakage_max_diff"] == 0.0
    assert fr["hyper_wsp"]["keep_subspace_leak_below_1e6"] is True
    assert fr["hyper_wsp"]["detach_rollback_max_logit_diff"] == 0.0
    assert fr["hyper_wsp"]["zero_base_drift"] is True
    table = bench_mod.format_comparison_table(rep)
    for ref_name in ("SmolLM2-360M", "Qwen2.5-0.5B", "Llama-3.2-1B"):
        assert ref_name in table
