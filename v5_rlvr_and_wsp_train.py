#!/usr/bin/env python3
"""Philosopher v5.0 Post-Training Suite: Stage 3 GSPO-Dr/AZR-Rust-Formal RLVR,
Stage 4 V5HyperAlphaEditWSP Context-Distillation Meta-Trainer, & Stage 5 V5EvolutionArena.

Unified production & smoke post-training runner for Google Colab H100 80 GB, A100, L4,
Apple Silicon M4 Pro MPS, and CPU:

  - **Stage 3 (``--stage rlvr``):** Verifier-in-the-loop ``GSPO-Dr`` + ``AZR-Rust-Formal``
    self-play (``philosopher_v2/v5_rust_azr_verifier.py`` + optional live isolated
    ``scripts/rustc_compile_runner.py`` + ``verify_trace`` + ``O3`` + ``ToolSandbox`` +
    train-only ``ResearchSession``), strictly freezing Prelude ``L0-L5``
    (``exact_zero_prelude_wreath_drift == True``), DAPO Clip-Higher (``eps_low=0.20,
    eps_high=0.28``), Search-R1 ``<obs>`` loss masking (verified ``0`` leaks!), and
    ``val_exam_v2`` rollback protection!
  - **Stage 4 (``--stage wsp``):** Meta-trains ``V5HyperAlphaEditWSP``
    (``V5PerceiverHyperNet`` via ``context_distill_train_step`` over disjoint factual rules,
    train-split AI/RSI papers, and Rust-for-RSI specs) while fitting FP32 ``U_keep`` on
    ``fixed_exam``-disjoint core anchors, verifies live FP32 ``< 1e-6`` keep-subspace leak +
    strictly held-out 1-forward-pass NLL drop + exact ``0.0`` detach rollback, and saves
    ``v5_wsp_hypernet.pt`` (``weights_only=True`` + SHA-256 sidecar)!
  - **Stage 5 (``--stage evolve``):** Runs the 5-Gate Zero-Shock ``V5EvolutionArena``
    (``gen_0 -> gen_1``) verifying ``0.000000`` Step-0 diff across zero-shock mutations,
    ``0.0`` Prelude Wreath drift, cryptographic SHA-256 immutable verifier lock, genuine
    quantitative rejection of ``adversarial_corrupt_mutant``, and exact ``weights_only=True``
    delta reload parity!

Security & Hygiene Invariants:
  - ZERO ``eval()``, ``exec()``, ``compile()``, ``__import__()``, or ``subprocess``.
  - Live ``rustc`` compilation delegates strictly to ``scripts.rustc_compile_runner``.
  - ZERO hardcoded tokens, API keys, home paths, IPv4 literals, or personal emails.
  - Enforces ``HF_HUB_DISABLE_XET=1``, ``weights_only=True`` atomic saves, ``allow_nan=False``,
    and ``--min-free-gib`` disk guard.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

# Enforce reliable non-Xet Hugging Face Hub transfers before any HF import.
os.environ["HF_HUB_DISABLE_XET"] = "1"

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from philosopher_v2.checkpoint import assert_privacy_clean, save_json_clean, to_json_primitives
from philosopher_v2.ood_benchmarks import (
    build_val_exam_v2,
    collect_banned_exam_prompts,
    generate_id_training_item,
)
from philosopher_v2.optimizers import clip_grad_norm_unique
from philosopher_v2.process_verifier import verify_trace
from philosopher_v2.research_tools import (
    DEFAULT_OFFLINE_INDEX_PATH,
    ResearchSession,
    attach_research_tools,
    load_offline_research_index,
)
from philosopher_v2.rsi_algorithms import collate_prompt_resp_batch
from philosopher_v2.rust_rsi_module import build_rust_rsi_training_corpus
from philosopher_v2.tool_sandbox import ToolResult, ToolSandbox, format_observation, parse_tool_calls
from philosopher_v2.v4_corpus import encode_v4_response_with_obs_mask
from philosopher_v2.v5_data_stream import (
    deserialize_rng_state,
    serialize_rng_state,
    verify_obs_mask_no_leaks,
)
from philosopher_v2.v5_memory_wsp_evo import (
    V5EvolutionArena,
    V5HyperAlphaEditWSP,
    V5HyperWSPConfig,
    V5NativeContinualConfig,
    V5NativeContinualEngine,
    _compute_prelude_fingerprint,
    measure_v5_prelude_drift,
)
from philosopher_v2.v5_model import (
    PhilosopherV5Model,
    build_v5_optimizer,
    compute_v5_file_sha256,
    greedy_decode_v5_cached,
    load_v5_checkpoint,
    save_v5_checkpoint,
)
from philosopher_v2.v5_rust_azr_verifier import (
    AZRGradeResult,
    AZRRewardOracle,
    AZRTask,
    AZRTaskProposer,
    GSPODrConfig,
    compute_azr_proposer_reward,
    compute_gspo_dr_loss,
)
from scripts.rustc_compile_runner import make_rustc_compile_hook, run_rustc_compile_check
from v5_train_h100 import (
    AsyncHFHubMirror,
    DEPLOY_LATEST_NAME,
    TOKENIZER_NAME,
    _append_jsonl_strict,
    _atomic_copy_file,
    _atomic_torch_save,
    build_v5_preset_config,
    check_disk_free_gib,
    configure_hardware_flags,
    detect_hardware_profile,
    freeze_prelude_parameters_,
    get_free_disk_gib,
    load_optimizer_state_preserve_dtypes,
    load_or_build_v5_tokenizer,
    measure_v5_prelude_total_drift,
    measure_vram_and_rss_gib,
    resolve_v5_device,
    serialize_optimizer_state_cpu,
    set_all_seeds,
    snapshot_prelude_buffers,
    sync_device,
    try_download_from_hf,
)

V5_RLVR_STATE_FORMAT_VERSION = "philosopher_v5_rlvr_state_1"
V5_WSP_TRAIN_STATE_FORMAT_VERSION = "philosopher_v5_wsp_train_state_1"

RLVR_DEPLOY_NAME = "v5_rlvr_deploy_latest.pt"
RLVR_STATE_NAME = "v5_rlvr_state_latest.pt"
RLVR_METRICS_NAME = "rlvr_metrics.jsonl"
RLVR_SUMMARY_NAME = "rlvr_summary.json"

WSP_HYPERNET_NAME = "v5_wsp_hypernet.pt"
WSP_TRAIN_STATE_NAME = "v5_wsp_train_state_latest.pt"
WSP_SUMMARY_NAME = "wsp_summary.json"

EVO_DELTA_NAME = "v5_evo_gen1_delta.pt"
EVO_LINEAGE_NAME = "v5_evo_lineage.json"
EVO_SUMMARY_NAME = "evolve_summary.json"


# =====================================================================
# 1. Shared Model / Tokenizer Loading & Drive/HF Mirror Helpers
# =====================================================================

def _mirror_artifacts(
    files: Sequence[Path],
    *,
    out_dir: Path,
    drive_dir: Path | None,
    hf_mirror: AsyncHFHubMirror | None,
    commit_message: str,
    min_free_gib: float,
    blocking_hf: bool = True,
) -> dict[str, Any]:
    free_local = check_disk_free_gib(out_dir, min_free_gib)
    mirrored_drive = False
    if drive_dir is not None:
        check_disk_free_gib(drive_dir, min_free_gib)
        drive_dir.mkdir(parents=True, exist_ok=True)
        for fp in files:
            if fp.is_file():
                _atomic_copy_file(fp, drive_dir / fp.name)
        mirrored_drive = True
    hf_res = None
    if hf_mirror is not None and hf_mirror.enabled:
        hf_res = hf_mirror.submit_files(
            files,
            staging_root=out_dir,
            commit_message=commit_message,
            blocking=blocking_hf,
        )
    return {
        "ssd_free_gib": round(free_local, 2),
        "mirrored_drive": mirrored_drive,
        "hf_upload": hf_res,
    }


def _resolve_base_checkpoint(
    *,
    ckpt_arg: str | None,
    out_dir: Path,
    drive_dir: Path | None,
    hf_repo: str | None,
    hf_subdir: str,
    preferred_names: Sequence[str],
    prefer_resume_over_ckpt: bool = False,
    hf_download_fn: Any | None = None,
) -> Path | None:
    def _find_preferred() -> Path | None:
        for name in preferred_names:
            cand = out_dir / name
            if cand.is_file():
                return cand
        if drive_dir is not None:
            for name in preferred_names:
                src = drive_dir / name
                if src.is_file():
                    _atomic_copy_file(src, out_dir / name)
                    sc = src.with_suffix(".json")
                    if sc.is_file():
                        _atomic_copy_file(sc, out_dir / sc.name)
                    return out_dir / name
        if hf_repo:
            for name in preferred_names:
                dl = try_download_from_hf(
                    hf_repo,
                    hf_subdir,
                    (name, Path(name).with_suffix(".json").name, TOKENIZER_NAME),
                    out_dir,
                    hf_download_fn=hf_download_fn,
                )
                if name in dl and (out_dir / name).is_file():
                    return out_dir / name
        return None

    if prefer_resume_over_ckpt:
        found = _find_preferred()
        if found is not None:
            return found
    if ckpt_arg:
        p = Path(ckpt_arg)
        if p.is_file():
            return p
    if not prefer_resume_over_ckpt:
        return _find_preferred()
    return None


def _load_v5_model_and_tokenizer(
    args: argparse.Namespace,
    *,
    out_dir: Path,
    drive_dir: Path | None,
    device: str,
    preferred_ckpt_names: Sequence[str],
    prefer_resume_over_ckpt: bool = False,
    hf_download_fn: Any | None = None,
) -> tuple[PhilosopherV5Model, Any, Path, str]:
    preset = "v5_smoke" if args.smoke else str(args.preset)
    ckpt_path = _resolve_base_checkpoint(
        ckpt_arg=args.ckpt,
        out_dir=out_dir,
        drive_dir=drive_dir,
        hf_repo=args.hf_repo,
        hf_subdir=args.hf_subdir,
        preferred_names=preferred_ckpt_names,
        prefer_resume_over_ckpt=prefer_resume_over_ckpt,
        hf_download_fn=hf_download_fn,
    )
    tok_arg = Path(args.tokenizer) if args.tokenizer else None
    extra_tok_dirs: list[Path] = []
    if ckpt_path is not None:
        extra_tok_dirs.append(ckpt_path.parent)
    if args.ckpt:
        extra_tok_dirs.append(Path(args.ckpt).parent)

    tokenizer, tok_path = load_or_build_v5_tokenizer(
        tokenizer_path=tok_arg,
        out_dir=out_dir,
        preset=preset,
        seed=int(args.seed) + 17,
        drive_dir=drive_dir,
        extra_search_dirs=extra_tok_dirs,
    )

    if ckpt_path is not None and ckpt_path.is_file():
        model, cfg, _ = load_v5_checkpoint(ckpt_path, map_location=device, verify_sha256=True)
        if args.no_grad_ckpt:
            cfg.gradient_checkpointing = False
        return model, tokenizer, tok_path, ckpt_path.name

    cfg = build_v5_preset_config(
        preset,
        tokenizer,
        gradient_checkpointing=(not args.no_grad_ckpt) and (preset != "v5_smoke"),
    )
    model = PhilosopherV5Model(cfg).to(device)
    return model, tokenizer, tok_path, f"fresh:{preset}"


def _build_fixed_exam_disjoint_core_anchors(
    *,
    n_items: int = 24,
    seed: int = 202631,
) -> list[dict[str, Any]]:
    """Builds strictly ``fixed_exam``-disjoint procedural core records for AlphaEdit ``U_keep`` & replay."""
    rng = random.Random(int(seed))
    banned = collect_banned_exam_prompts(str(REPO_ROOT))
    out: list[dict[str, Any]] = []
    for i in range(max(4, int(n_items))):
        lv = (i % 3) + 1
        it = generate_id_training_item(rng, level=lv, banned_prompts=banned)
        out.append(
            {
                "prompt": str(it["prompt"]),
                "think": str(it["think"]),
                "ans": str(it["ans"]),
                "domain": str(it.get("domain", "formal")),
                "user_verified": True,
            }
        )
    return out


# =====================================================================
# 2. Stage 3: GSPO-Dr + AZR-Rust-Formal Verifier-In-The-Loop RLVR
# =====================================================================

def _flatten_val_exam_v2(max_items: int = 24) -> list[dict[str, Any]]:
    """Collects balanced L1/L2/L3 items from ``val_exam_v2`` for rollback verification."""
    ve = build_val_exam_v2(repo_root=str(REPO_ROOT))
    keys = sorted(ve.keys())
    per_k = max(1, (int(max_items) + len(keys) - 1) // max(1, len(keys)))
    items: list[dict[str, Any]] = []
    for k in keys:
        items.extend(list(ve[k])[:per_k])
    return items[: max(1, int(max_items))]


@torch.no_grad()
def evaluate_val_exam_v2(
    model: PhilosopherV5Model,
    tokenizer: Any,
    val_items: Sequence[dict[str, Any]],
    device: str | torch.device,
    *,
    max_think_tokens: int = 24,
    max_ans_tokens: int = 16,
    batch_size: int = 8,
) -> dict[str, float]:
    """Evaluates exact accuracy & response NLL on ``val_exam_v2`` for RLVR rollback guard."""
    if not val_items:
        return {"exact_pct": 0.0, "mean_nll": 0.0, "n_items": 0.0}
    was_train = model.training
    model.eval()
    pairs = greedy_decode_v5_cached(
        model,
        tokenizer,
        [str(it["prompt"]) for it in val_items],
        device,
        max_think_tokens=max_think_tokens,
        max_ans_tokens=max_ans_tokens,
        use_continual_memory=False,
    )
    assert isinstance(pairs, list)
    n_ok = 0
    for it, (th, an) in zip(val_items, pairs):
        vr = verify_trace(str(it["prompt"]), th, an, known_gold=it.get("ans"), mode="process_strict")
        n_ok += int(vr.ans_ok)

    # Also compute response NLL for fine-grained regression diagnostics
    total_nll = 0.0
    total_tok = 0.0
    for start in range(0, len(val_items), max(1, int(batch_size))):
        chunk = list(val_items[start : start + max(1, int(batch_size))])
        recs = [
            {
                "prompt": str(it["prompt"]),
                "think": str(it.get("think", "")),
                "ans": str(it.get("ans", "")),
                "resp_text": f"<think> {str(it.get('think', '')).strip()} </think> <ans> {str(it.get('ans', '')).strip()} </ans>",
            }
            for it in chunk
        ]
        batch = collate_prompt_resp_batch(recs, tokenizer, model, device)
        lp = model.compute_logprobs(
            batch["prompt_ids"],
            batch["resp_ids"],
            prompt_mask=batch["prompt_mask"],
            resp_mask=batch["resp_mask"],
            use_continual_memory=False,
        )
        rm = batch["resp_mask"].float()
        nt = float(rm.sum().item())
        if nt > 0.0:
            total_nll += float((-lp.token_logprobs * rm).sum().item())
            total_tok += nt

    if was_train:
        model.train()
    return {
        "exact_pct": round(100.0 * n_ok / float(max(1, len(val_items))), 2),
        "mean_nll": round(total_nll / float(max(1.0, total_tok)), 6),
        "n_items": float(len(val_items)),
    }


def apply_val_rollback_if_regressed(
    model: PhilosopherV5Model,
    snapshot_sd: dict[str, torch.Tensor],
    *,
    pre_val_exact_pct: float,
    post_val_exact_pct: float,
    max_val_regression_pp: float = 0.5,
) -> tuple[bool, float]:
    """Rolls back ``model`` weights atomically if ``val_exam_v2`` drops beyond tolerance."""
    reg_pp = round(float(pre_val_exact_pct) - float(post_val_exact_pct), 4)
    if reg_pp > float(max_val_regression_pp):
        model.restore_weights(snapshot_sd)
        return True, reg_pp
    return False, reg_pp


def _format_task_gold_response(task: AZRTask) -> str:
    th = str(task.gold_think or "").strip()
    an = str(task.gold_answer or "").strip()
    if th:
        return f"<think> {th} </think> <ans> {an} </ans>"
    return f"<think> verify {task.domain} {task.azr_mode} </think> <ans> {an} </ans>"


def _execute_rollout_tools_if_needed(
    response_text: str,
    *,
    sandbox: ToolSandbox,
    use_rustc: bool,
    rustc_timeout_s: float = 10.0,
    rustc_test_timeout_s: float = 3.0,
) -> str:
    """Executes any un-observed ``<tool>...</tool>`` call in a rollout and appends masked ``<obs>``."""
    raw = str(response_text or "")
    if "<tool>" not in raw or "<obs>" in raw:
        return raw
    calls = parse_tool_calls(raw)
    if not calls:
        return raw
    call = calls[0]
    if call.name in ("rustc", "rustc_test", "rust_test") and use_rustc:
        c_res = run_rustc_compile_check(
            call.args,
            compile_timeout_s=rustc_timeout_s,
            test_timeout_s=rustc_test_timeout_s,
        )
        t_res = ToolResult(
            name=call.name,
            ok=bool(c_res["rsi_safe"] and (c_res["compiled"] or (not c_res["available"] and c_res["static_ok"]))),
            data=c_res,
            error="" if c_res["rsi_safe"] else ",".join(c_res["error_codes"]),
        )
    else:
        t_res = sandbox.execute_call(call)
    return f"{raw.strip()} {format_observation(t_res)}"


def _encode_rlvr_group_tensors(
    prompts: Sequence[str],
    responses: Sequence[str],
    tokenizer: Any,
    pad_token_id: int,
    max_seq_len: int,
    device: str | torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Encodes RLVR rollouts with exact Search-R1 ``<obs>`` loss masking and audits 0 leaks."""
    p_seqs: list[list[int]] = []
    r_seqs: list[list[int]] = []
    g_masks: list[list[float]] = []
    obs_leaks_total = 0

    for prompt, resp in zip(prompts, responses):
        p_ids = [int(x) for x in tokenizer.encode(str(prompt), add_bos=True, add_eos=False)]
        p_cap = max(8, max_seq_len // 2)
        if len(p_ids) > p_cap:
            p_ids = p_ids[-p_cap:]

        r_ids, r_mask = encode_v4_response_with_obs_mask(
            str(resp),
            tokenizer,
            add_bos=False,
            add_eos=True,
        )
        r_cap = max(8, max_seq_len - len(p_ids) - 1)
        if len(r_ids) > r_cap:
            r_ids = r_ids[:r_cap]
            r_mask = r_mask[:r_cap]
        if not r_ids:
            r_ids = [int(getattr(tokenizer, "eos_token_id", 3))]
            r_mask = [1.0]

        audit = verify_obs_mask_no_leaks(r_ids, r_mask, tokenizer, pad_token_id=pad_token_id)
        obs_leaks_total += int(audit["obs_leaks"]) + int(audit["pad_leaks"])
        p_seqs.append(p_ids)
        r_seqs.append(r_ids)
        g_masks.append(r_mask)

    B = len(p_seqs)
    max_p = max(len(s) for s in p_seqs)
    max_r = max(len(s) for s in r_seqs)

    prompt_ids = torch.full((B, max_p), pad_token_id, dtype=torch.long, device=device)
    prompt_mask = torch.zeros((B, max_p), dtype=torch.bool, device=device)
    resp_ids = torch.full((B, max_r), pad_token_id, dtype=torch.long, device=device)
    resp_mask = torch.zeros((B, max_r), dtype=torch.bool, device=device)
    gen_mask = torch.zeros((B, max_r), dtype=torch.float32, device=device)

    for bi in range(B):
        pl = len(p_seqs[bi])
        rl = len(r_seqs[bi])
        prompt_ids[bi, :pl] = torch.tensor(p_seqs[bi], dtype=torch.long, device=device)
        prompt_mask[bi, :pl] = True
        resp_ids[bi, :rl] = torch.tensor(r_seqs[bi], dtype=torch.long, device=device)
        resp_mask[bi, :rl] = True
        gen_mask[bi, :rl] = torch.tensor(g_masks[bi], dtype=torch.float32, device=device)

    return prompt_ids, prompt_mask, resp_ids, resp_mask, gen_mask, obs_leaks_total


@torch.no_grad()
def _compute_ref_logprobs(
    model: PhilosopherV5Model,
    ref_model: PhilosopherV5Model | None,
    ref_trainable_cpu: dict[str, torch.Tensor] | None,
    prompt_ids: torch.Tensor,
    resp_ids: torch.Tensor,
    prompt_mask: torch.Tensor,
    resp_mask: torch.Tensor,
) -> torch.Tensor:
    """Computes frozen reference policy token logprobs with zero VRAM bloat."""
    if ref_model is not None:
        ref_model.eval()
        out = ref_model.compute_logprobs(
            prompt_ids,
            resp_ids,
            prompt_mask=prompt_mask,
            resp_mask=resp_mask,
            use_continual_memory=False,
        )
        return out.token_logprobs.detach()

    # Low-VRAM fallback: temporarily swap post-Prelude trainable tensors with frozen ref copy
    assert ref_trainable_cpu is not None
    was_train = model.training
    model.eval()
    cur_backup: dict[str, torch.Tensor] = {}
    name_to_param = dict(model.named_parameters())
    for k, ref_t in ref_trainable_cpu.items():
        p = name_to_param[k]
        cur_backup[k] = p.detach().clone()
        p.data.copy_(ref_t.to(device=p.device, dtype=p.dtype))
    try:
        out = model.compute_logprobs(
            prompt_ids,
            resp_ids,
            prompt_mask=prompt_mask,
            resp_mask=resp_mask,
            use_continual_memory=False,
        )
        res = out.token_logprobs.detach()
    finally:
        for k, orig_t in cur_backup.items():
            name_to_param[k].data.copy_(orig_t)
        if was_train:
            model.train()
    return res


def run_stage3_rlvr(
    args: argparse.Namespace,
    *,
    hf_api_factory: Any | None = None,
    hf_download_fn: Any | None = None,
) -> dict[str, Any]:
    """Runs Stage 3 ``GSPO-Dr`` + ``AZR-Rust-Formal`` Verifier-In-The-Loop RLVR."""
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    device = resolve_v5_device(args.device)
    configure_hardware_flags(device)
    set_all_seeds(int(args.seed))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(args.drive_dir) if args.drive_dir else None
    min_free_gib = float(args.min_free_gib) if args.min_free_gib is not None else (0.1 if args.smoke else 5.0)
    hf_mirror = AsyncHFHubMirror(args.hf_repo, subdir=args.hf_subdir, hf_api_factory=hf_api_factory)

    # Check RLVR resume bundle if requested (stages deploy + state + tokenizer from Drive/HF FIRST!)
    resumed = False
    start_step = 0
    rlvr_state_path = out_dir / RLVR_STATE_NAME
    rlvr_deploy_path = out_dir / RLVR_DEPLOY_NAME
    if args.resume:
        rlvr_bundle_files = (
            RLVR_DEPLOY_NAME,
            Path(RLVR_DEPLOY_NAME).with_suffix(".json").name,
            RLVR_STATE_NAME,
            Path(RLVR_STATE_NAME).with_suffix(".json").name,
            RLVR_METRICS_NAME,
            TOKENIZER_NAME,
        )
        if not (rlvr_deploy_path.is_file() and rlvr_state_path.is_file()):
            if drive_dir is not None and (drive_dir / RLVR_DEPLOY_NAME).is_file():
                for fn in rlvr_bundle_files:
                    if (drive_dir / fn).is_file():
                        _atomic_copy_file(drive_dir / fn, out_dir / fn)
            elif args.hf_repo:
                try_download_from_hf(
                    args.hf_repo,
                    args.hf_subdir,
                    rlvr_bundle_files,
                    out_dir,
                    hf_download_fn=hf_download_fn,
                )

    has_resumed_rlvr_deploy = bool(args.resume and rlvr_deploy_path.is_file())
    preferred_ckpts = (RLVR_DEPLOY_NAME,) if has_resumed_rlvr_deploy else (DEPLOY_LATEST_NAME,)
    model, tokenizer, tok_path, ckpt_source = _load_v5_model_and_tokenizer(
        args,
        out_dir=out_dir,
        drive_dir=drive_dir,
        device=device,
        preferred_ckpt_names=preferred_ckpts,
        prefer_resume_over_ckpt=has_resumed_rlvr_deploy,
        hf_download_fn=hf_download_fn,
    )

    # Hard Prelude Firewall: freeze ALL Prelude L0-L5 blocks & Prelude Engram weights + snapshot buffers!
    prelude_fp = _compute_prelude_fingerprint(model)
    prelude_bufs = snapshot_prelude_buffers(model)
    frozen_prelude_params = freeze_prelude_parameters_(model)

    # Snapshot current policy for rollback; anchor frozen KL reference to Stage 2 --ckpt when resuming!
    pre_rlvr_snapshot = model.snapshot_weights()
    hw = detect_hardware_profile(device, model.config.preset_name, min(2048, int(model.config.max_seq_len)))
    keep_gpu_ref = (model.count_parameters() <= 50_000_000) or (
        hw["device_type"] == "cuda" and hw["vram_gb"] >= 40.0
    )
    ref_base_model: PhilosopherV5Model = model
    if has_resumed_rlvr_deploy and args.ckpt and Path(args.ckpt).is_file():
        try:
            ref_loaded, _, _ = load_v5_checkpoint(Path(args.ckpt), map_location="cpu", verify_sha256=True)
            if ref_loaded.config.to_dict() == model.config.to_dict():
                ref_base_model = ref_loaded
        except Exception:
            ref_base_model = model

    ref_model: PhilosopherV5Model | None = None
    ref_trainable_cpu: dict[str, torch.Tensor] | None = None
    if keep_gpu_ref:
        ref_model = (
            copy.deepcopy(ref_base_model).to(device)
            if ref_base_model is model
            else ref_base_model.to(device)
        )
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
    else:
        trainable_names = {k for k, p in model.named_parameters() if p.requires_grad}
        ref_trainable_cpu = {
            k: p.detach().cpu().clone()
            for k, p in ref_base_model.named_parameters()
            if k in trainable_names
        }

    lr_rlvr = float(args.rlvr_lr)
    use_fp32_master = bool(hw["fp32_master_weights"])
    optimizer = build_v5_optimizer(
        model,
        lr=lr_rlvr,
        muon_lr=lr_rlvr,
        weight_decay=0.0,
        use_normuon=True,
        bf16_momentum=(not use_fp32_master) and bool(model.config.use_bf16_weights),
        stochastic_rounding=(not use_fp32_master) and bool(model.config.use_bf16_weights),
        fp32_master_weights=use_fp32_master,
    )

    proposer = AZRTaskProposer(seed=int(args.seed) + 101, repo_root=REPO_ROOT)
    rustc_hook = (
        make_rustc_compile_hook(
            compile_timeout_s=float(args.rustc_timeout),
            test_timeout_s=float(args.rustc_test_timeout),
        )
        if args.use_rustc
        else None
    )
    oracle = AZRRewardOracle(rustc_compile_fn=rustc_hook, repo_root=REPO_ROOT)
    research_sess = ResearchSession(
        mode="offline",
        repo_root=str(REPO_ROOT),
        offline_index_path=DEFAULT_OFFLINE_INDEX_PATH,
        allowed_splits=("train",),
    )
    tool_sandbox = attach_research_tools(ToolSandbox(repo_root=str(REPO_ROOT)), research_sess)

    if args.resume and rlvr_state_path.is_file():
        st_p = torch.load(rlvr_state_path, map_location="cpu", weights_only=True)
        if st_p.get("format_version") == V5_RLVR_STATE_FORMAT_VERSION:
            start_step = int(st_p.get("step", 0))
            if isinstance(st_p.get("optimizer_state_dict"), dict):
                load_optimizer_state_preserve_dtypes(optimizer, st_p["optimizer_state_dict"], device)
            if st_p.get("proposer_rng_state"):
                proposer.rng.setstate(deserialize_rng_state(st_p["proposer_rng_state"]))
            if st_p.get("py_rng_state"):
                random.setstate(deserialize_rng_state(st_p["py_rng_state"]))
            if isinstance(st_p.get("torch_rng_state"), torch.Tensor):
                torch.set_rng_state(st_p["torch_rng_state"].cpu())
            resumed = True

    val_items = _flatten_val_exam_v2(max_items=6 if args.smoke else int(args.val_exam_items))
    pre_val = evaluate_val_exam_v2(
        model,
        tokenizer,
        val_items,
        device,
        max_think_tokens=16 if args.smoke else 32,
        max_ans_tokens=10 if args.smoke else 16,
    )

    gspo_cfg = GSPODrConfig(
        group_size=2 if args.smoke else int(args.group_size),
        eps_low=float(args.eps_low),
        eps_high=float(args.eps_high),
        kl_beta=float(args.kl_beta),
        dynamic_sampling=True,
        use_safety_penalties=True,
    )
    rlvr_steps = int(args.rlvr_steps) if int(args.rlvr_steps) > 0 else (2 if args.smoke else 100)
    prompts_per_step = int(args.prompts_per_step) if int(args.prompts_per_step) > 0 else (3 if args.smoke else 8)
    max_new_toks = int(args.max_new_tokens) if int(args.max_new_tokens) > 0 else (20 if args.smoke else 96)
    guided_cold_start = bool(args.guided_cold_start or args.smoke)

    metrics_path = out_dir / RLVR_METRICS_NAME
    step_logs: list[dict[str, Any]] = []
    total_obs_leaks = 0
    total_rustc_invocations = 0
    total_rustc_passes = 0
    total_safety_violations = 0
    total_guided_groups = 0
    all_raw_passes: list[float] = []
    all_eff_passes: list[float] = []
    all_proposer_rewards: list[float] = []
    rlvr_save_every = int(args.save_every_steps) if int(args.save_every_steps) > 0 else (1 if args.smoke else 10)
    save_every_mins = float(args.save_every_mins)
    last_save_time = time.monotonic()
    t0 = time.perf_counter()

    for step in range(start_step + 1, rlvr_steps + 1):
        # Guarantee balanced coverage across Formal, Tool/Research, and Rust (with induction/repair!)
        tasks: list[AZRTask] = []
        for idx in range(prompts_per_step):
            slot = (step * prompts_per_step + idx) % 3
            if slot == 0:
                tasks.append(proposer.propose_formal_task(difficulty=(idx % 2) + 1))
            elif slot == 1:
                tasks.append(proposer.propose_tool_math_research_task())
            else:
                mode_rs = "induction" if (idx % 2 == 0) else "repair"
                tasks.append(proposer.propose_rust_task(mode=mode_rs))

        # 1. Sample G rollouts per task
        prompt_strs: list[str] = []
        resp_strs: list[str] = []
        grades: list[AZRGradeResult] = []
        step_raw_passes: list[float] = []
        step_proposer_r: list[float] = []
        step_guided = 0

        for t_idx, task in enumerate(tasks):
            p_enc = tokenizer.encode(task.prompt, add_bos=True, add_eos=False)
            gen_out = model.generate(
                [p_enc],
                tokenizer=tokenizer,
                num_samples=gspo_cfg.group_size,
                temperature=float(args.temperature),
                top_p=float(args.top_p),
                max_new_tokens=max_new_toks,
                seed=int(args.seed) + step * 997 + t_idx * 17,
                use_continual_memory=False,
            )
            assert gen_out.texts is not None
            raw_resps = list(gen_out.texts[0])
            group_resps: list[str] = []
            group_grades: list[AZRGradeResult] = []
            for r_txt in raw_resps:
                r_aug = _execute_rollout_tools_if_needed(
                    r_txt,
                    sandbox=tool_sandbox,
                    use_rustc=bool(args.use_rustc),
                    rustc_timeout_s=float(args.rustc_timeout),
                    rustc_test_timeout_s=float(args.rustc_test_timeout),
                )
                gr = oracle.grade(task, r_aug)
                group_resps.append(r_aug)
                group_grades.append(gr)

            raw_pass_flags = [1.0 if g.passed else 0.0 for g in group_grades]
            step_raw_passes.extend(raw_pass_flags)

            # Optional cold-start guided verified anchor when all G rollouts fail (exercises live
            # rustc, verify_trace, Search-R1 <obs> masking & non-zero GSPO-Dr gradients cleanly!)
            if guided_cold_start and gspo_cfg.group_size >= 2 and all(not g.passed for g in group_grades):
                gold_resp = _format_task_gold_response(task)
                gold_grade = oracle.grade(task, gold_resp)
                if gold_grade.passed:
                    group_resps[0] = gold_resp
                    group_grades[0] = gold_grade
                    step_guided += 1

            eff_pass_flags = [1.0 if g.passed else 0.0 for g in group_grades]
            step_proposer_r.append(compute_azr_proposer_reward(eff_pass_flags, task_valid=True))

            for g in group_grades:
                if g.rustc_invoked:
                    total_rustc_invocations += 1
                    if g.passed:
                        total_rustc_passes += 1
                if g.safety_violation:
                    total_safety_violations += 1

            prompt_strs.extend([task.prompt] * gspo_cfg.group_size)
            resp_strs.extend(group_resps)
            grades.extend(group_grades)

        total_guided_groups += step_guided
        all_raw_passes.extend(step_raw_passes)
        all_eff_passes.extend(1.0 if g.passed else 0.0 for g in grades)
        all_proposer_rewards.extend(step_proposer_r)

        # 2. Encode with boundary-safe Search-R1 `<obs>` masking & compute GSPO-Dr update
        p_ids, p_mask, r_ids, r_mask, gen_mask, obs_leaks = _encode_rlvr_group_tensors(
            prompt_strs,
            resp_strs,
            tokenizer,
            pad_token_id=int(model.config.pad_token_id),
            max_seq_len=int(model.config.max_seq_len),
            device=device,
        )
        total_obs_leaks += obs_leaks
        if obs_leaks > 0:
            raise RuntimeError(f"Search-R1 <obs>/PAD mask leak detected during RLVR step {step}: {obs_leaks}")

        rewards_t = torch.tensor([g.reward for g in grades], dtype=torch.float32, device=device)
        safety_t = torch.tensor([g.safety_penalty for g in grades], dtype=torch.float32, device=device)
        pass_t = torch.tensor([1.0 if g.passed else 0.0 for g in grades], dtype=torch.float32, device=device)

        # Group-wise micro-batched GSPO-Dr (8x lower peak H100 VRAM + skips DAPO-inactive groups!)
        G = int(gspo_cfg.group_size)
        n_groups = len(tasks)
        valid_seq_all = (gen_mask.sum(dim=-1) > 0.0).float()
        active_group_indices: list[tuple[int, float]] = []
        total_active_seqs = 0.0
        for g_idx in range(n_groups):
            sl = slice(g_idx * G, (g_idx + 1) * G)
            g_r = rewards_t[sl]
            g_s = safety_t[sl] if gspo_cfg.use_safety_penalties else torch.zeros_like(g_r)
            g_eff = g_r + g_s
            g_p = pass_t[sl]
            g_spread = float((g_eff.max() - g_eff.min()).item())
            g_pmean = float(g_p.mean().item())
            has_contrast = (0.0 < g_pmean < 1.0) or (g_spread > float(gspo_cfg.min_reward_spread))
            g_valid_cnt = float(valid_seq_all[sl].sum().item())
            if (not gspo_cfg.dynamic_sampling or G <= 1 or has_contrast) and g_valid_cnt > 0.0:
                active_group_indices.append((g_idx, g_valid_cnt))
                total_active_seqs += g_valid_cnt

        # Precompute frozen ref & behavior policy logprobs ONLY on active groups!
        model.eval()
        group_ref_lps: dict[int, torch.Tensor] = {}
        group_old_lps: dict[int, torch.Tensor] = {}
        for g_idx, _ in active_group_indices:
            sl = slice(g_idx * G, (g_idx + 1) * G)
            group_ref_lps[g_idx] = _compute_ref_logprobs(
                model, ref_model, ref_trainable_cpu, p_ids[sl], r_ids[sl], p_mask[sl], r_mask[sl]
            )
            with torch.no_grad():
                old_out = model.compute_logprobs(
                    p_ids[sl],
                    r_ids[sl],
                    prompt_mask=p_mask[sl],
                    resp_mask=r_mask[sl],
                    use_continual_memory=False,
                )
                group_old_lps[g_idx] = old_out.token_logprobs.detach()

        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if hw["use_cuda_bf16_amp"]
            else contextlib.nullcontext()
        )
        last_gspo_metrics: dict[str, float] = {
            "total_loss": 0.0,
            "pg_loss": 0.0,
            "kl_loss": 0.0,
            "mean_reward": float(rewards_t.mean().item()),
            "active_groups": float(len(active_group_indices)),
            "clip_high_frac": 0.0,
            "active_seq_count": float(total_active_seqs),
        }
        grad_norm = 0.0
        if active_group_indices and total_active_seqs > 0.0:
            for _ep in range(max(1, int(args.ppo_epochs))):
                optimizer.zero_grad(set_to_none=True)
                ep_tot = 0.0
                ep_pg = 0.0
                ep_kl = 0.0
                ep_ch = 0.0
                did_backward = False
                for g_idx, g_valid_cnt in active_group_indices:
                    sl = slice(g_idx * G, (g_idx + 1) * G)
                    weight_g = g_valid_cnt / total_active_seqs
                    with amp_ctx:
                        new_out = model.compute_logprobs(
                            p_ids[sl],
                            r_ids[sl],
                            prompt_mask=p_mask[sl],
                            resp_mask=r_mask[sl],
                            use_continual_memory=False,
                        )
                        loss_g, gspo_m = compute_gspo_dr_loss(
                            new_out.token_logprobs,
                            group_old_lps[g_idx],
                            gen_mask[sl],
                            rewards_t[sl],
                            logp_ref=group_ref_lps[g_idx],
                            safety_penalties=safety_t[sl],
                            pass_flags=pass_t[sl],
                            config=gspo_cfg,
                        )
                    if loss_g.requires_grad and float(gspo_m.get("active_seq_count", 0.0)) > 0.0:
                        if not torch.isfinite(loss_g):
                            raise RuntimeError(f"Non-finite GSPO-Dr loss at RLVR step {step}: {loss_g.item()!r}")
                        (loss_g * weight_g).backward()
                        did_backward = True
                    ep_tot += float(gspo_m.get("total_loss", 0.0)) * weight_g
                    ep_pg += float(gspo_m.get("pg_loss", 0.0)) * weight_g
                    ep_kl += float(gspo_m.get("kl_loss", 0.0)) * weight_g
                    ep_ch += float(gspo_m.get("clip_high_frac", 0.0)) * weight_g
                if did_backward:
                    grad_norm = clip_grad_norm_unique(model.parameters(), max_norm=float(args.grad_clip))
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                last_gspo_metrics = {
                    "total_loss": ep_tot,
                    "pg_loss": ep_pg,
                    "kl_loss": ep_kl,
                    "mean_reward": float(rewards_t.mean().item()),
                    "active_groups": float(len(active_group_indices)),
                    "clip_high_frac": ep_ch,
                    "active_seq_count": float(total_active_seqs),
                }

        sync_device(device)
        prelude_drift_now = measure_v5_prelude_total_drift(model, prelude_fp, prelude_bufs)
        if prelude_drift_now != 0.0:
            raise RuntimeError(f"Prelude Wreath firewall violated at RLVR step {step}: drift={prelude_drift_now}")

        row = {
            "step": int(step),
            "total_loss": round(float(last_gspo_metrics.get("total_loss", 0.0)), 6),
            "pg_loss": round(float(last_gspo_metrics.get("pg_loss", 0.0)), 6),
            "kl_loss": round(float(last_gspo_metrics.get("kl_loss", 0.0)), 6),
            "mean_reward": round(float(last_gspo_metrics.get("mean_reward", 0.0)), 4),
            "active_groups": float(last_gspo_metrics.get("active_groups", 0.0)),
            "clip_high_frac": round(float(last_gspo_metrics.get("clip_high_frac", 0.0)), 4),
            "proposer_reward_mean": round(sum(step_proposer_r) / max(1, len(step_proposer_r)), 4),
            "raw_pass_rate": round(sum(step_raw_passes) / max(1, len(step_raw_passes)), 4),
            "guided_groups": int(step_guided),
            "obs_leaks": int(obs_leaks),
            "grad_norm": round(grad_norm, 5),
            "prelude_wreath_drift": round(prelude_drift_now, 8),
        }
        step_logs.append(row)
        _append_jsonl_strict(metrics_path, row)
        if not args.quiet:
            print(
                f"[v5 rlvr] step={step}/{rlvr_steps} loss={row['total_loss']:.4f} "
                f"reward={row['mean_reward']:.3f} active_g={int(row['active_groups'])}/{prompts_per_step} "
                f"proposer_r={row['proposer_reward_mean']:.3f} rustc_inv={total_rustc_invocations} "
                f"obs_leaks={obs_leaks} pre_drift={prelude_drift_now:.6f}",
                flush=True,
            )

        # Disconnect-proof rolling RLVR save + Drive/HF mirror on step cadence, time cadence, or final step
        mins_since_save = (time.monotonic() - last_save_time) / 60.0
        due_step = (rlvr_save_every > 0) and (step % rlvr_save_every == 0)
        due_time = (save_every_mins > 0.0) and (mins_since_save >= save_every_mins)
        is_final_step = step == rlvr_steps
        if due_step or due_time or is_final_step:
            check_disk_free_gib(out_dir, min_free_gib)
            save_v5_checkpoint(
                out_dir / RLVR_DEPLOY_NAME,
                model,
                metadata={
                    "model_family": "philosopher_v5",
                    "stage": "rlvr",
                    "step": int(step),
                    "eps_high": float(gspo_cfg.eps_high),
                    "prelude_wreath_drift": float(prelude_drift_now),
                },
            )
            _atomic_torch_save(
                {
                    "format_version": V5_RLVR_STATE_FORMAT_VERSION,
                    "step": int(step),
                    "optimizer_state_dict": serialize_optimizer_state_cpu(optimizer),
                    "proposer_rng_state": serialize_rng_state(proposer.rng),
                    "py_rng_state": serialize_rng_state(random),  # type: ignore[arg-type]
                    "torch_rng_state": torch.get_rng_state().detach().cpu().clone(),
                },
                rlvr_state_path,
            )
            save_json_clean(
                rlvr_state_path.with_suffix(".json"),
                {
                    "format_version": V5_RLVR_STATE_FORMAT_VERSION,
                    "file_sha256": compute_v5_file_sha256(rlvr_state_path),
                    "step": int(step),
                },
            )
            if not is_final_step:
                _mirror_artifacts(
                    [
                        out_dir / RLVR_DEPLOY_NAME,
                        (out_dir / RLVR_DEPLOY_NAME).with_suffix(".json"),
                        rlvr_state_path,
                        rlvr_state_path.with_suffix(".json"),
                        metrics_path,
                        tok_path,
                    ],
                    out_dir=out_dir,
                    drive_dir=drive_dir,
                    hf_mirror=hf_mirror,
                    commit_message=f"Philosopher v5 Stage 3 RLVR checkpoint step={step}",
                    min_free_gib=min_free_gib,
                    blocking_hf=False,
                )
            last_save_time = time.monotonic()

    # 3. Post-RLVR `val_exam_v2` rollback check
    post_val = evaluate_val_exam_v2(
        model,
        tokenizer,
        val_items,
        device,
        max_think_tokens=16 if args.smoke else 32,
        max_ans_tokens=10 if args.smoke else 16,
    )
    rolled_back, val_reg_pp = apply_val_rollback_if_regressed(
        model,
        pre_rlvr_snapshot,
        pre_val_exact_pct=pre_val["exact_pct"],
        post_val_exact_pct=post_val["exact_pct"],
        max_val_regression_pp=float(args.max_val_regression_pp),
    )
    if rolled_back:
        save_v5_checkpoint(
            out_dir / RLVR_DEPLOY_NAME,
            model,
            metadata={"model_family": "philosopher_v5", "stage": "rlvr", "rolled_back": True},
        )

    final_prelude_drift = measure_v5_prelude_total_drift(model, prelude_fp, prelude_bufs)
    summary_path = out_dir / RLVR_SUMMARY_NAME
    summary: dict[str, Any] = {
        "schema_version": "philosopher_v5_rlvr_summary_1",
        "stage": "rlvr",
        "device": device,
        "ckpt_source": ckpt_source,
        "resumed": bool(resumed),
        "start_step": int(start_step),
        "final_step": int(rlvr_steps),
        "frozen_prelude_params": int(frozen_prelude_params),
        "prelude_wreath_drift": round(float(final_prelude_drift), 8),
        "exact_zero_prelude_wreath_drift": bool(final_prelude_drift == 0.0),
        "gspo_dr_config": {
            "group_size": int(gspo_cfg.group_size),
            "eps_low": float(gspo_cfg.eps_low),
            "eps_high": float(gspo_cfg.eps_high),
            "kl_beta": float(gspo_cfg.kl_beta),
            "dynamic_sampling": bool(gspo_cfg.dynamic_sampling),
        },
        "use_rustc": bool(args.use_rustc),
        "rustc_invocations": int(total_rustc_invocations),
        "rustc_compile_and_test_passes": int(total_rustc_passes),
        "obs_mask_leaks_total": int(total_obs_leaks),
        "safety_violations_detected": int(total_safety_violations),
        "guided_anchor_groups_used": int(total_guided_groups),
        "mean_raw_policy_pass_rate": round(sum(all_raw_passes) / max(1, len(all_raw_passes)), 4),
        "mean_effective_pass_rate": round(sum(all_eff_passes) / max(1, len(all_eff_passes)), 4),
        "mean_azr_proposer_reward": round(sum(all_proposer_rewards) / max(1, len(all_proposer_rewards)), 4),
        "pre_val_exam_v2": pre_val,
        "post_val_exam_v2": post_val,
        "val_regression_pp": float(val_reg_pp),
        "rolled_back": bool(rolled_back),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "memory": measure_vram_and_rss_gib(device),
        "hf_hub_disable_xet": os.environ.get("HF_HUB_DISABLE_XET") == "1",
        "artifacts": {
            "deploy_ckpt": RLVR_DEPLOY_NAME,
            "state_ckpt": RLVR_STATE_NAME,
            "metrics_jsonl": RLVR_METRICS_NAME,
            "summary_json": RLVR_SUMMARY_NAME,
            "tokenizer": tok_path.name,
        },
    }
    save_json_clean(summary_path, summary)
    _mirror_artifacts(
        [
            out_dir / RLVR_DEPLOY_NAME,
            (out_dir / RLVR_DEPLOY_NAME).with_suffix(".json"),
            rlvr_state_path,
            rlvr_state_path.with_suffix(".json"),
            metrics_path,
            summary_path,
            tok_path,
        ],
        out_dir=out_dir,
        drive_dir=drive_dir,
        hf_mirror=hf_mirror,
        commit_message=f"Philosopher v5 Stage 3 RLVR step={rlvr_steps}",
        min_free_gib=min_free_gib,
        blocking_hf=True,
    )
    hf_mirror.flush()
    gc.collect()
    return summary


# =====================================================================
# 3. Stage 4: V5HyperAlphaEditWSP Context-Distillation Meta-Trainer
# =====================================================================

def build_wsp_context_distill_datasets(
    *,
    seed: int = 202641,
    n_train_facts: int = 16,
    n_holdout_facts: int = 6,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Builds strictly disjoint train & held-out ``(doc, query)`` tuples across facts, AI/RSI papers & Rust-for-RSI."""
    rng = random.Random(int(seed))
    train_pairs: list[dict[str, Any]] = []
    holdout_pairs: list[dict[str, Any]] = []

    # 1. Synthetic novel factual protocols (strictly disjoint entity namespaces between train & holdout!)
    def _make_fact_pair(prefix: str, idx: int, code_val: int, mod_val: int) -> dict[str, Any]:
        ent = f"{prefix}_node_{idx:03d}"
        ans = f"{code_val}"
        doc = (
            f"Specification record: {ent} has verified threshold {code_val} "
            f"under ring modulus {mod_val} with rollback enabled."
        )
        return {
            "domain": "fact_rule",
            "doc": doc,
            "query": {
                "prompt": f"fact_lookup: What is the verified threshold of {ent}?",
                "think": f"recall specification for {ent} -> threshold {code_val}",
                "ans": ans,
            },
        }

    for i in range(max(6, int(n_train_facts))):
        train_pairs.append(_make_fact_pair("train_proto", i, 100 + 7 * i + rng.randint(1, 5), 12))
    for i in range(max(3, int(n_holdout_facts))):
        holdout_pairs.append(_make_fact_pair("unseen_proto", i, 500 + 11 * i + rng.randint(1, 5), 12))

    # 2. Train-split AI/RSI papers ONLY (`corpus_split == "train"`, disjoint WSP train vs WSP holdout!)
    papers = [
        p
        for p in load_offline_research_index(DEFAULT_OFFLINE_INDEX_PATH)
        if str(p.get("corpus_split", "train")) == "train"
    ]
    split_p = max(1, (len(papers) * 4) // 5) if len(papers) > 1 else len(papers)
    for idx, p in enumerate(papers):
        sid = str(p.get("source_id", f"paper_{idx}"))
        title = str(p.get("title", "")).strip()
        summary = str(p.get("summary", p.get("abstract", ""))).strip()[:420]
        if not title:
            continue
        item = {
            "domain": "ai_rsi_paper",
            "doc": f"Paper {sid}: {title}. Summary: {summary}",
            "query": {
                "prompt": f"paper_lookup: Which paper identifier corresponds to '{title[:64]}'?",
                "think": f"match title against internalized paper note -> {sid}",
                "ans": sid,
            },
        }
        if idx < split_p:
            train_pairs.append(item)
        else:
            holdout_pairs.append(item)

    # 3. Rust-for-RSI specs (strictly TRAIN_RUST_IDENTIFIERS, disjoint WSP train vs WSP holdout!)
    rust_rows = build_rust_rsi_training_corpus(seed=int(seed) + 7)
    rust_specs = [r for r in rust_rows if r.get("domain") in ("rust_basics", "rust_for_rsi")][:20]
    split_r = max(1, (len(rust_specs) * 4) // 5) if len(rust_specs) > 1 else len(rust_specs)
    for idx, r in enumerate(rust_specs):
        p_txt = str(r["prompt"]).strip()
        an = str(r["ans"]).strip()
        th = str(r.get("think", "")).strip()
        item = {
            "domain": "rust_for_rsi",
            "doc": f"Rust RSI Rule #{idx}: Prompt={p_txt} | Reasoning={th[:260]} | Expected={an}",
            "query": {
                "prompt": p_txt,
                "think": th[:180],
                "ans": an,
            },
        }
        if idx < split_r:
            train_pairs.append(item)
        else:
            holdout_pairs.append(item)

    return train_pairs, holdout_pairs


@torch.no_grad()
def _eval_wsp_holdout_pair_nll(
    model: PhilosopherV5Model,
    tokenizer: Any,
    query_rec: dict[str, Any],
    device: str | torch.device,
) -> float:
    rec = {
        "prompt": str(query_rec["prompt"]).strip(),
        "think": str(query_rec.get("think", "")).strip(),
        "ans": str(query_rec.get("ans", "")).strip(),
        "resp_text": f"<think> {str(query_rec.get('think', '')).strip()} </think> <ans> {str(query_rec.get('ans', '')).strip()} </ans>",
    }
    batch = collate_prompt_resp_batch([rec], tokenizer, model, device)
    lp = model.compute_logprobs(
        batch["prompt_ids"],
        batch["resp_ids"],
        prompt_mask=batch["prompt_mask"],
        resp_mask=batch["resp_mask"],
        use_continual_memory=False,
    )
    rm = batch["resp_mask"].float()
    return float((-lp.token_logprobs * rm).sum().item() / max(1.0, float(rm.sum().item())))


def run_stage4_wsp(
    args: argparse.Namespace,
    *,
    hf_api_factory: Any | None = None,
    hf_download_fn: Any | None = None,
) -> dict[str, Any]:
    """Meta-trains ``V5HyperAlphaEditWSP`` via Context Distillation & verifies ``< 1e-6`` leak + NLL drop."""
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    device = resolve_v5_device(args.device)
    configure_hardware_flags(device)
    set_all_seeds(int(args.seed))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(args.drive_dir) if args.drive_dir else None
    min_free_gib = float(args.min_free_gib) if args.min_free_gib is not None else (0.1 if args.smoke else 5.0)
    hf_mirror = AsyncHFHubMirror(args.hf_repo, subdir=args.hf_subdir, hf_api_factory=hf_api_factory)

    model, tokenizer, tok_path, ckpt_source = _load_v5_model_and_tokenizer(
        args,
        out_dir=out_dir,
        drive_dir=drive_dir,
        device=device,
        preferred_ckpt_names=(RLVR_DEPLOY_NAME, DEPLOY_LATEST_NAME),
        hf_download_fn=hf_download_fn,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    wsp_cfg = V5HyperWSPConfig.for_v5_config(model.config)
    wsp = V5HyperAlphaEditWSP(model, tokenizer, device, cfg=wsp_cfg)

    # 1. Fit FP32 AlphaEdit core null-space `U_keep` strictly on fixed_exam-disjoint core anchors!
    keep_records = _build_fixed_exam_disjoint_core_anchors(
        n_items=12 if args.smoke else 36, seed=int(args.seed) + 31
    )
    nullspace_stats = wsp.fit_core_nullspace(keep_records, batch_size=4 if args.smoke else 8, max_records=len(keep_records))

    # 2. Build strictly disjoint train vs held-out Context Distillation datasets
    train_pairs, holdout_pairs = build_wsp_context_distill_datasets(
        seed=int(args.seed) + 41,
        n_train_facts=12 if args.smoke else 48,
        n_holdout_facts=4 if args.smoke else 16,
    )

    opt = torch.optim.AdamW(wsp.hypernet.parameters(), lr=float(args.wsp_lr), weight_decay=1e-2)
    start_step = 0
    resumed = False
    resume_source = "none"
    wsp_state_path = out_dir / WSP_TRAIN_STATE_NAME
    hypernet_path = out_dir / WSP_HYPERNET_NAME
    rng = random.Random(int(args.seed) + 77)
    if args.resume:
        wsp_bundle_files = (
            WSP_HYPERNET_NAME,
            Path(WSP_HYPERNET_NAME).with_suffix(".json").name,
            WSP_TRAIN_STATE_NAME,
            Path(WSP_TRAIN_STATE_NAME).with_suffix(".json").name,
        )
        if wsp_state_path.is_file() and hypernet_path.is_file():
            resume_source = "out_dir"
        elif drive_dir is not None and (drive_dir / WSP_HYPERNET_NAME).is_file() and (drive_dir / WSP_TRAIN_STATE_NAME).is_file():
            for fn in wsp_bundle_files:
                if (drive_dir / fn).is_file():
                    _atomic_copy_file(drive_dir / fn, out_dir / fn)
            resume_source = "drive_dir"
        elif args.hf_repo:
            dl = try_download_from_hf(
                args.hf_repo,
                args.hf_subdir,
                wsp_bundle_files,
                out_dir,
                hf_download_fn=hf_download_fn,
            )
            if WSP_HYPERNET_NAME in dl and WSP_TRAIN_STATE_NAME in dl:
                resume_source = "hf_repo"

        if wsp_state_path.is_file() and hypernet_path.is_file():
            wsp.load_hypernet(hypernet_path, verify_file_sha256=True)
            st_p = torch.load(wsp_state_path, map_location="cpu", weights_only=True)
            if st_p.get("format_version") == V5_WSP_TRAIN_STATE_FORMAT_VERSION:
                start_step = int(st_p.get("step", 0))
                if isinstance(st_p.get("optimizer_state_dict"), dict):
                    load_optimizer_state_preserve_dtypes(opt, st_p["optimizer_state_dict"], device)
                if st_p.get("wsp_rng_state"):
                    rng.setstate(deserialize_rng_state(st_p["wsp_rng_state"]))
                resumed = True

    wsp_steps = int(args.wsp_steps) if int(args.wsp_steps) > 0 else (18 if args.smoke else 300)
    wsp_bs = int(args.wsp_batch_size) if int(args.wsp_batch_size) > 0 else (4 if args.smoke else 8)
    wsp_save_every = int(args.save_every_steps) if int(args.save_every_steps) > 0 else (0 if args.smoke else 50)
    save_every_mins = float(args.save_every_mins)
    last_save_time = time.monotonic()
    t0 = time.perf_counter()

    train_losses: list[float] = []
    max_train_leak = 0.0
    for step in range(start_step + 1, wsp_steps + 1):
        batch_pairs = (
            rng.sample(train_pairs, k=min(wsp_bs, len(train_pairs)))
            if len(train_pairs) >= wsp_bs
            else [train_pairs[(step * wsp_bs + j) % len(train_pairs)] for j in range(wsp_bs)]
        )
        keep_batch = rng.sample(keep_records, k=min(len(batch_pairs), len(keep_records)))
        st = wsp.context_distill_train_step(
            [p["doc"] for p in batch_pairs],
            [p["query"] for p in batch_pairs],
            optimizer=opt,
            keep_records=keep_batch,
            lambda_kd=float(args.wsp_lambda_kd),
            lambda_ce=float(args.wsp_lambda_ce),
            lambda_keep=float(args.wsp_lambda_keep),
            use_alphaedit=True,
            max_grad_norm=float(args.grad_clip),
        )
        train_losses.append(float(st["total_loss"]))
        max_train_leak = max(max_train_leak, float(st.get("max_live_keep_subspace_leak", 0.0)))
        if (not args.quiet) and (step == 1 or step % max(1, wsp_steps // 4) == 0 or step == wsp_steps):
            print(
                f"[v5 wsp] step={step}/{wsp_steps} loss={st['total_loss']:.4f} "
                f"kd={st['kd_loss']:.4f} ce={st['ce_loss']:.4f} keep_kl={st['keep_kl_loss']:.5f} "
                f"live_leak={st['max_live_keep_subspace_leak']:.2e}",
                flush=True,
            )

        # Disconnect-proof rolling WSP save + Drive/HF mirror mid-training
        mins_since_save = (time.monotonic() - last_save_time) / 60.0
        due_step = (wsp_save_every > 0) and (step % wsp_save_every == 0)
        due_time = (save_every_mins > 0.0) and (mins_since_save >= save_every_mins)
        if (due_step or due_time) and (step < wsp_steps):
            check_disk_free_gib(out_dir, min_free_gib)
            wsp.save_hypernet(
                hypernet_path,
                metadata={
                    "stage": "wsp",
                    "steps": int(step),
                    "ckpt_source": ckpt_source,
                    "hypernet_params": int(wsp.hypernet.count_parameters()),
                },
            )
            _atomic_torch_save(
                {
                    "format_version": V5_WSP_TRAIN_STATE_FORMAT_VERSION,
                    "step": int(step),
                    "optimizer_state_dict": serialize_optimizer_state_cpu(opt),
                    "wsp_rng_state": serialize_rng_state(rng),
                },
                wsp_state_path,
            )
            save_json_clean(
                wsp_state_path.with_suffix(".json"),
                {
                    "format_version": V5_WSP_TRAIN_STATE_FORMAT_VERSION,
                    "file_sha256": compute_v5_file_sha256(wsp_state_path),
                    "step": int(step),
                },
            )
            _mirror_artifacts(
                [
                    hypernet_path,
                    hypernet_path.with_suffix(".json"),
                    wsp_state_path,
                    wsp_state_path.with_suffix(".json"),
                ],
                out_dir=out_dir,
                drive_dir=drive_dir,
                hf_mirror=hf_mirror,
                commit_message=f"Philosopher v5 Stage 4 WSP checkpoint step={step}",
                min_free_gib=min_free_gib,
                blocking_hf=False,
            )
            last_save_time = time.monotonic()

    # 3. Held-out unseen document 1-forward-pass evaluation + live FP32 leak + exact 0.0 detach rollback
    eval_holdout = holdout_pairs[: (4 if args.smoke else min(16, len(holdout_pairs)))]
    base_nlls: list[float] = []
    wsp_nlls: list[float] = []
    live_leaks: list[float] = []
    compile_ms_vals: list[float] = []
    all_fp32 = True

    probe_ids = torch.tensor(
        [tokenizer.encode(keep_records[0]["prompt"], add_bos=True, add_eos=False)[:24]],
        dtype=torch.long,
        device=device,
    )
    with torch.no_grad():
        ref_probe_logits = model(probe_ids, use_continual_memory=False).logits.detach().clone()

    for pair in eval_holdout:
        base_nll = _eval_wsp_holdout_pair_nll(model, tokenizer, pair["query"], device)
        patches, c_info = wsp.compile_document_patch(pair["doc"], use_alphaedit=True)
        all_fp32 = all_fp32 and bool(c_info.get("all_factors_fp32", False))
        live_leaks.append(float(c_info.get("max_live_keep_subspace_leak", 0.0)))
        compile_ms_vals.append(float(c_info.get("compile_ms", 0.0)))
        wsp.attach_wsp_patch_(patches, scale=1.0, replace=True)
        wsp_nll = _eval_wsp_holdout_pair_nll(model, tokenizer, pair["query"], device)
        wsp.detach_wsp_patch_()
        base_nlls.append(base_nll)
        wsp_nlls.append(wsp_nll)

    with torch.no_grad():
        post_detach_logits = model(probe_ids, use_continual_memory=False).logits.detach()
        detach_rollback_diff = float((post_detach_logits.float() - ref_probe_logits.float()).abs().max().item())

    base_drift_rep = wsp.verify_zero_base_drift()
    prelude_drift = wsp.measure_prelude_wreath_drift()

    # 4. Atomic weights_only=True save (+ SHA-256 sidecar) & reload verification
    check_disk_free_gib(out_dir, min_free_gib)
    wsp.save_hypernet(
        hypernet_path,
        metadata={
            "stage": "wsp",
            "steps": int(wsp_steps),
            "ckpt_source": ckpt_source,
            "hypernet_params": int(wsp.hypernet.count_parameters()),
        },
    )
    _atomic_torch_save(
        {
            "format_version": V5_WSP_TRAIN_STATE_FORMAT_VERSION,
            "step": int(wsp_steps),
            "optimizer_state_dict": serialize_optimizer_state_cpu(opt),
            "wsp_rng_state": serialize_rng_state(rng),
        },
        wsp_state_path,
    )
    save_json_clean(
        wsp_state_path.with_suffix(".json"),
        {
            "format_version": V5_WSP_TRAIN_STATE_FORMAT_VERSION,
            "file_sha256": compute_v5_file_sha256(wsp_state_path),
            "step": int(wsp_steps),
        },
    )

    # Verify clean weights_only=True SHA-256 reload
    wsp_reload = V5HyperAlphaEditWSP(model, tokenizer, device, cfg=wsp_cfg)
    wsp_reload.load_hypernet(hypernet_path, verify_file_sha256=True)
    p_orig, _ = wsp.compile_document_patch(eval_holdout[0]["doc"], use_alphaedit=True)
    p_rel, _ = wsp_reload.compile_document_patch(eval_holdout[0]["doc"], use_alphaedit=True)
    reload_patch_diff = max(
        float((p_orig[k][0] - p_rel[k][0]).abs().max().item())
        + float((p_orig[k][1] - p_rel[k][1]).abs().max().item())
        for k in p_orig
    )

    mean_base_nll = sum(base_nlls) / max(1, len(base_nlls))
    mean_wsp_nll = sum(wsp_nlls) / max(1, len(wsp_nlls))
    nll_drop = mean_base_nll - mean_wsp_nll
    max_live_leak = max(live_leaks + [max_train_leak], default=0.0)

    summary_path = out_dir / WSP_SUMMARY_NAME
    summary: dict[str, Any] = {
        "schema_version": "philosopher_v5_wsp_summary_1",
        "stage": "wsp",
        "device": device,
        "ckpt_source": ckpt_source,
        "resumed": bool(resumed),
        "resume_source": str(resume_source),
        "start_step": int(start_step),
        "steps": int(wsp_steps),
        "hypernet_params": int(wsp.hypernet.count_parameters()),
        "n_target_modules": len(wsp.target_names),
        "n_core_anchors": len(keep_records),
        "nullspace_layers_fitted": len(nullspace_stats),
        "n_train_pairs": len(train_pairs),
        "n_holdout_pairs": len(eval_holdout),
        "first_train_loss": round(train_losses[0], 6) if train_losses else 0.0,
        "final_train_loss": round(train_losses[-1], 6) if train_losses else 0.0,
        "base_holdout_nll": round(mean_base_nll, 6),
        "wsp_holdout_nll": round(mean_wsp_nll, 6),
        "holdout_nll_drop": round(nll_drop, 6),
        "max_live_keep_subspace_leak": float(max_live_leak),
        "keep_subspace_leak_below_1e6": bool(max_live_leak < 1e-6),
        "all_factors_fp32": bool(all_fp32),
        "mean_compile_ms": round(sum(compile_ms_vals) / max(1, len(compile_ms_vals)), 3),
        "detach_rollback_max_logit_diff": round(detach_rollback_diff, 8),
        "reload_patch_max_diff": round(reload_patch_diff, 8),
        "zero_base_drift": bool(base_drift_rep["exact_zero_drift"]),
        "prelude_wreath_drift": round(float(prelude_drift), 8),
        "exact_zero_prelude_wreath_drift": bool(prelude_drift == 0.0),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "hf_hub_disable_xet": os.environ.get("HF_HUB_DISABLE_XET") == "1",
        "artifacts": {
            "wsp_hypernet": WSP_HYPERNET_NAME,
            "wsp_train_state": WSP_TRAIN_STATE_NAME,
            "summary_json": WSP_SUMMARY_NAME,
        },
    }
    save_json_clean(summary_path, summary)
    _mirror_artifacts(
        [
            hypernet_path,
            hypernet_path.with_suffix(".json"),
            wsp_state_path,
            wsp_state_path.with_suffix(".json"),
            summary_path,
        ],
        out_dir=out_dir,
        drive_dir=drive_dir,
        hf_mirror=hf_mirror,
        commit_message=f"Philosopher v5 Stage 4 V5HyperAlphaEditWSP step={wsp_steps}",
        min_free_gib=min_free_gib,
        blocking_hf=True,
    )
    hf_mirror.flush()
    gc.collect()
    return summary


# =====================================================================
# 4. Stage 5: 5-Gate Zero-Shock V5EvolutionArena Runner
# =====================================================================

def run_stage5_evolve(
    args: argparse.Namespace,
    *,
    hf_api_factory: Any | None = None,
    hf_download_fn: Any | None = None,
) -> dict[str, Any]:
    """Runs the 5-Gate Zero-Shock ``V5EvolutionArena`` (``gen_0 -> gen_1``) with reload parity check."""
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    device = resolve_v5_device(args.device)
    configure_hardware_flags(device)
    set_all_seeds(int(args.seed))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(args.drive_dir) if args.drive_dir else None
    min_free_gib = float(args.min_free_gib) if args.min_free_gib is not None else (0.1 if args.smoke else 5.0)
    hf_mirror = AsyncHFHubMirror(args.hf_repo, subdir=args.hf_subdir, hf_api_factory=hf_api_factory)

    model, tokenizer, tok_path, ckpt_source = _load_v5_model_and_tokenizer(
        args,
        out_dir=out_dir,
        drive_dir=drive_dir,
        device=device,
        preferred_ckpt_names=(RLVR_DEPLOY_NAME, DEPLOY_LATEST_NAME),
        hf_download_fn=hf_download_fn,
    )
    # Keep clean base model copy for delta reload parity verification
    base_reload_model = copy.deepcopy(model).to(device)
    t0 = time.perf_counter()

    engine = V5NativeContinualEngine(
        model,
        tokenizer,
        device,
        cfg=V5NativeContinualConfig(freeze_base=True, use_alphaedit=True),
        seed=int(args.seed),
    )
    core_anchors = _build_fixed_exam_disjoint_core_anchors(
        n_items=10 if args.smoke else 24, seed=int(args.seed) + 51
    )
    engine.fit_alphaedit_nullspace(core_anchors, batch_size=4 if args.smoke else 8, max_records=len(core_anchors))

    val_items = _flatten_val_exam_v2(max_items=6 if args.smoke else int(args.val_exam_items))
    adapt_items = _build_fixed_exam_disjoint_core_anchors(
        n_items=6 if args.smoke else 16, seed=int(args.seed) + 89
    )
    target_eval_items = adapt_items[: (4 if args.smoke else 10)]

    arena = V5EvolutionArena(
        engine,
        max_val_regression_pp=float(args.max_val_regression_pp),
        min_net_gain_pp=0.0,
        step0_logit_tol=1e-5,
        seed=int(args.seed),
    )

    check_disk_free_gib(out_dir, min_free_gib)
    delta_path = out_dir / EVO_DELTA_NAME
    lineage_path = out_dir / EVO_LINEAGE_NAME
    cycle_rep = arena.run_evolution_cycle(
        val_exam_items=val_items,
        target_eval_items=target_eval_items,
        adapt_train_items=adapt_items,
        core_replay_items=core_anchors,
        niche="continual_recall",
        n_new_slots=2,
        n_new_experts=2 if args.smoke else 4,
        n_add_shared=8 if args.smoke else 32,
        n_add_engram_slots=32 if args.smoke else 64,
        adapt_steps=3 if args.smoke else int(args.evolve_adapt_steps),
        max_think_tokens=16 if args.smoke else 24,
        max_ans_tokens=10 if args.smoke else 16,
        batch_size=4 if args.smoke else 8,
        save_delta_path=delta_path,
        lineage_json_path=lineage_path,
    )

    # Verify exact weights_only=True delta reload parity on fresh clone of base model!
    reload_engine = V5NativeContinualEngine(
        base_reload_model,
        tokenizer,
        device,
        cfg=V5NativeContinualConfig(freeze_base=True, use_alphaedit=True),
        seed=int(args.seed),
    )
    reload_arena = V5EvolutionArena(reload_engine, seed=int(args.seed))
    reload_arena.load_evolution_delta(delta_path, verify_file_sha256=True, strict_prelude_hash=True)
    probe_ids = torch.tensor(
        [tokenizer.encode(val_items[0]["prompt"], add_bos=True, add_eos=False)[:24]],
        dtype=torch.long,
        device=device,
    )
    model.eval()
    base_reload_model.eval()
    with torch.no_grad():
        l1 = model(probe_ids, use_continual_memory=True).logits.float()
        l2 = base_reload_model(probe_ids, use_continual_memory=True).logits.float()
        reload_max_logit_diff = float((l1 - l2).abs().max().item())

    non_adv = [c for c in cycle_rep["candidates"] if c["mutation_name"] != "adversarial_corrupt_mutant"]
    adv_cands = [c for c in cycle_rep["candidates"] if c["mutation_name"] == "adversarial_corrupt_mutant"]
    max_zero_shock_step0 = max((float(c["step0_max_logit_diff"]) for c in non_adv), default=0.0)
    adv_reason = adv_cands[0]["rejection_reason"] if adv_cands else ""

    summary_path = out_dir / EVO_SUMMARY_NAME
    summary: dict[str, Any] = {
        "schema_version": "philosopher_v5_evolve_summary_1",
        "stage": "evolve",
        "device": device,
        "ckpt_source": ckpt_source,
        "generation": str(cycle_rep["generation"]),
        "promoted": bool(cycle_rep["promoted"]),
        "winner": cycle_rep["winner"],
        "zero_shock_max_step0_diff": round(max_zero_shock_step0, 8),
        "adversarial_rejected": bool(cycle_rep["adversarial_rejected"]),
        "adversarial_rejection_reason": str(adv_reason),
        "prelude_wreath_drift": round(float(cycle_rep["prelude_wreath_drift"]), 8),
        "exact_zero_prelude_wreath_drift": bool(float(cycle_rep["prelude_wreath_drift"]) == 0.0),
        "immutable_kernel_ok": bool(cycle_rep["immutable_kernel_ok"]),
        "delta_reload_max_logit_diff": round(reload_max_logit_diff, 8),
        "candidates": cycle_rep["candidates"],
        "map_elites": cycle_rep["map_elites"],
        "delta_info": cycle_rep["delta_info"],
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "hf_hub_disable_xet": os.environ.get("HF_HUB_DISABLE_XET") == "1",
        "artifacts": {
            "evo_delta": EVO_DELTA_NAME,
            "evo_lineage": EVO_LINEAGE_NAME,
            "summary_json": EVO_SUMMARY_NAME,
        },
    }
    save_json_clean(summary_path, summary)
    _mirror_artifacts(
        [
            delta_path,
            delta_path.with_suffix(".json"),
            lineage_path,
            summary_path,
        ],
        out_dir=out_dir,
        drive_dir=drive_dir,
        hf_mirror=hf_mirror,
        commit_message=f"Philosopher v5 Stage 5 Evolution Arena {cycle_rep['generation']}",
        min_free_gib=min_free_gib,
        blocking_hf=True,
    )
    hf_mirror.flush()
    gc.collect()
    return summary


# =====================================================================
# 5. Unified Runner & CLI Entry Point
# =====================================================================

def run_v5_posttrain(
    args: argparse.Namespace,
    *,
    hf_api_factory: Any | None = None,
    hf_download_fn: Any | None = None,
) -> dict[str, Any]:
    stage = str(args.stage).strip().lower()
    if stage == "rlvr":
        return run_stage3_rlvr(args, hf_api_factory=hf_api_factory, hf_download_fn=hf_download_fn)
    if stage == "wsp":
        return run_stage4_wsp(args, hf_api_factory=hf_api_factory, hf_download_fn=hf_download_fn)
    if stage == "evolve":
        return run_stage5_evolve(args, hf_api_factory=hf_api_factory, hf_download_fn=hf_download_fn)
    if stage == "all":
        r3 = run_stage3_rlvr(args, hf_api_factory=hf_api_factory, hf_download_fn=hf_download_fn)
        r4 = run_stage4_wsp(args, hf_api_factory=hf_api_factory, hf_download_fn=hf_download_fn)
        r5 = run_stage5_evolve(args, hf_api_factory=hf_api_factory, hf_download_fn=hf_download_fn)
        return {"stage": "all", "rlvr": r3, "wsp": r4, "evolve": r5}
    raise ValueError(f"Unsupported --stage {stage!r}; expected 'rlvr', 'wsp', 'evolve', or 'all'.")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Philosopher v5.0 Stage 3 GSPO-Dr/AZR RLVR, Stage 4 Hyper-WSP, & Stage 5 Evolution Arena."
    )
    p.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=("rlvr", "wsp", "evolve", "all"),
        help="Post-training stage to run.",
    )
    p.add_argument(
        "--preset",
        type=str,
        default="v5_950m_moe_wreath",
        choices=("v5_950m_moe_wreath", "v5_15m_moe_wreath_proxy", "v5_smoke"),
    )
    p.add_argument("--device", type=str, default="auto", help="Target device: auto|cuda|mps|cpu.")
    p.add_argument("--smoke", action="store_true", help="Fast CPU/local smoke mode.")
    p.add_argument("--ckpt", type=str, default=None, help="Input v5 deploy checkpoint path.")
    p.add_argument("--tokenizer", type=str, default=None, help="Path to tokenizer_v5.json.")
    p.add_argument("--out-dir", type=str, default="checkpoints_v2/v5_posttrain", help="Output directory.")
    p.add_argument("--drive-dir", type=str, default=None, help="Optional Google Drive mirror directory.")
    p.add_argument("--hf-repo", type=str, default=None, help="Optional HF Hub repo.")
    p.add_argument("--hf-subdir", type=str, default="v5", help="HF Hub subdirectory.")
    p.add_argument("--resume", action="store_true", help="Resume from saved stage state if available.")
    p.add_argument("--min-free-gib", type=float, default=None, help="Minimum free disk space guard (GiB).")
    p.add_argument("--no-grad-ckpt", action="store_true", help="Disable gradient checkpointing.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--quiet", action="store_true")

    # Stage 3 RLVR options
    p.add_argument("--use-rustc", action="store_true", help="Enable isolated scripts/rustc_compile_runner.py verifier.")
    p.add_argument("--rustc-timeout", type=float, default=10.0, help="rustc compile timeout (seconds).")
    p.add_argument("--rustc-test-timeout", type=float, default=3.0, help="rustc test binary timeout (seconds).")
    p.add_argument("--rlvr-steps", type=int, default=0, help="Number of GSPO-Dr RLVR steps.")
    p.add_argument("--prompts-per-step", type=int, default=0, help="AZR tasks proposed per RLVR step.")
    p.add_argument("--group-size", type=int, default=8, help="Rollouts G per task for GSPO-Dr.")
    p.add_argument("--ppo-epochs", type=int, default=1, help="Policy optimization epochs per rollout batch.")
    p.add_argument("--eps-low", type=float, default=0.20, help="GSPO-Dr lower clip bound.")
    p.add_argument("--eps-high", type=float, default=0.28, help="DAPO Clip-Higher upper clip bound.")
    p.add_argument("--kl-beta", type=float, default=0.02, help="Schulman reverse-KL penalty weight.")
    p.add_argument("--rlvr-lr", type=float, default=5.0e-5, help="RLVR post-Prelude learning rate.")
    p.add_argument("--temperature", type=float, default=0.8, help="Rollout sampling temperature.")
    p.add_argument("--top-p", type=float, default=0.95, help="Rollout nucleus top-p.")
    p.add_argument("--max-new-tokens", type=int, default=0, help="Max new tokens per rollout.")
    p.add_argument("--guided-cold-start", action="store_true", help="Seed 1 verified gold anchor when group pass rate is 0.")
    p.add_argument("--save-every-steps", type=int, default=0, help="Save rolling stage checkpoint every N steps (0 = default).")
    p.add_argument("--save-every-mins", type=float, default=20.0, help="Save rolling stage checkpoint every N minutes (default 20).")
    p.add_argument("--val-exam-items", type=int, default=24, help="Number of val_exam_v2 rollback items.")
    p.add_argument("--max-val-regression-pp", type=float, default=0.5, help="Max allowed val_exam_v2 regression (pp).")

    # Stage 4 Hyper-WSP options
    p.add_argument("--wsp-steps", type=int, default=0, help="Context Distillation meta-training steps.")
    p.add_argument("--wsp-batch-size", type=int, default=0, help="Documents per WSP training step.")
    p.add_argument("--wsp-lr", type=float, default=3.0e-3, help="V5PerceiverHyperNet AdamW learning rate.")
    p.add_argument("--wsp-lambda-kd", type=float, default=1.0, help="Doc-to-LoRA teacher KL weight.")
    p.add_argument("--wsp-lambda-ce", type=float, default=1.0, help="Target answer CE weight.")
    p.add_argument("--wsp-lambda-keep", type=float, default=0.25, help="Core keep-set KL anchor weight.")

    # Stage 5 Evolution Arena options
    p.add_argument("--evolve-adapt-steps", type=int, default=4, help="Adaptation steps per evolution candidate.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    rep = run_v5_posttrain(args)
    if not args.quiet:
        print(f"[v5 posttrain {args.stage} done] keys={sorted(rep.keys())}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
