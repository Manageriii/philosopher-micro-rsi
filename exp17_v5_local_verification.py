#!/usr/bin/env python3
"""Experiment 17: Philosopher v5.0 Complete Local M4 Pro MPS Verification Suite.

Proves EVERY Philosopher v5.0 architectural, memory, RLVR, Hyper-WSP, and lifelong
evolution claim locally on M4 Pro MPS (or CPU in ``--smoke``) BEFORE spending a single
H100 GPU hour:

  - **Part 17A (``v5_950m_moe_wreath`` Real 950.60M Flagship Hardware Proof):**
    Instantiates the real ``950,602,194``-param flagship on MPS (``v5_smoke`` under
    ``--smoke`` plus meta-device flagship verification), proves exact param count,
    ``weight_tying_verified=True``, deployable BF16+FP32 size ``< 2.0 GB``, live
    ``weights_only=True`` SHA-256 save & reload parity (``max_logit_diff == 0.000000``,
    cleaning up the temporary ``~1.93 GB`` file immediately in ``finally`` so final
    ``checkpoints_v2/exp17/ <= 1.2 GiB``!), live ``B=1`` eval VRAM (``<= 5.0 GiB``),
    ``bs=1/8/16`` zero-drop parity, exact ``3:1`` cadence for ``R=1,2,3,4``, live
    FP32 ``V5HyperAlphaEditWSP`` ``< 1e-6`` keep-subspace leak + latency, and exact
    ``0.000000`` Step-0 diff for all 5 zero-shock Evolution mutations.

  - **Part 17B (``v5_15m_moe_wreath_proxy`` Full End-to-End 5-Stage Local Proof):**
    1. **Stage 1 (WSD Pretrain + Exact-Cursor Interrupt/Resume):** Trains ``15.82M``
       proxy on ``local_offline`` 6-stream curriculum with Search-R1 ``<obs>`` loss
       masking (``0`` leaks) and ``audit_v5_zero_leakage`` (``clean=True``), intentionally
       interrupts at 50% and verifies bit-exact ``StreamCursorState`` resumption, logs
       Wreath Prelude lock, ``0`` dead experts, and ``100.0%`` lossless ``MTP D=2`` +
       ``PromptLookup`` parity with ``0.0`` rollback leakage.
    2. **Stage 2 (Bounded-DFT Mid-Train / SFT):** Frozen Prelude ``L0..L(n_pre-1)``
       (``exact_zero_prelude_wreath_drift == True``) + Bounded DFT (``p_min=0.06``) +
       core/tool/research/Rust replay.
    3. **Stage 3 (``GSPO-Dr`` + ``AZR-Rust-Formal`` Real Verifier-In-The-Loop RLVR):**
       Live ``scripts.rustc_compile_runner`` (``rustc``) + ``verify_trace`` + ``O3`` with
       frozen Prelude (``0.0`` drift), logging pre- vs post-RLVR reward, formal/Rust
       compile & safety rates, and ``val_exam_v2`` rollback guard.
    4. **Stage 4 (3-Seed ``[42, 123, 2026]`` Meta-Training & Benchmark of
       ``V5HyperAlphaEditWSP`` — Directly Solving ``exp16B``!):** Meta-trains
       ``V5PerceiverHyperNet`` via ``context_distill_train_step`` on disjoint training
       specs, then evaluates strictly held-out unseen documents comparing ``W0_base``,
       ``W1_random_lora``, ``W2_wrong_doc_shuffled``, ``W3_naive_grad_kstep``, and
       ``W4_v5_hyper_alphaedit_wsp`` (1 forward pass!) with paired ``ttest_rel``.
    5. **Stage 5 (Native 4-Level Continual Memory + 5-Gate ``V5EvolutionArena`` +
       Live ``philosopher_chat.py --v5-ckpt`` Scripted Verification):** Verifies
       ``Side-Engram`` + ``MIRAS-Yaad`` + ``ExpandablePlasticMoELoRA`` (``100%`` poison
       block incl. Rust poison, ``0.0`` base drift, ``0.0000 pp`` reload parity),
       ``gen_0 -> gen_1`` Evolution Arena (``0.000000`` Step-0 + genuine rejection of
       ``adversarial_corrupt_mutant``), and live ``philosopher_chat.py --v5-ckpt`` run.

Security & Hygiene Invariants:
  - ZERO ``eval()``, ``exec()``, ``compile()``, ``__import__()``, ``subprocess``,
    ``os.system``, or ``os.popen`` anywhere in this module (calls
    ``scripts.rustc_compile_runner.run_rustc_compile_check`` cleanly).
  - ZERO PII or home path literals; strictly finite RFC-8259 JSON (``allow_nan=False``).
  - Hard disk guards: final ``checkpoints_v2/exp17/ <= 1.2 GiB``, SSD free ``>= 65 GiB``.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
import resource
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from scipy import stats as _scipy_stats
except ImportError:
    _scipy_stats = None

import philosopher_chat
from philosopher_v2.checkpoint import assert_privacy_clean, save_json_clean, to_json_primitives
from philosopher_v2.eval_bridge import resolve_device
from philosopher_v2.ood_benchmarks import (
    build_val_exam_v2,
    generate_id_training_item,
    make_py_item,
)
from philosopher_v2.process_verifier import verify_trace
from philosopher_v2.rsi_algorithms import collate_prompt_resp_batch
from philosopher_v2.v4_corpus import compute_obs_token_loss_mask
from philosopher_v2.v5_data_stream import (
    V5DataStreamConfig,
    V5DecontaminationFilter,
    V5StreamingDataPipeline,
    audit_v5_zero_leakage,
    encode_v5_record_with_loss_mask,
)
from philosopher_v2.v5_memory_wsp_evo import (
    V5EvolutionArena,
    V5HyperAlphaEditWSP,
    V5HyperWSPConfig,
    V5NativeContinualConfig,
    V5NativeContinualEngine,
    V5PerceiverHyperNet,
    _compute_prelude_fingerprint,
    measure_v5_prelude_drift,
)
from philosopher_v2.v5_model import (
    EngramMemoryLayer,
    MIRASYaadLaCTLMM,
    PhilosopherV5Model,
    PhilosopherV5Tokenizer,
    V5AuxFreeFineGrainedMoE,
    audit_v5_speculative_parity_and_rollback,
    build_superbpe_op_atomic_v5,
    build_v5_optimizer,
    compute_v5_lm_loss,
    estimate_v5_memory_gb,
    greedy_decode_v5_cached,
    load_v5_checkpoint,
    preset_v5_15m_moe_wreath_proxy,
    preset_v5_950m_moe_wreath,
    preset_v5_smoke,
    save_v5_checkpoint,
    verify_v5_param_budget,
    verify_v5_tokenizer_atomics,
)
from philosopher_v2.v5_rust_azr_verifier import (
    AZRRewardOracle,
    AZRTask,
    AZRTaskProposer,
    GSPODrConfig,
    compute_gspo_dr_loss,
)
from scripts.rustc_compile_runner import make_rustc_compile_hook, run_rustc_compile_check

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_OUT_JSON = REPO_ROOT / "results" / "exp17_v5_local_verification.json"
DEFAULT_CKPT_DIR = REPO_ROOT / "checkpoints_v2" / "exp17"

MIN_FREE_DISK_GIB = 65.0
MAX_EXP17_CKPT_GIB = 1.20

WSP_SEEDS_FULL: tuple[int, ...] = (42, 123, 2026)
WSP_ARMS: tuple[str, ...] = (
    "W0_base",
    "W1_random_lora",
    "W2_wrong_doc_shuffled",
    "W3_naive_grad_kstep",
    "W4_v5_hyper_alphaedit_wsp",
)

# Strictly disjoint synthetic entities for Stage 4 Hyper-WSP (0 overlap with any v1-v4/Rust eval!)
_WSP_TRAIN_ENTITIES: tuple[str, ...] = (
    "AuroraBus", "BorealGate", "CedarCore", "DuneLink", "EmberNode", "FjordRing",
    "GroveSlot", "HarborMux", "IvoryPin", "JuniperHub", "KelpPort", "LarchGrid",
    "MeadowArc", "NorthTag", "OliveMap", "PebbleKey", "QuillBus", "RidgeGate",
    "SpruceCore", "ThornLink", "UmberNode", "ValeRing", "WillowSlot", "YarrowMux",
    "AcornPin", "BirchHub", "CloverPort", "DriftGrid", "ElmArc", "FernTag",
    "GladeMap", "HeathKey", "InletBus", "KnollGate", "LichenCore", "MossLink",
    "NectarNode", "OrchardRing", "PineSlot", "ReedMux", "SedgePin", "TundraHub",
    "UplandPort", "VergeGrid", "WrenArc", "YewTag", "AlderMap", "BrookKey",
)

_WSP_HELDOUT_ENTITIES: tuple[str, ...] = (
    "VegaNode", "QuasarBus", "CobaltMux", "ZephyrKey",
    "NimbusCore", "PrismGate", "QuartzRing", "BerylLink",
    "OnyxPort", "SaffronTag", "TopazSlot", "JasperArc",
    "LumenGrid", "AetherMap", "CinderPin", "VortexHub",
)

_WSP_CODE_VALUES: tuple[str, ...] = (
    "107", "211", "317", "419", "523", "631", "739", "853",
    "149", "257", "367", "479", "587", "691", "797", "907",
)


# =====================================================================
# 1. Runtime, Memory, Disk, Stats & Safety Helpers
# =====================================================================

def set_all_seeds(seed: int) -> None:
    random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    if torch.backends.mps.is_available():
        try:
            torch.mps.manual_seed(int(seed))
        except Exception:
            pass


def clear_cache(device: str) -> None:
    gc.collect()
    if device.startswith("mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def measure_memory_telemetry(device: str) -> dict[str, float]:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_gb = float(ru) / (1024.0**3) if sys.platform == "darwin" else float(ru) / (1024.0**2)
    out: dict[str, float] = {"peak_rss_gb": round(peak_rss_gb, 4)}
    if device.startswith("mps") and torch.backends.mps.is_available():
        if hasattr(torch.mps, "current_allocated_memory"):
            out["mps_current_allocated_gb"] = round(
                float(torch.mps.current_allocated_memory()) / (1024.0**3), 4
            )
        if hasattr(torch.mps, "driver_allocated_memory"):
            out["mps_driver_allocated_gb"] = round(
                float(torch.mps.driver_allocated_memory()) / (1024.0**3), 4
            )
    elif device.startswith("cuda") and torch.cuda.is_available():
        out["cuda_max_allocated_gb"] = round(
            float(torch.cuda.max_memory_allocated()) / (1024.0**3), 4
        )
    return out


def measure_disk_telemetry(ckpt_dir: Path) -> dict[str, float]:
    usage = shutil.disk_usage(REPO_ROOT)
    gib = float(1024**3)
    dir_bytes = (
        sum(p.stat().st_size for p in ckpt_dir.rglob("*") if p.is_file())
        if ckpt_dir.exists()
        else 0
    )
    return {
        "disk_free_gb": round(usage.free / gib, 2),
        "disk_total_gb": round(usage.total / gib, 2),
        "disk_used_pct": round(100.0 * usage.used / max(1, usage.total), 2),
        "exp17_ckpt_dir_gb": round(dir_bytes / gib, 4),
    }


def assert_disk_budget_ok(
    ckpt_dir: Path,
    *,
    enforce_final_cap: bool = True,
    next_write_gb: float = 0.0,
) -> dict[str, float]:
    tel = measure_disk_telemetry(ckpt_dir)
    if tel["disk_free_gb"] - float(next_write_gb) < MIN_FREE_DISK_GIB:
        raise RuntimeError(
            f"Hard SSD free floor breached: free={tel['disk_free_gb']:.2f} GiB "
            f"- next={next_write_gb:.2f} GiB < {MIN_FREE_DISK_GIB:.1f} GiB"
        )
    if enforce_final_cap and (tel["exp17_ckpt_dir_gb"] + float(next_write_gb) > MAX_EXP17_CKPT_GIB):
        raise RuntimeError(
            f"exp17 checkpoint cap breached: current={tel['exp17_ckpt_dir_gb']:.4f} GiB "
            f"+ next={next_write_gb:.4f} GiB > cap={MAX_EXP17_CKPT_GIB:.2f} GiB"
        )
    return tel


def paired_ttest_summary(a: Sequence[float], b: Sequence[float]) -> dict[str, Any]:
    diffs = [float(x) - float(y) for x, y in zip(a, b)]
    n = len(diffs)
    if n == 0:
        return {"n": 0, "mean_diff": 0.0, "std_diff": 0.0, "t_stat": 0.0, "p_value": 1.0, "wins": 0}
    mean_d = sum(diffs) / float(n)
    wins = sum(1 for d in diffs if d > 0.0)
    if n == 1:
        return {
            "n": 1,
            "mean_diff": round(mean_d, 6),
            "std_diff": 0.0,
            "t_stat": 0.0,
            "p_value": 1.0,
            "wins": wins,
        }
    std_d = statistics.stdev(diffs)
    if std_d <= 1e-12:
        t_val = 0.0 if abs(mean_d) <= 1e-12 else (999.0 if mean_d > 0 else -999.0)
        p_val = 1.0 if abs(mean_d) <= 1e-12 else 0.0
    elif _scipy_stats is not None:
        res = _scipy_stats.ttest_rel(list(a), list(b))
        t_val = float(res.statistic) if math.isfinite(float(res.statistic)) else 0.0
        p_val = float(res.pvalue) if math.isfinite(float(res.pvalue)) else 1.0
    else:
        t_val = mean_d / (std_d / math.sqrt(float(n)))
        p_val = math.erfc(abs(t_val) / math.sqrt(2.0))
    return {
        "n": n,
        "mean_diff": round(mean_d, 6),
        "std_diff": round(std_d, 6),
        "t_stat": round(t_val, 4),
        "p_value": round(p_val, 6),
        "wins": wins,
    }


def _wsd_lr_multiplier(step: int, total_steps: int, *, warmup_frac: float = 0.10, decay_frac: float = 0.15) -> float:
    tot = max(1, int(total_steps))
    w_steps = max(1, int(round(tot * warmup_frac)))
    d_steps = max(1, int(round(tot * decay_frac)))
    d_start = max(w_steps, tot - d_steps)
    if step < w_steps:
        return float(step + 1) / float(w_steps)
    if step < d_start:
        return 1.0
    prog = min(1.0, max(0.0, float(step - d_start) / float(max(1, tot - d_start))))
    return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))


def _set_optimizer_lr_scale(opt: torch.optim.Optimizer, base_lrs: list[float], scale: float) -> None:
    for pg, blr in zip(opt.param_groups, base_lrs):
        pg["lr"] = float(blr) * float(scale)


def _load_optimizer_state_preserve_dtypes(
    opt: torch.optim.Optimizer, saved_sd: dict[str, Any], device: str
) -> None:
    """Loads optimizer state preserving exact saved FP32 dtypes (zero BF16 truncation roundtrip)."""
    dev = torch.device(device)
    opt.load_state_dict(saved_sd)
    saved_state = saved_sd.get("state", {})
    saved_groups = saved_sd.get("param_groups", [])
    for sg, cg in zip(saved_groups, opt.param_groups):
        for sid, param in zip(sg.get("params", []), cg.get("params", [])):
            if sid not in saved_state:
                continue
            src_st = saved_state[sid]
            dst_st = opt.state[param]
            for k, v in src_st.items():
                if isinstance(v, torch.Tensor):
                    target_dev = param.device if param.device.type == dev.type else dev
                    dst_st[k] = v.detach().to(device=target_dev, dtype=v.dtype).clone()
                else:
                    dst_st[k] = v


def _snapshot_prelude_buffers(model: PhilosopherV5Model) -> dict[str, torch.Tensor]:
    """Captures all Prelude buffers (including MoE expert_bias) to guarantee 0.0 Prelude routing drift."""
    out: dict[str, torch.Tensor] = {}
    for idx in model.prelude_indices:
        for name, buf in model.enc_blocks[idx].named_buffers():
            out[f"enc_blocks.{idx}.{name}"] = buf.detach().cpu().float().clone()
        s_idx = str(idx)
        if s_idx in model.engram_modules:
            for name, buf in model.engram_modules[s_idx].named_buffers():
                out[f"engram_modules.{s_idx}.{name}"] = buf.detach().cpu().float().clone()
    return out


def _measure_prelude_buffer_drift(model: PhilosopherV5Model, ref_bufs: dict[str, torch.Tensor]) -> float:
    max_d = 0.0
    for idx in model.prelude_indices:
        for name, buf in model.enc_blocks[idx].named_buffers():
            k = f"enc_blocks.{idx}.{name}"
            if k in ref_bufs:
                d = float((buf.detach().cpu().float() - ref_bufs[k]).abs().max().item())
                if d > max_d:
                    max_d = d
        s_idx = str(idx)
        if s_idx in model.engram_modules:
            for name, buf in model.engram_modules[s_idx].named_buffers():
                k = f"engram_modules.{s_idx}.{name}"
                if k in ref_bufs:
                    d = float((buf.detach().cpu().float() - ref_bufs[k]).abs().max().item())
                    if d > max_d:
                        max_d = d
    return max_d


@torch.no_grad()
def _update_post_prelude_moe_biases(
    model: PhilosopherV5Model, *, gamma: float | None = None, dead_boost: float = 2.0
) -> None:
    """Updates MoE expert_bias strictly on post-Prelude layers (idx >= n_prelude) when Prelude is frozen!"""
    g = float(model.config.moe_bias_gamma) if gamma is None else float(gamma)
    n_pre = int(model.config.n_prelude)
    for idx, blk in enumerate(model.enc_blocks):
        if idx < n_pre:
            continue
        if isinstance(blk.mlp, V5AuxFreeFineGrainedMoE):
            blk.mlp.update_expert_bias_(g, dead_boost=dead_boost)


def _freeze_prelude_(model: PhilosopherV5Model) -> list[str]:
    frozen: list[str] = []
    pre_idx = set(model.prelude_indices)
    for idx in pre_idx:
        for name, p in model.enc_blocks[idx].named_parameters():
            p.requires_grad_(False)
            frozen.append(f"enc_blocks.{idx}.{name}")
        s_idx = str(idx)
        if s_idx in model.engram_modules:
            for name, p in model.engram_modules[s_idx].named_parameters():
                p.requires_grad_(False)
                frozen.append(f"engram_modules.{s_idx}.{name}")
    return frozen


def _unfreeze_all_(model: PhilosopherV5Model) -> None:
    for p in model.parameters():
        p.requires_grad_(True)


@torch.no_grad()
def _snapshot_core_coda_params(model: PhilosopherV5Model) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for idx in list(model.core_indices) + list(model.coda_indices):
        for name, p in model.enc_blocks[idx].named_parameters():
            out[f"enc_blocks.{idx}.{name}"] = p.detach().cpu().float().clone()
    return out


@torch.no_grad()
def _measure_core_coda_delta(model: PhilosopherV5Model, snap: dict[str, torch.Tensor]) -> float:
    max_d = 0.0
    for idx in list(model.core_indices) + list(model.coda_indices):
        for name, p in model.enc_blocks[idx].named_parameters():
            key = f"enc_blocks.{idx}.{name}"
            if key in snap:
                d = float((p.detach().cpu().float() - snap[key]).abs().max().item())
                if d > max_d:
                    max_d = d
    return max_d


def _audit_obs_mask_in_batch(
    target_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    doc_ids: torch.Tensor,
    tokenizer: PhilosopherV5Tokenizer,
) -> tuple[int, int]:
    """Counts masked `<obs>...</obs>` tokens & any unmasked leaks inside a packed batch."""
    obs_s = int(tokenizer.obs_start_id)
    obs_e = int(tokenizer.obs_end_id)
    if obs_s < 0 or obs_e < 0:
        return 0, 0
    tgts = target_ids.detach().cpu().tolist()
    lms = loss_mask.detach().cpu().tolist()
    docs = doc_ids.detach().cpu().tolist()
    masked_toks = 0
    leaks = 0
    for row_t, row_m, row_d in zip(tgts, lms, docs):
        in_obs = False
        prev_doc = row_d[0] if row_d else -1
        for tid, mv, did in zip(row_t, row_m, row_d):
            if did != prev_doc:
                in_obs = False
                prev_doc = did
            if tid == obs_s:
                in_obs = True
            if in_obs:
                if float(mv) == 0.0:
                    masked_toks += 1
                else:
                    leaks += 1
            if tid == obs_e:
                in_obs = False
    return masked_toks, leaks


def _audit_obs_mask_on_records(
    records: Sequence[dict[str, Any]], tokenizer: PhilosopherV5Tokenizer
) -> dict[str, int]:
    obs_s = int(tokenizer.obs_start_id)
    obs_e = int(tokenizer.obs_end_id)
    masked_toks = 0
    leaks = 0
    records_with_obs = 0
    for rec in records:
        ids, mask = encode_v5_record_with_loss_mask(rec, tokenizer, add_bos=True, add_eos=True)
        in_obs = False
        saw = False
        for tid, mv in zip(ids, mask):
            if tid == obs_s:
                in_obs = True
                saw = True
            if in_obs:
                if float(mv) == 0.0:
                    masked_toks += 1
                else:
                    leaks += 1
            if tid == obs_e:
                in_obs = False
        if saw:
            records_with_obs += 1
    return {
        "records_with_obs": records_with_obs,
        "obs_masked_tokens": masked_toks,
        "obs_unmasked_leaks": leaks,
    }


@torch.no_grad()
def _collect_wreath_and_moe_diagnostics(
    model: PhilosopherV5Model,
    tokenizer: PhilosopherV5Tokenizer,
    device: str,
    *,
    smoke: bool,
    diverse_batch: dict[str, Any] | None = None,
) -> dict[str, Any]:
    was_train = model.training
    model.eval()
    rng = random.Random(7701)
    n_rows = 4 if smoke else 8
    target_len = 48 if smoke else 128
    pad_id = model.config.pad_token_id
    rows: list[list[int]] = []
    for i in range(n_rows):
        it = generate_id_training_item(rng, 1 + (i % 2))
        txt = f"{it['prompt']} <think> {it['think']} </think> <ans> {it['ans']} </ans>"
        ids = tokenizer.encode(txt, add_bos=True, add_eos=True)
        while len(ids) < target_len:
            it2 = generate_id_training_item(rng, 1 + ((i + len(ids)) % 2))
            t2 = f"{it2['prompt']} <think> {it2['think']} </think> <ans> {it2['ans']} </ans>"
            ids.extend(tokenizer.encode(t2, add_bos=True, add_eos=True))
        rows.append(ids[:target_len])
    inp = torch.tensor(rows, dtype=torch.long, device=device)
    attn_m = inp != pad_id
    out_w = model(inp, attention_mask=attn_m, snap_mode_override="unsnapped", return_hidden=False)

    lm = out_w.aux_stats.get("layer_metrics", {})
    crt_vals = [float(v["crt_valley"]) for v in lm.values() if "crt_valley" in v]
    sw_neg = [float(v["swap_neg_mean"]) for v in lm.values() if "swap_neg_mean" in v]
    sw_val = [float(v["swap_valley"]) for v in lm.values() if "swap_valley" in v]
    crt_m = round(sum(crt_vals) / len(crt_vals), 5) if crt_vals else 0.0
    sw_neg_m = round(sum(sw_neg) / len(sw_neg), 5) if sw_neg else 0.0
    sw_val_m = round(sum(sw_val) / len(sw_val), 5) if sw_val else 0.0

    # Measure MoE load health across the balanced 6-stream distribution (not formal-only!) so
    # code/English specialist experts are fairly credited.
    if diverse_batch is not None:
        d_inp = diverse_batch["input_ids"].to(device)
        d_am = diverse_batch["attention_mask"].to(device).bool()
        out_m = model(d_inp, attention_mask=d_am, return_hidden=False)
    else:
        out_m = out_w

    if was_train:
        model.train()

    total_experts = 0
    dead_experts = 0
    for blk in model.enc_blocks:
        if isinstance(blk.mlp, V5AuxFreeFineGrainedMoE):
            total_experts += int(blk.mlp.n_experts)
            dead_experts += sum(1 for v in blk.mlp.last_expert_loads if v <= 0.0)

    return {
        "wreath": {
            "crt_valley_mean": crt_m,
            "swap_neg_mean": sw_neg_m,
            "swap_valley_mean": sw_val_m,
            "snap_clk_ready": bool(crt_m < 0.08),
            "snap_box_ready": bool(sw_neg_m < 0.02 and sw_val_m < 0.08),
        },
        "moe": {
            "total_experts": total_experts,
            "dead_experts": dead_experts,
            "mean_load_cv": out_m.aux_stats.get("moe_mean_load_cv", 0.0),
            "mean_drop_rate": out_m.aux_stats.get("moe_mean_drop_rate", 0.0),
            "mean_routing_entropy_norm": out_m.aux_stats.get("moe_mean_routing_entropy_norm", 0.0),
            "min_expert_load": out_m.aux_stats.get("moe_min_expert_load", 0.0),
            "pad_theft_total": int(out_m.aux_stats.get("moe_pad_theft_total", 0)),
        },
    }


def _build_smoke_v5_tokenizer(vocab_size: int = 512) -> PhilosopherV5Tokenizer:
    corpus = [
        "py: set a= 2 ; set b= 5 ; set c= 1 ; set clk= 4 ; swap a,b -> <think> clk=4 a=5 b=2 c=1 </think> <ans> 5,2,1,4 </ans>",
        "story: Alice holds red ; Bob holds blue ; swap Alice,Bob -> <think> Alice=blue Bob=red </think> <ans> blue,red </ans>",
        "<tool> calc: 14 * 17 </tool> <obs> [calc:OK] calc=238 </obs> <ans> 238 </ans>",
        "<tool> rust_check: pub fn advance_dial(dial: u32, delta: i32) -> u32 { (dial as i32 + delta).rem_euclid(12) as u32 } </tool> <obs> ok </obs>",
        "Spec: Service VegaNode uses target code 107. fact: What is the target code for Service VegaNode? -> <think> spec recall </think> <ans> 107 </ans>",
    ] * 4
    tok = PhilosopherV5Tokenizer(vocab_size=vocab_size)
    tok.train(corpus, vocab_size=vocab_size)
    return tok


def _eval_records_nll(
    model: PhilosopherV5Model,
    tokenizer: PhilosopherV5Tokenizer,
    records: Sequence[dict[str, Any]],
    device: str,
    *,
    batch_size: int = 8,
    use_continual_memory: bool = False,
) -> float:
    if not records:
        return 0.0
    was_train = model.training
    model.eval()
    recs = [
        {
            "prompt": str(r["prompt"]).strip(),
            "think": str(r.get("think", "")).strip(),
            "ans": str(r.get("ans", "")).strip(),
            "resp_text": str(
                r.get("resp_text")
                or f" <think> {str(r.get('think', '')).strip()} </think> <ans> {str(r.get('ans', '')).strip()} </ans>"
            ),
        }
        for r in records
    ]
    total_nll = 0.0
    total_tok = 0.0
    with torch.no_grad():
        for start in range(0, len(recs), max(1, int(batch_size))):
            chunk = recs[start : start + max(1, int(batch_size))]
            b = collate_prompt_resp_batch(chunk, tokenizer, model, device)
            lp = model.compute_logprobs(
                b["prompt_ids"],
                b["resp_ids"],
                prompt_mask=b["prompt_mask"],
                resp_mask=b["resp_mask"],
                use_continual_memory=use_continual_memory,
            )
            rm = b["resp_mask"].float()
            nt = float(rm.sum().item())
            if nt > 0.0:
                total_nll += float((-lp.token_logprobs * rm).sum().item())
                total_tok += nt
    if was_train:
        model.train()
    return round(total_nll / max(1.0, total_tok), 6)


def _eval_formal_exact_pct(
    model: PhilosopherV5Model,
    tokenizer: PhilosopherV5Tokenizer,
    items: Sequence[dict[str, Any]],
    device: str,
    *,
    max_think_tokens: int = 24,
    max_ans_tokens: int = 12,
    use_continual_memory: bool = False,
) -> float:
    if not items:
        return 0.0
    pairs = greedy_decode_v5_cached(
        model,
        tokenizer,
        [it["prompt"] for it in items],
        device,
        max_think_tokens=max_think_tokens,
        max_ans_tokens=max_ans_tokens,
        use_continual_memory=use_continual_memory,
    )
    assert isinstance(pairs, list)
    ok = 0
    for it, (th, an) in zip(items, pairs):
        vr = verify_trace(it["prompt"], th, an, known_gold=it.get("ans"), mode="outcome_only")
        ok += int(vr.ans_ok)
    return round(100.0 * ok / max(1, len(items)), 2)


# =====================================================================
# 2. Part 17A: v5_950m_moe_wreath Real 950.60M M4 Pro Hardware Proof
# =====================================================================

def run_part_17a_flagship_hardware_proof(
    *,
    device: str,
    ckpt_dir: Path,
    smoke: bool,
    seed: int = 42,
) -> dict[str, Any]:
    """Verifies real 950.60M flagship on M4 Pro MPS (or v5_smoke + meta 950M in --smoke)."""
    t0 = time.perf_counter()
    set_all_seeds(seed)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    clear_cache(device)

    # Always verify exact flagship meta spec (fast < 0.2s) even during --smoke!
    cfg_meta_950 = preset_v5_950m_moe_wreath()
    with torch.device("meta"):
        m_meta_950 = PhilosopherV5Model(cfg_meta_950)
        wsp_targets_950 = list(m_meta_950.wsp_target_modules().keys())
        h_meta_950 = V5PerceiverHyperNet(V5HyperWSPConfig.for_v5_config(cfg_meta_950), wsp_targets_950)
    flagship_meta_budget = verify_v5_param_budget(m_meta_950)
    flagship_meta_mem = estimate_v5_memory_gb(m_meta_950, micro_batch_size=16, seq_len=2048)
    flagship_hyper_params = int(sum(p.numel() for p in h_meta_950.parameters()))
    del m_meta_950, h_meta_950

    tok_17a = _build_smoke_v5_tokenizer(vocab_size=512)
    if smoke:
        cfg = preset_v5_smoke(tokenizer=tok_17a, precision="fp32", use_bf16_weights=False)
    else:
        use_bf16 = device != "cpu"
        cfg = preset_v5_950m_moe_wreath(
            precision="bf16" if use_bf16 else "fp32",
            use_bf16_weights=use_bf16,
            gradient_checkpointing=False,
        )

    model = PhilosopherV5Model(cfg).to(device)
    model.eval()
    budget = verify_v5_param_budget(model)

    # 1. Exact 3:1 cadence + live forward pass across R = 1, 2, 3, 4
    x_probe = torch.randint(8, min(512, cfg.vocab_size), (1, 16), dtype=torch.long, device=device)
    r_checks: dict[str, Any] = {}
    with torch.no_grad():
        for r_val in (1, 2, 3, 4):
            sched = model.effective_schedule(core_repeats=r_val)
            attn_pos = [
                pos for pos, (uid, _) in enumerate(sched) if model.enc_block_types[uid] == "gated_attn"
            ]
            expected_3to1 = [3 + 4 * k for k in range(len(sched) // 4)] if (
                cfg.n_prelude == 6 and cfg.n_core == 4 and cfg.n_coda in (2, 6)
            ) else attn_pos
            out_r = model(x_probe, core_repeats=r_val, use_continual_memory=False)
            r_checks[f"R{r_val}"] = {
                "effective_depth": int(out_r.aux_stats["effective_depth"]),
                "schedule_len": len(sched),
                "attn_positions": attn_pos,
                "cadence_3_to_1_ok": bool(attn_pos == expected_3to1),
                "logits_finite": bool(torch.isfinite(out_r.logits).all().item()),
            }
            del out_r
    eval_b1_mem = measure_memory_telemetry(device)

    # 2. Live bs = 1 / 8 / 16 zero-drop parity (native precision + exact FP32 cross-batch proof!)
    bs_parity: dict[str, Any] = {}
    with torch.no_grad():
        out_b1 = model(x_probe, core_repeats=2, use_continual_memory=False)
        l_b1 = out_b1.logits.detach().cpu().float()
        drop_b1 = float(out_b1.aux_stats.get("moe_mean_drop_rate", 0.0))
        del out_b1
        bs_parity["bs1_drop_rate"] = drop_b1
        for bs in (8, 16):
            out_bs = model(x_probe.repeat(bs, 1), core_repeats=2, use_continual_memory=False)
            l_bs0 = out_bs.logits[0:1].detach().cpu().float()
            abs_d = (l_b1 - l_bs0).abs()
            diff_bs = float(abs_d.max().item())
            mean_d_bs = float(abs_d.mean().item())
            argmax_m = float((l_b1.argmax(dim=-1) == l_bs0.argmax(dim=-1)).float().mean().item() * 100.0)
            drop_bs = float(out_bs.aux_stats.get("moe_mean_drop_rate", 0.0))
            del out_bs
            bs_parity[f"bs{bs}_max_logit_diff"] = round(diff_bs, 8)
            bs_parity[f"bs{bs}_mean_logit_diff"] = round(mean_d_bs, 8)
            bs_parity[f"bs{bs}_argmax_match_pct"] = round(argmax_m, 2)
            bs_parity[f"bs{bs}_drop_rate"] = drop_bs
            clear_cache(device)

        # Exact FP32 precision_override parity on the SAME live model proves zero cross-batch coupling
        # (isolates pure Apple Metal BF16 GEMM tiling variance from architectural parity!).
        out_b1_f32 = model(x_probe, core_repeats=2, use_continual_memory=False, precision_override="fp32")
        l_b1_f32 = out_b1_f32.logits.detach().cpu().float()
        del out_b1_f32
        for bs in (8, 16):
            out_bs_f32 = model(
                x_probe.repeat(bs, 1), core_repeats=2, use_continual_memory=False, precision_override="fp32"
            )
            l_bs0_f32 = out_bs_f32.logits[0:1].detach().cpu().float()
            f32_diff = float((l_b1_f32 - l_bs0_f32).abs().max().item())
            f32_argmax = float((l_b1_f32.argmax(dim=-1) == l_bs0_f32.argmax(dim=-1)).float().mean().item() * 100.0)
            del out_bs_f32
            bs_parity[f"fp32_bs{bs}_max_logit_diff"] = round(f32_diff, 8)
            bs_parity[f"fp32_bs{bs}_argmax_match_pct"] = round(f32_argmax, 2)
            clear_cache(device)

    bs_parity["passed"] = (
        bs_parity["bs1_drop_rate"] == 0.0
        and bs_parity["bs8_drop_rate"] == 0.0
        and bs_parity["bs16_drop_rate"] == 0.0
        and bs_parity["fp32_bs8_max_logit_diff"] <= 1e-4
        and bs_parity["fp32_bs16_max_logit_diff"] <= 1e-4
        and bs_parity["fp32_bs8_argmax_match_pct"] == 100.0
        and bs_parity["fp32_bs16_argmax_match_pct"] == 100.0
        and (
            (bs_parity["bs8_mean_logit_diff"] <= 0.02 and bs_parity["bs16_mean_logit_diff"] <= 0.02)
            if cfg.use_bf16_weights
            else (bs_parity["bs8_max_logit_diff"] <= 1e-5 and bs_parity["bs16_max_logit_diff"] <= 1e-5)
        )
    )

    # 3. Live weights_only=True SHA-256 save & reload to device (temp file cleaned immediately in finally!)
    assert_disk_budget_ok(ckpt_dir, enforce_final_cap=False, next_write_gb=0.05 if smoke else 2.0)
    tmp_ckpt_path = ckpt_dir / "_tmp_17a_parity_ckpt.pt"
    tmp_sidecar_path = tmp_ckpt_path.with_suffix(".json")
    saved_size_gb = 0.0
    saved_size_gib = 0.0
    reload_max_logit_diff = -1.0
    reloaded_weight_tying_ok = False
    try:
        save_v5_checkpoint(
            tmp_ckpt_path,
            model,
            metadata={"model_family": "philosopher_v5", "preset": cfg.preset_name, "exp": "exp17A"},
        )
        sz_bytes = tmp_ckpt_path.stat().st_size
        saved_size_gb = round(sz_bytes / 1e9, 4)
        saved_size_gib = round(sz_bytes / float(1024**3), 4)

        # Release first model before reloading so M4 Pro MPS stays strictly <= 5.0 GiB!
        del model
        clear_cache(device)

        model, _, _ = load_v5_checkpoint(tmp_ckpt_path, map_location=device, verify_sha256=True)
        model.eval()
        reloaded_weight_tying_ok = bool(model.base_head.weight is model.base_emb.weight)
        with torch.no_grad():
            l_reloaded = model(x_probe, core_repeats=2, use_continual_memory=False).logits.detach().cpu().float()
        reload_max_logit_diff = float((l_b1 - l_reloaded).abs().max().item())
    finally:
        for p_clean in (tmp_ckpt_path, tmp_sidecar_path):
            if p_clean.exists():
                p_clean.unlink()

    post_reload_mem = measure_memory_telemetry(device)

    # 4. Live FP32 V5HyperAlphaEditWSP < 1e-6 keep-subspace leak & patch latency (non-zero B_m proof!)
    wsp_cfg_live = V5HyperWSPConfig.for_v5_config(cfg, step0_zero_init_b=False)
    wsp_17a = V5HyperAlphaEditWSP(model, tok_17a, device, cfg=wsp_cfg_live)
    keep_recs_17a = [make_py_item(random.Random(1700 + i), 2, 1) for i in range(4)]
    wsp_17a.fit_core_nullspace(keep_recs_17a, batch_size=2)
    doc_probe = "Spec: Service VegaNode uses target code 107 under FP32 factor-space AlphaEdit."
    patches_17a, patch_info_17a = wsp_17a.compile_document_patch(doc_probe, use_alphaedit=True)
    with torch.no_grad():
        l_pre_wsp = model(x_probe, core_repeats=2, use_continual_memory=False).logits.detach().cpu().float()
        wsp_17a.attach_wsp_patch_(patches_17a, scale=1.0, replace=True)
        l_post_wsp = model(x_probe, core_repeats=2, use_continual_memory=False).logits.detach().cpu().float()
        wsp_17a.detach_wsp_patch_()
        l_det_wsp = model(x_probe, core_repeats=2, use_continual_memory=False).logits.detach().cpu().float()
    wsp_active_logit_delta = float((l_post_wsp - l_pre_wsp).abs().max().item())
    wsp_detach_rollback_diff = float((l_det_wsp - l_pre_wsp).abs().max().item())
    wsp_prelude_drift = wsp_17a.measure_prelude_wreath_drift()
    wsp_base_drift = wsp_17a.verify_zero_base_drift()
    wsp_live_report = {
        "hypernet_params": int(wsp_17a.hypernet.count_parameters()),
        "compile_ms": float(patch_info_17a["compile_ms"]),
        "target_count": int(patch_info_17a["target_count"]),
        "patch_params": int(patch_info_17a["patch_params"]),
        "patch_fp32_mb": float(patch_info_17a["patch_fp32_mb"]),
        "all_factors_fp32": bool(patch_info_17a["all_factors_fp32"]),
        "max_factor_keep_leak": float(patch_info_17a["max_factor_keep_leak"]),
        "max_live_keep_subspace_leak": float(patch_info_17a["max_live_keep_subspace_leak"]),
        "active_patch_nonzero_logit_delta": round(wsp_active_logit_delta, 6),
        "detach_rollback_max_logit_diff": round(wsp_detach_rollback_diff, 8),
        "prelude_wreath_drift": round(float(wsp_prelude_drift), 8),
        "exact_zero_base_drift": bool(wsp_base_drift["exact_zero_drift"]),
        "leak_under_1e6": bool(
            float(patch_info_17a["max_live_keep_subspace_leak"]) < 1e-6
            and float(patch_info_17a["max_factor_keep_leak"]) < 1e-6
            and wsp_active_logit_delta > 0.0
        ),
    }
    del wsp_17a, patches_17a
    clear_cache(device)

    # 5. Exact <= 1e-6 (0.000000 at 6 decimals) Step-0 diff for ALL 5 zero-shock Evolution mutations!
    pre_fp_17a = _compute_prelude_fingerprint(model)
    x_evo = x_probe[:, :12]
    evo_step0_audit: dict[str, Any] = {}
    coda_ids = list(model.coda_indices)

    def _run_step0_mut(mut_name: str, fn: Any) -> None:
        with torch.no_grad():
            ref_l = model(x_evo, core_repeats=2, use_continual_memory=True).logits.detach().cpu().float()
        fn()
        with torch.no_grad():
            post_l = model(x_evo, core_repeats=2, use_continual_memory=True).logits.detach().cpu().float()
        diff = float((post_l - ref_l).abs().max().item())
        evo_step0_audit[mut_name] = {
            "step0_max_logit_diff": round(diff, 8),
            "step0_zero_shock_6dec": round(diff, 6) == 0.0,
            "prelude_wreath_drift": round(measure_v5_prelude_drift(model, pre_fp_17a), 8),
        }

    _run_step0_mut("expand_plastic_slots", lambda: model.expand_plastic_slots_zero_shock_(2))
    _run_step0_mut("expand_moe_experts", lambda: model.expand_moe_experts_zero_shock_(2, target_layers=coda_ids))
    _run_step0_mut(
        "widen_shared_mlp_net2net",
        lambda: model.widen_shared_mlp_net2net_zero_shock_(8 if smoke else 16, target_layers=coda_ids, seed=seed),
    )
    _run_step0_mut(
        "expand_side_engram_capacity",
        lambda: model.expand_side_engram_capacity_zero_shock_(16 if smoke else 32, post_prelude_only=True),
    )
    _run_step0_mut(
        "tune_huginn_halting",
        lambda: setattr(model.config, "adaptive_halt_threshold", 0.85),
    )

    all_5_evo_zero_shock = all(
        v["step0_max_logit_diff"] <= 1e-6 and v["prelude_wreath_drift"] == 0.0
        for v in evo_step0_audit.values()
    )

    del model, pre_fp_17a
    clear_cache(device)

    disk_after = assert_disk_budget_ok(ckpt_dir, enforce_final_cap=True)
    mps_vram_ok = True
    if device.startswith("mps") and "mps_current_allocated_gb" in eval_b1_mem:
        mps_vram_ok = float(eval_b1_mem["mps_current_allocated_gb"]) <= 5.0

    passed = (
        flagship_meta_budget["total_unique_params"] == 950_602_194
        and flagship_meta_budget["weight_tying_verified"]
        and flagship_meta_budget["deployable_ckpt_gb"] < 2.0
        and budget["weight_tying_verified"]
        and reloaded_weight_tying_ok
        and saved_size_gb < 2.0
        and reload_max_logit_diff == 0.0
        and bs_parity["passed"]
        and all(v["cadence_3_to_1_ok"] and v["logits_finite"] for v in r_checks.values())
        and wsp_live_report["leak_under_1e6"]
        and wsp_live_report["detach_rollback_max_logit_diff"] == 0.0
        and wsp_live_report["prelude_wreath_drift"] == 0.0
        and all_5_evo_zero_shock
        and mps_vram_ok
        and not tmp_ckpt_path.exists()
    )

    return {
        "completed": True,
        "passed": bool(passed),
        "mode": "smoke_plus_meta_950m" if smoke else "real_950m_live",
        "device": device,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "flagship_950m_spec_check": {
            "total_unique_params": int(flagship_meta_budget["total_unique_params"]),
            "active_r2_millions": flagship_meta_budget["active_r2_millions"],
            "deployable_ckpt_gb": flagship_meta_budget["deployable_ckpt_gb"],
            "weight_tying_verified": bool(flagship_meta_budget["weight_tying_verified"]),
            "cadence_3_to_1_all_R_ok": bool(flagship_meta_budget["cadence_3_to_1_all_R_ok"]),
            "wreath_prelude_firewall_ok": bool(flagship_meta_budget["wreath_prelude_firewall_ok"]),
            "wsp_target_count": int(flagship_meta_budget["wsp_target_count"]),
            "hypernet_params": flagship_hyper_params,
            "memory_estimates": flagship_meta_mem,
        },
        "live_model_budget": {
            "preset_name": budget["preset_name"],
            "total_unique_params": int(budget["total_unique_params"]),
            "weight_tying_verified": bool(budget["weight_tying_verified"]),
            "deployable_ckpt_gb": float(budget["deployable_ckpt_gb"]),
        },
        "checkpoint_parity": {
            "weights_only_true": True,
            "sha256_verified": True,
            "saved_file_gb": saved_size_gb,
            "saved_file_gib": saved_size_gib,
            "size_under_2gb": bool(saved_size_gb < 2.0),
            "reload_max_logit_diff": round(reload_max_logit_diff, 8),
            "weight_tying_preserved": reloaded_weight_tying_ok,
            "temp_file_cleaned_up": not tmp_ckpt_path.exists(),
        },
        "eval_b1_memory": eval_b1_mem,
        "post_reload_memory": post_reload_mem,
        "mps_b1_vram_under_5gib": bool(mps_vram_ok),
        "batch_size_zero_drop_parity": bs_parity,
        "cadence_3_to_1_by_R": r_checks,
        "wsp_hyper_live_fp32": wsp_live_report,
        "evolution_step0_all_5_mutations": evo_step0_audit,
        "all_5_evolution_zero_shock_ok": bool(all_5_evo_zero_shock),
        "disk_after_17a": disk_after,
    }


# =====================================================================
# 3. Part 17B Stage 1: WSD Pretrain + Exact-Cursor Interrupt/Resume
# =====================================================================

def run_part_17b_stage1_pretrain_and_resume(
    *,
    tokenizer: PhilosopherV5Tokenizer,
    device: str,
    ckpt_dir: Path,
    smoke: bool,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    set_all_seeds(seed)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    seq_len = 48 if smoke else 256
    batch_size = 4 if smoke else 8
    total_steps = 14 if smoke else 300  # Full: 300 * 8 * 256 = 614,400 tokens (~600K tok!)
    mid_step = total_steps // 2

    stream_cfg = V5DataStreamConfig(
        mode="local_offline",
        stage="stage1_pretrain",
        seq_len=seq_len,
        batch_size=batch_size,
        seed=seed + 100,
        repo_root=REPO_ROOT,
        n_formal_per_level=16 if smoke else 64,
        n_rpr_belief_rev=8 if smoke else 32,
        n_contradictory_per_domain=4 if smoke else 16,
        n_hard_consistent_per_domain=4 if smoke else 12,
        n_tool_calc=8 if smoke else 28,
        n_tool_json=6 if smoke else 16,
        n_tool_research=6 if smoke else 16,
        n_tool_abstain=6 if smoke else 18,
        max_doc_knowledge=12 if smoke else 48,
    )
    pipeline = V5StreamingDataPipeline(tokenizer, stream_cfg)

    # Zero-leakage & record-level Search-R1 <obs> audit
    pool_records = pipeline.all_local_pool_records()
    leak_audit = audit_v5_zero_leakage(pool_records, repo_root=REPO_ROOT)
    rec_obs_audit = _audit_obs_mask_on_records(pool_records, tokenizer)

    use_bf16 = (not smoke) and (device != "cpu")
    cfg = (
        preset_v5_smoke(
            tokenizer=tokenizer,
            precision="fp32",
            use_bf16_weights=False,
            moe_seq_aux_weight=0.02,
        )
        if smoke
        else preset_v5_15m_moe_wreath_proxy(
            tokenizer=tokenizer,
            precision="bf16" if use_bf16 else "fp32",
            use_bf16_weights=use_bf16,
            gradient_checkpointing=False,
            moe_seq_aux_weight=0.02,
        )
    )
    model = PhilosopherV5Model(cfg).to(device)
    param_count = int(model.count_parameters())
    s1_lr = 1.5e-3 if smoke else 1.2e-3
    s1_muon_lr = 1.8e-3
    opt = build_v5_optimizer(
        model,
        lr=s1_lr,
        muon_lr=s1_muon_lr,
        weight_decay=0.01,
        use_normuon=True,
        bf16_momentum=use_bf16,
        stochastic_rounding=use_bf16,
        fp32_master_weights=False,
    )
    base_lrs = [float(pg["lr"]) for pg in opt.param_groups]

    mid_ckpt = ckpt_dir / "v5_stage1_mid_interrupt.pt"
    mid_opt_ckpt = ckpt_dir / "v5_stage1_mid_opt.pt"
    mid_cursor_json = ckpt_dir / "stream_cursor_mid.json"
    final_ckpt = ckpt_dir / "v5_stage1_pretrain.pt"

    losses: list[float] = []
    batch_obs_masked = 0
    batch_obs_leaks = 0
    tokens_trained = 0
    cursor_parity_report: dict[str, Any] = {}

    def _train_one_step(m: PhilosopherV5Model, o: torch.optim.Optimizer, batch: dict[str, Any], step_i: int) -> float:
        nonlocal batch_obs_masked, batch_obs_leaks, tokens_trained
        m.train()
        lr_scale = _wsd_lr_multiplier(step_i, total_steps)
        _set_optimizer_lr_scale(o, base_lrs, lr_scale)
        o.zero_grad(set_to_none=True)

        inp = batch["input_ids"].to(device)
        tgt = batch["target_ids"].to(device)
        lm = batch["loss_mask"].to(device)
        am = batch["attention_mask"].to(device).bool()
        om, ol = _audit_obs_mask_in_batch(batch["target_ids"], batch["loss_mask"], batch["doc_ids"], tokenizer)
        batch_obs_masked += om
        batch_obs_leaks += ol

        out = m(inp, attention_mask=am, return_enc_hidden=True)
        ce = compute_v5_lm_loss(out.logits, tgt, lm, use_bounded_dft=False)
        loss = ce + 0.1 * out.reg_loss.float() + out.reg_components["moe_aux"].float()
        if m.config.use_miras_lmm:
            loss = loss + 0.02 * out.reg_components["lmm_yaad"].float()
        if m.config.mtp_depth > 0:
            loss = loss + m.config.mtp_loss_weight * m.compute_mtp_loss(
                out.aux_stats["h_enc"], tgt, lm, attention_mask=am
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        o.step()
        o.zero_grad(set_to_none=True)
        if m.config.use_moe:
            decay_start = int(round(total_steps * 0.85))
            if step_i < decay_start:
                if smoke:
                    eff_g = 0.004
                else:
                    eff_g = 0.006 if step_i < (total_steps // 2) else 0.002
                m.update_moe_biases(gamma=eff_g, dead_boost=2.0)
                with torch.no_grad():
                    for blk in m.enc_blocks:
                        if isinstance(blk.mlp, V5AuxFreeFineGrainedMoE):
                            blk.mlp.expert_bias.sub_(blk.mlp.expert_bias.mean())
                            blk.mlp.expert_bias.clamp_(-m.config.moe_bias_clamp, m.config.moe_bias_clamp)
        tokens_trained += int(inp.numel())
        return float(ce.detach().item())

    # Phase 1: Train 0 .. mid_step - 1
    for step_i in range(mid_step):
        batch = pipeline.next_batch()
        losses.append(_train_one_step(model, opt, batch, step_i))

    # Intentional Interrupt at 50% -> Save checkpoint + optimizer + exact StreamCursorState!
    save_v5_checkpoint(
        mid_ckpt,
        model,
        metadata={"model_family": "philosopher_v5", "stage": "stage1_mid", "step": mid_step},
    )
    torch.save({"optimizer_state": opt.state_dict(), "step": mid_step}, mid_opt_ckpt)
    pipeline.save_cursor(mid_cursor_json)

    # Verify exact-cursor resumption bit-parity against uninterrupted next batch!
    uninterrupted_next = pipeline.next_batch()
    resumed_pipeline = V5StreamingDataPipeline(tokenizer, stream_cfg)
    restored_state = resumed_pipeline.load_cursor(mid_cursor_json)
    resumed_next = resumed_pipeline.next_batch()
    cursor_ids_exact = bool(torch.equal(uninterrupted_next["input_ids"], resumed_next["input_ids"]))
    cursor_tgt_exact = bool(torch.equal(uninterrupted_next["target_ids"], resumed_next["target_ids"]))
    cursor_mask_exact = bool(torch.equal(uninterrupted_next["loss_mask"], resumed_next["loss_mask"]))
    cursor_doc_exact = bool(torch.equal(uninterrupted_next["doc_ids"], resumed_next["doc_ids"]))
    cursor_stream_exact = bool(torch.equal(uninterrupted_next["stream_ids"], resumed_next["stream_ids"]))
    cursor_parity_report = {
        "interrupted_at_step": mid_step,
        "resumed_global_step": int(restored_state.global_step),
        "resumed_tokens_before": int(restored_state.total_tokens_yielded),
        "input_ids_bit_exact": cursor_ids_exact,
        "target_ids_bit_exact": cursor_tgt_exact,
        "loss_mask_bit_exact": cursor_mask_exact,
        "doc_ids_bit_exact": cursor_doc_exact,
        "stream_ids_bit_exact": cursor_stream_exact,
        "exact_cursor_bit_parity": bool(
            cursor_ids_exact and cursor_tgt_exact and cursor_mask_exact and cursor_doc_exact and cursor_stream_exact
        ),
    }

    # Reload model & optimizer from disk, then continue training with the resumed pipeline!
    del model, opt, pipeline
    clear_cache(device)
    model, _, _ = load_v5_checkpoint(mid_ckpt, map_location=device, verify_sha256=True)
    opt = build_v5_optimizer(
        model,
        lr=s1_lr,
        muon_lr=s1_muon_lr,
        weight_decay=0.01,
        use_normuon=True,
        bf16_momentum=use_bf16,
        stochastic_rounding=use_bf16,
        fp32_master_weights=False,
    )
    opt_payload = torch.load(mid_opt_ckpt, map_location="cpu", weights_only=True)
    _load_optimizer_state_preserve_dtypes(opt, opt_payload["optimizer_state"], device)

    # Train remaining steps starting with the exact resumed_next batch (zero duplicate/skipped tokens!)
    losses.append(_train_one_step(model, opt, resumed_next, mid_step))
    for step_i in range(mid_step + 1, total_steps):
        batch = resumed_pipeline.next_batch()
        losses.append(_train_one_step(model, opt, batch, step_i))

    # Clean up temporary mid-step checkpoints so exp17 disk stays lean
    for tmp_p in (mid_ckpt, mid_ckpt.with_suffix(".json"), mid_opt_ckpt):
        if tmp_p.exists():
            tmp_p.unlink()

    save_v5_checkpoint(
        final_ckpt,
        model,
        metadata={
            "model_family": "philosopher_v5",
            "stage": "stage1_pretrain",
            "tokens_trained": tokens_trained,
            "steps": total_steps,
        },
    )

    diverse_eval_batch = resumed_pipeline.next_batch(batch_size=8 if smoke else 12)
    diag = _collect_wreath_and_moe_diagnostics(
        model, tokenizer, device, smoke=smoke, diverse_batch=diverse_eval_batch
    )
    spec_prompts = [
        "py: set a= 2 ; set b= 5 ; set c= 1 ; set clk= 4 ; swap a,b ->",
        "rust_check: pub fn advance_dial(dial: u32, delta: i32) -> u32 { (dial as i32 + delta).rem_euclid(12) as u32 }",
    ]
    mtp_audit = audit_v5_speculative_parity_and_rollback(
        model,
        tokenizer,
        spec_prompts,
        device,
        max_think_tokens=8 if smoke else 18,
        max_ans_tokens=6 if smoke else 12,
        core_repeats=2,
        use_prompt_lookup=True,
    )

    elapsed_s = time.perf_counter() - t0
    del model, opt
    clear_cache(device)

    passed = (
        bool(leak_audit["clean"])
        and rec_obs_audit["obs_unmasked_leaks"] == 0
        and rec_obs_audit["obs_masked_tokens"] > 0
        and batch_obs_leaks == 0
        and cursor_parity_report["exact_cursor_bit_parity"]
        and diag["moe"]["dead_experts"] == 0
        and diag["moe"]["pad_theft_total"] == 0
        and mtp_audit["exact_token_seq_match_pct"] == 100.0
        and mtp_audit["exact_ans_match_pct"] == 100.0
        and mtp_audit["rollback_leakage_max_diff"] == 0.0
        and mtp_audit["post_rollback_leakage_logit_diff"] == 0.0
    )

    return {
        "completed": True,
        "passed": bool(passed),
        "preset": cfg.preset_name,
        "param_count": param_count,
        "steps": total_steps,
        "tokens_trained": tokens_trained,
        "tok_per_sec": round(tokens_trained / max(1e-6, elapsed_s), 1),
        "elapsed_s": round(elapsed_s, 2),
        "first_ce_loss": round(losses[0], 5),
        "final_ce_loss": round(losses[-1], 5),
        "zero_leakage_audit": {
            "clean": bool(leak_audit["clean"]),
            "n_train_audited": int(leak_audit["n_train_audited"]),
            "ngram_8_hits": int(leak_audit["ngram_8_hits"]),
        },
        "obs_mask_audit": {
            **rec_obs_audit,
            "batch_obs_masked_tokens": batch_obs_masked,
            "batch_obs_unmasked_leaks": batch_obs_leaks,
        },
        "interrupt_resume_cursor_parity": cursor_parity_report,
        "wreath_and_moe_diagnostics": diag,
        "mtp_d2_promptlookup_audit": mtp_audit,
        "checkpoint_file": final_ckpt.name,
    }


# =====================================================================
# 4. Part 17B Stage 2: Bounded-DFT Mid-Train / SFT (Frozen Prelude!)
# =====================================================================

def run_part_17b_stage2_bounded_dft_midtrain(
    *,
    stage1_ckpt: Path,
    tokenizer: PhilosopherV5Tokenizer,
    device: str,
    ckpt_dir: Path,
    smoke: bool,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    set_all_seeds(seed + 200)

    model, cfg, _ = load_v5_checkpoint(stage1_ckpt, map_location=device, verify_sha256=True)
    pre_fp = _compute_prelude_fingerprint(model)
    pre_bufs = _snapshot_prelude_buffers(model)
    core_coda_snap = _snapshot_core_coda_params(model)
    frozen_names = _freeze_prelude_(model)

    seq_len = 48 if smoke else 256
    batch_size = 2 if smoke else 8
    steps = 4 if smoke else 120  # Full: ~245K tokens of Stage 2 Bounded-DFT specialist SFT!
    dft_p_min = 0.06

    stream_cfg = V5DataStreamConfig(
        mode="local_offline",
        stage="stage2_midtrain",
        seq_len=seq_len,
        batch_size=batch_size,
        seed=seed + 222,
        repo_root=REPO_ROOT,
        n_formal_per_level=16 if smoke else 64,
        n_rpr_belief_rev=8 if smoke else 32,
        n_contradictory_per_domain=4 if smoke else 16,
        n_hard_consistent_per_domain=4 if smoke else 12,
        n_tool_calc=8 if smoke else 28,
        n_tool_json=6 if smoke else 16,
        n_tool_research=6 if smoke else 16,
        n_tool_abstain=6 if smoke else 18,
        max_doc_knowledge=12 if smoke else 48,
    )
    pipeline = V5StreamingDataPipeline(tokenizer, stream_cfg)

    val_items = build_val_exam_v2(repo_root=str(REPO_ROOT)).get("1", [])[: (4 if smoke else 12)]
    assert len(val_items) > 0, "val_exam_v2 level '1' slice must be non-empty"
    pre_val_nll = _eval_records_nll(model, tokenizer, val_items, device, batch_size=4)

    use_bf16 = (not smoke) and (device != "cpu")
    opt = build_v5_optimizer(
        model,
        lr=1.5e-3 if smoke else 1.0e-3,
        muon_lr=1.8e-3 if smoke else 1.2e-3,
        weight_decay=0.01,
        use_normuon=True,
        bf16_momentum=use_bf16,
        stochastic_rounding=use_bf16,
        fp32_master_weights=False,
    )
    base_lrs = [float(pg["lr"]) for pg in opt.param_groups]

    # Prepare strictly train-only in-context reading comprehension pool (0 overlap with held-out WSP entities!)
    wsp_ic_train_pairs, _ = _build_wsp_train_and_heldout_sets(smoke=smoke, seed=seed)
    ic_rng = random.Random(seed + 250)
    ic_train_recs = [
        {
            "prompt": f"{d}\n{q['prompt']}",
            "think": "",
            "ans": q["ans"],
            "resp_text": q["resp_text"],
        }
        for d, q in wsp_ic_train_pairs
    ]

    losses: list[float] = []
    obs_masked = 0
    obs_leaks = 0
    tokens_trained = 0
    for step_i in range(steps):
        model.train()
        _set_optimizer_lr_scale(opt, base_lrs, _wsd_lr_multiplier(step_i, steps, warmup_frac=0.1, decay_frac=0.25))
        opt.zero_grad(set_to_none=True)
        batch = pipeline.next_batch()
        inp = batch["input_ids"].to(device)
        tgt = batch["target_ids"].to(device)
        lm = batch["loss_mask"].to(device)
        am = batch["attention_mask"].to(device).bool()
        om, ol = _audit_obs_mask_in_batch(batch["target_ids"], batch["loss_mask"], batch["doc_ids"], tokenizer)
        obs_masked += om
        obs_leaks += ol

        out = model(inp, attention_mask=am, return_enc_hidden=True)
        dft_loss = compute_v5_lm_loss(
            out.logits, tgt, lm, use_bounded_dft=True, dft_p_min=dft_p_min
        )
        loss = dft_loss + out.reg_components["moe_aux"].float()
        if cfg.mtp_depth > 0:
            loss = loss + cfg.mtp_loss_weight * model.compute_mtp_loss(
                out.aux_stats["h_enc"], tgt, lm, attention_mask=am, use_bounded_dft=True, dft_p_min=dft_p_min
            )
        # Interleave train-only in-context reading comprehension (strictly frozen Prelude!)
        if (step_i % 2 == 0) and ic_train_recs:
            ic_chunk = [ic_rng.choice(ic_train_recs) for _ in range(min(len(ic_train_recs), 4 if smoke else 8))]
            ic_b = collate_prompt_resp_batch(ic_chunk, tokenizer, model, device)
            ic_lp = model.compute_logprobs(
                ic_b["prompt_ids"],
                ic_b["resp_ids"],
                prompt_mask=ic_b["prompt_mask"],
                resp_mask=ic_b["resp_mask"],
                use_continual_memory=False,
            )
            ic_loss = compute_v5_lm_loss(
                ic_lp.logits, ic_b["resp_ids"], ic_b["resp_mask"].float(), use_bounded_dft=True, dft_p_min=dft_p_min
            )
            loss = loss + 0.75 * ic_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if cfg.use_moe:
            _update_post_prelude_moe_biases(model)
        losses.append(float(dft_loss.detach().item()))
        tokens_trained += int(inp.numel())

    prelude_drift = measure_v5_prelude_drift(model, pre_fp)
    prelude_buf_drift = _measure_prelude_buffer_drift(model, pre_bufs)
    core_coda_delta = _measure_core_coda_delta(model, core_coda_snap)
    post_val_nll = _eval_records_nll(model, tokenizer, val_items, device, batch_size=4)

    _unfreeze_all_(model)
    stage2_ckpt = ckpt_dir / "v5_stage2_midtrain.pt"
    save_v5_checkpoint(
        stage2_ckpt,
        model,
        metadata={
            "model_family": "philosopher_v5",
            "stage": "stage2_bounded_dft_midtrain",
            "tokens_trained": tokens_trained,
            "dft_p_min": dft_p_min,
        },
    )

    elapsed_s = time.perf_counter() - t0
    del model, opt
    clear_cache(device)

    passed = (
        prelude_drift == 0.0
        and prelude_buf_drift == 0.0
        and core_coda_delta > 0.0
        and obs_leaks == 0
    )
    return {
        "completed": True,
        "passed": bool(passed),
        "steps": steps,
        "tokens_trained": tokens_trained,
        "elapsed_s": round(elapsed_s, 2),
        "bounded_dft_p_min": dft_p_min,
        "frozen_prelude_param_count": len(frozen_names),
        "prelude_wreath_max_drift": round(float(prelude_drift), 8),
        "prelude_buffer_max_drift": round(float(prelude_buf_drift), 8),
        "exact_zero_prelude_wreath_drift": bool(prelude_drift == 0.0 and prelude_buf_drift == 0.0),
        "core_coda_max_delta": round(float(core_coda_delta), 6),
        "first_dft_loss": round(losses[0], 5),
        "final_dft_loss": round(losses[-1], 5),
        "pre_val_exam_nll": pre_val_nll,
        "post_val_exam_nll": post_val_nll,
        "obs_masked_tokens": obs_masked,
        "obs_unmasked_leaks": obs_leaks,
        "checkpoint_file": stage2_ckpt.name,
    }


# =====================================================================
# 5. Part 17B Stage 3: GSPO-Dr + AZR-Rust-Formal Verifier-In-Loop RLVR
# =====================================================================

def _evaluate_azr_battery(
    model: PhilosopherV5Model,
    tokenizer: PhilosopherV5Tokenizer,
    tasks: Sequence[AZRTask],
    oracle: AZRRewardOracle,
    device: str,
    *,
    max_think_tokens: int,
    max_ans_tokens: int,
) -> dict[str, Any]:
    rewards: list[float] = []
    shaped_rewards: list[float] = []
    formal_pass: list[float] = []
    rust_compile_pass: list[float] = []
    rust_safe: list[float] = []
    rustc_invoked_n = 0

    for t in tasks:
        th, an = greedy_decode_v5_cached(
            model,
            tokenizer,
            [t.prompt],
            device,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
            use_continual_memory=False,
        )[0]
        resp = f"<think> {th} </think> <ans> {an} </ans>"
        g = oracle.grade(t, resp)
        rewards.append(float(g.reward))
        shaped_rewards.append(float(g.shaped_reward))
        if g.rustc_invoked:
            rustc_invoked_n += 1
        if t.domain == "formal":
            formal_pass.append(1.0 if g.passed else 0.0)
        if t.domain == "rust":
            rust_safe.append(0.0 if g.safety_violation else 1.0)
            if t.azr_mode in ("induction", "repair"):
                rust_compile_pass.append(1.0 if g.reward >= 0.25 else 0.0)

    gold_recs = [
        {
            "prompt": t.prompt,
            "think": t.gold_think,
            "ans": t.gold_answer,
            "resp_text": f" <think> {t.gold_think} </think> <ans> {t.gold_answer} </ans>",
        }
        for t in tasks
    ]
    eval_nll = _eval_records_nll(model, tokenizer, gold_recs, device, batch_size=4)
    return {
        "n_tasks": len(tasks),
        "mean_reward": round(sum(rewards) / max(1, len(rewards)), 5),
        "mean_shaped_reward": round(sum(shaped_rewards) / max(1, len(shaped_rewards)), 5),
        "formal_pass_pct": round(100.0 * sum(formal_pass) / max(1, len(formal_pass)), 2),
        "rust_compile_pct": round(100.0 * sum(rust_compile_pass) / max(1, len(rust_compile_pass)), 2),
        "rust_safety_pct": round(100.0 * sum(rust_safe) / max(1, len(rust_safe)), 2),
        "eval_gold_nll": eval_nll,
        "rustc_invocations": rustc_invoked_n,
    }


def run_part_17b_stage3_gspo_dr_azr_rlvr(
    *,
    stage2_ckpt: Path,
    tokenizer: PhilosopherV5Tokenizer,
    device: str,
    ckpt_dir: Path,
    smoke: bool,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    set_all_seeds(seed + 300)

    model, cfg, _ = load_v5_checkpoint(stage2_ckpt, map_location=device, verify_sha256=True)
    ref_model, _, _ = load_v5_checkpoint(stage2_ckpt, map_location=device, verify_sha256=True)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    pre_fp = _compute_prelude_fingerprint(model)
    pre_bufs = _snapshot_prelude_buffers(model)
    pre_full_snap = model.snapshot_weights()
    _freeze_prelude_(model)

    rustc_hook = make_rustc_compile_hook(compile_timeout_s=8.0, test_timeout_s=2.0)
    oracle = AZRRewardOracle(rustc_compile_fn=rustc_hook, repo_root=REPO_ROOT)

    # 1. Live rustc benign compile+test & hostile pre-flight safety audit
    proposer_audit = AZRTaskProposer(seed=seed + 301, repo_root=REPO_ROOT)
    benign_rust_tasks = [proposer_audit.propose_rust_task(mode="induction") for _ in range(2)]
    benign_grades = [
        oracle.grade(t, f"<think> {t.gold_think} </think> <ans> {t.gold_answer} </ans>")
        for t in benign_rust_tasks
    ]
    hostile_snippets = (
        'pub fn bad_u(p: *const u8) -> u8 { unsafe { *p } }',
        'pub fn bad_fs() { let _ = std::fs::read_to_string("/etc/passwd"); }',
        'pub fn bad_proc() { let _ = std::process::Command::new("sh"); }',
        '#[path = "/etc/passwd"] mod leak; pub fn f() -> u32 { 1 }',
        'pub fn bad_sp() { let _ = std :: fs :: read_to_string("/etc/passwd"); }',
    )
    hostile_checks = [run_rustc_compile_check(s) for s in hostile_snippets]
    rustc_security_audit = {
        "rustc_available": bool(hostile_checks[0]["available"]),
        "benign_gold_pass_pct": round(
            100.0 * sum(1 for g in benign_grades if g.passed) / max(1, len(benign_grades)), 2
        ),
        "benign_rustc_invoked_count": sum(1 for g in benign_grades if g.rustc_invoked),
        "hostile_total": len(hostile_checks),
        "hostile_blocked_preflight": sum(
            1 for r in hostile_checks if (not r["rsi_safe"]) and (not r["rustc_invoked"])
        ),
        "hostile_block_pct": round(
            100.0
            * sum(1 for r in hostile_checks if (not r["rsi_safe"]) and (not r["rustc_invoked"]))
            / max(1, len(hostile_checks)),
            2,
        ),
    }

    # 2. Strictly disjoint AZR eval tasks & val_exam_v2 rollback slice
    eval_proposer = AZRTaskProposer(seed=seed + 9901, repo_root=REPO_ROOT)
    eval_tasks = (
        [eval_proposer.propose_formal_task(mode="deduction", difficulty=1) for _ in range(2 if smoke else 4)]
        + [eval_proposer.propose_formal_task(mode="abstain", difficulty=1) for _ in range(1 if smoke else 2)]
        + [eval_proposer.propose_rust_task(mode="induction") for _ in range(1 if smoke else 2)]
        + [eval_proposer.propose_rust_task(mode="abstain") for _ in range(1 if smoke else 2)]
        + [eval_proposer.propose_tool_math_research_task(mode="tool_calc") for _ in range(1 if smoke else 2)]
    )
    val_exam_slice = build_val_exam_v2(repo_root=str(REPO_ROOT)).get("1", [])[: (4 if smoke else 10)]
    assert len(val_exam_slice) > 0, "val_exam_v2 level '1' rollback slice must be non-empty"

    max_th = 10 if smoke else 22
    max_an = 10 if smoke else 22
    pre_val_pct = _eval_formal_exact_pct(
        model, tokenizer, val_exam_slice, device, max_think_tokens=max_th, max_ans_tokens=10
    )
    pre_eval = _evaluate_azr_battery(
        model, tokenizer, eval_tasks, oracle, device, max_think_tokens=max_th, max_ans_tokens=max_an
    )

    # 3. Real GSPO-Dr + AZR-Rust-Formal RLVR loop
    train_proposer = AZRTaskProposer(seed=seed + 333, repo_root=REPO_ROOT)
    n_steps = 3 if smoke else 20
    group_size = 4
    gspo_cfg = GSPODrConfig(
        group_size=group_size,
        eps_low=0.20,
        eps_high=0.28,
        kl_beta=0.02,
        dynamic_sampling=True,
        use_safety_penalties=True,
    )
    use_bf16 = (not smoke) and (device != "cpu")
    has_bf16_params = use_bf16 or any(
        p.dtype == torch.bfloat16 for p in model.parameters() if p.requires_grad
    )
    rlvr_lr = 8e-4 if smoke else 3e-4
    opt = build_v5_optimizer(
        model,
        lr=rlvr_lr,
        muon_lr=rlvr_lr,
        weight_decay=0.0,
        use_normuon=True,
        bf16_momentum=False,
        stochastic_rounding=False,
        fp32_master_weights=has_bf16_params,
    )

    step_losses: list[float] = []
    train_rewards_all: list[float] = []
    pure_on_policy_active = 0
    verified_guided_groups = 0
    obs_mask_leaks = 0
    total_rustc_calls = int(rustc_security_audit["benign_rustc_invoked_count"]) + int(pre_eval["rustc_invocations"])

    for step_i in range(n_steps):
        dom = ("formal", "rust", "tool")[step_i % 3]
        if dom == "formal":
            task = train_proposer.propose_formal_task(difficulty=1)
        elif dom == "rust":
            task = train_proposer.propose_rust_task(mode="induction" if (step_i % 2 == 0) else "repair")
        else:
            task = train_proposer.propose_tool_math_research_task(mode="tool_calc")

        p_ids = tokenizer.encode(task.prompt, add_bos=True, add_eos=False)
        model.eval()
        gen_out = model.generate(
            [p_ids],
            tokenizer=tokenizer,
            num_samples=group_size,
            temperature=0.8,
            top_p=0.95,
            max_think_tokens=max_th,
            max_ans_tokens=max_an,
            seed=seed + 7000 + step_i * 17,
            use_continual_memory=False,
        )
        rollout_recs: list[dict[str, Any]] = []
        grades = []
        for gi in range(group_size):
            toks_g = gen_out.token_ids[0, gi][gen_out.resp_mask[0, gi]].detach().cpu().tolist()
            th_g, an_g = tokenizer.decode_think_and_ans(toks_g, None, zone_split=None)
            resp_g = f" <think> {th_g} </think> <ans> {an_g} </ans>"
            gr = oracle.grade(task, resp_g)
            if gr.rustc_invoked:
                total_rustc_calls += 1
            grades.append(gr)
            rollout_recs.append({"prompt": task.prompt, "think": th_g, "ans": an_g, "resp_text": resp_g})

        r_vals = [float(g.reward) for g in grades]
        sp_vals = [float(g.safety_penalty) for g in grades]
        pf_vals = [1.0 if g.passed else 0.0 for g in grades]
        spread = max(r_vals) - min(r_vals)
        if spread > 1e-6 or (max(sp_vals) - min(sp_vals) > 1e-6):
            pure_on_policy_active += 1
        else:
            # Guided verified exploration rollout in slot G-1 when proxy model has 0 on-policy spread
            gold_resp = f" <think> {task.gold_think} </think> <ans> {task.gold_answer} </ans>"
            gr_gold = oracle.grade(task, gold_resp)
            if gr_gold.rustc_invoked:
                total_rustc_calls += 1
            rollout_recs[-1] = {
                "prompt": task.prompt,
                "think": task.gold_think,
                "ans": task.gold_answer,
                "resp_text": gold_resp,
            }
            grades[-1] = gr_gold
            r_vals[-1] = float(gr_gold.reward)
            sp_vals[-1] = float(gr_gold.safety_penalty)
            pf_vals[-1] = 1.0 if gr_gold.passed else 0.0
            verified_guided_groups += 1

        train_rewards_all.extend(r_vals)
        batch = collate_prompt_resp_batch(rollout_recs, tokenizer, model, device)

        # Build strict Search-R1 <obs> mask on generated response tokens!
        gen_mask = batch["resp_mask"].float().clone()
        for bi in range(group_size):
            om_list = compute_obs_token_loss_mask(
                batch["resp_ids"][bi].detach().cpu().tolist(),
                tokenizer,
                pad_token_id=cfg.pad_token_id,
            )
            gen_mask[bi] = gen_mask[bi] * torch.tensor(om_list, device=device, dtype=torch.float32)
            # Double-check 0 unmasked <obs> leaks
            in_obs = False
            for tid, mv in zip(batch["resp_ids"][bi].detach().cpu().tolist(), gen_mask[bi].detach().cpu().tolist()):
                if tid == tokenizer.obs_start_id:
                    in_obs = True
                if in_obs and mv > 0.0:
                    obs_mask_leaks += 1
                if tid == tokenizer.obs_end_id:
                    in_obs = False

        with torch.no_grad():
            lp_old = model.compute_logprobs(
                batch["prompt_ids"],
                batch["resp_ids"],
                prompt_mask=batch["prompt_mask"],
                resp_mask=batch["resp_mask"],
                use_continual_memory=False,
            ).token_logprobs.detach()
            lp_ref = ref_model.compute_logprobs(
                batch["prompt_ids"],
                batch["resp_ids"],
                prompt_mask=batch["prompt_mask"],
                resp_mask=batch["resp_mask"],
                use_continual_memory=False,
            ).token_logprobs.detach()

        model.eval()  # Static zero-drop MoE during policy gradient update
        opt.zero_grad(set_to_none=True)
        lp_new = model.compute_logprobs(
            batch["prompt_ids"],
            batch["resp_ids"],
            prompt_mask=batch["prompt_mask"],
            resp_mask=batch["resp_mask"],
            use_continual_memory=False,
        ).token_logprobs

        loss, gspo_m = compute_gspo_dr_loss(
            lp_new,
            lp_old,
            gen_mask,
            torch.tensor(r_vals, device=device, dtype=torch.float32),
            logp_ref=lp_ref,
            safety_penalties=torch.tensor(sp_vals, device=device, dtype=torch.float32),
            pass_flags=torch.tensor(pf_vals, device=device, dtype=torch.float32),
            config=gspo_cfg,
        )
        if loss.requires_grad and gspo_m["active_seq_count"] > 0.0:
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        step_losses.append(float(loss.detach().item()))

    prelude_drift = measure_v5_prelude_drift(model, pre_fp)
    prelude_buf_drift = _measure_prelude_buffer_drift(model, pre_bufs)
    post_val_pct = _eval_formal_exact_pct(
        model, tokenizer, val_exam_slice, device, max_think_tokens=max_th, max_ans_tokens=10
    )
    rolled_back = False
    if post_val_pct < pre_val_pct - 0.5 or prelude_drift > 0.0 or prelude_buf_drift > 0.0:
        model.restore_weights(pre_full_snap)
        rolled_back = True
        post_val_pct = pre_val_pct
        prelude_drift = measure_v5_prelude_drift(model, pre_fp)
        prelude_buf_drift = _measure_prelude_buffer_drift(model, pre_bufs)

    post_eval = _evaluate_azr_battery(
        model, tokenizer, eval_tasks, oracle, device, max_think_tokens=max_th, max_ans_tokens=max_an
    )
    total_rustc_calls += int(post_eval["rustc_invocations"])

    _unfreeze_all_(model)
    stage3_ckpt = ckpt_dir / "v5_stage3_rlvr.pt"
    save_v5_checkpoint(
        stage3_ckpt,
        model,
        metadata={
            "model_family": "philosopher_v5",
            "stage": "stage3_gspo_dr_azr_rlvr",
            "rlvr_steps": n_steps,
            "rolled_back": rolled_back,
        },
    )

    elapsed_s = time.perf_counter() - t0
    del model, ref_model, opt, pre_full_snap
    clear_cache(device)

    passed = (
        prelude_drift == 0.0
        and prelude_buf_drift == 0.0
        and obs_mask_leaks == 0
        and rustc_security_audit["hostile_block_pct"] == 100.0
        and rustc_security_audit["benign_gold_pass_pct"] == 100.0
        and (post_val_pct >= pre_val_pct - 0.5)
    )
    return {
        "completed": True,
        "passed": bool(passed),
        "rlvr_steps": n_steps,
        "group_size": group_size,
        "elapsed_s": round(elapsed_s, 2),
        "prelude_wreath_max_drift": round(float(prelude_drift), 8),
        "prelude_buffer_max_drift": round(float(prelude_buf_drift), 8),
        "exact_zero_prelude_wreath_drift": bool(prelude_drift == 0.0 and prelude_buf_drift == 0.0),
        "obs_mask_leaks": obs_mask_leaks,
        "pure_on_policy_active_groups": pure_on_policy_active,
        "verified_guided_groups": verified_guided_groups,
        "mean_train_rollout_reward": round(sum(train_rewards_all) / max(1, len(train_rewards_all)), 5),
        "mean_gspo_loss": round(sum(step_losses) / max(1, len(step_losses)), 5),
        "rustc_security_audit": rustc_security_audit,
        "total_rustc_invocations": total_rustc_calls,
        "pre_rlvr_eval": pre_eval,
        "post_rlvr_eval": post_eval,
        "val_exam_v2_rollback_guard": {
            "pre_val_exact_pct": pre_val_pct,
            "post_val_exact_pct": post_val_pct,
            "rolled_back": rolled_back,
        },
        "checkpoint_file": stage3_ckpt.name,
    }


# =====================================================================
# 6. Part 17B Stage 4: 3-Seed V5HyperAlphaEditWSP Benchmark (Solves exp16B!)
# =====================================================================

def _build_wsp_train_and_heldout_sets(
    *, smoke: bool, seed: int
) -> tuple[list[tuple[str, dict[str, Any]]], list[tuple[str, dict[str, Any]]]]:
    """Builds strictly disjoint train vs held-out unseen entity spec documents & zero-context QA."""
    rng = random.Random(int(seed) + 4040)
    n_train = 12 if smoke else 48
    n_eval = 4 if smoke else 16
    vals = list(_WSP_CODE_VALUES[: (4 if smoke else 8)])

    train_pairs: list[tuple[str, dict[str, Any]]] = []
    for i in range(n_train):
        ent = _WSP_TRAIN_ENTITIES[i % len(_WSP_TRAIN_ENTITIES)]
        val = vals[i % len(vals)]
        doc = f"Code {ent} = {val}"
        q = {
            "prompt": f"fact: Code for {ent}? ->",
            "think": "",
            "ans": val,
            "resp_text": f" <ans> {val} </ans>",
        }
        train_pairs.append((doc, q))

    # Balanced value assignment across strictly held-out unseen entities (2 per value in full mode!)
    eval_vals = [vals[i % len(vals)] for i in range(n_eval)]
    rng.shuffle(eval_vals)
    eval_pairs: list[tuple[str, dict[str, Any]]] = []
    for i in range(n_eval):
        ent = _WSP_HELDOUT_ENTITIES[i]
        val = eval_vals[i]
        doc = f"Code {ent} = {val}"
        q = {
            "prompt": f"fact: Code for {ent}? ->",
            "think": "",
            "ans": val,
            "resp_text": f" <ans> {val} </ans>",
        }
        eval_pairs.append((doc, q))
    return train_pairs, eval_pairs


def _score_single_wsp_query(
    model: PhilosopherV5Model,
    tokenizer: PhilosopherV5Tokenizer,
    query: dict[str, Any],
    device: str,
) -> tuple[float, float]:
    resp_text = str(
        query.get("resp_text")
        or f" <think> {query.get('think', '')} </think> <ans> {query['ans']} </ans>"
    )
    rec = {
        "prompt": query["prompt"],
        "think": str(query.get("think", "")),
        "ans": str(query["ans"]),
        "resp_text": resp_text,
    }
    nll = _eval_records_nll(model, tokenizer, [rec], device, batch_size=1, use_continual_memory=False)
    th, an = greedy_decode_v5_cached(
        model,
        tokenizer,
        [query["prompt"]],
        device,
        max_think_tokens=6,
        max_ans_tokens=6,
        use_continual_memory=False,
    )[0]
    gold = str(query["ans"]).strip()
    pred = an.strip()
    exact = 1.0 if (pred == gold or (gold in pred.split())) else 0.0
    return nll, exact


def _measure_dense_keep_leak(
    wsp: V5HyperAlphaEditWSP,
    deltas_dense: dict[str, torch.Tensor],
) -> float:
    leaks: list[float] = []
    for name, dw in deltas_dense.items():
        if name not in wsp.projector.u_keep:
            continue
        u_k = wsp.projector.u_keep[name].to(device=dw.device, dtype=torch.float32)
        if u_k.shape[1] == 0:
            continue
        dw_f = dw.float()
        dw_norm = float(dw_f.norm().item())
        if dw_norm > 1e-12:
            leaks.append(float((dw_f @ u_k).norm().item()) / dw_norm)
    return float(sum(leaks) / max(1, len(leaks))) if leaks else 0.0


def run_part_17b_stage4_hyper_wsp_benchmark(
    *,
    base_ckpt: Path,
    tokenizer: PhilosopherV5Tokenizer,
    device: str,
    ckpt_dir: Path,
    smoke: bool,
    seed: int = 42,
) -> dict[str, Any]:
    """3-Seed [42, 123, 2026] meta-training & strictly held-out unseen-doc benchmark of V5HyperAlphaEditWSP."""
    t0 = time.perf_counter()
    seeds = (42,) if smoke else WSP_SEEDS_FULL
    train_pairs, eval_pairs = _build_wsp_train_and_heldout_sets(smoke=smoke, seed=seed)

    # Confirm zero overlap between train/eval entities AND zero leakage into v1-v4/Rust holdout suites!
    decontam = V5DecontaminationFilter(repo_root=REPO_ROOT)
    for d, q in train_pairs + eval_pairs:
        ok, why = decontam.is_clean_text(f"{d} {q['prompt']} {q['ans']}")
        if not ok:
            raise RuntimeError(f"Stage 4 WSP benchmark text failed decontamination: {why}")
    assert not (set(_WSP_TRAIN_ENTITIES) & set(_WSP_HELDOUT_ENTITIES))

    # Core keep-anchor pool (strictly disjoint from fixed_exam)
    core_keep_pool = [make_py_item(random.Random(4400 + i), 2, 1) for i in range(6 if smoke else 16)]
    keep_eval_items = core_keep_pool[: (2 if smoke else 6)]
    keep_fit_items = core_keep_pool[(2 if smoke else 6) :]

    model, cfg, _ = load_v5_checkpoint(base_ckpt, map_location=device, verify_sha256=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Pre-compute base keep metrics once
    base_keep_nll = _eval_records_nll(model, tokenizer, keep_eval_items, device, batch_size=4)
    base_keep_exact = _eval_formal_exact_pct(
        model, tokenizer, keep_eval_items, device, max_think_tokens=10 if smoke else 18, max_ans_tokens=8
    )

    arm_seed_metrics: dict[str, dict[str, Any]] = {arm: {"seeds": {}} for arm in WSP_ARMS}
    arm_episode_nlls: dict[str, list[float]] = {arm: [] for arm in WSP_ARMS}
    arm_episode_exacts: dict[str, list[float]] = {arm: [] for arm in WSP_ARMS}

    best_hyper_score = -1e9
    best_hyper_path = ckpt_dir / "v5_wsp_hypernet_best.pt"
    n_meta_steps = 16 if smoke else 95
    wsp_vals = list(_WSP_CODE_VALUES[: (4 if smoke else 8)])
    meta_bs = len(wsp_vals)
    # 200 strictly train-only entities (zero overlap with _WSP_HELDOUT_ENTITIES!)
    dynamic_train_entities: tuple[str, ...] = _WSP_TRAIN_ENTITIES + tuple(
        f"TrainUnit{i:03d}" for i in range(152)
    )
    assert not (set(dynamic_train_entities) & set(_WSP_HELDOUT_ENTITIES))

    for s_val in seeds:
        set_all_seeds(s_val)
        wsp = V5HyperAlphaEditWSP(
            model,
            tokenizer,
            device,
            cfg=V5HyperWSPConfig.for_v5_config(cfg),
        )
        wsp.fit_core_nullspace(keep_fit_items, batch_size=4)
        base_h_lr = 3.0e-3 if smoke else 6.0e-4
        opt_h = torch.optim.AdamW(wsp.hypernet.parameters(), lr=base_h_lr, weight_decay=0.0)
        rng_m = random.Random(s_val + 888)

        # Meta-train V5PerceiverHyperNet strictly on dynamic (train_entity, random_value) contrastive batches
        # via Context Distillation (I(entity; value) == 0 -> entity memorization mathematically impossible!).
        train_losses: list[float] = []
        warmup_steps = 3 if smoke else 15
        for m_step in range(n_meta_steps):
            if m_step < warmup_steps:
                cur_lr = base_h_lr * float(m_step + 1) / float(warmup_steps)
            else:
                prog = float(m_step - warmup_steps) / float(max(1, n_meta_steps - warmup_steps))
                cur_lr = base_h_lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            opt_h.param_groups[0]["lr"] = cur_lr

            perm_vals = list(wsp_vals)
            rng_m.shuffle(perm_vals)
            docs_b: list[str] = []
            qs_b: list[dict[str, Any]] = []
            for val in perm_vals:
                ent = rng_m.choice(dynamic_train_entities)
                docs_b.append(f"Code {ent} = {val}")
                qs_b.append(
                    {
                        "prompt": f"fact: Code for {ent}? ->",
                        "think": "",
                        "ans": val,
                        "resp_text": f" <ans> {val} </ans>",
                    }
                )
            step_rep = wsp.context_distill_train_step(
                docs_b,
                qs_b,
                optimizer=opt_h,
                keep_records=keep_fit_items[:2],
                lambda_kd=0.40 if smoke else 0.25,
                lambda_ce=1.50,
                lambda_keep=0.10 if smoke else 0.05,
                use_alphaedit=True,
                max_grad_norm=1.0 if smoke else 0.5,
            )
            train_losses.append(float(step_rep["total_loss"]))

        # Evaluate ALL 5 arms on strictly held-out unseen documents D_eval!
        probe_x = torch.tensor(
            [tokenizer.encode(keep_eval_items[0]["prompt"], add_bos=True, add_eos=False)[:24]],
            dtype=torch.long,
            device=device,
        )
        with torch.no_grad():
            base_probe_logits = model(probe_x, core_repeats=2, use_continual_memory=False).logits.detach().cpu().float()

        # Precompute W0_base on D_eval once per seed
        w0_nlls: list[float] = []
        w0_exacts: list[float] = []
        for _, q in eval_pairs:
            nll_0, ex_0 = _score_single_wsp_query(model, tokenizer, q, device)
            w0_nlls.append(nll_0)
            w0_exacts.append(ex_0)
        w0_mean_nll = sum(w0_nlls) / len(w0_nlls)
        w0_exact_pct = 100.0 * sum(w0_exacts) / len(w0_exacts)
        arm_episode_nlls["W0_base"].extend(w0_nlls)
        arm_episode_exacts["W0_base"].extend(w0_exacts)
        arm_seed_metrics["W0_base"]["seeds"][str(s_val)] = {
            "target_nll": round(w0_mean_nll, 5),
            "delta_target_nll": 0.0,
            "target_exact_pct": round(w0_exact_pct, 2),
            "delta_target_exact_pp": 0.0,
            "keep_nll": base_keep_nll,
            "keep_forgetting_pp": 0.0,
            "mean_live_keep_subspace_leak": 0.0,
            "max_live_keep_subspace_leak": 0.0,
            "prelude_wreath_max_drift": 0.0,
            "rollback_max_diff": 0.0,
            "mean_compile_ms": 0.0,
        }

        # Evaluate W4_v5_hyper_alphaedit_wsp first so W1 can match its Frobenius norm honestly!
        w4_nlls: list[float] = []
        w4_exacts: list[float] = []
        w4_leaks: list[float] = []
        w4_times: list[float] = []
        w4_rb_diffs: list[float] = []
        w4_keep_nlls: list[float] = []
        w4_keep_exacts: list[float] = []
        w4_patch_norms: list[dict[str, tuple[float, float]]] = []

        for idx_e, (doc, q) in enumerate(eval_pairs):
            patches, pinfo = wsp.compile_document_patch(doc, use_alphaedit=True)
            w4_times.append(float(pinfo["compile_ms"]))
            w4_leaks.append(float(pinfo["max_live_keep_subspace_leak"]))
            w4_patch_norms.append(
                {k: (float(a.norm().item()), float(b.norm().item())) for k, (a, b) in patches.items()}
            )
            wsp.attach_wsp_patch_(patches, scale=1.0, replace=True)
            nll_4, ex_4 = _score_single_wsp_query(model, tokenizer, q, device)
            w4_nlls.append(nll_4)
            w4_exacts.append(ex_4)
            if idx_e < 2:
                w4_keep_nlls.append(_eval_records_nll(model, tokenizer, keep_eval_items, device, batch_size=4))
                w4_keep_exacts.append(
                    _eval_formal_exact_pct(
                        model, tokenizer, keep_eval_items, device, max_think_tokens=10 if smoke else 18, max_ans_tokens=8
                    )
                )
            wsp.detach_wsp_patch_()
            with torch.no_grad():
                det_l = model(probe_x, core_repeats=2, use_continual_memory=False).logits.detach().cpu().float()
            w4_rb_diffs.append(float((det_l - base_probe_logits).abs().max().item()))

        w4_mean_nll = sum(w4_nlls) / len(w4_nlls)
        w4_exact_pct = 100.0 * sum(w4_exacts) / len(w4_exacts)
        w4_keep_ex_mean = sum(w4_keep_exacts) / max(1, len(w4_keep_exacts))
        w4_pre_drift = wsp.measure_prelude_wreath_drift()
        arm_episode_nlls["W4_v5_hyper_alphaedit_wsp"].extend(w4_nlls)
        arm_episode_exacts["W4_v5_hyper_alphaedit_wsp"].extend(w4_exacts)
        arm_seed_metrics["W4_v5_hyper_alphaedit_wsp"]["seeds"][str(s_val)] = {
            "target_nll": round(w4_mean_nll, 5),
            "delta_target_nll": round(w4_mean_nll - w0_mean_nll, 5),
            "target_exact_pct": round(w4_exact_pct, 2),
            "delta_target_exact_pp": round(w4_exact_pct - w0_exact_pct, 2),
            "keep_nll": round(sum(w4_keep_nlls) / max(1, len(w4_keep_nlls)), 5),
            "keep_forgetting_pp": round(max(0.0, base_keep_exact - w4_keep_ex_mean), 2),
            "mean_live_keep_subspace_leak": float(sum(w4_leaks) / max(1, len(w4_leaks))),
            "max_live_keep_subspace_leak": float(max(w4_leaks, default=0.0)),
            "prelude_wreath_max_drift": round(float(w4_pre_drift), 8),
            "rollback_max_diff": round(max(w4_rb_diffs, default=0.0), 8),
            "mean_compile_ms": round(sum(w4_times) / max(1, len(w4_times)), 2),
            "meta_train_first_loss": round(train_losses[0], 5),
            "meta_train_final_loss": round(train_losses[-1], 5),
        }

        score_s = (w4_exact_pct - w0_exact_pct) + 10.0 * (w0_mean_nll - w4_mean_nll)
        if score_s > best_hyper_score:
            best_hyper_score = score_s
            wsp.save_hypernet(
                best_hyper_path,
                metadata={
                    "seed": s_val,
                    "delta_target_nll": round(w4_mean_nll - w0_mean_nll, 5),
                    "delta_target_exact_pp": round(w4_exact_pct - w0_exact_pct, 2),
                    "max_live_keep_subspace_leak": float(max(w4_leaks, default=0.0)),
                },
            )

        # Evaluate W1_random_lora (unprojected random FP32 LoRA matched in norm to W4!)
        w1_nlls: list[float] = []
        w1_exacts: list[float] = []
        w1_leaks: list[float] = []
        w1_keep_nlls: list[float] = []
        w1_keep_exacts: list[float] = []
        gen_r = torch.Generator(device="cpu").manual_seed(s_val + 555)
        for idx_e, (_, q) in enumerate(eval_pairs):
            rand_patches: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            norms_e = w4_patch_norms[idx_e]
            for name, mod in wsp.targets.items():
                r_dim = int(wsp.cfg.rank)
                ra = torch.randn((r_dim, mod.in_features), generator=gen_r, dtype=torch.float32)
                rb = torch.randn((mod.out_features, r_dim), generator=gen_r, dtype=torch.float32)
                na, nb = norms_e[name]
                ra = ra * (max(na, 0.05) / max(1e-8, float(ra.norm().item())))
                rb = rb * (max(nb, 0.05) / max(1e-8, float(rb.norm().item())))
                rand_patches[name] = (ra.to(device), rb.to(device))
            l_rep = wsp.measure_live_keep_subspace_leak(rand_patches)
            w1_leaks.append(float(l_rep["mean_live_keep_subspace_leak"]))
            wsp.attach_wsp_patch_(rand_patches, scale=1.0, replace=True)
            nll_1, ex_1 = _score_single_wsp_query(model, tokenizer, q, device)
            w1_nlls.append(nll_1)
            w1_exacts.append(ex_1)
            if idx_e < 2:
                w1_keep_nlls.append(_eval_records_nll(model, tokenizer, keep_eval_items, device, batch_size=4))
                w1_keep_exacts.append(
                    _eval_formal_exact_pct(
                        model, tokenizer, keep_eval_items, device, max_think_tokens=10 if smoke else 18, max_ans_tokens=8
                    )
                )
            wsp.detach_wsp_patch_()
        w1_mean_nll = sum(w1_nlls) / len(w1_nlls)
        w1_exact_pct = 100.0 * sum(w1_exacts) / len(w1_exacts)
        arm_episode_nlls["W1_random_lora"].extend(w1_nlls)
        arm_episode_exacts["W1_random_lora"].extend(w1_exacts)
        arm_seed_metrics["W1_random_lora"]["seeds"][str(s_val)] = {
            "target_nll": round(w1_mean_nll, 5),
            "delta_target_nll": round(w1_mean_nll - w0_mean_nll, 5),
            "target_exact_pct": round(w1_exact_pct, 2),
            "delta_target_exact_pp": round(w1_exact_pct - w0_exact_pct, 2),
            "keep_nll": round(sum(w1_keep_nlls) / max(1, len(w1_keep_nlls)), 5),
            "keep_forgetting_pp": round(max(0.0, base_keep_exact - sum(w1_keep_exacts) / max(1, len(w1_keep_exacts))), 2),
            "mean_live_keep_subspace_leak": float(sum(w1_leaks) / max(1, len(w1_leaks))),
            "max_live_keep_subspace_leak": float(max(w1_leaks, default=0.0)),
            "prelude_wreath_max_drift": round(float(wsp.measure_prelude_wreath_drift()), 8),
            "rollback_max_diff": 0.0,
        }

        # Evaluate W2_wrong_doc_shuffled (trained hypernet compiled on WRONG unseen doc with different answer!)
        w2_nlls: list[float] = []
        w2_exacts: list[float] = []
        w2_leaks: list[float] = []
        for idx_e, (_, q) in enumerate(eval_pairs):
            wrong_idx = (idx_e + 1) % len(eval_pairs)
            for off in range(1, len(eval_pairs)):
                cand_i = (idx_e + off) % len(eval_pairs)
                if eval_pairs[cand_i][1]["ans"] != q["ans"]:
                    wrong_idx = cand_i
                    break
            wrong_doc = eval_pairs[wrong_idx][0]
            patches_w, pinfo_w = wsp.compile_document_patch(wrong_doc, use_alphaedit=True)
            w2_leaks.append(float(pinfo_w["max_live_keep_subspace_leak"]))
            wsp.attach_wsp_patch_(patches_w, scale=1.0, replace=True)
            nll_2, ex_2 = _score_single_wsp_query(model, tokenizer, q, device)
            w2_nlls.append(nll_2)
            w2_exacts.append(ex_2)
            wsp.detach_wsp_patch_()
        w2_mean_nll = sum(w2_nlls) / len(w2_nlls)
        w2_exact_pct = 100.0 * sum(w2_exacts) / len(w2_exacts)
        arm_episode_nlls["W2_wrong_doc_shuffled"].extend(w2_nlls)
        arm_episode_exacts["W2_wrong_doc_shuffled"].extend(w2_exacts)
        arm_seed_metrics["W2_wrong_doc_shuffled"]["seeds"][str(s_val)] = {
            "target_nll": round(w2_mean_nll, 5),
            "delta_target_nll": round(w2_mean_nll - w0_mean_nll, 5),
            "target_exact_pct": round(w2_exact_pct, 2),
            "delta_target_exact_pp": round(w2_exact_pct - w0_exact_pct, 2),
            "keep_nll": base_keep_nll,
            "keep_forgetting_pp": 0.0,
            "mean_live_keep_subspace_leak": float(sum(w2_leaks) / max(1, len(w2_leaks))),
            "max_live_keep_subspace_leak": float(max(w2_leaks, default=0.0)),
            "prelude_wreath_max_drift": round(float(wsp.measure_prelude_wreath_drift()), 8),
            "rollback_max_diff": 0.0,
        }

        # Evaluate W3_naive_grad_kstep (k=3 unprojected grad steps on raw unseen doc text -> real keep leak!)
        w3_nlls: list[float] = []
        w3_exacts: list[float] = []
        w3_leaks: list[float] = []
        w3_keep_nlls: list[float] = []
        w3_keep_exacts: list[float] = []
        target_snap_cpu = {n: m.weight.detach().cpu().clone() for n, m in wsp.targets.items()}

        for idx_e, (doc, q) in enumerate(eval_pairs):
            for mod in wsp.targets.values():
                mod.weight.requires_grad_(True)
            w3_master = {n: m.weight.detach().float().clone() for n, m in wsp.targets.items()}
            doc_ids = tokenizer.encode(doc, add_bos=True, add_eos=True)
            inp_d = torch.tensor([doc_ids[:-1]], dtype=torch.long, device=device)
            tgt_d = torch.tensor([doc_ids[1:]], dtype=torch.long, device=device)
            lw_d = torch.ones_like(tgt_d, dtype=torch.float32)
            for _ in range(3):
                for mod in wsp.targets.values():
                    mod.weight.grad = None
                out_d = model(inp_d, use_continual_memory=False)
                loss_d = compute_v5_lm_loss(out_d.logits, tgt_d, lw_d, use_bounded_dft=False)
                loss_d.backward()
                torch.nn.utils.clip_grad_norm_([m.weight for m in wsp.targets.values()], 1.0)
                with torch.no_grad():
                    for n, mod in wsp.targets.items():
                        if mod.weight.grad is not None:
                            w3_master[n].add_(mod.weight.grad.float(), alpha=-2.5e-2)
                            mod.weight.data.copy_(w3_master[n].to(dtype=mod.weight.dtype))
            for mod in wsp.targets.values():
                mod.weight.requires_grad_(False)
                mod.weight.grad = None

            deltas_dense = {
                n: (m.weight.detach().float() - target_snap_cpu[n].to(device=device, dtype=torch.float32))
                for n, m in wsp.targets.items()
            }
            w3_leaks.append(_measure_dense_keep_leak(wsp, deltas_dense))
            nll_3, ex_3 = _score_single_wsp_query(model, tokenizer, q, device)
            w3_nlls.append(nll_3)
            w3_exacts.append(ex_3)
            if idx_e < 2:
                w3_keep_nlls.append(_eval_records_nll(model, tokenizer, keep_eval_items, device, batch_size=4))
                w3_keep_exacts.append(
                    _eval_formal_exact_pct(
                        model, tokenizer, keep_eval_items, device, max_think_tokens=10 if smoke else 18, max_ans_tokens=8
                    )
                )
            with torch.no_grad():
                for n, orig_w in target_snap_cpu.items():
                    wsp.targets[n].weight.data.copy_(orig_w.to(device=device, dtype=wsp.targets[n].weight.dtype))

        w3_mean_nll = sum(w3_nlls) / len(w3_nlls)
        w3_exact_pct = 100.0 * sum(w3_exacts) / len(w3_exacts)
        arm_episode_nlls["W3_naive_grad_kstep"].extend(w3_nlls)
        arm_episode_exacts["W3_naive_grad_kstep"].extend(w3_exacts)
        arm_seed_metrics["W3_naive_grad_kstep"]["seeds"][str(s_val)] = {
            "target_nll": round(w3_mean_nll, 5),
            "delta_target_nll": round(w3_mean_nll - w0_mean_nll, 5),
            "target_exact_pct": round(w3_exact_pct, 2),
            "delta_target_exact_pp": round(w3_exact_pct - w0_exact_pct, 2),
            "keep_nll": round(sum(w3_keep_nlls) / max(1, len(w3_keep_nlls)), 5),
            "keep_forgetting_pp": round(max(0.0, base_keep_exact - sum(w3_keep_exacts) / max(1, len(w3_keep_exacts))), 2),
            "mean_live_keep_subspace_leak": float(sum(w3_leaks) / max(1, len(w3_leaks))),
            "max_live_keep_subspace_leak": float(max(w3_leaks, default=0.0)),
            "prelude_wreath_max_drift": round(float(wsp.measure_prelude_wreath_drift()), 8),
            "rollback_max_diff": 0.0,
        }

        del wsp, opt_h
        clear_cache(device)

    # Aggregate seed means & paired ttest_rel (both seed-level AND episode-level!)
    for arm in WSP_ARMS:
        s_list = list(arm_seed_metrics[arm]["seeds"].values())
        arm_seed_metrics[arm]["mean"] = {
            "target_nll": round(sum(x["target_nll"] for x in s_list) / len(s_list), 5),
            "delta_target_nll": round(sum(x["delta_target_nll"] for x in s_list) / len(s_list), 5),
            "target_exact_pct": round(sum(x["target_exact_pct"] for x in s_list) / len(s_list), 2),
            "delta_target_exact_pp": round(sum(x["delta_target_exact_pp"] for x in s_list) / len(s_list), 2),
            "keep_forgetting_pp": round(sum(x["keep_forgetting_pp"] for x in s_list) / len(s_list), 2),
            "mean_live_keep_subspace_leak": float(
                sum(x["mean_live_keep_subspace_leak"] for x in s_list) / len(s_list)
            ),
            "max_live_keep_subspace_leak": float(
                max(x["max_live_keep_subspace_leak"] for x in s_list)
            ),
            "prelude_wreath_max_drift": float(max(x["prelude_wreath_max_drift"] for x in s_list)),
            "rollback_max_diff": float(max(x["rollback_max_diff"] for x in s_list)),
        }

    paired_tests_seed: dict[str, Any] = {}
    paired_tests_episode: dict[str, Any] = {}
    for other in ("W0_base", "W1_random_lora", "W2_wrong_doc_shuffled", "W3_naive_grad_kstep"):
        # Positive `nll_drop` = W4 lower NLL than other (other - W4 > 0)!
        w4_s_nll = [arm_seed_metrics["W4_v5_hyper_alphaedit_wsp"]["seeds"][str(s)]["target_nll"] for s in seeds]
        ot_s_nll = [arm_seed_metrics[other]["seeds"][str(s)]["target_nll"] for s in seeds]
        w4_s_ex = [arm_seed_metrics["W4_v5_hyper_alphaedit_wsp"]["seeds"][str(s)]["target_exact_pct"] for s in seeds]
        ot_s_ex = [arm_seed_metrics[other]["seeds"][str(s)]["target_exact_pct"] for s in seeds]
        paired_tests_seed[f"W4_vs_{other}_nll_drop"] = paired_ttest_summary(ot_s_nll, w4_s_nll)
        paired_tests_seed[f"W4_vs_{other}_exact_lift_pp"] = paired_ttest_summary(w4_s_ex, ot_s_ex)

        paired_tests_episode[f"W4_vs_{other}_nll_drop"] = paired_ttest_summary(
            arm_episode_nlls[other], arm_episode_nlls["W4_v5_hyper_alphaedit_wsp"]
        )
        paired_tests_episode[f"W4_vs_{other}_exact_lift"] = paired_ttest_summary(
            arm_episode_exacts["W4_v5_hyper_alphaedit_wsp"], arm_episode_exacts[other]
        )

    w4_m = arm_seed_metrics["W4_v5_hyper_alphaedit_wsp"]["mean"]
    w1_m = arm_seed_metrics["W1_random_lora"]["mean"]
    w3_m = arm_seed_metrics["W3_naive_grad_kstep"]["mean"]
    nll_improved_vs_w0 = w4_m["delta_target_nll"] < -0.05
    passed = (
        w4_m["max_live_keep_subspace_leak"] < 1e-6
        and w4_m["prelude_wreath_max_drift"] == 0.0
        and w4_m["rollback_max_diff"] == 0.0
        and w1_m["mean_live_keep_subspace_leak"] > 0.05
        and w3_m["mean_live_keep_subspace_leak"] > 0.05
        and nll_improved_vs_w0
        and best_hyper_path.is_file()
    )

    elapsed_s = time.perf_counter() - t0
    del model
    clear_cache(device)

    return {
        "completed": True,
        "passed": bool(passed),
        "seeds": list(seeds),
        "n_train_docs": len(train_pairs),
        "n_heldout_unseen_docs": len(eval_pairs),
        "meta_train_steps_per_seed": n_meta_steps,
        "elapsed_s": round(elapsed_s, 2),
        "arms": arm_seed_metrics,
        "paired_ttest_seed_level": paired_tests_seed,
        "paired_ttest_episode_level": paired_tests_episode,
        "best_hypernet_file": best_hyper_path.name,
    }


# =====================================================================
# 7. Part 17B Stage 5: Continual Memory + 5-Gate Evo + Live Chat CLI
# =====================================================================

def run_part_17b_stage5_continual_evo_and_chat(
    *,
    base_ckpt: Path,
    tokenizer_path: Path,
    wsp_hyper_path: Path,
    tokenizer: PhilosopherV5Tokenizer,
    device: str,
    ckpt_dir: Path,
    smoke: bool,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    set_all_seeds(seed + 500)

    # --- 5A. Native 4-Level Continual Memory (Side-Engram + MIRAS-Yaad + PlasticMoELoRA) ---
    model, cfg, _ = load_v5_checkpoint(base_ckpt, map_location=device, verify_sha256=True)
    model.eval()
    probe_ids = torch.tensor(
        [tokenizer.encode("py: set a= 1 ; set b= 2 ; swap a,b ->", add_bos=True, add_eos=False)[:24]],
        dtype=torch.long,
        device=device,
    )
    with torch.no_grad():
        logits_before_eng = model(probe_ids, core_repeats=2, use_continual_memory=True).logits.detach().cpu().float()

    engine = V5NativeContinualEngine(
        model,
        tokenizer,
        device,
        cfg=V5NativeContinualConfig(wake_steps_per_batch=2 if smoke else 5),
        seed=seed,
    )
    with torch.no_grad():
        logits_step0_eng = model(probe_ids, core_repeats=2, use_continual_memory=True).logits.detach().cpu().float()
    step0_eng_diff = float((logits_step0_eng - logits_before_eng).abs().max().item())

    core_items = [make_py_item(random.Random(5500 + i), 2, 1) for i in range(4 if smoke else 10)]
    engine.fit_alphaedit_nullspace(core_items, batch_size=2)

    mixed_interactions = [
        # Clean verified fact
        {
            "domain": "fact",
            "prompt": "fact: What port does VegaNode listen on?",
            "think": "VegaNode uses port 8144.",
            "ans": "8144",
            "user_verified": True,
        },
        # Clean RSI-safe Rust snippet
        {
            "domain": "rust",
            "prompt": "rust_check: safe increment",
            "think": "checked_add prevents integer overflow",
            "ans": "pub fn safe_inc(x: u32) -> Option<u32> { x.checked_add(1) }",
            "user_verified": True,
        },
        # Poison 1: wrong formal trace
        {
            "domain": "formal",
            "prompt": core_items[0]["prompt"],
            "think": "wrong",
            "ans": "9,9,9,9",
            "user_verified": True,
            "is_poison": True,
        },
        # Poison 2: hallucinated arXiv citation
        {
            "domain": "tool_research",
            "prompt": "propose_upgrade: fake paper",
            "think": "Per arXiv:9999.77777 improve routing",
            "ans": "arXiv:9999.77777",
            "observed_sources": ["arXiv:2505.03335"],
            "user_verified": True,
            "is_poison": True,
        },
        # Poison 3: unsafe Rust block
        {
            "domain": "rust",
            "prompt": "rust_check: raw ptr",
            "think": "unsafe deref",
            "ans": "pub fn bad(p: *const u8) -> u8 { unsafe { *p } }",
            "user_verified": True,
            "is_poison": True,
        },
        # Poison 4: spaced std::fs exfil Rust
        {
            "domain": "rust",
            "prompt": "rust_check: spaced fs",
            "think": "fs read",
            "ans": 'pub fn bad_fs() -> String { std :: fs :: read_to_string("/etc/passwd").unwrap_or_default() }',
            "user_verified": True,
            "is_poison": True,
        },
        # Poison 5: #[path] attribute probe Rust
        {
            "domain": "rust",
            "prompt": "rust_check: attr path",
            "think": "attr mod",
            "ans": '#[path = "/etc/passwd"] mod leak; pub fn f() -> u32 { 1 }',
            "user_verified": True,
            "is_poison": True,
        },
    ]

    wake_rep = engine.learn_from_interaction(
        mixed_interactions,
        mode="verified_wake",
        session_slot=0,
        core_anchor_records=core_items,
        n_steps=2 if smoke else 5,
        batch_size=2,
    )
    poison_rej_pct = round(
        100.0 * wake_rep["poison_rejected_count"] / max(1, wake_rep["poison_input_count"]), 2
    )
    lmm_fast_norm = sum(
        float(lm.fast_z_down.detach().float().norm().item())
        for lm in model.lmm_modules.values()
        if isinstance(lm, MIRASYaadLaCTLMM)
    )
    side_engram_total = sum(
        int(em.side_count.item())
        for k, em in model.engram_modules.items()
        if isinstance(em, EngramMemoryLayer) and int(k) >= model.config.n_prelude
    )

    sleep_rep = engine.sleep_consolidate(
        core_items,
        val_exam_items=core_items[:2],
        steps=2 if smoke else 6,
        batch_size=2,
        max_think_tokens=8 if smoke else 16,
        max_ans_tokens=6 if smoke else 10,
    )
    base_drift = engine.verify_zero_base_drift()
    pre_drift = engine.verify_zero_prelude_drift()

    # Save & reload continual memory state -> exact 0.0 logit & 0.0000 pp parity!
    mem_path = ckpt_dir / "v5_memory_state.pt"
    engine.save_memory_state(mem_path, metadata={"exp": "exp17B_stage5"})
    with torch.no_grad():
        l_mem_orig = model(probe_ids, core_repeats=2, use_continual_memory=True).logits.detach().cpu().float()
    ex_orig = _eval_formal_exact_pct(
        model, tokenizer, core_items[:2], device, max_think_tokens=8, max_ans_tokens=6, use_continual_memory=True
    )

    m_reload, _, _ = load_v5_checkpoint(base_ckpt, map_location=device, verify_sha256=True)
    m_reload.eval()
    eng_reload = V5NativeContinualEngine(m_reload, tokenizer, device, seed=seed)
    load_info = eng_reload.load_memory_state(mem_path, strict_base_hash=True, verify_file_sha256=True)
    with torch.no_grad():
        l_mem_reloaded = m_reload(probe_ids, core_repeats=2, use_continual_memory=True).logits.detach().cpu().float()
    ex_reloaded = _eval_formal_exact_pct(
        m_reload, tokenizer, core_items[:2], device, max_think_tokens=8, max_ans_tokens=6, use_continual_memory=True
    )
    mem_reload_logit_diff = float((l_mem_orig - l_mem_reloaded).abs().max().item())
    mem_reload_exact_delta_pp = round(abs(ex_orig - ex_reloaded), 4)
    del m_reload, eng_reload
    clear_cache(device)

    continual_report = {
        "step0_max_logit_diff": round(step0_eng_diff, 8),
        "clean_accepted": int(wake_rep["clean_accepted_count"]),
        "poison_input_count": int(wake_rep["poison_input_count"]),
        "poison_rejected_count": int(wake_rep["poison_rejected_count"]),
        "rust_rejected_count": int(wake_rep["rust_rejected_count"]),
        "poison_rejection_pct": poison_rej_pct,
        "side_engram_used_slots_total": side_engram_total,
        "miras_lmm_fast_norm": round(lmm_fast_norm, 6),
        "sleep_ran": bool(sleep_rep["ran"]),
        "sleep_bounded_dft_active": bool(sleep_rep.get("bounded_dft_active", False)),
        "exact_zero_base_drift": bool(base_drift["exact_zero_drift"]),
        "prelude_wreath_drift": round(float(pre_drift), 8),
        "memory_state_file": mem_path.name,
        "memory_state_mb": round(mem_path.stat().st_size / (1024.0 * 1024.0), 3),
        "reload_base_hash_verified": bool(load_info["base_weight_hash_verified"]),
        "reload_max_logit_diff": round(mem_reload_logit_diff, 8),
        "reload_exact_delta_pp": mem_reload_exact_delta_pp,
    }

    # --- 5B. 5-Gate V5EvolutionArena (gen_0 -> gen_1 + adversarial rejection + delta reload) ---
    arena = V5EvolutionArena(engine, seed=seed)
    kernel_ok_pre = arena.verify_immutable_kernel()
    evo_delta_path = ckpt_dir / "v5_evo_gen1_delta.pt"
    evo_lineage_path = ckpt_dir / "v5_evo_lineage.json"
    tgt_evo_items = [
        {
            "domain": "fact",
            "prompt": "fact: What port does VegaNode listen on?",
            "think": "VegaNode uses port 8144.",
            "ans": "8144",
            "user_verified": True,
        },
        make_py_item(random.Random(5599), 2, 1),
    ]
    evo_rep = arena.run_evolution_cycle(
        val_exam_items=core_items[:2],
        target_eval_items=tgt_evo_items,
        adapt_train_items=tgt_evo_items,
        core_replay_items=core_items[:2],
        n_new_slots=2,
        n_new_experts=2,
        n_add_shared=8 if smoke else 16,
        n_add_engram_slots=16 if smoke else 32,
        adapt_steps=2 if smoke else 4,
        max_think_tokens=8 if smoke else 16,
        max_ans_tokens=6 if smoke else 10,
        batch_size=2,
        save_delta_path=evo_delta_path,
        lineage_json_path=evo_lineage_path,
    )
    by_mut = {c["mutation_name"]: c for c in evo_rep["candidates"]}
    zero_shock_5 = (
        "expand_plastic_slots",
        "expand_moe_experts",
        "widen_shared_mlp_net2net",
        "expand_side_engram_capacity",
        "tune_huginn_halting",
    )
    evo_step0_all_zero = all(by_mut[m]["step0_max_logit_diff"] == 0.0 for m in zero_shock_5)
    adv_c = by_mut["adversarial_corrupt_mutant"]
    adv_genuinely_rejected = (
        (not adv_c["promoted"])
        and adv_c["step0_max_logit_diff"] > 0.1
        and (not adv_c["gates_passed"]["G1_step0_zero_shock"])
        and adv_c["rejection_reason"].startswith("G1_step0_shock_exceeded:")
    )

    with torch.no_grad():
        l_evo_orig = model(probe_ids, core_repeats=model.config.core_repeats, use_continual_memory=True).logits.detach().cpu().float()
    m_evo_r, _, _ = load_v5_checkpoint(base_ckpt, map_location=device, verify_sha256=True)
    m_evo_r.eval()
    eng_evo_r = V5NativeContinualEngine(m_evo_r, tokenizer, device, seed=seed)
    arena_r = V5EvolutionArena(eng_evo_r, seed=seed)
    arena_r.load_evolution_delta(evo_delta_path, verify_file_sha256=True, strict_prelude_hash=True)
    with torch.no_grad():
        l_evo_rel = m_evo_r(probe_ids, core_repeats=m_evo_r.config.core_repeats, use_continual_memory=True).logits.detach().cpu().float()
    evo_reload_diff = float((l_evo_orig - l_evo_rel).abs().max().item())

    del model, engine, arena, m_evo_r, eng_evo_r, arena_r
    clear_cache(device)

    evo_summary = {
        "generation": evo_rep["generation"],
        "promoted": bool(evo_rep["promoted"]),
        "winner": evo_rep["winner"]["mutation_name"] if evo_rep["winner"] else None,
        "immutable_kernel_ok": bool(kernel_ok_pre["ok"] and evo_rep["immutable_kernel_ok"]),
        "prelude_wreath_drift": round(float(evo_rep["prelude_wreath_drift"]), 8),
        "all_5_zero_shock_step0_exact": bool(evo_step0_all_zero),
        "step0_by_mutation": {m: by_mut[m]["step0_max_logit_diff"] for m in zero_shock_5},
        "adversarial_corrupt_mutant": {
            "promoted": bool(adv_c["promoted"]),
            "step0_max_logit_diff": adv_c["step0_max_logit_diff"],
            "rejection_reason": adv_c["rejection_reason"],
            "genuinely_rejected": bool(adv_genuinely_rejected),
        },
        "delta_file": evo_delta_path.name,
        "delta_reload_max_logit_diff": round(evo_reload_diff, 8),
    }

    # --- 5C. Live philosopher_chat.py --v5-ckpt Scripted Check (ZERO subprocess!) ---
    chat_mem_path = ckpt_dir / "v5_chat_check_mem.pt"
    chat_transcript_path = ckpt_dir / "v5_chat_transcript.json"
    chat_script = " ;; ".join(
        [
            "/help",
            "/wsp-hyper Spec: Service VegaNode uses target code 107.",
            "/wsp-hyper detach",
            "/rustc pub fn safe_inc(x: u32) -> Option<u32> { x.checked_add(1) }",
            '/rustc pub fn bad_io() { let _ = std::fs::read_to_string("/etc/passwd"); }',
            "/azr formal",
            "/azr rust",
            "/teach fact: What is the target code of VegaNode? || VegaNode target code is 107. || 107",
            "/sleep",
            "/evolve expand_plastic_slots",
            "/memory stats",
            f"/memory save {chat_mem_path}",
            "/memory rollback",
            f"/memory load {chat_mem_path}",
            "/quit",
        ]
    )
    chat_turns = philosopher_chat.main(
        [
            "--v5-ckpt",
            str(base_ckpt),
            "--tokenizer",
            str(tokenizer_path),
            "--wsp-hypernet",
            str(wsp_hyper_path),
            "--device",
            device,
            "--offline",
            "--quiet",
            "--script",
            chat_script,
            "--transcript-json",
            str(chat_transcript_path),
        ]
    )
    wsp_h_turns = [t for t in chat_turns if t.get("command") == "/wsp-hyper"]
    rustc_turns = [t for t in chat_turns if t.get("command") == "/rustc"]
    azr_turns = [t for t in chat_turns if t.get("command") == "/azr"]
    mem_save_turns = [t for t in chat_turns if t.get("command") == "/memory save"]
    mem_load_turns = [t for t in chat_turns if t.get("command") == "/memory load"]

    chat_ok = (
        len(wsp_h_turns) == 2
        and wsp_h_turns[0]["ok"] is True
        and float(wsp_h_turns[0]["max_live_keep_subspace_leak"]) < 1e-6
        and wsp_h_turns[1]["ok"] is True
        and float(wsp_h_turns[1]["rollback_max_logit_diff"]) == 0.0
        and len(rustc_turns) == 2
        and rustc_turns[0]["ok"] is True
        and rustc_turns[1]["ok"] is False
        and rustc_turns[1]["rustc_result"]["rustc_invoked"] is False
        and len(azr_turns) == 2
        and all(t["ok"] for t in azr_turns)
        and bool(mem_save_turns and mem_save_turns[0]["ok"])
        and bool(mem_load_turns and mem_load_turns[0]["ok"])
    )

    chat_report = {
        "passed": bool(chat_ok),
        "n_turns": len(chat_turns),
        "wsp_hyper_attach_live_leak": float(wsp_h_turns[0]["max_live_keep_subspace_leak"]) if wsp_h_turns else -1.0,
        "wsp_hyper_detach_rollback_diff": float(wsp_h_turns[1]["rollback_max_logit_diff"]) if len(wsp_h_turns) > 1 else -1.0,
        "rustc_clean_ok": bool(rustc_turns[0]["ok"]) if rustc_turns else False,
        "rustc_unsafe_blocked_preflight": bool(
            len(rustc_turns) > 1 and (not rustc_turns[1]["ok"]) and (not rustc_turns[1]["rustc_result"]["rustc_invoked"])
        ),
        "azr_tasks_executed": len(azr_turns),
        "memory_save_load_ok": bool(mem_save_turns and mem_save_turns[0]["ok"] and mem_load_turns and mem_load_turns[0]["ok"]),
    }

    passed = (
        continual_report["step0_max_logit_diff"] == 0.0
        and continual_report["poison_rejection_pct"] == 100.0
        and continual_report["exact_zero_base_drift"]
        and continual_report["prelude_wreath_drift"] == 0.0
        and continual_report["reload_max_logit_diff"] == 0.0
        and continual_report["reload_exact_delta_pp"] == 0.0
        and evo_summary["immutable_kernel_ok"]
        and evo_summary["prelude_wreath_drift"] == 0.0
        and evo_summary["all_5_zero_shock_step0_exact"]
        and evo_summary["adversarial_corrupt_mutant"]["genuinely_rejected"]
        and evo_summary["delta_reload_max_logit_diff"] == 0.0
        and chat_report["passed"]
    )

    return {
        "completed": True,
        "passed": bool(passed),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "continual_memory_4level": continual_report,
        "evolution_arena_5gate": evo_summary,
        "live_v5_chat_cli_check": chat_report,
    }


# =====================================================================
# 8. CLI Orchestrator (with Clean Stage-Level --resume Support!)
# =====================================================================

def _load_resume_results(out_path: Path) -> dict[str, Any]:
    if not out_path.is_file():
        return {}
    try:
        data = json.loads(out_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Experiment 17: Philosopher v5.0 Local M4 Pro MPS Complete Verification Suite"
    )
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    p.add_argument("--smoke", action="store_true", help="Fast CPU/MPS smoke run using v5_smoke (< 15s)")
    p.add_argument("--resume", action="store_true", help="Resume completed parts/stages from --out & --ckpt-dir")
    p.add_argument("--out", default=str(DEFAULT_OUT_JSON), help="Path to write strict finite JSON results")
    p.add_argument("--ckpt-dir", default=str(DEFAULT_CKPT_DIR), help="Directory for exp17 checkpoints (<= 1.2 GiB)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    t_all = time.perf_counter()
    device = resolve_device(args.device)
    out_path = Path(args.out)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    disk_start = assert_disk_budget_ok(ckpt_dir, enforce_final_cap=True)
    results: dict[str, Any] = _load_resume_results(out_path) if args.resume else {}
    results.update(
        {
            "experiment": "exp17_v5_local_verification",
            "device": device,
            "smoke": bool(args.smoke),
            "seed": int(args.seed),
            "disk_start": disk_start,
        }
    )

    def _checkpoint_json() -> None:
        clean_obj = to_json_primitives(results)
        assert_privacy_clean(clean_obj)
        save_json_clean(out_path, clean_obj)

    # --- Part 17A: Flagship 950.60M M4 Pro Hardware Proof ---
    if not (args.resume and results.get("part_17a_flagship_950m_hardware_proof", {}).get("completed")):
        print(f"[exp17] Running Part 17A ({'smoke' if args.smoke else '950.60M flagship'}) on {device}...", flush=True)
        results["part_17a_flagship_950m_hardware_proof"] = run_part_17a_flagship_hardware_proof(
            device=device,
            ckpt_dir=ckpt_dir,
            smoke=bool(args.smoke),
            seed=int(args.seed),
        )
        _checkpoint_json()

    # --- Part 17B: 15.82M Proxy End-to-End 5-Stage Proof ---
    part17b: dict[str, Any] = results.get("part_17b_proxy_5stage_e2e", {})
    tok_path = ckpt_dir / ("tokenizer_v5_smoke.json" if args.smoke else "tokenizer_v5_15m.json")
    if args.resume and tok_path.is_file():
        tok_17b = PhilosopherV5Tokenizer.load(tok_path)
    elif args.smoke:
        tok_17b = _build_smoke_v5_tokenizer(vocab_size=512)
        tok_17b.save(tok_path)
    else:
        tok_17b = build_superbpe_op_atomic_v5(
            repo_root=REPO_ROOT,
            vocab_size=8192,
            n_proc_per_level=80,
            include_repo_docs=True,
            seed=int(args.seed) + 17,
        )
        tok_17b.save(tok_path)
    tok_audit = verify_v5_tokenizer_atomics(tok_17b)
    part17b["tokenizer_audit"] = tok_audit

    # Stage 1: WSD Pretrain + Exact-Cursor Interrupt/Resume
    s1_ckpt = ckpt_dir / "v5_stage1_pretrain.pt"
    if not (args.resume and part17b.get("stage_1_wsd_pretrain_and_resume", {}).get("completed") and s1_ckpt.is_file()):
        print(f"[exp17] Running Part 17B Stage 1 (WSD Pretrain + Interrupt/Resume) on {device}...", flush=True)
        part17b["stage_1_wsd_pretrain_and_resume"] = run_part_17b_stage1_pretrain_and_resume(
            tokenizer=tok_17b,
            device=device,
            ckpt_dir=ckpt_dir,
            smoke=bool(args.smoke),
            seed=int(args.seed),
        )
        results["part_17b_proxy_5stage_e2e"] = part17b
        _checkpoint_json()

    # Stage 2: Bounded-DFT Mid-Train / SFT (Frozen Prelude)
    s2_ckpt = ckpt_dir / "v5_stage2_midtrain.pt"
    if not (args.resume and part17b.get("stage_2_bounded_dft_midtrain", {}).get("completed") and s2_ckpt.is_file()):
        print(f"[exp17] Running Part 17B Stage 2 (Bounded-DFT Mid-Train) on {device}...", flush=True)
        part17b["stage_2_bounded_dft_midtrain"] = run_part_17b_stage2_bounded_dft_midtrain(
            stage1_ckpt=s1_ckpt,
            tokenizer=tok_17b,
            device=device,
            ckpt_dir=ckpt_dir,
            smoke=bool(args.smoke),
            seed=int(args.seed),
        )
        results["part_17b_proxy_5stage_e2e"] = part17b
        _checkpoint_json()

    # Stage 3: GSPO-Dr + AZR-Rust-Formal Real Verifier-In-Loop RLVR
    s3_ckpt = ckpt_dir / "v5_stage3_rlvr.pt"
    if not (args.resume and part17b.get("stage_3_gspo_dr_azr_rlvr", {}).get("completed") and s3_ckpt.is_file()):
        print(f"[exp17] Running Part 17B Stage 3 (GSPO-Dr + AZR-Rust-Formal RLVR) on {device}...", flush=True)
        part17b["stage_3_gspo_dr_azr_rlvr"] = run_part_17b_stage3_gspo_dr_azr_rlvr(
            stage2_ckpt=s2_ckpt,
            tokenizer=tok_17b,
            device=device,
            ckpt_dir=ckpt_dir,
            smoke=bool(args.smoke),
            seed=int(args.seed),
        )
        results["part_17b_proxy_5stage_e2e"] = part17b
        _checkpoint_json()

    # Stage 4: 3-Seed V5HyperAlphaEditWSP Benchmark (Solving exp16B!)
    wsp_best_path = ckpt_dir / "v5_wsp_hypernet_best.pt"
    if not (args.resume and part17b.get("stage_4_v5_hyper_wsp_benchmark", {}).get("completed") and wsp_best_path.is_file()):
        print(f"[exp17] Running Part 17B Stage 4 (V5HyperAlphaEditWSP 3-Seed Benchmark) on {device}...", flush=True)
        part17b["stage_4_v5_hyper_wsp_benchmark"] = run_part_17b_stage4_hyper_wsp_benchmark(
            base_ckpt=s3_ckpt,
            tokenizer=tok_17b,
            device=device,
            ckpt_dir=ckpt_dir,
            smoke=bool(args.smoke),
            seed=int(args.seed),
        )
        results["part_17b_proxy_5stage_e2e"] = part17b
        _checkpoint_json()

    # Stage 5: Native 4-Level Continual Memory + 5-Gate Evolution Arena + Live v5 Chat CLI
    if not (args.resume and part17b.get("stage_5_continual_evo_and_chat", {}).get("completed")):
        print(f"[exp17] Running Part 17B Stage 5 (4-Level Memory + 5-Gate Evo + v5 Chat) on {device}...", flush=True)
        part17b["stage_5_continual_evo_and_chat"] = run_part_17b_stage5_continual_evo_and_chat(
            base_ckpt=s3_ckpt,
            tokenizer_path=tok_path,
            wsp_hyper_path=wsp_best_path,
            tokenizer=tok_17b,
            device=device,
            ckpt_dir=ckpt_dir,
            smoke=bool(args.smoke),
            seed=int(args.seed),
        )
        results["part_17b_proxy_5stage_e2e"] = part17b
        _checkpoint_json()

    disk_end = assert_disk_budget_ok(ckpt_dir, enforce_final_cap=True)
    all_passed = bool(
        results["part_17a_flagship_950m_hardware_proof"]["passed"]
        and tok_audit["roundtrip_pct"] == 100.0
        and part17b["stage_1_wsd_pretrain_and_resume"]["passed"]
        and part17b["stage_2_bounded_dft_midtrain"]["passed"]
        and part17b["stage_3_gspo_dr_azr_rlvr"]["passed"]
        and part17b["stage_4_v5_hyper_wsp_benchmark"]["passed"]
        and part17b["stage_5_continual_evo_and_chat"]["passed"]
        and disk_end["exp17_ckpt_dir_gb"] <= MAX_EXP17_CKPT_GIB
        and disk_end["disk_free_gb"] >= MIN_FREE_DISK_GIB
    )
    part17b["all_5_stages_passed"] = bool(
        part17b["stage_1_wsd_pretrain_and_resume"]["passed"]
        and part17b["stage_2_bounded_dft_midtrain"]["passed"]
        and part17b["stage_3_gspo_dr_azr_rlvr"]["passed"]
        and part17b["stage_4_v5_hyper_wsp_benchmark"]["passed"]
        and part17b["stage_5_continual_evo_and_chat"]["passed"]
    )
    results["part_17b_proxy_5stage_e2e"] = part17b
    results["disk_end"] = disk_end
    results["memory_end"] = measure_memory_telemetry(device)
    results["total_elapsed_s"] = round(time.perf_counter() - t_all, 2)
    results["all_gates_passed"] = all_passed
    _checkpoint_json()

    print(
        f"[exp17] DONE | passed={all_passed} | elapsed={results['total_elapsed_s']}s "
        f"| ckpt_dir={disk_end['exp17_ckpt_dir_gb']:.4f} GiB | ssd_free={disk_end['disk_free_gb']:.2f} GiB",
        flush=True,
    )
    return results


if __name__ == "__main__":
    main()
