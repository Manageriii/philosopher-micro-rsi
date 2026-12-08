#!/usr/bin/env python3
"""Philosopher v5.0 Stage 1 Pretrain & Stage 2 Bounded-DFT Mid-Train / Context-Extension Trainer.

Designed for dual-platform execution across Google Colab NVIDIA H100 80 GB (plus A100 / L4),
Apple Silicon M4 Pro MPS, and CPU CI verification:

  - **Presets:** ``v5_950m_moe_wreath`` (``950.60M`` flagship), ``v5_15m_moe_wreath_proxy``
    (``15.82M`` proxy), and ``v5_smoke`` (``~0.5M`` CPU CI smoke).
  - **Stage 1 (``--stage pretrain``):** Warmup-Stable-Decay (WSD) schedule (Warmup -> Stable ->
    Decay), standard cross-entropy + Search-R1 ``<obs>`` loss masking, ``MTP D = 2``,
    aux-loss-free fine-grained MoE bias balancing, and ``L_train = 2048`` default.
  - **Stage 2 (``--stage midtrain``):** Bounded DFT (``sg(clip(p_t, p_min, 1.0))``,
    ``p_min = 0.06``), optional Dynamic YaRN context extension (``L_train = 4096`` / ``8192``),
    optional ``--freeze-prelude`` locking Prelude ``L0-L5`` Wreath gears at exact ``0.0`` drift,
    and balanced ``stage2_midtrain`` Core/Tool/Research/Rust replay.
  - **H100 80 GB Hardware Optimization:** Automatic CUDA TF32, ``torch.amp.autocast("cuda",
    dtype=torch.bfloat16)``, ``fp32_master_weights=True`` in ``NorMuonAdamW`` (with dtype-preserving
    state reload!), optional block-level ``--compile``, gradient checkpointing, and checkpointed
    **chunked FP32 logit CE + MTP** (``0.50 GiB`` peak logit VRAM vs. ``4+ GiB``!).
  - **Disconnect-Proof Checkpointing & Exact-Cursor Resumption:**
    Saves atomically (``.tmp -> os.replace``) every ``--save-every-steps`` OR ``--save-every-mins``
    (default ``20`` min):
      1. ``v5_deploy_latest.pt`` (+ SHA-256 sidecar, ``weights_only=True``, ``~1.93 GB`` on 950M),
      2. ``v5_train_state_latest.pt`` (+ SHA-256 sidecar, ``weights_only=True`` optimizer + step +
         tokens + WSD phase + RNG state) & ``stream_cursor_latest.json`` (exact ``StreamCursorState``).
    Supports optional ``--drive-dir`` atomic mirror and optional ``--hf-repo`` background upload
    with ``HF_HUB_DISABLE_XET=1``. ``--resume`` checks ``--out-dir -> --drive-dir -> --hf-repo``
    and restores the exact next step and exact stream token cursor with bit-exact parity.

Security & Hygiene Invariants:
  - ZERO ``eval()``, ``exec()``, ``compile()``, ``__import__()``, or ``subprocess``.
  - ZERO hardcoded tokens, API keys, home paths, IPv4 literals, or personal emails.
  - Strict finite RFC-8259 JSON (``allow_nan=False``), ``weights_only=True``, ``--min-free-gib`` guard.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import gc
import json
import math
import os
import queue
import random
import resource
import shutil
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Sequence

# Enforce reliable non-Xet Hugging Face transfers for large checkpoints before any HF import.
os.environ["HF_HUB_DISABLE_XET"] = "1"

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_checkpoint

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from philosopher_v2.checkpoint import assert_privacy_clean, save_json_clean, to_json_primitives
from philosopher_v2.optimizers import clip_grad_norm_unique
from philosopher_v2.tokenizers import PhilosopherV2Tokenizer
from philosopher_v2.v4_model import PhilosopherV4Tokenizer
from philosopher_v2.v5_data_stream import (
    DEFAULT_V5_STREAM_SEED,
    StreamCursorState,
    V5DataStreamConfig,
    V5StreamingDataPipeline,
    audit_v5_zero_leakage,
    deserialize_rng_state,
    preview_live_streams,
    serialize_rng_state,
)
from philosopher_v2.v5_memory_wsp_evo import (
    _compute_prelude_fingerprint,
    measure_v5_prelude_drift,
)
from philosopher_v2.v5_model import (
    NorMuonAdamW,
    PhilosopherV5Config,
    PhilosopherV5Model,
    PhilosopherV5Tokenizer,
    V5AuxFreeFineGrainedMoE,
    build_superbpe_op_atomic_v5,
    build_v5_optimizer,
    compute_v5_file_sha256,
    compute_v5_lm_loss,
    estimate_v5_memory_gb,
    load_v5_checkpoint,
    preset_v5_15m_moe_wreath_proxy,
    preset_v5_950m_moe_wreath,
    preset_v5_smoke,
    save_v5_checkpoint,
    verify_v5_tokenizer_atomics,
)

V5_TRAIN_STATE_FORMAT_VERSION = "philosopher_v5_train_state_1"

DEPLOY_LATEST_NAME = "v5_deploy_latest.pt"
DEPLOY_BEST_NAME = "v5_deploy_best.pt"
TRAIN_STATE_LATEST_NAME = "v5_train_state_latest.pt"
CURSOR_LATEST_NAME = "stream_cursor_latest.json"
TOKENIZER_NAME = "tokenizer_v5.json"
METRICS_JSONL_NAME = "train_metrics.jsonl"
SUMMARY_JSON_NAME = "train_summary.json"


# =====================================================================
# 1. Hardware Auto-Configuration, Disk Guard & Strict JSON Utilities
# =====================================================================

def resolve_v5_device(device_arg: str = "auto") -> str:
    """Resolves ``auto|cuda|mps|cpu`` cleanly without failing on missing accelerators."""
    req = str(device_arg or "auto").strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if req.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device {req!r}, but CUDA is not available.")
    if req == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Requested device 'mps', but Apple MPS is not available.")
    return req


def detect_hardware_profile(device: str, preset: str, seq_len: int) -> dict[str, Any]:
    """Detects hardware capabilities & returns auto-tuned defaults for H100/A100/L4/MPS/CPU."""
    dev_type = torch.device(device).type
    gpu_name = "cpu"
    vram_gb = 0.0
    peak_tflops_bf16 = 0.0

    if dev_type == "cuda" and torch.cuda.is_available():
        idx = torch.device(device).index or 0
        props = torch.cuda.get_device_properties(idx)
        gpu_name = str(props.name)
        vram_gb = float(props.total_memory) / float(1024**3)
        uname = gpu_name.upper()
        if "H100" in uname:
            peak_tflops_bf16 = 989.0 if ("SXM" in uname or "HBM3" in uname) else 756.0
        elif "H200" in uname:
            peak_tflops_bf16 = 989.0
        elif "B200" in uname:
            peak_tflops_bf16 = 2250.0
        elif "A100" in uname:
            peak_tflops_bf16 = 312.0
        elif "L40" in uname:
            peak_tflops_bf16 = 181.0
        elif "L4" in uname:
            peak_tflops_bf16 = 121.0
        elif "T4" in uname:
            peak_tflops_bf16 = 65.0
        else:
            peak_tflops_bf16 = 150.0
    elif dev_type == "mps":
        gpu_name = "apple_mps"

    # Auto-tune micro-batch & grad-accum for target ~262K tok/step on H100/A100 flagship
    if preset == "v5_smoke":
        def_mb, def_ga = 2, 1
    elif preset == "v5_15m_moe_wreath_proxy":
        if dev_type == "cuda":
            def_mb, def_ga = (16, 2) if vram_gb >= 36.0 else (8, 4)
        else:
            def_mb, def_ga = 4, 2
    else:
        # Flagship v5_950m_moe_wreath
        if dev_type == "cuda":
            if vram_gb >= 70.0:
                def_mb = 16 if seq_len <= 2048 else (8 if seq_len <= 4096 else 4)
                def_ga = max(1, (128 * 2048) // max(1, def_mb * seq_len))
            elif vram_gb >= 36.0:
                def_mb = 8 if seq_len <= 2048 else 4
                def_ga = max(1, (128 * 2048) // max(1, def_mb * seq_len))
            else:
                def_mb = 4 if seq_len <= 2048 else 2
                def_ga = max(1, (128 * 2048) // max(1, def_mb * seq_len))
        else:
            def_mb, def_ga = 1, 8

    return {
        "device": device,
        "device_type": dev_type,
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "peak_tflops_bf16": round(peak_tflops_bf16, 1),
        "default_micro_batch": int(def_mb),
        "default_grad_accum": int(def_ga),
        "use_cuda_bf16_amp": bool(dev_type == "cuda"),
        "fp32_master_weights": bool(dev_type == "cuda"),
        "bf16_momentum": bool(dev_type != "cuda"),
        "stochastic_rounding": bool(dev_type != "cuda"),
    }


def configure_hardware_flags(device: str) -> None:
    """Enables TF32 matmul & high float32 precision on CUDA GPUs."""
    if torch.device(device).type == "cuda" and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass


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


def sync_device(device: str) -> None:
    dt = torch.device(device).type
    if dt == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif dt == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()


def get_free_disk_gib(path: str | Path) -> float:
    p = Path(path)
    probe = p if p.exists() else p.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    return float(usage.free) / float(1024**3)


def check_disk_free_gib(path: str | Path, min_free_gib: float) -> float:
    """Enforces minimum free disk space before writing checkpoints."""
    free_gib = get_free_disk_gib(path)
    if free_gib < float(min_free_gib):
        raise RuntimeError(
            f"Disk guard triggered: only {free_gib:.2f} GiB free (< --min-free-gib {min_free_gib:.2f} GiB). "
            "Refusing to write checkpoint to protect local storage."
        )
    return free_gib


def measure_vram_and_rss_gib(device: str) -> dict[str, float]:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_gib = float(ru) / float(1024**3) if sys.platform == "darwin" else float(ru) / float(1024**2)
    peak_vram_gib = 0.0
    dt = torch.device(device).type
    if dt == "cuda" and torch.cuda.is_available():
        peak_vram_gib = float(torch.cuda.max_memory_allocated()) / float(1024**3)
    elif dt == "mps" and torch.backends.mps.is_available():
        try:
            peak_vram_gib = float(torch.mps.current_allocated_memory()) / float(1024**3)
        except Exception:
            peak_vram_gib = 0.0
    return {
        "peak_vram_gib": round(peak_vram_gib, 4),
        "peak_rss_gib": round(peak_rss_gib, 4),
    }


def _append_jsonl_strict(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = to_json_primitives(record)
    assert_privacy_clean(clean)
    line = json.dumps(clean, sort_keys=True, allow_nan=False)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
        fh.flush()


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


# =====================================================================
# 2. WSD Learning-Rate Schedule, FLOPs/MFU & Telemetry Helpers
# =====================================================================

def compute_wsd_lr(
    step: int,
    *,
    total_steps: int,
    warmup_steps: int,
    decay_start_step: int,
    lr_max: float,
    lr_min: float,
    decay_style: str = "sqrt",
) -> tuple[float, str]:
    """Warmup-Stable-Decay (WSD) schedule returning ``(lr, phase)``.

    ``step`` is 1-indexed (``1..total_steps``).
    Phases:
      - ``warmup``: linear ramp ``lr_max * (step / warmup_steps)``
      - ``stable``: flat plateau ``lr_max`` (branchable at any time!)
      - ``decay`` : ``1 - sqrt(prog)`` (or cosine) down to ``lr_min``
    """
    s = max(1, int(step))
    tot = max(1, int(total_steps))
    wu = max(0, int(warmup_steps))
    ds = max(wu, int(decay_start_step))
    hi = float(lr_max)
    lo = max(0.0, min(hi, float(lr_min)))

    if wu > 0 and s <= wu:
        frac = float(s) / float(wu)
        return float(lo + (hi - lo) * frac), "warmup"
    if s <= ds or ds >= tot:
        return hi, "stable"

    decay_len = max(1, tot - ds)
    prog = min(1.0, max(0.0, float(s - ds) / float(decay_len)))
    if decay_style == "cosine":
        mult = 0.5 * (1.0 + math.cos(math.pi * prog))
    else:
        # WSD 1 - sqrt(prog) cooldown (MiniCPM / DeepSeek-style)
        mult = 1.0 - math.sqrt(prog)
    return float(lo + (hi - lo) * mult), "decay"


def compute_moe_bias_gamma(
    step: int,
    *,
    total_steps: int,
    decay_start_step: int,
    gamma_early: float = 0.006,
    gamma_late: float = 0.002,
) -> float:
    """Smooth WSD aux-loss-free MoE bias update rate (``0.006 -> 0.002 -> 0.0``).

    Derived from ``exp17`` (#455), where faster early bias correction + zero-mean recentering
    plus ``moe_seq_aux_weight = 0.02`` dropped dead experts from ``66/192 -> 0/192`` and
    ``load_cv`` from ``2.03 -> 0.29`` before freezing routing cleanly during WSD decay.
    """
    s = max(1, int(step))
    ds = max(1, int(decay_start_step))
    if s > ds:
        return 0.0
    mid = max(1, ds // 2)
    return float(gamma_early) if s <= mid else float(gamma_late)


def evaluate_training_health_check(
    row: dict[str, Any],
    *,
    hw: dict[str, Any],
    preset: str,
    min_free_gib: float,
    loss_ema: float | None = None,
) -> dict[str, Any]:
    """Evaluates live H100/MPS/CPU health bounds and flags throughput/routing/loss anomalies."""
    alerts: list[str] = []
    step = int(row.get("step", 0))
    loss_val = float(row.get("loss", 0.0))
    grad_norm = float(row.get("grad_norm", 0.0))
    dead_exp = int(row.get("dead_experts", 0))
    moe_cv = float(row.get("moe_cv", 0.0))
    pad_theft = int(row.get("moe_pad_theft", 0))
    tok_per_s = float(row.get("tok_per_s", 0.0))
    mfu_pct = float(row.get("mfu_pct", 0.0))
    ssd_free = float(row.get("ssd_free_gib", 0.0))

    if not math.isfinite(loss_val) or loss_val > 50.0:
        alerts.append(f"loss_unhealthy({loss_val:.4f})")
    elif loss_ema is not None and loss_ema > 0.0 and loss_val > max(12.0, 3.0 * loss_ema):
        alerts.append(f"loss_spike({loss_val:.4f} vs ema {loss_ema:.4f})")

    if not math.isfinite(grad_norm) or grad_norm > 50.0:
        alerts.append(f"grad_norm_high({grad_norm:.2f})")

    if step >= 5 and dead_exp > 0:
        alerts.append(f"dead_experts({dead_exp})")

    if step >= 5 and moe_cv > 1.5:
        alerts.append(f"moe_load_cv_high({moe_cv:.3f})")

    if pad_theft > 0:
        alerts.append(f"moe_pad_theft({pad_theft})")

    if hw.get("device_type") == "cuda" and preset == "v5_950m_moe_wreath" and step >= 5:
        if tok_per_s < 1000.0:
            alerts.append(f"low_cuda_throughput({tok_per_s:.1f}_tok_s)")
        if float(hw.get("peak_tflops_bf16", 0.0)) >= 300.0 and mfu_pct < 5.0:
            alerts.append(f"low_mfu({mfu_pct:.2f}%)")

    if ssd_free < max(1.0, float(min_free_gib) * 2.0):
        alerts.append(f"low_disk_headroom({ssd_free:.2f}G)")

    return {
        "step": step,
        "healthy": len(alerts) == 0,
        "alerts": alerts,
        "tok_per_s": round(tok_per_s, 1),
        "mfu_pct": round(mfu_pct, 2),
        "dead_experts": dead_exp,
        "moe_cv": round(moe_cv, 4),
        "loss": round(loss_val, 6),
        "grad_norm": round(grad_norm, 5),
    }


class DeterministicBatchPrefetcher:
    """Background CPU prefetch thread (``queue.Queue(maxsize=4)`` + CUDA ``pin_memory``) with exact cursors.

    Attaches the exact post-batch ``StreamCursorState`` snapshot to every queued batch so
    checkpoints saved while prefetching ahead ALWAYS record the exact cursor immediately after
    the last GPU-consumed batch — preserving **100% bit-exact resume determinism**!
    """

    def __init__(
        self,
        pipeline: V5StreamingDataPipeline,
        *,
        batch_size: int,
        prefetch_batches: int = 4,
        pin_memory: bool = False,
    ) -> None:
        self.pipeline = pipeline
        self.batch_size = max(1, int(batch_size))
        self.prefetch_batches = max(0, int(prefetch_batches))
        self.pin_memory = bool(pin_memory and torch.cuda.is_available())
        self._queue: queue.Queue[tuple[str, Any, StreamCursorState | None]] | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_consumed_cursor: StreamCursorState | None = None
        if self.prefetch_batches > 0:
            self._queue = queue.Queue(maxsize=self.prefetch_batches)
            self._thread = threading.Thread(
                target=self._worker_loop,
                name="v5-cpu-prefetch",
                daemon=True,
            )
            self._thread.start()

    def _worker_loop(self) -> None:
        assert self._queue is not None
        while not self._stop_event.is_set():
            try:
                batch = self.pipeline.next_batch(batch_size=self.batch_size)
                cursor_snap = self.pipeline.get_cursor_state()
                if self.pin_memory:
                    batch = {
                        k: (v.pin_memory() if isinstance(v, torch.Tensor) else v)
                        for k, v in batch.items()
                    }
                item: tuple[str, Any, StreamCursorState | None] = ("ok", batch, cursor_snap)
            except Exception as exc:
                item = ("err", exc, None)
                while not self._stop_event.is_set():
                    try:
                        self._queue.put(item, timeout=0.1)
                        return
                    except queue.Full:
                        continue
                return

            while not self._stop_event.is_set():
                try:
                    self._queue.put(item, timeout=0.1)
                    break
                except queue.Full:
                    continue

    def next_batch(self) -> dict[str, Any]:
        if self._queue is None:
            batch = self.pipeline.next_batch(batch_size=self.batch_size)
            self.last_consumed_cursor = self.pipeline.get_cursor_state()
            return batch
        kind, payload, cursor_snap = self._queue.get()
        if kind == "err":
            raise payload
        self.last_consumed_cursor = cursor_snap
        return payload

    def close(self) -> None:
        self._stop_event.set()
        if self._queue is not None:
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

    def __enter__(self) -> "DeterministicBatchPrefetcher":
        return self

    def __exit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        self.close()


def set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float, muon_lr_ratio: float = 1.0) -> None:
    for pg in optimizer.param_groups:
        if bool(pg.get("use_muon", False)):
            pg["lr"] = float(lr) * float(muon_lr_ratio)
        else:
            pg["lr"] = float(lr)


def estimate_flops_per_token(model: PhilosopherV5Model, seq_len: int, core_repeats: int | None = None) -> float:
    """Exact Section 6.4 training FLOPs/token (fwd + bwd, including 2x MTP tied LM-head projections)."""
    cfg = model.config
    eff_r = int(core_repeats) if core_repeats is not None else int(cfg.core_repeats)
    n_act = float(model.count_active_parameters(core_repeats=eff_r))
    n_mtp = float(sum(int(p.numel()) for p in model.mtp_modules.parameters()))
    n_lm = float(cfg.vocab_size) * float(cfg.d_model)
    n_pre_coda_attn = sum(
        1 for i in (list(model.prelude_indices) + list(model.coda_indices)) if i in cfg.attn_layers
    )
    n_core_attn = sum(1 for i in model.core_indices if i in cfg.attn_layers)
    n_eff_attn = n_pre_coda_attn + n_core_attn * max(1, eff_r)
    return 1.12 * (
        6.0 * (n_act + n_mtp)
        + 6.0 * float(cfg.mtp_depth) * n_lm
        + 12.0 * float(n_eff_attn) * float(seq_len) * float(cfg.d_model)
    )


def extract_wreath_telemetry(aux_stats: dict[str, Any]) -> dict[str, float]:
    """Extracts mean ``crt_valley``, ``swap_valley``, and ``swap_neg`` from ``ForwardOutput.aux_stats``."""
    lm = aux_stats.get("layer_metrics", {})
    crt_vals: list[float] = []
    swap_vals: list[float] = []
    swap_negs: list[float] = []
    for metrics in lm.values():
        if not isinstance(metrics, dict):
            continue
        if "crt_valley" in metrics:
            crt_vals.append(float(metrics["crt_valley"]))
        if "swap_valley" in metrics:
            swap_vals.append(float(metrics["swap_valley"]))
        if "swap_neg_mean" in metrics:
            swap_negs.append(float(metrics["swap_neg_mean"]))
    return {
        "crt_valley": round(sum(crt_vals) / len(crt_vals), 6) if crt_vals else 0.0,
        "swap_valley": round(sum(swap_vals) / len(swap_vals), 6) if swap_vals else 0.0,
        "swap_neg": round(sum(swap_negs) / len(swap_negs), 6) if swap_negs else 0.0,
    }


# =====================================================================
# 3. Checkpointed Chunked FP32 Logit CE & MTP (0.50 GiB Peak vs 4+ GiB!)
# =====================================================================

@contextlib.contextmanager
def _skip_full_lm_head(model: PhilosopherV5Model) -> Iterator[None]:
    """Bypasses full ``[B, T, V]`` FP32 logit materialization inside ``PhilosopherV5Model.forward``.

    ``PhilosopherV5Model.forward`` returns ``out.hidden = h_out`` and ``out.aux_stats["h_enc"] = h_enc``
    without touching ``logits`` after ``_lm_head_fp32(h_out)``. Skipping the dense ``[B, T, V]``
    projection here lets ``compute_chunked_lm_loss`` materialize only ``[chunk_tokens, V]``
    (``0.50 GiB`` at ``4096 x 32768`` vs. ``4+ GiB``!) without modifying ``v5_model.py``.
    """
    orig = model._lm_head_fp32

    def _noop_lm_head(h_out: torch.Tensor) -> torch.Tensor:
        return h_out.new_empty((0,), dtype=torch.float32)

    model._lm_head_fp32 = _noop_lm_head  # type: ignore[method-assign]
    try:
        yield
    finally:
        model._lm_head_fp32 = orig  # type: ignore[method-assign]


def compute_chunked_lm_loss(
    h_out: torch.Tensor,
    lm_weight: torch.Tensor,
    target_ids: torch.Tensor,
    loss_weights: torch.Tensor,
    *,
    chunk_tokens: int = 4096,
    use_bounded_dft: bool = False,
    dft_p_min: float = 0.06,
    use_checkpoint: bool = True,
) -> torch.Tensor:
    """Exact chunked FP32 LM cross-entropy (with optional Bounded DFT) peaking at ``chunk_tokens * V * 4B``.

    Uses ``torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`` per chunk when gradients are
    enabled so intermediate ``[chunk_tokens, V]`` FP32 logit tensors are immediately freed between
    chunks during forward and recomputed one chunk at a time during backward!
    """
    D = h_out.shape[-1]
    h_flat = h_out.reshape(-1, D)
    t_flat = target_ids.reshape(-1)
    w_flat = loss_weights.float().reshape(-1)
    n_tok = int(h_flat.shape[0])
    denom = w_flat.sum().clamp(min=1.0)
    c_size = max(1, int(chunk_tokens))
    need_ckpt = bool(
        use_checkpoint
        and torch.is_grad_enabled()
        and (h_flat.requires_grad or lm_weight.requires_grad)
    )
    dev_type = h_flat.device.type

    def _chunk_sum(
        h_c: torch.Tensor,
        w_lm: torch.Tensor,
        t_c: torch.Tensor,
        lw_c: torch.Tensor,
    ) -> torch.Tensor:
        amp_ctx = (
            torch.amp.autocast(device_type=dev_type, enabled=False)
            if dev_type in ("cuda", "cpu")
            else contextlib.nullcontext()
        )
        with amp_ctx:
            logits_c = F.linear(h_c.float(), w_lm.float())
            ce_c = F.cross_entropy(logits_c, t_c, reduction="none")
            if use_bounded_dft:
                # Exact p_t = exp(-ce) avoids allocating a second [chunk_tokens, V] log_softmax buffer!
                p_t = torch.exp(-ce_c.detach()).clamp(min=float(dft_p_min), max=1.0)
                ce_c = ce_c * p_t
            return (ce_c * lw_c.float()).sum()

    total_sum = h_flat.new_zeros((), dtype=torch.float32)
    for start in range(0, n_tok, c_size):
        end = min(n_tok, start + c_size)
        lw_c = w_flat[start:end]
        if float(lw_c.sum().item()) <= 0.0:
            continue
        h_c = h_flat[start:end]
        t_c = t_flat[start:end]
        if need_ckpt:
            chunk_val = _torch_checkpoint(_chunk_sum, h_c, lm_weight, t_c, lw_c, use_reentrant=False)
        else:
            chunk_val = _chunk_sum(h_c, lm_weight, t_c, lw_c)
        total_sum = total_sum + chunk_val
    return total_sum / denom


def compute_chunked_mtp_loss(
    model: PhilosopherV5Model,
    h_enc: torch.Tensor,
    target_ids: torch.Tensor,
    loss_weights: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    chunk_tokens: int = 4096,
    use_bounded_dft: bool = False,
    dft_p_min: float = 0.06,
    precision_override: str | None = None,
    use_checkpoint: bool = True,
) -> torch.Tensor:
    """Exact chunked FP32 MTP ``D = 2`` loss matching ``PhilosopherV5Model.compute_mtp_loss``."""
    if not model.mtp_modules:
        return h_enc.new_zeros((), dtype=torch.float32)
    T = int(target_ids.shape[1])
    d_mtp = len(model.mtp_modules)
    if T <= d_mtp:
        return h_enc.new_zeros((), dtype=torch.float32)

    w_dt = (
        torch.bfloat16
        if (model.config.use_bf16_weights and precision_override != "fp32")
        else torch.float32
    )
    h_prev = h_enc.to(w_dt)
    total_mtp = h_enc.new_zeros((), dtype=torch.float32)
    n_valid_k = 0
    pad_id = int(model.config.pad_token_id)

    for k_idx, mtp_mod in enumerate(model.mtp_modules):
        k = k_idx + 1
        L_k = T - k
        if L_k <= 0:
            break
        h_in = h_prev[:, :L_k]
        next_toks = target_ids[:, k_idx : k_idx + L_k]
        tok_e = model.base_emb(next_toks).to(w_dt)
        m_k = (
            attention_mask[:, :L_k].bool() & (next_toks != pad_id)
            if attention_mask is not None
            else (next_toks != pad_id)
        )
        h_cur = mtp_mod(
            h_in,
            tok_e,
            attention_mask=m_k,
            precision_override=precision_override,
        )
        h_mtp_out = model.out_norm(h_cur.float())
        mtp_tgt = target_ids[:, k : k + L_k]
        mtp_lw = loss_weights[:, k : k + L_k] * (next_toks != pad_id).to(loss_weights.dtype)
        if float(mtp_lw.sum().item()) > 0.0:
            loss_k = compute_chunked_lm_loss(
                h_mtp_out,
                model.base_head.weight,
                mtp_tgt,
                mtp_lw,
                chunk_tokens=chunk_tokens,
                use_bounded_dft=use_bounded_dft,
                dft_p_min=dft_p_min,
                use_checkpoint=use_checkpoint,
            )
            total_mtp = total_mtp + loss_k
            n_valid_k += 1
        h_prev = h_cur

    if n_valid_k == 0:
        return h_enc.new_zeros((), dtype=torch.float32)
    return total_mtp / float(n_valid_k)


# =====================================================================
# 4. Dtype-Preserving Optimizer State Reload & Prelude Freeze Helpers
# =====================================================================

def serialize_optimizer_state_cpu(optimizer: torch.optim.Optimizer) -> dict[str, Any]:
    """Clones ``optimizer.state_dict()`` cleanly to CPU preserving exact tensor dtypes (``weights_only=True`` safe)."""
    raw = optimizer.state_dict()
    cpu_state: dict[int, dict[str, Any]] = {}
    for pid, st in raw["state"].items():
        clean_st: dict[str, Any] = {}
        for k, v in st.items():
            if isinstance(v, torch.Tensor):
                clean_st[k] = v.detach().cpu().clone()
            elif isinstance(v, (int, float, bool, str)) or v is None:
                clean_st[k] = v
            else:
                clean_st[k] = to_json_primitives(v)
        cpu_state[int(pid)] = clean_st
    return {
        "state": cpu_state,
        "param_groups": [dict(pg) for pg in raw["param_groups"]],
    }


def load_optimizer_state_preserve_dtypes(
    optimizer: torch.optim.Optimizer,
    saved_state_dict: dict[str, Any],
    device: str | torch.device,
) -> None:
    """Loads optimizer state while strictly preserving FP32 ``fp32_master``/``row_var``/``exp_avg`` dtypes!

    Standard ``torch.optim.Optimizer.load_state_dict`` casts floating-point state tensors to
    ``param.dtype``, which would silently truncate H100 ``FP32`` master weights & ``NorMuon``
    ``row_var`` down to ``BF16``. This helper restores every state tensor in its exact saved dtype!
    """
    dev = torch.device(device)
    optimizer.load_state_dict(saved_state_dict)

    saved_state = saved_state_dict.get("state", {})
    saved_groups = saved_state_dict.get("param_groups", [])
    cur_groups = optimizer.param_groups
    for sg, cg in zip(saved_groups, cur_groups):
        for sid, param in zip(sg.get("params", []), cg.get("params", [])):
            if sid not in saved_state:
                continue
            src_st = saved_state[sid]
            dst_st = optimizer.state[param]
            for k, v in src_st.items():
                if isinstance(v, torch.Tensor):
                    dst_st[k] = v.detach().to(device=param.device if param.device.type == dev.type else dev, dtype=v.dtype).clone()
                else:
                    dst_st[k] = v


def freeze_prelude_parameters_(model: PhilosopherV5Model) -> int:
    """Freezes ALL Prelude ``L0..L(n_prelude-1)`` blocks & Prelude Engram parameters."""
    frozen = 0
    for idx in model.prelude_indices:
        for p in model.enc_blocks[idx].parameters():
            p.requires_grad_(False)
            frozen += int(p.numel())
        s_idx = str(idx)
        if s_idx in model.engram_modules:
            for p in model.engram_modules[s_idx].parameters():
                p.requires_grad_(False)
                frozen += int(p.numel())
    return frozen


@torch.no_grad()
def snapshot_prelude_buffers(model: PhilosopherV5Model) -> dict[str, torch.Tensor]:
    """Snapshots ALL Prelude ``L0..L(n_prelude-1)`` buffers (incl. MoE ``expert_bias`` & Prelude Engram)."""
    bufs: dict[str, torch.Tensor] = {}
    for idx in model.prelude_indices:
        for name, b in model.enc_blocks[idx].named_buffers():
            bufs[f"enc_blocks.{idx}.{name}"] = b.detach().cpu().clone()
        s_idx = str(idx)
        if s_idx in model.engram_modules:
            for name, b in model.engram_modules[s_idx].named_buffers():
                bufs[f"engram_modules.{s_idx}.{name}"] = b.detach().cpu().clone()
    return bufs


@torch.no_grad()
def measure_v5_prelude_total_drift(
    model: PhilosopherV5Model,
    prelude_fp: dict[str, Any],
    prelude_buffers: dict[str, torch.Tensor] | None = None,
) -> float:
    """Measures max abs drift across ALL Prelude parameters AND Prelude buffers (incl. MoE ``expert_bias``)."""
    max_d = measure_v5_prelude_drift(model, prelude_fp)
    if prelude_buffers:
        for idx in model.prelude_indices:
            for name, b in model.enc_blocks[idx].named_buffers():
                key = f"enc_blocks.{idx}.{name}"
                if key in prelude_buffers:
                    d = float((b.detach().cpu().float() - prelude_buffers[key].float()).abs().max().item())
                    max_d = max(max_d, d)
            s_idx = str(idx)
            if s_idx in model.engram_modules:
                for name, b in model.engram_modules[s_idx].named_buffers():
                    key = f"engram_modules.{s_idx}.{name}"
                    if key in prelude_buffers:
                        d = float((b.detach().cpu().float() - prelude_buffers[key].float()).abs().max().item())
                        max_d = max(max_d, d)
    return max_d


def update_moe_biases_respecting_freeze(
    model: PhilosopherV5Model,
    gamma: float,
    *,
    freeze_prelude: bool = False,
    dead_boost: float = 2.0,
    recenter: bool = True,
) -> None:
    """Updates Aux-Loss-Free MoE router biases with zero-mean recentering, skipping Prelude when frozen."""
    start_idx = int(model.config.n_prelude) if freeze_prelude else 0
    for idx in range(start_idx, len(model.enc_blocks)):
        mlp = model.enc_blocks[idx].mlp
        if isinstance(mlp, V5AuxFreeFineGrainedMoE):
            mlp.update_expert_bias_(gamma=float(gamma), dead_boost=float(dead_boost), recenter=bool(recenter))


def apply_block_level_compile_(model: PhilosopherV5Model, mode: str = "default") -> tuple[bool, str]:
    """Compiles each unique block in-place via ``blk.compile(...)`` preserving clean ``state_dict`` keys."""
    compiled_count = 0
    for blk in model.enc_blocks:
        if hasattr(blk, "compile"):
            try:
                blk.compile(mode=mode)
                compiled_count += 1
            except Exception as exc:
                return False, f"compile_fallback:{type(exc).__name__}"
    return (compiled_count > 0), f"compiled_{compiled_count}_blocks"


# =====================================================================
# 5. Preset / Tokenizer Construction & Background HF Hub Sync
# =====================================================================

def load_or_build_v5_tokenizer(
    *,
    tokenizer_path: Path | None,
    out_dir: Path,
    preset: str,
    vocab_size_override: int | None = None,
    seed: int = 202615,
    drive_dir: Path | None = None,
    extra_search_dirs: Sequence[Path] = (),
) -> tuple[PhilosopherV5Tokenizer | PhilosopherV2Tokenizer, Path]:
    """Loads an existing v5 tokenizer (checking fallback staged/Drive dirs before ever rebuilding!)."""
    target_path = tokenizer_path if tokenizer_path is not None else (out_dir / TOKENIZER_NAME)

    # Priority lookup order prevents silent tokenizer rebuild & ID mismatch after Colab disconnect!
    candidates: list[Path] = [target_path]
    fallback_dirs: list[Path] = [out_dir, *list(extra_search_dirs)]
    if drive_dir is not None:
        fallback_dirs.append(drive_dir)
        fallback_dirs.append(drive_dir.parent)
    for d in fallback_dirs:
        cand = Path(d) / TOKENIZER_NAME
        if cand not in candidates:
            candidates.append(cand)

    found_path: Path | None = next((p for p in candidates if p.is_file()), None)
    if found_path is not None:
        if found_path != target_path and not target_path.is_file():
            _atomic_copy_file(found_path, target_path)
            load_path = target_path
        else:
            load_path = found_path
        raw = json.loads(load_path.read_text(encoding="utf-8"))
        fv = str(raw.get("format_version", ""))
        if fv == "philosopher_v5_tokenizer_1":
            return PhilosopherV5Tokenizer.load(load_path), load_path
        if fv == "philosopher_v4_tokenizer_1":
            return PhilosopherV4Tokenizer.load(load_path), load_path
        return PhilosopherV2Tokenizer.load(str(load_path)), load_path

    default_v = 512 if preset == "v5_smoke" else (8192 if preset == "v5_15m_moe_wreath_proxy" else 32768)
    vocab_v = int(vocab_size_override) if vocab_size_override is not None else default_v
    n_proc = 24 if preset == "v5_smoke" else (120 if preset == "v5_15m_moe_wreath_proxy" else 250)
    tok = build_superbpe_op_atomic_v5(
        repo_root=REPO_ROOT,
        vocab_size=vocab_v,
        n_proc_per_level=n_proc,
        include_repo_docs=(preset != "v5_smoke"),
        seed=seed,
    )
    saved = tok.save(target_path)
    return tok, saved


def build_v5_preset_config(
    preset: str,
    tokenizer: Any,
    *,
    seq_len: int | None = None,
    gradient_checkpointing: bool | None = None,
    use_bf16_override: bool | None = None,
    moe_seq_aux_weight: float | None = 0.02,
) -> PhilosopherV5Config:
    ov: dict[str, Any] = {}
    if gradient_checkpointing is not None:
        ov["gradient_checkpointing"] = bool(gradient_checkpointing)
    if use_bf16_override is not None:
        ov["use_bf16_weights"] = bool(use_bf16_override)
        ov["precision"] = "bf16" if use_bf16_override else "fp32"
    if moe_seq_aux_weight is not None:
        ov["moe_seq_aux_weight"] = float(moe_seq_aux_weight)

    if preset == "v5_950m_moe_wreath":
        cfg = preset_v5_950m_moe_wreath(tokenizer=tokenizer, **ov)
    elif preset == "v5_15m_moe_wreath_proxy":
        cfg = preset_v5_15m_moe_wreath_proxy(tokenizer=tokenizer, **ov)
    elif preset == "v5_smoke":
        cfg = preset_v5_smoke(tokenizer=tokenizer, **ov)
    else:
        raise ValueError(
            f"Unknown preset {preset!r}; expected 'v5_950m_moe_wreath', "
            "'v5_15m_moe_wreath_proxy', or 'v5_smoke'."
        )
    if seq_len is not None and int(seq_len) > int(cfg.max_seq_len):
        cfg.max_seq_len = int(seq_len)
    return cfg


class AsyncHFHubMirror:
    """Non-blocking atomic Hugging Face Hub uploader enforcing ``HF_HUB_DISABLE_XET=1``."""

    def __init__(
        self,
        repo_id: str | None,
        subdir: str = "v5",
        *,
        token: str | None = None,
        hf_api_factory: Any | None = None,
    ) -> None:
        self.repo_id = str(repo_id).strip() if repo_id else ""
        self.subdir = str(subdir or "v5").strip().strip("/")
        self.token = token if token is not None else (os.environ.get("HF_TOKEN") or None)
        self._hf_api_factory = hf_api_factory
        self._executor: concurrent.futures.ThreadPoolExecutor | None = (
            concurrent.futures.ThreadPoolExecutor(max_workers=1) if self.repo_id else None
        )
        self._futures: list[concurrent.futures.Future[dict[str, Any]]] = []
        self.upload_history: list[dict[str, Any]] = []

    @property
    def enabled(self) -> bool:
        return bool(self.repo_id)

    def _upload_snapshot_sync(
        self,
        staged_files: list[tuple[Path, str]],
        commit_message: str,
        staging_dir: Path,
    ) -> dict[str, Any]:
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        try:
            if self._hf_api_factory is not None:
                api = self._hf_api_factory(token=self.token)
            else:
                from huggingface_hub import HfApi  # type: ignore[import-not-found]

                api = HfApi(token=self.token)
            uploaded: list[str] = []
            for local_p, remote_rel in staged_files:
                if not local_p.is_file():
                    continue
                api.upload_file(
                    path_or_fileobj=str(local_p),
                    path_in_repo=remote_rel,
                    repo_id=self.repo_id,
                    repo_type="model",
                    commit_message=commit_message,
                )
                uploaded.append(remote_rel)
            return {"ok": True, "uploaded": uploaded, "xet_disabled": os.environ.get("HF_HUB_DISABLE_XET") == "1"}
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "uploaded": []}
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)

    def submit_files(
        self,
        files: Sequence[Path],
        *,
        staging_root: Path,
        commit_message: str,
        blocking: bool = False,
    ) -> dict[str, Any] | None:
        if not self.enabled or self._executor is None:
            return None
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        staging_dir = staging_root / f".hf_stage_{int(time.time() * 1000)}"
        staging_dir.mkdir(parents=True, exist_ok=True)
        staged: list[tuple[Path, str]] = []
        for src in files:
            if src.is_file():
                dst = staging_dir / src.name
                shutil.copy2(src, dst)
                remote_rel = f"{self.subdir}/{src.name}" if self.subdir else src.name
                staged.append((dst, remote_rel))
        if not staged:
            shutil.rmtree(staging_dir, ignore_errors=True)
            return None
        if blocking:
            res = self._upload_snapshot_sync(staged, commit_message, staging_dir)
            self.upload_history.append(res)
            return res
        fut = self._executor.submit(self._upload_snapshot_sync, staged, commit_message, staging_dir)
        self._futures.append(fut)
        return None

    def flush(self) -> list[dict[str, Any]]:
        for fut in self._futures:
            try:
                self.upload_history.append(fut.result())
            except Exception as exc:
                self.upload_history.append({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        self._futures.clear()
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        return list(self.upload_history)


def try_download_from_hf(
    repo_id: str,
    subdir: str,
    filenames: Sequence[str],
    dest_dir: Path,
    *,
    token: str | None = None,
    hf_download_fn: Any | None = None,
) -> list[str]:
    """Downloads available resume files from Hugging Face Hub into ``dest_dir`` (``HF_HUB_DISABLE_XET=1``)."""
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    dest_dir.mkdir(parents=True, exist_ok=True)
    eff_token = token if token is not None else (os.environ.get("HF_TOKEN") or None)
    sub = str(subdir or "").strip().strip("/")
    downloaded: list[str] = []

    if hf_download_fn is None:
        try:
            from huggingface_hub import hf_hub_download as hf_download_fn  # type: ignore[import-not-found]
        except Exception:
            return []

    for fname in filenames:
        remote_rel = f"{sub}/{fname}" if sub else fname
        try:
            local_cached = hf_download_fn(
                repo_id=repo_id,
                filename=remote_rel,
                repo_type="model",
                token=eff_token,
            )
            _atomic_copy_file(Path(local_cached), dest_dir / fname)
            downloaded.append(fname)
        except Exception:
            continue
    return downloaded


# =====================================================================
# 6. Disconnect-Proof Checkpoint Save / 3-Tier Resume Discovery
# =====================================================================

def save_v5_training_bundle(
    *,
    out_dir: Path,
    model: PhilosopherV5Model,
    optimizer: torch.optim.Optimizer,
    pipeline: V5StreamingDataPipeline,
    step: int,
    tokens_seen: int,
    wsd_phase: str,
    stage: str,
    preset: str,
    loss_val: float,
    best_loss: float,
    elapsed_s: float,
    min_free_gib: float,
    save_best: bool = False,
    drive_dir: Path | None = None,
    hf_mirror: AsyncHFHubMirror | None = None,
    hf_upload_train_state: bool = False,
    blocking_hf: bool = False,
    tokenizer_path: Path | None = None,
    cursor_state_override: StreamCursorState | None = None,
) -> dict[str, Any]:
    """Atomically saves deployable weights + resumable trainer state + exact cursor (+ Drive / HF mirror)."""
    free_local = check_disk_free_gib(out_dir, min_free_gib)
    if drive_dir is not None:
        check_disk_free_gib(drive_dir, min_free_gib)

    out_dir.mkdir(parents=True, exist_ok=True)
    deploy_path = out_dir / DEPLOY_LATEST_NAME
    cursor_path = out_dir / CURSOR_LATEST_NAME
    state_path = out_dir / TRAIN_STATE_LATEST_NAME

    meta_clean = to_json_primitives(
        {
            "model_family": "philosopher_v5",
            "preset": preset,
            "stage": stage,
            "step": int(step),
            "tokens_seen": int(tokens_seen),
            "wsd_phase": str(wsd_phase),
            "loss": round(float(loss_val), 6),
            "best_loss": round(float(best_loss), 6),
            "elapsed_s": round(float(elapsed_s), 2),
        }
    )
    assert_privacy_clean(meta_clean)

    # 1. Deployable weight-only BF16+FP32 checkpoint (weights_only=True + SHA-256 sidecar)
    save_v5_checkpoint(deploy_path, model, metadata=meta_clean)
    deploy_sha = compute_v5_file_sha256(deploy_path)

    if save_best:
        best_path = out_dir / DEPLOY_BEST_NAME
        save_v5_checkpoint(best_path, model, metadata={**meta_clean, "is_best": True})

    # 2. Exact StreamCursorState JSON (privacy-clean, strictly finite; uses exact GPU-consumed cursor!)
    cursor_state = (
        cursor_state_override
        if cursor_state_override is not None
        else pipeline.get_cursor_state()
    )
    cursor_state.save_json(cursor_path)

    # 3. Resumable Trainer State (`weights_only=True` safe: tensors + primitives ONLY!)
    cuda_rng: list[torch.Tensor] | None = None
    if torch.cuda.is_available():
        try:
            cuda_rng = [t.detach().cpu().clone() for t in torch.cuda.get_rng_state_all()]
        except Exception:
            cuda_rng = None

    train_payload: dict[str, Any] = {
        "format_version": V5_TRAIN_STATE_FORMAT_VERSION,
        "preset": str(preset),
        "stage": str(stage),
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "wsd_phase": str(wsd_phase),
        "best_loss": float(best_loss),
        "elapsed_s": float(elapsed_s),
        "deploy_ckpt_sha256": deploy_sha,
        "optimizer_state_dict": serialize_optimizer_state_cpu(optimizer),
        "cursor_state": cursor_state.to_dict(),
        "py_rng_state": serialize_rng_state(random),  # type: ignore[arg-type]
        "torch_rng_state": torch.get_rng_state().detach().cpu().clone(),
        "cuda_rng_state": cuda_rng,
    }
    _atomic_torch_save(train_payload, state_path)
    state_sha = compute_v5_file_sha256(state_path)
    save_json_clean(
        state_path.with_suffix(".json"),
        {
            "format_version": V5_TRAIN_STATE_FORMAT_VERSION,
            "file_sha256": state_sha,
            "deploy_ckpt_sha256": deploy_sha,
            "step": int(step),
            "tokens_seen": int(tokens_seen),
            "wsd_phase": str(wsd_phase),
            "file_size_mb": round(state_path.stat().st_size / float(1024**2), 3),
        },
    )

    # 4. Mirror atomically to Google Drive (if provided)
    mirrored_drive = False
    if drive_dir is not None:
        drive_dir.mkdir(parents=True, exist_ok=True)
        to_copy = [
            deploy_path,
            deploy_path.with_suffix(".json"),
            state_path,
            state_path.with_suffix(".json"),
            cursor_path,
            out_dir / METRICS_JSONL_NAME,
            out_dir / SUMMARY_JSON_NAME,
        ]
        if save_best and (out_dir / DEPLOY_BEST_NAME).is_file():
            to_copy.extend([out_dir / DEPLOY_BEST_NAME, (out_dir / DEPLOY_BEST_NAME).with_suffix(".json")])
        if tokenizer_path is not None and tokenizer_path.is_file():
            to_copy.append(tokenizer_path)
        for fp in to_copy:
            if fp.is_file():
                _atomic_copy_file(fp, drive_dir / fp.name)
        mirrored_drive = True

    # 5. Optional async/atomic HF Hub backup (`HF_HUB_DISABLE_XET=1`)
    if hf_mirror is not None and hf_mirror.enabled:
        hf_files = [
            deploy_path,
            deploy_path.with_suffix(".json"),
            cursor_path,
            out_dir / METRICS_JSONL_NAME,
            out_dir / SUMMARY_JSON_NAME,
        ]
        if tokenizer_path is not None and tokenizer_path.is_file():
            hf_files.append(tokenizer_path)
        if hf_upload_train_state:
            hf_files.extend([state_path, state_path.with_suffix(".json")])
        hf_mirror.submit_files(
            hf_files,
            staging_root=out_dir,
            commit_message=f"Philosopher v5 {stage} checkpoint step={step} tokens={tokens_seen}",
            blocking=blocking_hf,
        )

    return {
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "deploy_sha256": deploy_sha,
        "train_state_sha256": state_sha,
        "deploy_size_mb": round(deploy_path.stat().st_size / float(1024**2), 3),
        "ssd_free_gib": round(free_local, 2),
        "mirrored_drive": mirrored_drive,
    }


def locate_and_stage_resume_bundle(
    *,
    out_dir: Path,
    drive_dir: Path | None = None,
    hf_repo: str | None = None,
    hf_subdir: str = "v5",
    hf_download_fn: Any | None = None,
) -> dict[str, Any]:
    """3-tier resume discovery: ``out_dir -> drive_dir -> hf_repo``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    deploy_local = out_dir / DEPLOY_LATEST_NAME
    state_local = out_dir / TRAIN_STATE_LATEST_NAME
    cursor_local = out_dir / CURSOR_LATEST_NAME

    if deploy_local.is_file() and (state_local.is_file() or cursor_local.is_file()):
        return {"found": True, "source": "out_dir"}

    # Tier 2: Check Google Drive mirror
    if drive_dir is not None and (drive_dir / DEPLOY_LATEST_NAME).is_file():
        candidates = (
            DEPLOY_LATEST_NAME,
            Path(DEPLOY_LATEST_NAME).with_suffix(".json").name,
            TRAIN_STATE_LATEST_NAME,
            Path(TRAIN_STATE_LATEST_NAME).with_suffix(".json").name,
            CURSOR_LATEST_NAME,
            TOKENIZER_NAME,
            METRICS_JSONL_NAME,
        )
        copied: list[str] = []
        for fn in candidates:
            src = drive_dir / fn
            if src.is_file():
                _atomic_copy_file(src, out_dir / fn)
                copied.append(fn)
        if deploy_local.is_file() and (state_local.is_file() or cursor_local.is_file()):
            return {"found": True, "source": "drive_dir", "copied": copied}

    # Tier 3: Check Hugging Face Hub mirror (`HF_HUB_DISABLE_XET=1`)
    if hf_repo:
        dl = try_download_from_hf(
            hf_repo,
            hf_subdir,
            (
                DEPLOY_LATEST_NAME,
                Path(DEPLOY_LATEST_NAME).with_suffix(".json").name,
                TRAIN_STATE_LATEST_NAME,
                Path(TRAIN_STATE_LATEST_NAME).with_suffix(".json").name,
                CURSOR_LATEST_NAME,
                TOKENIZER_NAME,
            ),
            out_dir,
            hf_download_fn=hf_download_fn,
        )
        if deploy_local.is_file() and (state_local.is_file() or cursor_local.is_file()):
            return {"found": True, "source": "hf_repo", "downloaded": dl}

    return {"found": False, "source": "none"}


def verify_train_state_sha256(state_path: Path) -> None:
    sc_path = state_path.with_suffix(".json")
    if not sc_path.is_file():
        return
    sc = json.loads(sc_path.read_text(encoding="utf-8"))
    exp = str(sc.get("file_sha256", "")).strip()
    if exp:
        act = compute_v5_file_sha256(state_path)
        if act != exp:
            raise ValueError(
                f"v5 train state SHA-256 mismatch: expected={exp[:16]}, got={act[:16]}"
            )


# =====================================================================
# 7. Core Training Runner (`run_v5_training`)
# =====================================================================

def run_v5_training(
    args: argparse.Namespace,
    *,
    hf_loader: Any | None = None,
    hf_api_factory: Any | None = None,
    hf_download_fn: Any | None = None,
) -> dict[str, Any]:
    """Executes Stage 1 Pretrain or Stage 2 Bounded-DFT Mid-Train with exact-cursor resumption."""
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    preset = "v5_smoke" if args.smoke else str(args.preset)
    stage = str(args.stage).strip().lower()
    if stage not in ("pretrain", "midtrain"):
        raise ValueError(f"Unsupported --stage {stage!r}; expected 'pretrain' or 'midtrain'.")

    device = resolve_v5_device(args.device)
    configure_hardware_flags(device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(args.drive_dir) if args.drive_dir else None

    default_seq = 32 if preset == "v5_smoke" else (
        512 if preset == "v5_15m_moe_wreath_proxy" else (4096 if stage == "midtrain" else 2048)
    )
    seq_len = int(args.seq_len) if int(args.seq_len) > 0 else default_seq
    hw = detect_hardware_profile(device, preset, seq_len)

    micro_batch = int(args.micro_batch) if int(args.micro_batch) > 0 else hw["default_micro_batch"]
    grad_accum = int(args.grad_accum) if int(args.grad_accum) > 0 else hw["default_grad_accum"]
    min_free_gib = float(args.min_free_gib) if args.min_free_gib is not None else (0.1 if args.smoke else 5.0)

    total_steps = int(args.total_steps) if int(args.total_steps) > 0 else (4 if args.smoke else 1000)
    warmup_steps = (
        int(args.warmup_steps)
        if int(args.warmup_steps) >= 0
        else max(1, int(round(0.02 * total_steps)))
    )
    decay_start_step = (
        int(args.decay_start_step)
        if int(args.decay_start_step) >= 0
        else max(warmup_steps, int(round(0.85 * total_steps)))
    )

    # Check 3-tier resume discovery BEFORE building tokenizer/model so tokenizer from Drive/HF is staged!
    resume_info: dict[str, Any] = {"found": False, "source": "none"}
    if args.resume:
        resume_info = locate_and_stage_resume_bundle(
            out_dir=out_dir,
            drive_dir=drive_dir,
            hf_repo=args.hf_repo,
            hf_subdir=args.hf_subdir,
            hf_download_fn=hf_download_fn,
        )

    set_all_seeds(int(args.seed))

    # Tokenizer (recover staged/Drive/init-ckpt tokenizer BEFORE ever building a new one!)
    tok_arg = Path(args.tokenizer) if args.tokenizer else None
    extra_tok_dirs: list[Path] = []
    if args.init_ckpt:
        extra_tok_dirs.append(Path(args.init_ckpt).parent)
    tokenizer, tok_path = load_or_build_v5_tokenizer(
        tokenizer_path=tok_arg,
        out_dir=out_dir,
        preset=preset,
        vocab_size_override=args.vocab_size,
        seed=int(args.seed) + 17,
        drive_dir=drive_dir,
        extra_search_dirs=extra_tok_dirs,
    )
    tok_audit = (
        verify_v5_tokenizer_atomics(tokenizer)
        if isinstance(tokenizer, PhilosopherV5Tokenizer)
        else {"vocab_size": int(tokenizer.vocab_size)}
    )

    # Model initialization (resume deploy ckpt -> init ckpt -> fresh preset)
    use_grad_ckpt = (not args.no_grad_ckpt) and (preset != "v5_smoke")
    if args.grad_ckpt:
        use_grad_ckpt = True

    if resume_info["found"]:
        model, cfg, _ = load_v5_checkpoint(out_dir / DEPLOY_LATEST_NAME, map_location=device, verify_sha256=True)
        cfg.gradient_checkpointing = bool(use_grad_ckpt)
        if args.moe_seq_aux_weight is not None:
            cfg.moe_seq_aux_weight = float(args.moe_seq_aux_weight)
        if seq_len > int(cfg.max_seq_len):
            cfg.max_seq_len = int(seq_len)
    elif args.init_ckpt:
        model, cfg, _ = load_v5_checkpoint(Path(args.init_ckpt), map_location=device, verify_sha256=True)
        cfg.gradient_checkpointing = bool(use_grad_ckpt)
        if args.moe_seq_aux_weight is not None:
            cfg.moe_seq_aux_weight = float(args.moe_seq_aux_weight)
        if seq_len > int(cfg.max_seq_len):
            cfg.max_seq_len = int(seq_len)
    else:
        bf16_ov: bool | None = True if args.bf16 else (False if args.fp32 else None)
        cfg = build_v5_preset_config(
            preset,
            tokenizer,
            seq_len=seq_len,
            gradient_checkpointing=use_grad_ckpt,
            use_bf16_override=bf16_ov,
            moe_seq_aux_weight=float(args.moe_seq_aux_weight) if args.moe_seq_aux_weight is not None else 0.02,
        )
        model = PhilosopherV5Model(cfg).to(device)

    # Optional Stage 2 Prelude Wreath freeze (locks BOTH Prelude parameters AND Prelude buffers!)
    prelude_fp = _compute_prelude_fingerprint(model)
    prelude_bufs = snapshot_prelude_buffers(model)
    frozen_prelude_params = 0
    if args.freeze_prelude:
        frozen_prelude_params = freeze_prelude_parameters_(model)

    # Optional block-level torch.compile (CUDA recommended; preserves clean state_dict keys)
    compile_status = "disabled"
    if args.compile:
        _, compile_status = apply_block_level_compile_(model, mode=str(args.compile_mode))

    # Build NorMuonAdamW (H100 CUDA -> fp32_master_weights=True; MPS/CPU -> BF16 stochastic rounding)
    use_fp32_master = bool(hw["fp32_master_weights"]) if args.fp32_master is None else bool(args.fp32_master)
    use_bf16_mom = (not use_fp32_master) and bool(cfg.use_bf16_weights)
    use_sr = (not use_fp32_master) and bool(cfg.use_bf16_weights)
    lr_max = float(args.lr) if args.lr is not None else (3.0e-4 if stage == "midtrain" else 1.5e-3)
    lr_min = float(args.min_lr) if args.min_lr is not None else (0.1 * lr_max)
    use_fused_adamw = bool(hw["device_type"] == "cuda" and torch.cuda.is_available() and hasattr(torch, "_fused_adamw_"))
    optimizer = build_v5_optimizer(
        model,
        lr=lr_max,
        muon_lr=lr_max * float(args.muon_lr_ratio),
        weight_decay=float(args.weight_decay),
        use_normuon=True,
        bf16_momentum=use_bf16_mom,
        stochastic_rounding=use_sr,
        fp32_master_weights=use_fp32_master,
        fused=use_fused_adamw,
    )

    # Build 6-stream WSD resumable pipeline (strict_streaming=True by default for streaming_hf!)
    stream_mode = "local_offline" if args.smoke else str(args.mode)
    stream_stage = "stage1_pretrain" if stage == "pretrain" else "stage2_midtrain"
    strict_streaming_eff = bool(args.strict_streaming) if stream_mode == "streaming_hf" else False
    stream_cfg = V5DataStreamConfig(
        mode=stream_mode,
        stage=stream_stage,
        seed=int(args.stream_seed),
        seq_len=seq_len,
        batch_size=micro_batch,
        curated_dir=args.curated_dir,
        repo_root=REPO_ROOT,
        strict_streaming=strict_streaming_eff,
        n_formal_per_level=6 if args.smoke else 24,
        n_rpr_belief_rev=4 if args.smoke else 12,
        n_contradictory_per_domain=4 if args.smoke else 12,
        n_hard_consistent_per_domain=4 if args.smoke else 10,
        n_tool_calc=6 if args.smoke else 28,
        n_tool_json=4 if args.smoke else 16,
        n_tool_research=4 if args.smoke else 16,
        n_tool_abstain=4 if args.smoke else 18,
        max_doc_knowledge=8 if args.smoke else 48,
    )
    pipeline = V5StreamingDataPipeline(tokenizer, stream_cfg, hf_loader=hf_loader)

    stream_preview_report: dict[str, Any] | None = None
    if int(args.preview_streams) > 0 and stream_mode == "streaming_hf":
        stream_preview_report = pipeline.preview_live_streams(
            n_per_stream=int(args.preview_streams),
            verbose=(not args.quiet),
        )

    leakage_audit: dict[str, Any] | None = None
    if args.audit_leakage:
        leakage_audit = audit_v5_zero_leakage(pipeline.all_local_pool_records(), repo_root=REPO_ROOT)
        if not leakage_audit["clean"]:
            raise RuntimeError(f"v5 zero-leakage audit FAILED before training: {leakage_audit}")

    # Restore exact trainer state, dtype-safe optimizer state, exact StreamCursorState, & RNG states!
    start_step = 0
    tokens_seen = 0
    best_loss = float("inf")
    prior_elapsed_s = 0.0
    resumed_from_step = 0

    if resume_info["found"]:
        state_path = out_dir / TRAIN_STATE_LATEST_NAME
        cursor_path = out_dir / CURSOR_LATEST_NAME
        if state_path.is_file():
            verify_train_state_sha256(state_path)
            st_payload = torch.load(state_path, map_location="cpu", weights_only=True)
            if st_payload.get("format_version") != V5_TRAIN_STATE_FORMAT_VERSION:
                raise ValueError(f"Unsupported train state format: {st_payload.get('format_version')!r}")
            exp_dep = str(st_payload.get("deploy_ckpt_sha256", "")).strip()
            act_dep = compute_v5_file_sha256(out_dir / DEPLOY_LATEST_NAME)
            if exp_dep and exp_dep != act_dep:
                raise ValueError(
                    f"Deploy checkpoint / train state SHA-256 mismatch: {exp_dep[:16]} vs {act_dep[:16]}"
                )
            start_step = int(st_payload["step"])
            resumed_from_step = start_step
            tokens_seen = int(st_payload["tokens_seen"])
            best_loss = float(st_payload.get("best_loss", float("inf")))
            prior_elapsed_s = float(st_payload.get("elapsed_s", 0.0))
            if isinstance(st_payload.get("optimizer_state_dict"), dict):
                load_optimizer_state_preserve_dtypes(optimizer, st_payload["optimizer_state_dict"], device)
            if cursor_path.is_file():
                pipeline.load_cursor(cursor_path)
            elif isinstance(st_payload.get("cursor_state"), dict):
                pipeline.restore_cursor_state(StreamCursorState.from_dict(st_payload["cursor_state"]))
            # Restore RNG states LAST so subsequent training steps are bit-identical!
            if st_payload.get("py_rng_state"):
                random.setstate(deserialize_rng_state(st_payload["py_rng_state"]))
            if isinstance(st_payload.get("torch_rng_state"), torch.Tensor):
                torch.set_rng_state(st_payload["torch_rng_state"].cpu())
            if torch.cuda.is_available() and isinstance(st_payload.get("cuda_rng_state"), list):
                try:
                    torch.cuda.set_rng_state_all([t.cpu() for t in st_payload["cuda_rng_state"]])
                except Exception:
                    pass
        elif cursor_path.is_file():
            c_st = pipeline.load_cursor(cursor_path)
            start_step = int(c_st.global_step) // max(1, grad_accum)
            resumed_from_step = start_step
            tokens_seen = int(c_st.total_tokens_yielded)

    # Set up HF mirror + graceful SIGINT/SIGTERM save flag
    hf_mirror = AsyncHFHubMirror(
        args.hf_repo,
        subdir=args.hf_subdir,
        hf_api_factory=hf_api_factory,
    )
    stop_requested = {"flag": False}

    def _handle_signal(_signum: int, _frame: Any) -> None:
        stop_requested["flag"] = True

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    if args.install_signal_handlers:
        try:
            signal.signal(signal.SIGINT, _handle_signal)
            signal.signal(signal.SIGTERM, _handle_signal)
        except ValueError:
            pass  # Not in main thread (e.g. pytest worker)

    use_chunked_ce = bool(args.chunked_ce) or (hw["device_type"] == "cuda" and not args.no_chunked_ce)
    ce_chunk_tokens = max(16, int(args.ce_chunk_tokens))
    use_bounded_dft = (stage == "midtrain") or bool(args.use_bounded_dft)
    dft_p_min = float(args.dft_p_min)
    flops_per_tok = estimate_flops_per_token(model, seq_len=seq_len)
    peak_flops = float(hw["peak_tflops_bf16"]) * 1.0e12

    metrics_path = out_dir / METRICS_JSONL_NAME
    summary_path = out_dir / SUMMARY_JSON_NAME
    last_save_time = time.monotonic()
    run_start_time = time.monotonic()
    last_step_metrics: dict[str, Any] = {}
    steps_completed_this_run = 0
    saved_checkpoints = 0
    health_checks: list[dict[str, Any]] = []
    loss_ema: float | None = None

    if hw["device_type"] == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    prefetch_depth = max(0, int(args.prefetch_batches))
    prefetcher = DeterministicBatchPrefetcher(
        pipeline,
        batch_size=micro_batch,
        prefetch_batches=prefetch_depth,
        pin_memory=(hw["device_type"] == "cuda"),
    )

    try:
        model.train()
        for step in range(start_step + 1, total_steps + 1):
            t_step0 = time.perf_counter()
            lr_now, wsd_phase = compute_wsd_lr(
                step,
                total_steps=total_steps,
                warmup_steps=warmup_steps,
                decay_start_step=decay_start_step,
                lr_max=lr_max,
                lr_min=lr_min,
                decay_style=str(args.wsd_decay_style),
            )
            set_optimizer_lr(optimizer, lr_now, muon_lr_ratio=float(args.muon_lr_ratio))
            optimizer.zero_grad(set_to_none=True)

            # Optional stochastic Huginn depth sampling (seeded via global random -> resume exact!)
            eff_r: int | None = None
            if args.sample_huginn_r and cfg.use_huginn_core and cfg.n_core > 0:
                u = random.random()
                eff_r = 1 if u < 0.15 else (2 if u < 0.90 else 3)

            acc_total = 0.0
            acc_p1 = 0.0
            acc_mtp = 0.0
            acc_aux = 0.0
            step_tokens = 0
            last_aux_stats: dict[str, Any] = {}

            amp_ctx = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if hw["use_cuda_bf16_amp"]
                else contextlib.nullcontext()
            )

            for _ga in range(grad_accum):
                batch = prefetcher.next_batch()
                in_ids = batch["input_ids"].to(device, non_blocking=(hw["device_type"] == "cuda"))
                tgt_ids = batch["target_ids"].to(device, non_blocking=(hw["device_type"] == "cuda"))
                l_mask = batch["loss_mask"].to(device, non_blocking=(hw["device_type"] == "cuda"))
                a_mask = batch["attention_mask"].to(device, non_blocking=(hw["device_type"] == "cuda"))
                step_tokens += int(in_ids.numel())

                with amp_ctx:
                    if use_chunked_ce:
                        with _skip_full_lm_head(model):
                            out = model(
                                in_ids,
                                attention_mask=a_mask,
                                core_repeats=eff_r,
                                return_hidden=True,
                                return_enc_hidden=(cfg.mtp_depth > 0),
                            )
                        p1_loss = compute_chunked_lm_loss(
                            out.hidden,
                            model.base_head.weight,
                            tgt_ids,
                            l_mask,
                            chunk_tokens=ce_chunk_tokens,
                            use_bounded_dft=use_bounded_dft,
                            dft_p_min=dft_p_min,
                            use_checkpoint=True,
                        )
                        if cfg.mtp_depth > 0:
                            mtp_loss = compute_chunked_mtp_loss(
                                model,
                                out.aux_stats["h_enc"],
                                tgt_ids,
                                l_mask,
                                attention_mask=a_mask,
                                chunk_tokens=ce_chunk_tokens,
                                use_bounded_dft=use_bounded_dft,
                                dft_p_min=dft_p_min,
                                use_checkpoint=True,
                            )
                        else:
                            mtp_loss = p1_loss.new_zeros(())
                    else:
                        out = model(
                            in_ids,
                            attention_mask=a_mask,
                            core_repeats=eff_r,
                            return_hidden=True,
                            return_enc_hidden=(cfg.mtp_depth > 0),
                        )
                        p1_loss = compute_v5_lm_loss(
                            out.logits,
                            tgt_ids,
                            l_mask,
                            use_bounded_dft=use_bounded_dft,
                            dft_p_min=dft_p_min,
                        )
                        if cfg.mtp_depth > 0:
                            mtp_loss = model.compute_mtp_loss(
                                out.aux_stats["h_enc"],
                                tgt_ids,
                                l_mask,
                                attention_mask=a_mask,
                                use_bounded_dft=use_bounded_dft,
                                dft_p_min=dft_p_min,
                            )
                        else:
                            mtp_loss = p1_loss.new_zeros(())

                    aux_loss = p1_loss.new_zeros(())
                    if cfg.use_wreath and not args.freeze_prelude:
                        aux_loss = aux_loss + float(args.wreath_reg_weight) * out.reg_loss.float()
                    if cfg.use_moe:
                        aux_loss = aux_loss + out.reg_components["moe_aux"].float()
                    if cfg.use_miras_lmm:
                        aux_loss = aux_loss + float(cfg.lmm_assoc_loss_weight) * out.reg_components["lmm_yaad"].float()
                    if cfg.use_native_plastic_lora:
                        aux_loss = aux_loss + float(cfg.plastic_ortho_weight) * out.reg_components["plastic_aux"].float()
                    if cfg.use_huginn_core and cfg.n_core > 0:
                        aux_loss = aux_loss + 0.01 * out.reg_components["halt_reg"].float()

                    micro_loss = p1_loss + float(cfg.mtp_loss_weight) * mtp_loss + aux_loss

                if not torch.isfinite(micro_loss):
                    raise RuntimeError(f"Non-finite training loss detected at step {step}: {micro_loss.item()!r}")

                if micro_loss.requires_grad:
                    (micro_loss / float(grad_accum)).backward()
                acc_total += float(micro_loss.detach().item()) / float(grad_accum)
                acc_p1 += float(p1_loss.detach().item()) / float(grad_accum)
                acc_mtp += float(mtp_loss.detach().item()) / float(grad_accum)
                acc_aux += float(aux_loss.detach().item()) / float(grad_accum)
                last_aux_stats = out.aux_stats

            grad_norm = clip_grad_norm_unique(model.parameters(), max_norm=float(args.grad_clip))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            # DeepSeek-V3 aux-loss-free bias update with exp17 (#455) smooth WSD gamma
            # (0.006 -> 0.002 -> 0.0) & zero-mean recentering (strictly skips Prelude when frozen!)
            if cfg.use_moe and cfg.moe_aux_loss_free:
                bias_gamma = compute_moe_bias_gamma(
                    step,
                    total_steps=total_steps,
                    decay_start_step=decay_start_step,
                    gamma_early=float(args.moe_bias_gamma_early),
                    gamma_late=float(args.moe_bias_gamma_late),
                )
                if bias_gamma > 0.0:
                    update_moe_biases_respecting_freeze(
                        model,
                        gamma=bias_gamma,
                        freeze_prelude=bool(args.freeze_prelude),
                        dead_boost=2.0,
                        recenter=True,
                    )

            sync_device(device)
            dt_step = max(1e-6, time.perf_counter() - t_step0)
            tokens_seen += step_tokens
            steps_completed_this_run += 1
            tok_per_s = float(step_tokens) / dt_step
            mfu_pct = (100.0 * (tok_per_s * flops_per_tok) / peak_flops) if peak_flops > 0.0 else 0.0
            wreath_tel = extract_wreath_telemetry(last_aux_stats)
            mem_tel = measure_vram_and_rss_gib(device)
            ssd_free = get_free_disk_gib(out_dir)

            improved = acc_total < best_loss
            if improved:
                best_loss = acc_total

            row = {
                "step": int(step),
                "tokens_seen": int(tokens_seen),
                "stage": stage,
                "wsd_phase": wsd_phase,
                "lr": round(lr_now, 8),
                "loss": round(acc_total, 6),
                "p1": round(acc_p1, 6),
                "mtp": round(acc_mtp, 6),
                "aux": round(acc_aux, 6),
                "grad_norm": round(grad_norm, 5),
                "dead_experts": int(last_aux_stats.get("moe_dead_experts_total", 0)),
                "moe_cv": round(float(last_aux_stats.get("moe_mean_load_cv", 0.0)), 4),
                "moe_drop": round(float(last_aux_stats.get("moe_mean_drop_rate", 0.0)), 5),
                "moe_pad_theft": int(last_aux_stats.get("moe_pad_theft_total", 0)),
                "crt_valley": wreath_tel["crt_valley"],
                "swap_valley": wreath_tel["swap_valley"],
                "swap_neg": wreath_tel["swap_neg"],
                "tok_per_s": round(tok_per_s, 1),
                "mfu_pct": round(mfu_pct, 2),
                "peak_vram_gib": mem_tel["peak_vram_gib"],
                "peak_rss_gib": mem_tel["peak_rss_gib"],
                "ssd_free_gib": round(ssd_free, 2),
            }
            last_step_metrics = row
            loss_ema = acc_total if loss_ema is None else (0.9 * loss_ema + 0.1 * acc_total)

            if (step % max(1, int(args.log_every)) == 0) or (step == total_steps) or (step == start_step + 1):
                _append_jsonl_strict(metrics_path, row)
                if not args.quiet:
                    print(
                        f"[v5 {stage}] step={step}/{total_steps} ({wsd_phase}) "
                        f"tok={tokens_seen:,} loss={row['loss']:.4f} p1={row['p1']:.4f} mtp={row['mtp']:.4f} "
                        f"dead_exp={row['dead_experts']} cv={row['moe_cv']:.3f} "
                        f"crt={row['crt_valley']:.4f} swp={row['swap_valley']:.4f} "
                        f"tok/s={row['tok_per_s']:.1f} mfu={row['mfu_pct']:.1f}% "
                        f"vram={row['peak_vram_gib']:.2f}G free={row['ssd_free_gib']:.1f}G",
                        flush=True,
                    )

            # Live H100 GPU utilization & routing health check at step 5 and every health_check_every steps
            hc_every = max(1, int(args.health_check_every))
            if (step == 5) or (step % hc_every == 0) or (step == total_steps):
                hc = evaluate_training_health_check(
                    row,
                    hw=hw,
                    preset=preset,
                    min_free_gib=min_free_gib,
                    loss_ema=loss_ema,
                )
                health_checks.append(hc)
                if not args.quiet:
                    tag = "HEALTH OK" if hc["healthy"] else f"HEALTH ALERT: {', '.join(hc['alerts'])}"
                    print(
                        f"[v5 {tag}] step={step} tok/s={hc['tok_per_s']:.1f} mfu={hc['mfu_pct']:.1f}% "
                        f"dead_exp={hc['dead_experts']} cv={hc['moe_cv']:.3f} "
                        f"loss={hc['loss']:.4f} grad_norm={hc['grad_norm']:.3f}",
                        flush=True,
                    )

            # Time-based OR step-based disconnect-proof checkpointing
            mins_since_save = (time.monotonic() - last_save_time) / 60.0
            due_step = (int(args.save_every_steps) > 0) and (step % int(args.save_every_steps) == 0)
            due_time = (float(args.save_every_mins) > 0.0) and (mins_since_save >= float(args.save_every_mins))
            is_final = (step == total_steps) or stop_requested["flag"]
            if due_step or due_time or is_final:
                elapsed_tot = prior_elapsed_s + (time.monotonic() - run_start_time)
                save_v5_training_bundle(
                    out_dir=out_dir,
                    model=model,
                    optimizer=optimizer,
                    pipeline=pipeline,
                    step=step,
                    tokens_seen=tokens_seen,
                    wsd_phase=wsd_phase,
                    stage=stage,
                    preset=preset,
                    loss_val=acc_total,
                    best_loss=best_loss,
                    elapsed_s=elapsed_tot,
                    min_free_gib=min_free_gib,
                    save_best=bool(args.save_best and improved),
                    drive_dir=drive_dir,
                    hf_mirror=hf_mirror,
                    hf_upload_train_state=bool(args.hf_upload_train_state),
                    blocking_hf=bool(is_final and args.hf_blocking_final),
                    tokenizer_path=tok_path,
                    cursor_state_override=prefetcher.last_consumed_cursor,
                )
                saved_checkpoints += 1
                last_save_time = time.monotonic()

            if stop_requested["flag"]:
                break
    finally:
        prefetcher.close()
        if args.install_signal_handlers:
            try:
                signal.signal(signal.SIGINT, prev_sigint)
                signal.signal(signal.SIGTERM, prev_sigterm)
            except ValueError:
                pass

    prelude_drift = measure_v5_prelude_total_drift(model, prelude_fp, prelude_bufs)
    total_elapsed_s = prior_elapsed_s + (time.monotonic() - run_start_time)
    mem_est = estimate_v5_memory_gb(model, micro_batch_size=micro_batch, seq_len=seq_len, h100_fp32_master=use_fp32_master)

    final_step = last_step_metrics.get("step", start_step)
    summary: dict[str, Any] = {
        "schema_version": "philosopher_v5_train_summary_1",
        "preset": preset,
        "stage": stage,
        "mode": stream_mode,
        "device": device,
        "hardware": hw,
        "compile_status": compile_status,
        "chunked_ce_enabled": bool(use_chunked_ce),
        "ce_chunk_tokens": int(ce_chunk_tokens),
        "use_bounded_dft": bool(use_bounded_dft),
        "dft_p_min": float(dft_p_min),
        "fp32_master_weights": bool(use_fp32_master),
        "fused_adamw_enabled": bool(use_fused_adamw),
        "prefetch_batches": int(prefetch_depth),
        "strict_streaming": bool(strict_streaming_eff),
        "moe_seq_aux_weight": float(cfg.moe_seq_aux_weight),
        "moe_bias_gamma_early": float(args.moe_bias_gamma_early),
        "moe_bias_gamma_late": float(args.moe_bias_gamma_late),
        "freeze_prelude": bool(args.freeze_prelude),
        "frozen_prelude_params": int(frozen_prelude_params),
        "prelude_wreath_drift": round(float(prelude_drift), 8),
        "exact_zero_prelude_wreath_drift": bool(prelude_drift == 0.0),
        "seq_len": int(seq_len),
        "micro_batch": int(micro_batch),
        "grad_accum": int(grad_accum),
        "tokens_per_step": int(micro_batch * grad_accum * seq_len),
        "total_params": int(model.count_parameters()),
        "active_r2_params": int(model.count_active_parameters(core_repeats=cfg.core_repeats)),
        "resumed": bool(resume_info["found"]),
        "resume_source": str(resume_info["source"]),
        "resumed_from_step": int(resumed_from_step),
        "final_step": int(final_step),
        "target_total_steps": int(total_steps),
        "steps_completed_this_run": int(steps_completed_this_run),
        "tokens_seen": int(tokens_seen),
        "best_loss": round(float(best_loss), 6) if math.isfinite(best_loss) else 0.0,
        "elapsed_s": round(float(total_elapsed_s), 3),
        "saved_checkpoints": int(saved_checkpoints),
        "interrupted_cleanly": bool(stop_requested["flag"]),
        "last_step_metrics": last_step_metrics,
        "health_checks": health_checks[-10:],
        "stream_preview": stream_preview_report,
        "memory_estimate": mem_est,
        "tokenizer_audit": tok_audit,
        "leakage_audit_clean": None if leakage_audit is None else bool(leakage_audit["clean"]),
        "hf_hub_disable_xet": os.environ.get("HF_HUB_DISABLE_XET") == "1",
        "hf_uploads": [],
        "artifacts": {
            "deploy_latest": DEPLOY_LATEST_NAME,
            "train_state_latest": TRAIN_STATE_LATEST_NAME,
            "stream_cursor_latest": CURSOR_LATEST_NAME,
            "tokenizer": tok_path.name,
            "metrics_jsonl": METRICS_JSONL_NAME,
            "summary_json": SUMMARY_JSON_NAME,
        },
    }
    save_json_clean(summary_path, summary)
    if hf_mirror.enabled:
        hf_mirror.submit_files(
            [summary_path, metrics_path],
            staging_root=out_dir,
            commit_message=f"Philosopher v5 {stage} final summary step={final_step}",
            blocking=bool(args.hf_blocking_final),
        )
    hf_uploads = hf_mirror.flush()
    summary["hf_uploads"] = hf_uploads
    save_json_clean(summary_path, summary)
    if drive_dir is not None:
        _atomic_copy_file(summary_path, drive_dir / SUMMARY_JSON_NAME)
    gc.collect()
    return summary


# =====================================================================
# 8. CLI Entry Point
# =====================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Philosopher v5.0 H100 80 GB / A100 / L4 / MPS / CPU Stage 1 Pretrain & Stage 2 Mid-Train."
    )
    p.add_argument(
        "--preset",
        type=str,
        default="v5_950m_moe_wreath",
        choices=("v5_950m_moe_wreath", "v5_15m_moe_wreath_proxy", "v5_smoke"),
        help="Model architecture preset.",
    )
    p.add_argument(
        "--stage",
        type=str,
        default="pretrain",
        choices=("pretrain", "midtrain"),
        help="Training stage: Stage 1 pretrain (WSD + CE) or Stage 2 midtrain (Bounded DFT + long ctx).",
    )
    p.add_argument("--mode", type=str, default="local_offline", choices=("local_offline", "streaming_hf"))
    p.add_argument(
        "--strict-streaming",
        dest="strict_streaming",
        action="store_true",
        help="Raise loud error if all HF mirrors fail in streaming_hf mode (default ON).",
    )
    p.add_argument(
        "--no-strict-streaming",
        dest="strict_streaming",
        action="store_false",
        help="Allow local fallback in streaming_hf mode (offline tests only).",
    )
    p.set_defaults(strict_streaming=True)
    p.add_argument(
        "--preview-streams",
        type=int,
        default=0,
        help="Preview N real samples per live HF stream before Step 0 (0 = skip).",
    )
    p.add_argument(
        "--prefetch-batches",
        type=int,
        default=4,
        help="Background CPU prefetch queue depth with pin_memory & exact cursor snapshots (0 = disable).",
    )
    p.add_argument("--device", type=str, default="auto", help="Target device: auto|cuda|mps|cpu.")
    p.add_argument("--smoke", action="store_true", help="Fast CPU/local smoke run using v5_smoke preset.")
    p.add_argument("--out-dir", type=str, default="checkpoints_v2/v5_pretrain", help="Local checkpoint output directory.")
    p.add_argument("--drive-dir", type=str, default=None, help="Optional Google Drive mirror directory.")
    p.add_argument("--hf-repo", type=str, default=None, help="Optional HF Hub repo (e.g. Manageriii/philosopher-micro-rsi).")
    p.add_argument("--hf-subdir", type=str, default="v5", help="Subdirectory inside HF Hub repo.")
    p.add_argument("--hf-upload-train-state", action="store_true", help="Also upload optimizer state to HF Hub.")
    p.add_argument("--hf-blocking-final", action="store_true", help="Wait synchronously on final HF Hub upload.")
    p.add_argument("--tokenizer", type=str, default=None, help="Path to tokenizer_v5.json (auto-built if missing).")
    p.add_argument("--vocab-size", type=int, default=None, help="Override tokenizer vocab size when building.")
    p.add_argument("--init-ckpt", type=str, default=None, help="Optional Stage 1 deploy checkpoint for Stage 2 midtrain.")
    p.add_argument("--curated-dir", type=str, default=None, help="Optional runtime-only curated corpus directory.")
    p.add_argument("--resume", action="store_true", help="Resume from out-dir -> drive-dir -> hf-repo exact cursor.")

    # Schedule & optimization hyperparameters
    p.add_argument("--seq-len", type=int, default=0, help="Sequence length (0 = preset/stage default).")
    p.add_argument("--micro-batch", type=int, default=0, help="Micro-batch size (0 = hardware auto-tune).")
    p.add_argument("--grad-accum", type=int, default=0, help="Gradient accumulation steps (0 = hardware auto-tune).")
    p.add_argument("--total-steps", type=int, default=0, help="Total optimizer steps (0 = preset default).")
    p.add_argument("--warmup-steps", type=int, default=-1, help="WSD warmup steps (-1 = 2%% of total_steps).")
    p.add_argument("--decay-start-step", type=int, default=-1, help="WSD decay start step (-1 = 85%% of total_steps).")
    p.add_argument("--wsd-decay-style", type=str, default="sqrt", choices=("sqrt", "cosine"))
    p.add_argument("--lr", type=float, default=None, help="Peak learning rate.")
    p.add_argument("--min-lr", type=float, default=None, help="Minimum WSD decay learning rate.")
    p.add_argument("--muon-lr-ratio", type=float, default=1.0, help="NorMuon / AdamW LR multiplier.")
    p.add_argument("--weight-decay", type=float, default=0.01, help="Decoupled weight decay for NorMuon matrices.")
    p.add_argument("--grad-clip", type=float, default=1.0, help="Unique-parameter global gradient clip norm.")
    p.add_argument("--wreath-reg-weight", type=float, default=0.05, help="Wreath regularization loss weight.")
    p.add_argument("--moe-seq-aux-weight", type=float, default=0.02, help="Fine-grained MoE sequence aux weight (exp17 optimal: 0.02).")
    p.add_argument("--moe-bias-gamma-early", type=float, default=0.006, help="Early WSD MoE router bias update rate.")
    p.add_argument("--moe-bias-gamma-late", type=float, default=0.002, help="Late pre-decay WSD MoE router bias update rate.")
    p.add_argument("--health-check-every", type=int, default=100, help="Run live GPU/MoE/loss health check every N steps (plus step 5).")
    p.add_argument("--use-bounded-dft", action="store_true", help="Force Bounded DFT even in pretrain.")
    p.add_argument("--dft-p-min", type=float, default=0.06, help="Bounded DFT probability floor p_min.")
    p.add_argument("--freeze-prelude", action="store_true", help="Freeze Prelude L0-L5 Wreath gears (exact 0.0 drift).")
    p.add_argument("--sample-huginn-r", action="store_true", help="Stochastically sample Huginn depth R in {1,2,3}.")

    # Precision, VRAM & compilation controls
    p.add_argument("--chunked-ce", action="store_true", help="Enable chunked FP32 logit CE (default ON on CUDA).")
    p.add_argument("--no-chunked-ce", action="store_true", help="Disable chunked FP32 logit CE.")
    p.add_argument("--ce-chunk-tokens", type=int, default=4096, help="Tokens per FP32 CE chunk (4096 -> 0.50 GiB).")
    p.add_argument("--compile", action="store_true", help="Enable block-level PyTorch compile.")
    p.add_argument("--compile-mode", type=str, default="default", help="PyTorch compile mode.")
    p.add_argument("--grad-ckpt", action="store_true", help="Force gradient checkpointing ON.")
    p.add_argument("--no-grad-ckpt", action="store_true", help="Force gradient checkpointing OFF.")
    p.add_argument("--bf16", action="store_true", help="Force BF16 weights on fresh preset.")
    p.add_argument("--fp32", action="store_true", help="Force FP32 weights on fresh preset.")
    p.add_argument("--fp32-master", type=lambda s: s.lower() in ("1", "true", "yes"), default=None)

    # Checkpointing, logging, determinism & safety guards
    p.add_argument("--save-every-steps", type=int, default=0, help="Save rolling bundle every N steps (0 = time/final only).")
    p.add_argument("--save-every-mins", type=float, default=20.0, help="Save rolling bundle every N minutes (default 20).")
    p.add_argument("--save-best", action="store_true", help="Also maintain v5_deploy_best.pt on loss improvements.")
    p.add_argument("--min-free-gib", type=float, default=None, help="Minimum free disk space guard (GiB).")
    p.add_argument("--log-every", type=int, default=1, help="Log progress every N optimizer steps.")
    p.add_argument("--audit-leakage", action="store_true", help="Run audit_v5_zero_leakage before training.")
    p.add_argument("--seed", type=int, default=42, help="Master model/training RNG seed.")
    p.add_argument("--stream-seed", type=int, default=DEFAULT_V5_STREAM_SEED, help="Streaming data cursor seed.")
    p.add_argument("--quiet", action="store_true", help="Suppress per-step stdout logs.")
    p.add_argument("--no-signal-handlers", dest="install_signal_handlers", action="store_false")
    p.set_defaults(install_signal_handlers=True)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    summary = run_v5_training(args)
    if not args.quiet:
        print(
            f"[v5 {summary['stage']} done] step={summary['final_step']}/{summary['target_total_steps']} "
            f"tokens={summary['tokens_seen']:,} best_loss={summary['best_loss']:.4f} "
            f"prelude_drift={summary['prelude_wreath_drift']:.6f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
