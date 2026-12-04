"""Flagship 10M-50M Scaling Presets, Memory Estimator & Zero-Dead-Param Auditor.

Built cleanly on top of the existing ``PhilosopherV2Config`` and
``PhilosopherV2Model`` (without modifying ``config.py`` or ``models.py``),
providing strictly parameter-matched 12M architectures plus BF16-safe 25M and
50M capacity points tuned for a single 24 GB Apple M4 Pro laptop:

  - ``ar_1_5m_deltanet``  : ~1.49M reference (exact Exp3 M1_ar_deltanet baseline)
  - ``ar_12m_deltanet``   : ~12.01M dense SwiGLU 3:1 Hybrid DeltaNet + Sliding Attn
  - ``ar_12m_looped``     : ~11.98M recursive weight-shared 2x4 looped depth (8L eff.)
  - ``ar_12m_wreath_crt`` : ~12.00M Wreath v1.2 Prime-Power CRT Clock + 2-Stage Unsigned Swap-Box
  - ``ar_25m_deltanet``   : ~24.99M BF16-safe 8L 3:1 Hybrid DeltaNet
  - ``ar_50m_deltanet``   : ~49.76M BF16-safe 12L 3:1 Hybrid DeltaNet

Also exposes exact unique parameter counting (respecting weight tying),
theoretical FP32 / BF16-mixed / pure-BF16 weight+optimizer+activation memory
estimation in GB, and a CPU-only zero-dead-parameter gradient-flow verifier.
"""

from __future__ import annotations

import json
import math
from typing import Any, Callable

import torch
import torch.nn.functional as F

from philosopher_v2.config import PhilosopherV2Config
from philosopher_v2.models import PhilosopherV2Model
from philosopher_v2.optimizers import partition_muon_params

FLAGSHIP_SCALE_PRESETS: tuple[str, ...] = (
    "ar_12m_deltanet",
    "ar_12m_looped",
    "ar_12m_wreath_crt",
    "ar_25m_deltanet",
    "ar_50m_deltanet",
)

ALL_SCALE_PRESETS: tuple[str, ...] = (
    "ar_1_5m_deltanet",
    *FLAGSHIP_SCALE_PRESETS,
    "ar_12m_looped_3x4",
)

RECOMMENDED_MUON_BASE_LR: dict[str, float] = {
    "ar_1_5m_deltanet": 2.5e-3,
    "ar_12m_deltanet": 1.8e-3,
    "ar_12m_looped": 1.6e-3,
    "ar_12m_looped_3x4": 1.5e-3,
    "ar_12m_wreath_crt": 1.8e-3,
    "ar_25m_deltanet": 1.4e-3,
    "ar_50m_deltanet": 1.0e-3,
}


def _common_ar_defaults(
    *,
    vocab_size: int = 1024,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Shared AR defaults synced to ``superbpe_op_atomic`` (or any passed tokenizer)."""
    kw: dict[str, Any] = {
        "arch_type": "ar",
        "vocab_size": int(vocab_size),
        "mod_vocab_size": 0,
        "max_seq_len": 1024,
        "tie_embeddings": True,
        "lean_projections": True,
        "ffn_type": "swiglu",
        "use_engram": False,
        "use_specialist_bank": False,
        "residual_type": "prenorm",
        "pos_encoding": "rope_sliding",
        "attn_window": 24,
        "enable_probes": True,
        "enable_confidence_head": True,
        "conf_detach_backbone": True,
    }
    if tokenizer is not None:
        kw["vocab_size"] = int(tokenizer.vocab_size)
        kw["mod_vocab_size"] = int(getattr(tokenizer, "mod_vocab_size", 0))
        for attr in (
            "pad_token_id",
            "mask_token_id",
            "bos_token_id",
            "eos_token_id",
            "think_start_id",
            "think_end_id",
            "ans_start_id",
            "ans_end_id",
        ):
            val = getattr(tokenizer, attr, None)
            if val is not None:
                kw[attr] = int(val)
        b_ids = getattr(tokenizer, "boundary_token_ids", None)
        if b_ids is not None:
            kw["snap_boundary_token_ids"] = tuple(int(x) for x in b_ids)
    return kw


# =====================================================================
# 1. Clean 10M-50M Factory Presets (Built on Existing PhilosopherV2Config)
# =====================================================================

def preset_ar_1_5m_deltanet(
    *,
    tokenizer: Any | None = None,
    vocab_size: int = 1024,
    smoke: bool = False,
    **overrides: Any,
) -> PhilosopherV2Config:
    """~1.494M reference 4L 3:1 Hybrid DeltaNet AR preset (exact Exp3 M1 baseline)."""
    kw = _common_ar_defaults(vocab_size=vocab_size, tokenizer=tokenizer)
    kw.update(
        d_model=64 if smoke else 160,
        n_heads=4 if smoke else 8,
        n_layers=4,
        n_unique_blocks=4,
        loop_repeats=1,
        mlp_mult=2.0 if smoke else 2.85,
        attn_layers=(3,),
        use_wreath=False,
        wreath_clk_mode="none",
        wreath_swap_mode="none",
        wreath_clk_layers=(),
        wreath_swap_layers=(),
        std_alpha_max=None,
        precision="fp32",
    )
    kw.update(overrides)
    return PhilosopherV2Config(**kw)


def preset_ar_12m_deltanet(
    *,
    tokenizer: Any | None = None,
    vocab_size: int = 1024,
    smoke: bool = False,
    **overrides: Any,
) -> PhilosopherV2Config:
    """~12.011M dense SwiGLU 8L 3:1 Hybrid DeltaNet + Sliding Attn AR preset."""
    kw = _common_ar_defaults(vocab_size=vocab_size, tokenizer=tokenizer)
    kw.update(
        d_model=64 if smoke else 352,
        n_heads=4 if smoke else 8,  # d_head = 44 (even, RoPE-safe)
        n_layers=4 if smoke else 8,
        n_unique_blocks=4 if smoke else 8,
        loop_repeats=1,
        mlp_mult=2.0 if smoke else 2.52,
        attn_layers=(3,) if smoke else (3, 7),
        use_wreath=False,
        wreath_clk_mode="none",
        wreath_swap_mode="none",
        wreath_clk_layers=(),
        wreath_swap_layers=(),
        std_alpha_max=None,
        precision="fp32",
    )
    kw.update(overrides)
    return PhilosopherV2Config(**kw)


def preset_ar_12m_looped(
    *,
    tokenizer: Any | None = None,
    vocab_size: int = 1024,
    smoke: bool = False,
    **overrides: Any,
) -> PhilosopherV2Config:
    """~11.976M recursive weight-shared 2x4 looped depth preset (8L effective, d=640).

    Directly tests whether Exp1's looped-depth parameter-efficiency breakthrough
    (2 unique DeltaNet+Attn blocks looped 4x = 8L effective depth, matched to
    ar_12m_deltanet's 8L depth and 12.0M param count within +-0.2%) holds at 12M scale.
    """
    kw = _common_ar_defaults(vocab_size=vocab_size, tokenizer=tokenizer)
    kw.update(
        d_model=64 if smoke else 640,
        n_heads=4 if smoke else 16,  # d_head = 40 (even, clean for WY & FP8)
        n_layers=4 if smoke else 8,
        n_unique_blocks=2,
        loop_repeats=2 if smoke else 4,
        mlp_mult=2.0 if smoke else 3.08,
        attn_layers=(1,),
        use_wreath=False,
        wreath_clk_mode="none",
        wreath_swap_mode="none",
        wreath_clk_layers=(),
        wreath_swap_layers=(),
        std_alpha_max=None,
        precision="fp32",
    )
    kw.update(overrides)
    return PhilosopherV2Config(**kw)


def preset_ar_12m_looped_3x4(
    *,
    tokenizer: Any | None = None,
    vocab_size: int = 1024,
    smoke: bool = False,
    **overrides: Any,
) -> PhilosopherV2Config:
    """~11.99M optional 3x4 looped depth preset (12L effective, 2:1 DeltaNet:Attn)."""
    kw = _common_ar_defaults(vocab_size=vocab_size, tokenizer=tokenizer)
    kw.update(
        d_model=64 if smoke else 576,
        n_heads=4 if smoke else 12,  # d_head = 48
        n_layers=6 if smoke else 12,
        n_unique_blocks=3,
        loop_repeats=2 if smoke else 4,
        mlp_mult=2.0 if smoke else 2.35,
        attn_layers=(2,),
        use_wreath=False,
        wreath_clk_mode="none",
        wreath_swap_mode="none",
        wreath_clk_layers=(),
        wreath_swap_layers=(),
        std_alpha_max=None,
        precision="fp32",
    )
    kw.update(overrides)
    return PhilosopherV2Config(**kw)


def preset_ar_12m_wreath_crt(
    *,
    tokenizer: Any | None = None,
    vocab_size: int = 1024,
    smoke: bool = False,
    **overrides: Any,
) -> PhilosopherV2Config:
    """~11.996M 8L 3:1 Hybrid with Wreath v1.2 Prime-Power CRT Clock + 2-Stage Unsigned Swap-Box.

    Combines Exp3's top two Wreath mechanisms inside an 8L 3:1 stack matched within
    0.15% to ar_12m_deltanet:
      L0: DeltaNet | L1: CRT Clock (Z_4 x Z_3) | L2: Unsigned Swap-Box | L3: Sliding Attn
      L4: DeltaNet | L5: Unsigned Swap-Box     | L6: DeltaNet          | L7: Sliding Attn
    """
    kw = _common_ar_defaults(vocab_size=vocab_size, tokenizer=tokenizer)
    kw.update(
        d_model=64 if smoke else 352,
        n_heads=4 if smoke else 8,  # d_head = 44
        n_layers=4 if smoke else 8,
        n_unique_blocks=4 if smoke else 8,
        loop_repeats=1,
        mlp_mult=2.0 if smoke else 2.62,
        attn_layers=(3,) if smoke else (3, 7),
        use_wreath=True,
        wreath_clk_mode="crt_dials",
        wreath_swap_mode="unsigned_householder",
        wreath_clk_layers=(1,),
        wreath_swap_layers=(2,) if smoke else (2, 5),
        clk_wreath_heads=4 if smoke else 8,
        swap_wreath_heads=4 if smoke else 8,
        clock_moduli=(4, 3),
        d_swap=4,
        n_swap_reflections=2,
        std_alpha_max=0.45,
        wreath_alpha_one=True,
        precision="fp32",
    )
    kw.update(overrides)
    return PhilosopherV2Config(**kw)


def preset_ar_25m_deltanet(
    *,
    tokenizer: Any | None = None,
    vocab_size: int = 1024,
    smoke: bool = False,
    **overrides: Any,
) -> PhilosopherV2Config:
    """~24.991M BF16-safe 8L 3:1 Hybrid DeltaNet preset (d=512, H=16, d_head=32)."""
    kw = _common_ar_defaults(vocab_size=vocab_size, tokenizer=tokenizer)
    kw.update(
        d_model=64 if smoke else 512,
        n_heads=4 if smoke else 16,  # d_head = 32 (optimal Metal/WY/FP8 geometry)
        n_layers=4 if smoke else 8,
        n_unique_blocks=4 if smoke else 8,
        loop_repeats=1,
        mlp_mult=2.0 if smoke else 2.49,
        attn_layers=(3,) if smoke else (3, 7),
        use_wreath=False,
        wreath_clk_mode="none",
        wreath_swap_mode="none",
        wreath_clk_layers=(),
        wreath_swap_layers=(),
        std_alpha_max=None,
        precision="bf16",
    )
    kw.update(overrides)
    return PhilosopherV2Config(**kw)


def preset_ar_50m_deltanet(
    *,
    tokenizer: Any | None = None,
    vocab_size: int = 1024,
    smoke: bool = False,
    **overrides: Any,
) -> PhilosopherV2Config:
    """~49.763M BF16-safe 12L 3:1 Hybrid DeltaNet preset (d=576, H=12, d_head=48)."""
    kw = _common_ar_defaults(vocab_size=vocab_size, tokenizer=tokenizer)
    kw.update(
        d_model=64 if smoke else 576,
        n_heads=4 if smoke else 12,  # d_head = 48
        n_layers=4 if smoke else 12,
        n_unique_blocks=4 if smoke else 12,
        loop_repeats=1,
        mlp_mult=2.0 if smoke else 2.74,
        attn_layers=(3,) if smoke else (3, 7, 11),
        use_wreath=False,
        wreath_clk_mode="none",
        wreath_swap_mode="none",
        wreath_clk_layers=(),
        wreath_swap_layers=(),
        std_alpha_max=None,
        precision="bf16",
    )
    kw.update(overrides)
    return PhilosopherV2Config(**kw)


_PRESET_REGISTRY: dict[str, Callable[..., PhilosopherV2Config]] = {
    "ar_1_5m_deltanet": preset_ar_1_5m_deltanet,
    "ar_12m_deltanet": preset_ar_12m_deltanet,
    "ar_12m_looped": preset_ar_12m_looped,
    "ar_12m_looped_3x4": preset_ar_12m_looped_3x4,
    "ar_12m_wreath_crt": preset_ar_12m_wreath_crt,
    "ar_25m_deltanet": preset_ar_25m_deltanet,
    "ar_50m_deltanet": preset_ar_50m_deltanet,
}


def build_scale_config(
    preset_name: str,
    *,
    tokenizer: Any | None = None,
    vocab_size: int = 1024,
    smoke: bool = False,
    **overrides: Any,
) -> PhilosopherV2Config:
    """Constructs a ``PhilosopherV2Config`` for any named scaling preset."""
    key = preset_name.strip()
    if key not in _PRESET_REGISTRY:
        raise ValueError(
            f"Unknown scale preset {preset_name!r}; expected one of {sorted(_PRESET_REGISTRY)}"
        )
    return _PRESET_REGISTRY[key](
        tokenizer=tokenizer,
        vocab_size=vocab_size,
        smoke=smoke,
        **overrides,
    )


def recommended_lr_for_preset(preset_name: str, fallback: float = 1.8e-3) -> float:
    """Returns width/depth-calibrated MuonAdamW base LR for a scaling preset."""
    return float(RECOMMENDED_MUON_BASE_LR.get(preset_name.strip(), fallback))


# =====================================================================
# 2. Exact Parameter Accounting, Memory Model & Zero-Dead-Param Auditor
# =====================================================================

def _ensure_model(
    model_or_cfg: PhilosopherV2Model | PhilosopherV2Config,
) -> PhilosopherV2Model:
    if isinstance(model_or_cfg, PhilosopherV2Model):
        return model_or_cfg
    if isinstance(model_or_cfg, PhilosopherV2Config):
        return PhilosopherV2Model(model_or_cfg)
    raise TypeError(f"Expected PhilosopherV2Model or PhilosopherV2Config, got {type(model_or_cfg)}")


def measure_param_counts(
    model_or_cfg: PhilosopherV2Model | PhilosopherV2Config,
) -> dict[str, Any]:
    """Computes exact unique parameter breakdown (deduplicating tied weights)."""
    model = _ensure_model(model_or_cfg)
    cfg = model.config

    seen: set[int] = set()
    total_unique = 0
    trainable_unique = 0
    emb_params = 0
    backbone_params = 0
    probe_params = 0
    conf_params = 0
    other_params = 0

    for name, p in model.named_parameters():
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        n = int(p.numel())
        total_unique += n
        if p.requires_grad:
            trainable_unique += n
        if name.startswith(("base_emb", "mod_emb", "engram")):
            emb_params += n
        elif name.startswith(("enc_blocks", "enc_depth_emb", "enc_mhc_scales", "enc_norm_f", "out_norm")):
            backbone_params += n
        elif name.startswith("probe_"):
            probe_params += n
        elif name.startswith("conf_head"):
            conf_params += n
        else:
            other_params += n

    muon_ps, adamw_ps = partition_muon_params(model)
    muon_params = sum(int(p.numel()) for p in muon_ps)
    adamw_params = sum(int(p.numel()) for p in adamw_ps)
    tied_ok = (not cfg.tie_embeddings) or (model.base_head.weight is model.base_emb.weight)

    return {
        "total_unique_params": total_unique,
        "total_millions": round(total_unique / 1e6, 4),
        "trainable_unique_params": trainable_unique,
        "embedding_params": emb_params,
        "backbone_params": backbone_params,
        "probe_head_params": probe_params,
        "confidence_head_params": conf_params,
        "other_params": other_params,
        "muon_2d_params": muon_params,
        "adamw_other_params": adamw_params,
        "muon_param_fraction": round(muon_params / max(1, trainable_unique), 4),
        "weight_tying_verified": bool(tied_ok),
        "architecture": {
            "arch_type": cfg.arch_type,
            "d_model": cfg.d_model,
            "n_heads": cfg.n_heads,
            "d_head": cfg.d_head,
            "n_layers_effective": cfg.n_layers,
            "n_unique_blocks": cfg.n_unique_blocks,
            "loop_repeats": cfg.loop_repeats,
            "mlp_mult": cfg.mlp_mult,
            "vocab_size": cfg.vocab_size,
            "precision": cfg.precision,
            "use_wreath": cfg.use_wreath,
            "wreath_clk_mode": cfg.wreath_clk_mode,
            "wreath_swap_mode": cfg.wreath_swap_mode,
            "block_types": list(model.enc_block_types),
        },
    }


def estimate_memory_gb(
    model_or_cfg: PhilosopherV2Model | PhilosopherV2Config,
    *,
    batch_size: int = 32,
    seq_len: int = 192,
    optimizer: str = "muon",
    device_memory_gb: float = 24.0,
) -> dict[str, Any]:
    """Computes theoretical FP32 / BF16 weight, optimizer, and activation memory (GB).

    Accounts cleanly for Muon's 1-buffer momentum state on 2D hidden matrices vs
    AdamW's 2-buffer `(exp_avg, exp_avg_sq)` state on embeddings/norms/1D params,
    plus analytical per-layer activation footprint across effective depth `n_layers`.
    """
    counts = measure_param_counts(model_or_cfg)
    arch = counts["architecture"]
    n_tot = int(counts["total_unique_params"])
    n_muon = int(counts["muon_2d_params"])
    n_adam = int(counts["adamw_other_params"])

    gib = float(1024**3)
    w_fp32 = (n_tot * 4.0) / gib
    w_bf16 = (n_tot * 2.0) / gib
    w_fp8 = (n_tot * 1.0) / gib

    g_fp32 = (n_tot * 4.0) / gib
    g_bf16 = (n_tot * 2.0) / gib

    # Muon stores 1 FP32 momentum buffer per 2D matrix; AdamW stores 2 FP32 moments
    opt_muon_fp32 = (n_muon * 4.0 + n_adam * 8.0) / gib
    opt_adamw_fp32 = (n_tot * 8.0) / gib
    opt_muon_bf16 = (n_muon * 2.0 + n_adam * 4.0) / gib
    opt_adamw_bf16 = (n_tot * 4.0) / gib
    is_muon = optimizer.lower() == "muon"
    opt_active_fp32 = opt_muon_fp32 if is_muon else opt_adamw_fp32
    opt_active_bf16 = opt_muon_bf16 if is_muon else opt_adamw_bf16

    # Analytical activation memory estimate per effective layer:
    # Residual + norms + QKV + DeltaNet/Attn intermediates + SwiGLU (2*hid + silu + gate) + logits
    B = int(batch_size)
    T = int(seq_len)
    L = int(arch["n_layers_effective"])
    D = int(arch["d_model"])
    H = int(arch["n_heads"])
    dh = int(arch["d_head"])
    hid = int(round(D * float(arch["mlp_mult"])))
    V = int(arch["vocab_size"])

    # ~10*D residual/attn/conv + ~3*hid SwiGLU + recurrent WY chunk states (H*dh*dh per chunk)
    elems_per_layer = B * T * (10 * D + 3 * hid) + B * H * max(1, T // 16) * (dh * dh + 16 * dh)
    logit_elems = B * T * V * 2  # logits + log_softmax buffer in fp32
    act_fp32 = ((L * elems_per_layer + logit_elems) * 4.0) / gib
    act_bf16 = ((L * elems_per_layer) * 2.0 + logit_elems * 4.0) / gib

    # Static memory (weights + grads + optimizer states)
    static_fp32 = w_fp32 + g_fp32 + opt_active_fp32
    # Realistic mixed BF16: FP32 master weights + FP32 optimizer + BF16 activations/forward
    static_bf16_mixed = w_fp32 + g_bf16 + opt_active_fp32
    # Pure BF16 lower bound (if weights/grads/states stored in BF16)
    static_bf16_pure = w_bf16 + g_bf16 + opt_active_bf16

    # Peak training with ~1.25x allocator fragmentation margin
    peak_train_fp32 = static_fp32 + 1.25 * act_fp32
    peak_train_bf16_mixed = static_bf16_mixed + 1.25 * act_bf16
    # Inference (BF16 weights + single-pass no-grad scratch)
    inf_bf16 = w_bf16 + (B * T * (4 * D + V) * 2.0) / gib

    # Reserve 4 GB OS/Metal headroom on a 24 GB unified-memory MacBook Pro
    usable_gb = max(1.0, float(device_memory_gb) - 4.0)
    return {
        "assumptions": {
            "batch_size": B,
            "seq_len": T,
            "optimizer": optimizer.lower(),
            "device_memory_gb": float(device_memory_gb),
            "usable_budget_gb": usable_gb,
        },
        "weights_fp32_gb": round(w_fp32, 4),
        "weights_bf16_gb": round(w_bf16, 4),
        "weights_fp8_gb": round(w_fp8, 4),
        "grads_fp32_gb": round(g_fp32, 4),
        "optimizer_muon_fp32_gb": round(opt_muon_fp32, 4),
        "optimizer_adamw_fp32_gb": round(opt_adamw_fp32, 4),
        "static_train_fp32_gb": round(static_fp32, 4),
        "static_train_bf16_mixed_gb": round(static_bf16_mixed, 4),
        "static_train_pure_bf16_gb": round(static_bf16_pure, 4),
        "est_activations_fp32_gb": round(act_fp32, 4),
        "est_activations_bf16_gb": round(act_bf16, 4),
        "est_peak_train_fp32_gb": round(peak_train_fp32, 4),
        "est_peak_train_bf16_mixed_gb": round(peak_train_bf16_mixed, 4),
        "est_inference_bf16_gb": round(inf_bf16, 4),
        "fits_m4_pro_24gb_fp32": bool(peak_train_fp32 <= usable_gb),
        "fits_m4_pro_24gb_bf16_mixed": bool(peak_train_bf16_mixed <= usable_gb),
        "headroom_gb_bf16_mixed": round(usable_gb - peak_train_bf16_mixed, 3),
    }


def verify_zero_dead_parameters(
    model_or_cfg: PhilosopherV2Model | PhilosopherV2Config,
    *,
    batch_size: int = 2,
    seq_len: int = 16,
    seed: int = 0,
) -> dict[str, Any]:
    """Strictly CPU-only forward/backward gradient audit verifying ZERO dead parameters.

    Runs two checks on CPU (never touching MPS):
      1. Backbone LM + Wreath regularization pass: every non-auxiliary parameter
         (excluding optional ``probe_*`` and ``conf_head*``) must receive a finite,
         non-zero gradient.
      2. Full pass (LM + reg + probes + conf_head): EVERY trainable parameter in
         the entire model must receive a finite, non-zero gradient.
    """
    torch.manual_seed(int(seed))
    model = _ensure_model(model_or_cfg).to("cpu")
    model.train()
    cfg = model.config

    V = cfg.vocab_size
    x = torch.randint(8, max(9, min(V, 128)), (batch_size, seq_len), dtype=torch.long)
    y = torch.randint(8, max(9, min(V, 128)), (batch_size, seq_len), dtype=torch.long)
    attn_mask = torch.ones((batch_size, seq_len), dtype=torch.bool)
    use_bf16 = cfg.precision == "bf16"

    # Pass 1: LM + Wreath reg only -> verifies zero dead backbone/Wreath params
    model.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16):
        out1 = model(x, attention_mask=attn_mask, return_probes=False, return_hidden=True)
        loss1 = F.cross_entropy(out1.logits.float().reshape(-1, V), y.reshape(-1))
        if cfg.use_wreath:
            loss1 = loss1 + 0.1 * out1.reg_loss.float()
    loss1.backward()

    dead_backbone: list[str] = []
    nonfinite_grads: list[str] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(("probe_", "conf_head")):
            continue
        if p.grad is None:
            dead_backbone.append(name)
        else:
            if not torch.isfinite(p.grad).all():
                nonfinite_grads.append(name)
            elif float(p.grad.abs().max().item()) == 0.0:
                dead_backbone.append(name)

    # Pass 2: Full LM + Wreath reg + probes + conf_head -> verifies 100% of params
    model.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16):
        out2 = model(x, attention_mask=attn_mask, return_probes=cfg.enable_probes, return_hidden=True)
        loss2 = F.cross_entropy(out2.logits.float().reshape(-1, V), y.reshape(-1))
        if cfg.use_wreath:
            loss2 = loss2 + 0.1 * out2.reg_loss.float()
        if out2.probes is not None:
            loss2 = loss2 + 0.1 * sum(v.float().square().mean() for v in out2.probes.values())
        if out2.confidence_logit is not None:
            loss2 = loss2 + 0.1 * out2.confidence_logit.float().square().mean()
    loss2.backward()

    dead_all: list[str] = []
    seen_ids: set[int] = set()
    checked_unique = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) not in seen_ids:
            seen_ids.add(id(p))
            checked_unique += 1
        if p.grad is None:
            dead_all.append(name)
        else:
            if not torch.isfinite(p.grad).all():
                nonfinite_grads.append(name)
            elif float(p.grad.abs().max().item()) == 0.0:
                dead_all.append(name)

    model.zero_grad(set_to_none=True)
    tied_ok = (not cfg.tie_embeddings) or (model.base_head.weight is model.base_emb.weight)
    finite_ok = (
        math.isfinite(float(loss1.detach().item()))
        and math.isfinite(float(loss2.detach().item()))
        and len(nonfinite_grads) == 0
    )
    passed = (len(dead_backbone) == 0) and (len(dead_all) == 0) and tied_ok and finite_ok

    return {
        "passed": bool(passed),
        "checked_unique_trainable_tensors": checked_unique,
        "total_unique_params": model.count_parameters(),
        "weight_tying_ok": bool(tied_ok),
        "finite_ok": bool(finite_ok),
        "dead_backbone_params": dead_backbone,
        "dead_all_params": dead_all,
        "nonfinite_grad_params": sorted(set(nonfinite_grads)),
        "lm_loss": round(float(loss1.detach().item()), 4),
        "full_loss": round(float(loss2.detach().item()), 4),
    }


def audit_all_flagship_presets(
    *,
    vocab_size: int = 1024,
    include_reference: bool = True,
    run_grad_check: bool = True,
    batch_size: int = 32,
    seq_len: int = 192,
) -> dict[str, Any]:
    """Audits exact param counts, memory estimates, and zero-dead-param status on CPU."""
    names = (
        ("ar_1_5m_deltanet", *FLAGSHIP_SCALE_PRESETS)
        if include_reference
        else FLAGSHIP_SCALE_PRESETS
    )
    report: dict[str, Any] = {}
    all_passed = True
    for name in names:
        cfg = build_scale_config(name, vocab_size=vocab_size)
        model = PhilosopherV2Model(cfg)
        p_info = measure_param_counts(model)
        m_info = estimate_memory_gb(model, batch_size=batch_size, seq_len=seq_len, optimizer="muon")
        g_info = verify_zero_dead_parameters(model) if run_grad_check else None
        if g_info is not None and not g_info["passed"]:
            all_passed = False
        report[name] = {
            "recommended_lr": recommended_lr_for_preset(name),
            "params": p_info,
            "memory": m_info,
            "grad_audit": g_info,
        }
        del model
    return {"all_passed": all_passed, "presets": report}


def _main() -> None:
    res = audit_all_flagship_presets(run_grad_check=True)
    print(json.dumps(res, indent=2))
    if not res["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    _main()
