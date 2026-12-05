"""Philosopher v3.5 Path A Continual Test-Time Memory Engine for 500M MoE+Wreath.

Cleanly wraps a trained ``v3_500m_moe_wreath`` (``500.80M`` total / ``82.42M`` active,
16L 3:1 Hybrid Chunkwise WY DeltaNet + Full Causal RoPE Attention + Wreath v1.2 CRT Clock
at L1 & Unsigned Swap-Box at L2/L5 + Sparse SwiGLU MoE E=16 top-2) WITHOUT mutating its
saved checkpoint file on disk or editing any existing ``philosopher_v2/*`` module.

Core Components:
  0. **Zero-Drop MoE Eval Dispatch (``zero_drop_sparse_moe_forward``):**
     Eliminates fixed-capacity top-k token dropping on synchronized ``<think>`` batches
     (QA's ``#268`` discovery: ``45.56%`` at ``bs=16`` -> ``73.33%`` exact zero-drop) via
     static 8-token micro-chunking (``N <= 64``) and bucketed max-load dispatch (``N > 64``)
     with zero ``MPSGraph`` dynamic-shape leaks.

  1. **Component A — Surprise-Gated Neural Long-Term Memory (``TitansMemoryBlock``):**
     FP32 persistent 2-layer SwiGLU fast-weight memory mounted residually on upper layers
     strictly above Wreath gears & Plastic routing (``L13, L14, L15`` for 16L; ``L3`` for 4L smoke).
     Zero-initializes ONLY ``mem_w_down`` (keeping ``mem_w_gate``, ``mem_w_up``, and
     ``out_proj`` non-zero) so step-0 preserves ``v3_500m_moe_wreath`` to exact ``0.0000``
     logit diff while keeping step-1 gradients immediately live. Updated during live use
     via MIRAS/Yaad outlier-robust Huber associative surprise + verified LM surprise
     gradient descent with persistent momentum ``S_t`` and tightly capped adaptive weight-
     decay forgetting ``alpha_t <= 0.02``.

  2. **Component B — Plastic MoE Experts + Orthogonal Keyed LoRA Bank (``PlasticMoELoRAMemory``):**
     Keeps all 16 base MoE experts and all ``500.80M`` base weights bit-for-bit frozen
     (exact ``0.0`` drift), mounting ``+4`` compact zero-drop plastic SwiGLU experts
     (``exp_w3 = 0`` init) + a 4-slot orthogonal keyed plastic LoRA bank (``lora_B = 0``
     init, O-LoRA cross-slot subspace orthogonality penalty) with a learnable per-slot neural
     activation gate on upper layers (``L7, L9, L11, L13`` for 16L; ``L3`` for 4L smoke).

  3. **Component C — Verified Wake-Sleep Continual Engine (``WakeSleepMemoryEngine``):**
     - **Wake (``learn_from_interaction``):** 3-tier verification gate combining
       deterministic ``verify_trace`` / explicit user correction with ``O3`` prompt-only
       ontological contradiction checks, preventing unverified self-poisoning / collapse.
     - **Sleep (``sleep_consolidate``):** Offline consolidation mixing 50% core
       ``fixed_exam``-disjoint replay + 50% accumulated verified episodic buffer across
       sessions with bounded Schulman reverse-KL (computed against the SAME frozen base
       model with ``use_memory=False`` -> zero extra 500M RAM copy!), O-LoRA preservation,
       Titans momentum reset, and automatic ``val_exam_v2`` regression rollback.
     - **Persistence (``save_memory_state`` / ``load_memory_state``):** Lightweight
       ``weights_only=True`` delta checkpoints (``~35-45 MB`` vs ``966 MB`` frozen base)
       with privacy-audited JSON sidecars and base checkpoint SHA-256 verification.

Zero ``eval()``, zero ``exec()``, zero PII/home paths.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_checkpoint

from philosopher_v2.blocks import apply_rope
from philosopher_v2.checkpoint import assert_privacy_clean, save_json_clean, to_json_primitives
from philosopher_v2.models import ForwardOutput, GenerationOutput, LogProbOutput
from philosopher_v2.ontology_module import extract_symbolic_axiom_features
from philosopher_v2.process_verifier import (
    ABSTAIN_TOKENS,
    verify_prompt_only_self_consistency,
    verify_trace,
)
from philosopher_v2.quantization import fp8_matmul
from philosopher_v2.rsi_algorithms import collate_prompt_resp_batch
from philosopher_v2.scale_500m import (
    PhilosopherV3Config,
    PhilosopherV3Model,
    SparseSwiGLUMoE,
    V3CausalAttentionBlock,
    V3DeltaNetBlock,
    _delta_single_step,
    _delta_wy_prefill_with_state,
    _group_prefill_with_seg_state,
    _group_single_step,
    load_v3_checkpoint,
)
from philosopher_v2.tokenizers import PhilosopherV2Tokenizer
from philosopher_v2.wreath_gears import (
    WreathV2Layer,
    _cast_scan_tensor,
    apply_address_deadzone,
    apply_alpha_gate,
    apply_deadzone_gate,
    chunk_parallel_scalar_affine_scan,
    rot2d,
    snap_rot2d_m,
    snap_to_exact_unsigned_perm,
)

PATH_A_MEMORY_FORMAT_VERSION = "philosopher_v35_path_a_mem_1"


# =====================================================================
# 1. Configuration & Frozen Base Cryptographic Fingerprinting
# =====================================================================

@dataclass
class PathAConfig:
    """Hyperparameters for Path A Continual Test-Time Memory mounted on PhilosopherV3Model."""

    # Architectural toggles
    enable_titans: bool = True
    enable_plastic_moe: bool = True
    enable_zero_drop_moe: bool = True
    freeze_base: bool = True

    # Attachment geometry (strictly above Wreath L1/L2/L5 gears; Plastic below Titans prevents fast-weight routing drift!)
    titans_layers: tuple[int, ...] = (13, 14, 15)
    plastic_layers: tuple[int, ...] = (7, 9, 11, 13)

    # Component A: Titans Surprise-Gated Neural Long-Term Memory (FP32 fast weights)
    titans_d_mem: int = 256
    titans_d_hid: int = 512
    titans_max_theta: float = 0.028
    titans_eta_min: float = 0.50
    titans_eta_max: float = 0.88
    titans_alpha_max: float = 0.010
    titans_grad_clip: float = 1.0
    titans_huber_delta: float = 1.0
    titans_assoc_weight: float = 0.04

    # Component B: Plastic MoE Experts + Orthogonal Keyed LoRA Bank
    plastic_n_experts: int = 4
    plastic_top_k: int = 2
    plastic_d_exp: int = 256
    plastic_n_lora_slots: int = 4
    plastic_lora_rank: int = 16
    plastic_ortho_weight: float = 0.15
    plastic_gate_init_bias: float = -0.50
    plastic_old_slot_grad_scale: float = 0.0

    # Component C: Wake-Sleep Optimization & Safety Controls
    wake_lr: float = 2.5e-3
    wake_steps_per_batch: int = 4
    wake_surprise_floor: float = 0.08
    wake_min_steps: int = 8
    wake_core_anchor_weight: float = 1.0
    wake_core_kl_beta: float = 0.15
    wake_gate_reg_weight: float = 0.35
    wake_router_slot_weight: float = 0.30
    sleep_lr: float = 5.0e-4
    sleep_kl_beta: float = 0.35
    sleep_kl_max_delta: float = 3.0
    sleep_replay_ratio: float = 0.50
    sleep_rollback_tolerance_pp: float = 1.5
    max_episodic_buffer: int = 2048
    o3_gate_enabled: bool = True
    grad_clip: float = 1.0

    def __post_init__(self) -> None:
        self.titans_layers = tuple(sorted(set(int(i) for i in self.titans_layers)))
        self.plastic_layers = tuple(sorted(set(int(i) for i in self.plastic_layers)))

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PathAConfig":
        cleaned = dict(data)
        for key in ("titans_layers", "plastic_layers"):
            if key in cleaned and cleaned[key] is not None:
                cleaned[key] = tuple(int(x) for x in cleaned[key])
        valid = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in cleaned.items() if k in valid})

    @classmethod
    def for_base_config(
        cls,
        base_cfg: PhilosopherV3Config,
        *,
        enable_titans: bool = True,
        enable_plastic_moe: bool = True,
        enable_zero_drop_moe: bool = True,
        **overrides: Any,
    ) -> "PathAConfig":
        """Builds Wreath-safe default PathAConfig scaled cleanly to full 500M or tiny smoke models."""
        n_layers = int(base_cfg.n_layers)
        d_model = int(base_cfg.d_model)
        wreath_max = max(
            list(base_cfg.wreath_clk_layers) + list(base_cfg.wreath_swap_layers),
            default=-1,
        )
        safe_start = min(n_layers - 1, max(0, wreath_max + 1))

        if n_layers >= 16:
            titans_layers = tuple(l for l in (13, 14, 15) if safe_start <= l < n_layers)
            plastic_layers = tuple(l for l in (7, 9, 11, 13) if safe_start <= l < n_layers)
            d_mem = min(256, max(64, d_model // 2))
            d_hid = min(512, max(128, d_model))
            d_exp = min(256, max(64, d_model // 2))
            lora_rank = 16
        else:
            # Compact smoke architecture (e.g. n_layers=4, wreath at L1/L2 -> hook strictly at L3!)
            safe_layers = tuple(range(safe_start, n_layers))
            titans_layers = (safe_layers[-1],)
            plastic_layers = (safe_layers[-1],)
            d_mem = max(16, d_model // 2)
            d_hid = max(32, d_model)
            d_exp = max(16, d_model // 2)
            lora_rank = min(8, max(4, d_model // 8))

        kw: dict[str, Any] = dict(
            enable_titans=bool(enable_titans),
            enable_plastic_moe=bool(enable_plastic_moe),
            enable_zero_drop_moe=bool(enable_zero_drop_moe),
            titans_layers=titans_layers,
            plastic_layers=plastic_layers,
            titans_d_mem=d_mem,
            titans_d_hid=d_hid,
            plastic_d_exp=d_exp,
            plastic_lora_rank=lora_rank,
        )
        kw.update(overrides)
        return cls(**kw)


def compute_file_sha256(path: str | Path) -> str:
    """Streaming SHA-256 of a checkpoint file on disk (constant RAM)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def compute_base_weight_fingerprint(model: nn.Module) -> dict[str, Any]:
    """Computes compact cryptographic SHA-256 + per-tensor norm fingerprint for exact 0.0 drift audits."""
    h_all = hashlib.sha256()
    per_tensor_sha: dict[str, str] = {}
    per_tensor_sum: dict[str, float] = {}
    seen: set[int] = set()
    for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        if id(p) in seen:
            continue
        seen.add(id(p))
        cpu_t = p.detach().cpu().contiguous()
        raw = cpu_t.view(torch.uint8).numpy().tobytes()
        dig = hashlib.sha256(raw).hexdigest()
        per_tensor_sha[name] = dig
        per_tensor_sum[name] = float(cpu_t.float().abs().sum().item())
        h_all.update(name.encode("utf-8"))
        h_all.update(dig.encode("ascii"))
    return {
        "combined_sha256": h_all.hexdigest(),
        "n_unique_tensors": len(per_tensor_sha),
        "per_tensor_sha": per_tensor_sha,
        "per_tensor_abs_sum": per_tensor_sum,
    }


@torch.no_grad()
def verify_base_weight_drift(
    model: nn.Module,
    reference_fingerprint: dict[str, Any],
) -> dict[str, Any]:
    """Verifies exact bit-for-bit drift between current base weights and initial fingerprint."""
    cur = compute_base_weight_fingerprint(model)
    ref_sha = reference_fingerprint["per_tensor_sha"]
    ref_sum = reference_fingerprint["per_tensor_abs_sum"]
    changed: list[str] = []
    max_abs_sum_delta = 0.0
    for name, dig in cur["per_tensor_sha"].items():
        if ref_sha.get(name) != dig:
            changed.append(name)
            delta = abs(cur["per_tensor_abs_sum"][name] - float(ref_sum.get(name, 0.0)))
            max_abs_sum_delta = max(max_abs_sum_delta, delta)
    exact_zero_drift = (
        cur["combined_sha256"] == reference_fingerprint["combined_sha256"]
        and len(changed) == 0
    )
    return {
        "exact_zero_drift": bool(exact_zero_drift),
        "max_abs_sum_delta": 0.0 if exact_zero_drift else float(max_abs_sum_delta),
        "changed_tensor_count": len(changed),
        "changed_tensors": changed[:10],
        "combined_sha256": cur["combined_sha256"],
    }


# =====================================================================
# 2. Zero-Drop Sparse SwiGLU MoE Eval Dispatch (Fixes #268 Congestion!)
# =====================================================================

def zero_drop_sparse_moe_forward(
    mlp: SparseSwiGLUMoE,
    x: torch.Tensor,
    *,
    pad_mask: torch.Tensor | None = None,
    mlp_down_delta: tuple[torch.Tensor, torch.Tensor] | None = None,
    precision_override: str | None = None,
    micro_chunk_size: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact zero-drop top-k SparseSwiGLUMoE inference dispatch (zero MPSGraph shape leaks).

    Solves QA's ``#268`` synchronized ``<think>`` congestion where ``scale_500m.py`` dropped
    tokens at ``N > 8`` (e.g. ``bs=16`` ``cap=4/16=25%`` -> ``45.56%`` vs ``bs<=8`` ``73.33%``):
      - For ``N <= 8``: exact single-call ``index_select`` + ``bmm`` (identical to ``scale_500m.py``).
      - For ``8 < N <= 64`` (all single-token cached decode batches ``bs <= 64``): pads ``N`` to
        multiples of ``8`` and runs static-shape 8-token micro-chunks via ``index_select`` + ``bmm``.
        Zero dynamic MPSGraph shapes, ``0.0`` drop rate, exact ``bs<=8`` parity at ALL batch sizes!
      - For ``N > 64`` (prefill / batched eval): computes ``max_assigned`` per expert and buckets
        ``cap`` to multiples of 16 ``>= max_assigned`` -> guaranteed ``0.0`` drop rate in 1 fused ``bmm``.
    """
    B, T, D = x.shape
    N = B * T
    E = mlp.n_experts
    K = mlp.top_k
    dev = x.device
    x_flat = x.reshape(N, D)

    r_logits = mlp.router(x_flat.float())  # [N, E]
    r_probs = F.softmax(r_logits, dim=-1)
    top_w, top_idx = torch.topk(r_probs, k=K, dim=-1)  # [N, K]
    top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    if pad_mask is not None:
        v_mask = pad_mask.reshape(N).float()
    else:
        v_mask = torch.ones((N,), device=dev, dtype=torch.float32)
    v_denom = v_mask.sum().clamp(min=1.0)

    dispatch_oh = F.one_hot(top_idx, num_classes=E).float().sum(dim=1)
    f_e = (dispatch_oh * v_mask.unsqueeze(-1)).sum(dim=0) / (v_denom * float(K))
    p_e = (r_probs * v_mask.unsqueeze(-1)).sum(dim=0) / v_denom
    lb_loss = float(E) * (f_e * p_e).sum()

    lse = torch.logsumexp(r_logits, dim=-1)
    z_loss = ((lse * lse) * v_mask).sum() / v_denom

    if precision_override == "fp32":
        comp_dtype = torch.float32
    elif precision_override == "bf16":
        comp_dtype = torch.bfloat16
    else:
        comp_dtype = mlp.exp_w12.dtype

    def _run_gathered_chunk(
        xc: torch.Tensor, idx_c: torch.Tensor, wc: torch.Tensor, mc: torch.Tensor
    ) -> torch.Tensor:
        nc = xc.shape[0]
        flat_exp = idx_c.reshape(-1)  # [nc*K]
        flat_w = wc.reshape(-1) * mc.unsqueeze(1).expand(nc, K).reshape(-1)
        x_rep = xc.unsqueeze(1).expand(nc, K, D).reshape(nc * K, 1, D)
        w12_sel = mlp.exp_w12.index_select(0, flat_exp)
        w3_sel = mlp.exp_w3.index_select(0, flat_exp)
        if precision_override == "fp8_sim":
            h12 = fp8_matmul(x_rep, w12_sel.to(x_rep.dtype), use_ste=False)
            a, b = h12.chunk(2, dim=-1)
            y_sel = fp8_matmul(F.silu(a) * b, w3_sel.to(x_rep.dtype), use_ste=False).squeeze(1)
        else:
            h12 = torch.bmm(x_rep.to(comp_dtype), w12_sel.to(comp_dtype))
            a, b = h12.chunk(2, dim=-1)
            y_sel = torch.bmm(F.silu(a) * b, w3_sel.to(comp_dtype)).squeeze(1)
        return (y_sel.float() * flat_w.unsqueeze(-1)).view(nc, K, D).sum(dim=1).to(x.dtype)

    if N <= micro_chunk_size:
        out_flat = _run_gathered_chunk(x_flat, top_idx, top_w, v_mask)
        drop_rate = 0.0
    elif N <= 64:
        # Static-shape 8-token zero-drop micro-chunks (zero MPSGraph dynamic shape explosion!)
        c_sz = int(micro_chunk_size)
        n_pad = ((N + c_sz - 1) // c_sz) * c_sz
        pad_n = n_pad - N
        if pad_n > 0:
            x_p = torch.cat([x_flat, x_flat.new_zeros((pad_n, D))], dim=0)
            idx_p = torch.cat([top_idx, top_idx.new_zeros((pad_n, K))], dim=0)
            w_p = torch.cat([top_w, top_w.new_zeros((pad_n, K))], dim=0)
            m_p = torch.cat([v_mask, v_mask.new_zeros((pad_n,))], dim=0)
        else:
            x_p, idx_p, w_p, m_p = x_flat, top_idx, top_w, v_mask
        chunks_out: list[torch.Tensor] = []
        for s in range(0, n_pad, c_sz):
            chunks_out.append(
                _run_gathered_chunk(
                    x_p[s : s + c_sz],
                    idx_p[s : s + c_sz],
                    w_p[s : s + c_sz],
                    m_p[s : s + c_sz],
                )
            )
        out_flat = torch.cat(chunks_out, dim=0)[:N]
        drop_rate = 0.0
    else:
        # Large prefill / batched forward: exact zero-drop bucketed max-load capacity!
        w_route = torch.zeros((N, E), device=dev, dtype=torch.float32)
        w_route.scatter_add_(1, top_idx, top_w)
        w_route = w_route * v_mask.unsqueeze(-1)
        w_en = w_route.transpose(0, 1)  # [E, N]

        max_assigned = int((w_en > 0.0).sum(dim=1).max().item())
        cap = min(N, max(16, ((max_assigned + 15) // 16) * 16))

        cap_w, cap_tok = torch.topk(w_en, k=cap, dim=-1)  # [E, cap]
        x_e = x_flat[cap_tok]
        if precision_override == "fp8_sim":
            h12 = fp8_matmul(x_e, mlp.exp_w12.to(x_e.dtype), use_ste=False)
            a, b = h12.chunk(2, dim=-1)
            y_e = fp8_matmul(F.silu(a) * b, mlp.exp_w3.to(x_e.dtype), use_ste=False)
        else:
            h12 = torch.bmm(x_e.to(comp_dtype), mlp.exp_w12.to(comp_dtype))
            a, b = h12.chunk(2, dim=-1)
            y_e = torch.bmm(F.silu(a) * b, mlp.exp_w3.to(comp_dtype))

        y_e_f32 = y_e.float() * cap_w.unsqueeze(-1)
        out_f32 = torch.zeros((N, D), device=dev, dtype=torch.float32)
        out_f32.index_add_(0, cap_tok.reshape(-1), y_e_f32.reshape(E * cap, D))
        out_flat = out_f32.to(x.dtype)

        with torch.no_grad():
            n_assigned = float((w_en > 0.0).float().sum().item())
            n_kept = float((cap_w > 0.0).float().sum().item())
            drop_rate = max(0.0, 1.0 - n_kept / max(1.0, n_assigned))

    routed_out = out_flat.view(B, T, D)
    if mlp.shared_w12 is not None and mlp.shared_down is not None:
        sa, sb = mlp.shared_w12(x, precision_override=precision_override).chunk(2, dim=-1)
        sh_out = mlp.shared_down(
            F.silu(sa) * sb,
            delta=mlp_down_delta,
            precision_override=precision_override,
        )
        y_out = routed_out + sh_out
    else:
        y_out = routed_out

    with torch.no_grad():
        loads = f_e.detach().cpu()
        mlp.last_expert_loads = [round(float(v), 5) for v in loads.tolist()]
        mean_l = float(loads.mean().clamp(min=1e-6).item())
        mlp.last_load_cv = round(float(loads.std(unbiased=False).item()) / mean_l, 4)
        mlp.last_drop_rate = round(float(drop_rate), 5)
        p_clip = loads.clamp(min=1e-9)
        ent = float(-(p_clip * p_clip.log()).sum().item())
        mlp.last_routing_entropy_norm = round(ent / max(1e-6, math.log(float(E))), 4)

    return y_out, lb_loss, z_loss


# =====================================================================
# 3. Component A: Surprise-Gated Neural Long-Term Memory (Titans LMM)
# =====================================================================

class TitansMemoryBlock(nn.Module):
    """Persistent Surprise-Gated SwiGLU Neural Long-Term Memory (Titans + MIRAS/Yaad + LaCT).

    Mounted residually after upper backbone layers (strictly above Wreath L0..L5).
    Fast weights ``M_t = (mem_w_gate, mem_w_up, mem_w_down)`` and momentum buffers
    ``S_t = (S_gate, S_up, S_down)`` live strictly in FP32 so small continual updates never
    underflow in BF16.

    Step-0 Identity + Live Step-1 Gradient Guarantee:
      - ``mem_w_down`` is initialized to exact ``0.0`` while ``mem_w_gate``, ``mem_w_up``,
        ``q_proj``, ``k_proj``, ``v_proj``, and ``out_proj`` have non-zero orthogonal/normal init.
      - At step 0: ``M_0(q) == 0.0`` -> residual output is exact ``0.000000`` (``0.0000 pp`` diff).
      - At step 1: BOTH LM loss and Huber associative loss yield non-zero gradients wrt ``mem_w_down``!
    """

    def __init__(
        self,
        d_model: int,
        d_mem: int = 256,
        d_hid: int = 512,
        *,
        max_theta: float = 0.045,
        eta_min: float = 0.50,
        eta_max: float = 0.92,
        alpha_max: float = 0.015,
        grad_clip: float = 1.0,
        huber_delta: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_mem = int(d_mem)
        self.d_hid = int(d_hid)
        self.max_theta = float(max_theta)
        self.eta_min = float(eta_min)
        self.eta_max = float(eta_max)
        self.alpha_max = float(alpha_max)
        self.grad_clip = float(grad_clip)
        self.huber_delta = float(huber_delta)

        self.norm = nn.RMSNorm(self.d_model)
        # Slow neural projections (FP32); associative targets project next-token residual increments
        # through out_proj.weight.T (detached) so self-supervised Huber surprise is co-aligned with
        # the LM residual stream and cannot collapse!
        self.q_proj = nn.Linear(self.d_model, self.d_mem, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_mem, bias=False)
        self.out_proj = nn.Linear(self.d_mem, self.d_model, bias=False)
        nn.init.orthogonal_(self.q_proj.weight, gain=1.0)
        nn.init.orthogonal_(self.k_proj.weight, gain=1.0)
        nn.init.orthogonal_(self.out_proj.weight, gain=0.5)

        # Data-dependent Titans hyper-gates (theta: surprise lr, eta: momentum, alpha: forgetting)
        self.gate_proj = nn.Linear(self.d_model, 3, bias=True)
        nn.init.normal_(self.gate_proj.weight, std=0.01)
        # Initial biases: theta ~ 0.5*max_theta, eta ~ 0.75, alpha ~ 0.12*alpha_max (tiny forgetting!)
        with torch.no_grad():
            self.gate_proj.bias.copy_(torch.tensor([0.0, 0.4, -2.0], dtype=torch.float32))

        # Learnable tokenwise relevance gate (keeps unrelated base tasks quiet after calibration!)
        self.rel_gate = nn.Linear(self.d_model, 1, bias=True)
        nn.init.normal_(self.rel_gate.weight, std=0.01)
        nn.init.constant_(self.rel_gate.bias, 0.0)

        # Fast-weight 2-layer SwiGLU Neural Memory M_t (FP32)
        scale_in = 1.0 / math.sqrt(float(max(1, self.d_mem)))
        self.mem_w_gate = nn.Parameter(torch.randn(self.d_hid, self.d_mem, dtype=torch.float32) * scale_in)
        self.mem_w_up = nn.Parameter(torch.randn(self.d_hid, self.d_mem, dtype=torch.float32) * scale_in)
        # Exact zero init on mem_w_down ONLY -> exact 0.0 step-0 output + live step-1 gradient!
        self.mem_w_down = nn.Parameter(torch.zeros(self.d_mem, self.d_hid, dtype=torch.float32))

        # Persistent Titans momentum S_t & initial memory anchor M_0 (saved in memory_state.pt!)
        self.register_buffer("S_gate", torch.zeros_like(self.mem_w_gate))
        self.register_buffer("S_up", torch.zeros_like(self.mem_w_up))
        self.register_buffer("S_down", torch.zeros_like(self.mem_w_down))
        self.register_buffer("M0_gate", self.mem_w_gate.detach().clone())
        self.register_buffer("M0_up", self.mem_w_up.detach().clone())
        self.register_buffer("M0_down", self.mem_w_down.detach().clone())
        self.register_buffer("update_count", torch.zeros((), dtype=torch.long))
        self.register_buffer("ema_surprise", torch.tensor(0.25, dtype=torch.float32))

        # Detached runtime telemetry (never serialized as tensors)
        self.last_gate_mean: float = 0.0
        self.last_delta_rms: float = 0.0
        self.last_assoc_loss: float = 0.0
        self.last_theta: float = 0.0
        self.last_eta: float = 0.0
        self.last_alpha: float = 0.0

    def fast_weight_params(self) -> tuple[nn.Parameter, nn.Parameter, nn.Parameter]:
        return (self.mem_w_gate, self.mem_w_up, self.mem_w_down)

    def slow_params(self) -> list[nn.Parameter]:
        fw_ids = {id(p) for p in self.fast_weight_params()}
        return [p for p in self.parameters() if id(p) not in fw_ids]

    def _eval_memory_mlp(self, q_or_k: torch.Tensor) -> torch.Tensor:
        mid = F.silu(F.linear(q_or_k, self.mem_w_gate)) * F.linear(q_or_k, self.mem_w_up)
        return F.linear(mid, self.mem_w_down)

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        h = self.norm(x.float())
        # Sphere-normalized query at unit RMS (||q||_2 = sqrt(d_mem)) so SwiGLU preserves O(1) variance!
        q = F.normalize(self.q_proj(h), dim=-1, eps=1e-6) * math.sqrt(float(self.d_mem))
        y_mem = self._eval_memory_mlp(q)
        g_logit = self.rel_gate(h)  # [B, T, 1]
        g_rel = torch.sigmoid(g_logit)
        delta_f32 = g_rel * self.out_proj(y_mem)
        delta = delta_f32.to(x.dtype)

        with torch.no_grad():
            self.last_gate_mean = float(g_rel.mean().item())
            self.last_delta_rms = float(delta_f32.pow(2).mean().sqrt().item())

        if return_aux:
            return delta, {"h": h, "g_logit": g_logit, "g_rel": g_rel, "delta_f32": delta_f32}
        return delta

    def compute_associative_loss(
        self,
        h_seq: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Computes MIRAS/Yaad outlier-robust Huber associative surprise & differentiable hyper-gates.

        Associates normalized key ``k_t`` with fixed-orthogonal next-step target ``v_{t+1}``
        so surprising new tokens/facts yield high associative surprise gradients without collapse.
        """
        h_det = h_seq.detach().float()
        B, T, _ = h_det.shape
        k = F.normalize(self.k_proj(h_det), dim=-1, eps=1e-6) * math.sqrt(float(self.d_mem))
        w_out_t = self.out_proj.weight.detach().float().t()  # [d_mem, d_model]
        if T > 1:
            k_in = k[:, :-1, :]
            delta_h = h_det[:, 1:, :] - h_det[:, :-1, :]
            v_tgt = F.linear(delta_h, w_out_t)
            m = pad_mask[:, 1:].float() if pad_mask is not None else torch.ones((B, T - 1), device=h_det.device)
        else:
            k_in = k
            v_tgt = F.linear(h_det, w_out_t)
            m = pad_mask.float() if pad_mask is not None else torch.ones((B, T), device=h_det.device)

        pred = self._eval_memory_mlp(k_in)
        per_elem = F.huber_loss(pred, v_tgt, reduction="none", delta=self.huber_delta).mean(dim=-1)
        loss_assoc = (per_elem * m).sum() / m.sum().clamp(min=1.0)

        # Data-dependent episode hyper-gates from chunk representation
        g_raw = self.gate_proj(h_det)  # [B, T, 3]
        if pad_mask is not None:
            pm = pad_mask.float().unsqueeze(-1)
            g_mean = (g_raw * pm).sum(dim=(0, 1)) / pm.sum().clamp(min=1.0)
        else:
            g_mean = g_raw.mean(dim=(0, 1))

        s_theta = torch.sigmoid(g_mean[0])
        s_eta = torch.sigmoid(g_mean[1])
        s_alpha = torch.sigmoid(g_mean[2])
        theta = self.max_theta * s_theta
        eta = self.eta_min + (self.eta_max - self.eta_min) * s_eta
        alpha = self.alpha_max * s_alpha

        # Differentiable meta-alignment keeps gate_proj live: high surprise -> higher theta & lower alpha
        surp_target = (loss_assoc.detach() / max(1e-4, float(self.ema_surprise.item()) * 2.0)).clamp(0.15, 0.90)
        gate_meta_loss = (
            (s_theta - surp_target).pow(2)
            + 0.25 * (s_eta - 0.65).pow(2)
            + 0.25 * (s_alpha - (1.0 - surp_target) * 0.25).pow(2)
        )
        return loss_assoc, theta, eta, alpha, gate_meta_loss

    @torch.no_grad()
    def apply_titans_momentum_step_(
        self,
        grads: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None],
        *,
        theta: float,
        eta: float,
        alpha: float,
        surprise_val: float,
        lr_scale: float = 1.0,
    ) -> dict[str, float]:
        """Applies exact Titans surprise-gated momentum + adaptive weight-decay forgetting in FP32.

        Uses MIRAS-style RMS-normalized surprise gradients for dimension-invariant convergence:
          ``S_t = eta * S_{t-1} - eff_theta * rms_norm(clip(g_t, grad_clip))``
          ``M_t = (1 - alpha) * (M_{t-1} - M_0) + M_0 + S_t``
        """
        ema_prev = float(self.ema_surprise.item())
        s_factor = max(0.35, min(2.0, float(surprise_val) / max(1e-4, ema_prev)))
        eff_theta = min(self.max_theta * 2.0, float(theta) * s_factor * float(lr_scale))
        eff_eta = max(0.0, min(0.95, float(eta)))
        eff_alpha = max(0.0, min(self.alpha_max, float(alpha)))

        triples = (
            (self.mem_w_gate, self.S_gate, self.M0_gate, grads[0]),
            (self.mem_w_up, self.S_up, self.M0_up, grads[1]),
            (self.mem_w_down, self.S_down, self.M0_down, grads[2]),
        )
        grad_norm_sq = 0.0
        for _, _, _, g in triples:
            if g is not None and torch.isfinite(g).all():
                grad_norm_sq += float(g.float().pow(2).sum().item())
        grad_norm = math.sqrt(grad_norm_sq)
        clip_scale = min(1.0, self.grad_clip / max(1e-6, grad_norm))

        for param, s_buf, m0_buf, g in triples:
            if g is None or not torch.isfinite(g).all():
                continue
            gf = g.float() * clip_scale
            g_rms = float(gf.pow(2).mean().sqrt().item())
            if g_rms < 1e-10:
                continue
            # Dimension-calibrated RMS preconditioning + EMA-normalized momentum prevents overshoot
            fan_scale = 1.0 / math.sqrt(max(1.0, float(param.shape[-1]) / 64.0))
            rms_scale = min(1.0 / g_rms, 100.0)
            g_precond = gf * (rms_scale * fan_scale)
            s_buf.mul_(eff_eta).add_(g_precond, alpha=-(1.0 - eff_eta) * eff_theta)
            # Adaptive weight decay toward M_0 + momentum injection
            param.data.sub_(m0_buf).mul_(1.0 - eff_alpha).add_(m0_buf).add_(s_buf)

        self.update_count.add_(1)
        new_ema = 0.90 * ema_prev + 0.10 * float(surprise_val)
        self.ema_surprise.fill_(new_ema)
        self.last_assoc_loss = float(surprise_val)
        self.last_theta = float(eff_theta)
        self.last_eta = float(eff_eta)
        self.last_alpha = float(eff_alpha)
        return {
            "assoc_loss": round(float(surprise_val), 5),
            "grad_norm": round(grad_norm, 5),
            "eff_theta": round(eff_theta, 5),
            "eff_eta": round(eff_eta, 4),
            "eff_alpha": round(eff_alpha, 5),
        }

    @torch.no_grad()
    def decay_momentum_(self, factor: float = 0.0) -> None:
        """Damps or resets Titans fast momentum buffers during Sleep consolidation."""
        f = max(0.0, min(1.0, float(factor)))
        self.S_gate.mul_(f)
        self.S_up.mul_(f)
        self.S_down.mul_(f)

    @torch.no_grad()
    def reanchor_m0_(self, blend: float = 0.25) -> None:
        """Gently consolidates M_t into M_0 after validated Sleep so retained skills resist decay."""
        b = max(0.0, min(1.0, float(blend)))
        self.M0_gate.lerp_(self.mem_w_gate.detach(), b)
        self.M0_up.lerp_(self.mem_w_up.detach(), b)
        self.M0_down.lerp_(self.mem_w_down.detach(), b)


# =====================================================================
# 4. Component B: Plastic MoE Experts + Orthogonal Keyed Plastic LoRA
# =====================================================================

class PlasticMoELoRAMemory(nn.Module):
    """Frozen-base-preserving +4 Plastic SwiGLU Experts + 4-Slot Orthogonal Plastic LoRA Bank.

    Zero-init ``exp_w3`` and ``lora_B`` guarantee exact ``0.000000`` residual output at step 0
    while keeping step-1 gradients immediately live on both plastic experts and LoRA slots.
    Learns end-to-end neural activation gating (``plastic_gate``) and cross-slot routing
    without requiring task IDs at test time.
    """

    def __init__(
        self,
        d_model: int,
        *,
        n_experts: int = 4,
        top_k: int = 2,
        d_exp: int = 256,
        n_lora_slots: int = 4,
        lora_rank: int = 16,
        gate_init_bias: float = -1.25,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_experts = int(n_experts)
        self.top_k = min(int(top_k), self.n_experts)
        self.d_exp = int(d_exp)
        self.n_lora_slots = int(n_lora_slots)
        self.lora_rank = int(lora_rank)

        self.norm = nn.RMSNorm(self.d_model)

        # Per-slot neural activation gates (isolated per session slot -> prevents cross-session gate collapse!)
        self.plastic_gate = nn.Linear(self.d_model, self.n_lora_slots, bias=True)
        nn.init.normal_(self.plastic_gate.weight, std=0.01)
        nn.init.constant_(self.plastic_gate.bias, float(gate_init_bias))

        # +4 Plastic SwiGLU Experts (FP32, zero-drop top-k!)
        self.exp_router = nn.Linear(self.d_model, self.n_experts, bias=False)
        nn.init.orthogonal_(self.exp_router.weight, gain=0.1)
        self.exp_w12 = nn.Parameter(
            torch.randn(self.n_experts, self.d_model, 2 * self.d_exp, dtype=torch.float32)
            * (1.0 / math.sqrt(float(max(1, self.d_model))))
        )
        # Exact zero init on exp_w3 -> 0.0 step-0 output + live step-1 grad!
        self.exp_w3 = nn.Parameter(torch.zeros(self.n_experts, self.d_exp, self.d_model, dtype=torch.float32))

        # Orthogonal Keyed Plastic LoRA Bank (S slots x rank r)
        self.lora_router = nn.Linear(self.d_model, self.n_lora_slots, bias=False)
        nn.init.orthogonal_(self.lora_router.weight, gain=0.1)
        # Initialize A slots as mutually orthogonal subspaces (O-LoRA clean start!)
        a_init = torch.empty(self.n_lora_slots, self.lora_rank, self.d_model, dtype=torch.float32)
        total_rows = self.n_lora_slots * self.lora_rank
        if total_rows <= self.d_model:
            q_mat = torch.empty(total_rows, self.d_model, dtype=torch.float32)
            nn.init.orthogonal_(q_mat)
            a_init.copy_(q_mat.view(self.n_lora_slots, self.lora_rank, self.d_model))
        else:
            for s in range(self.n_lora_slots):
                nn.init.orthogonal_(a_init[s])
        self.lora_A = nn.Parameter(a_init)
        # Exact zero init on lora_B -> 0.0 step-0 output + live step-1 grad!
        self.lora_B = nn.Parameter(torch.zeros(self.n_lora_slots, self.d_model, self.lora_rank, dtype=torch.float32))

        # Persistent session prototype keys, core prototype & slot usage counter (saved in memory_state.pt!)
        self.proto_route_scale = nn.Parameter(torch.tensor(20.0, dtype=torch.float32))
        self.proto_gate_scale = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
        self.register_buffer("slot_prototypes", torch.zeros(self.n_lora_slots, self.d_model, dtype=torch.float32))
        self.register_buffer("slot_counts", torch.zeros(self.n_lora_slots, dtype=torch.long))
        self.register_buffer("consolidated_slots", torch.zeros(self.n_lora_slots, dtype=torch.bool))
        self.register_buffer("core_prototype", torch.zeros(self.d_model, dtype=torch.float32))
        self.register_buffer("core_proto_count", torch.zeros((), dtype=torch.long))

        # Detached telemetry
        self.last_gate_mean: float = 0.0
        self.last_delta_rms: float = 0.0
        self.last_slot_usage: list[float] = [1.0 / max(1, self.n_lora_slots)] * self.n_lora_slots

    def orthogonality_loss(self) -> torch.Tensor:
        """O-LoRA cross-slot subspace orthogonality penalty ``sum_{i != j} ||A_i A_j^T||_F^2``."""
        if self.n_lora_slots <= 1:
            return self.lora_A.new_zeros(())
        a_norm = F.normalize(self.lora_A.float(), dim=-1, eps=1e-6)  # [S, r, D]
        gram = torch.einsum("sid,tjd->stij", a_norm, a_norm)  # [S, S, r, r]
        eye = torch.eye(self.n_lora_slots, device=gram.device, dtype=gram.dtype).view(
            self.n_lora_slots, self.n_lora_slots, 1, 1
        )
        off_mask = 1.0 - eye
        denom = float(max(1, self.n_lora_slots * (self.n_lora_slots - 1) * self.lora_rank))
        return (gram.pow(2) * off_mask).sum() / denom

    @torch.no_grad()
    def update_slot_prototype_(self, slot_idx: int, h_seq: torch.Tensor, pad_mask: torch.Tensor | None = None) -> None:
        s = int(slot_idx) % self.n_lora_slots
        hf = h_seq.detach().float()
        if pad_mask is not None:
            pm = pad_mask.float().unsqueeze(-1)
            mean_h = (hf * pm).sum(dim=(0, 1)) / pm.sum().clamp(min=1.0)
        else:
            mean_h = hf.mean(dim=(0, 1))
        mean_h = F.normalize(mean_h, dim=-1, eps=1e-6)
        cnt = int(self.slot_counts[s].item())
        if cnt == 0:
            self.slot_prototypes[s].copy_(mean_h)
        else:
            self.slot_prototypes[s].mul_(0.85).add_(mean_h, alpha=0.15)
            self.slot_prototypes[s].copy_(F.normalize(self.slot_prototypes[s], dim=-1, eps=1e-6))
        self.slot_counts[s].add_(1)

    @torch.no_grad()
    def update_core_prototype_(self, h_seq: torch.Tensor, pad_mask: torch.Tensor | None = None) -> None:
        hf = h_seq.detach().float()
        if pad_mask is not None:
            pm = pad_mask.float().unsqueeze(-1)
            mean_h = (hf * pm).sum(dim=(0, 1)) / pm.sum().clamp(min=1.0)
        else:
            mean_h = hf.mean(dim=(0, 1))
        mean_h = F.normalize(mean_h, dim=-1, eps=1e-6)
        cnt = int(self.core_proto_count.item())
        if cnt == 0:
            self.core_prototype.copy_(mean_h)
        else:
            self.core_prototype.mul_(0.90).add_(mean_h, alpha=0.10)
            self.core_prototype.copy_(F.normalize(self.core_prototype, dim=-1, eps=1e-6))
        self.core_proto_count.add_(1)

    @torch.no_grad()
    def mark_slot_consolidated_(self, slot_idx: int) -> None:
        s = int(slot_idx) % self.n_lora_slots
        self.consolidated_slots[s] = True

    @torch.no_grad()
    def protect_consolidated_slot_grads_(self, active_slot: int | None, old_scale: float = 0.0) -> None:
        """Freezes or damps gradients on previously consolidated slots, their router rows & per-slot gates."""
        if active_slot is None:
            return
        act = int(active_slot) % self.n_lora_slots
        for s in range(self.n_lora_slots):
            if s != act and bool(self.consolidated_slots[s].item()):
                if self.lora_A.grad is not None:
                    self.lora_A.grad[s].mul_(float(old_scale))
                if self.lora_B.grad is not None:
                    self.lora_B.grad[s].mul_(float(old_scale))
                if self.lora_router.weight.grad is not None:
                    self.lora_router.weight.grad[s].mul_(float(old_scale))
                if self.plastic_gate.weight.grad is not None:
                    self.plastic_gate.weight.grad[s].mul_(float(old_scale))
                if self.plastic_gate.bias is not None and self.plastic_gate.bias.grad is not None:
                    self.plastic_gate.bias.grad[s].mul_(float(old_scale))
                if s < self.n_experts:
                    if self.exp_w12.grad is not None:
                        self.exp_w12.grad[s].mul_(float(old_scale))
                    if self.exp_w3.grad is not None:
                        self.exp_w3.grad[s].mul_(float(old_scale))
                    if self.exp_router.weight.grad is not None:
                        self.exp_router.weight.grad[s].mul_(float(old_scale))

    def forward(
        self,
        x: torch.Tensor,
        *,
        pad_mask: torch.Tensor | None = None,
        prefix_state: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_aux: bool = False,
        return_state: bool = False,
    ) -> Any:
        h = self.norm(x.float())  # [B, T, D]
        B, T, _ = h.shape
        if pad_mask is not None:
            pm = pad_mask.float().unsqueeze(-1)
            h_sum = (h * pm).cumsum(dim=1)
            h_cnt = pm.cumsum(dim=1)
        else:
            h_sum = h.cumsum(dim=1)
            h_cnt = torch.arange(1, T + 1, device=h.device, dtype=h.dtype).view(1, T, 1).expand(B, T, 1)
        if prefix_state is not None:
            prev_sum, prev_cnt = prefix_state
            h_sum = h_sum + prev_sum
            h_cnt = h_cnt + prev_cnt
        next_state = (h_sum[:, -1:, :].detach(), h_cnt[:, -1:, :].detach())
        # Causal running prefix-mean key eliminates single-token routing bleed & matches cached decode bit-for-bit!
        h_cum_hat = F.normalize(h_sum / h_cnt.clamp(min=1.0), dim=-1, eps=1e-6)  # [B, T, D]

        g_logits = self.plastic_gate(h)  # [B, T, S]

        # Autonomous causal prefix-prototype resonance (ZERO task IDs at test time!)
        active_slots = self.slot_counts > 0  # [S]
        has_protos = bool(active_slots.any().item())
        proto_route_bias = None
        if has_protos:
            sim_slots = torch.matmul(h_cum_hat, self.slot_prototypes.t())  # [B, T, S]
            sim_masked = sim_slots.masked_fill(~active_slots.view(1, 1, -1), -1.0)
            proto_route_bias = self.proto_route_scale.clamp(0.0, 28.0) * sim_masked
            if int(self.core_proto_count.item()) > 0:
                core_sim = torch.matmul(h_cum_hat, self.core_prototype).unsqueeze(-1)  # [B, T, 1]
                g_logits = g_logits + self.proto_gate_scale.clamp(0.0, 6.0) * (sim_masked - core_sim)

        g_slots = torch.sigmoid(g_logits)  # [B, T, S]

        # 1. Zero-drop top-k Plastic SwiGLU Experts (unit-norm cosine prefix router prevents norm hijack & bleed!)
        exp_w_hat = F.normalize(self.exp_router.weight.float(), dim=-1, eps=1e-6)
        exp_logits = 10.0 * torch.matmul(h_cum_hat, exp_w_hat.t())  # [B, T, E_p]
        if proto_route_bias is not None and self.n_experts == self.n_lora_slots:
            exp_logits = exp_logits + proto_route_bias
        exp_probs = F.softmax(exp_logits, dim=-1)
        top_w, top_idx = torch.topk(exp_probs, k=self.top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        w_sparse = torch.zeros_like(exp_probs).scatter_(-1, top_idx, top_w)

        h12 = torch.einsum("btd,edk->btek", h, self.exp_w12)
        ea, eb = h12.chunk(2, dim=-1)
        y_e = torch.einsum("btek,ekd->bted", F.silu(ea) * eb, self.exp_w3)

        # 2. Orthogonal Keyed Plastic LoRA Bank (unit-norm cosine prefix router + prototype resonance!)
        lora_w_hat = F.normalize(self.lora_router.weight.float(), dim=-1, eps=1e-6)
        slot_logits = 10.0 * torch.matmul(h_cum_hat, lora_w_hat.t())  # [B, T, S]
        if proto_route_bias is not None:
            slot_logits = slot_logits + proto_route_bias
        slot_probs = F.softmax(slot_logits, dim=-1)
        low = torch.einsum("btd,srd->btsr", h, self.lora_A)
        y_s = torch.einsum("btsr,sdr->btsd", low, self.lora_B)

        # Apply isolated per-slot gates + smooth residual trust-region cap (step-0 exact 0.0, no blowup!)
        g_eff = (slot_probs * g_slots).sum(dim=-1, keepdim=True)  # [B, T, 1]
        y_lora = (y_s * (slot_probs * g_slots).unsqueeze(-1)).sum(dim=2)
        if self.n_experts == self.n_lora_slots:
            y_exp = (y_e * (w_sparse * g_slots).unsqueeze(-1)).sum(dim=2)
        else:
            y_exp = g_eff * (y_e * w_sparse.unsqueeze(-1)).sum(dim=2)

        raw_delta = y_exp + y_lora
        delta_cap = 1.5
        delta_f32 = delta_cap * torch.tanh(raw_delta / delta_cap)
        delta = delta_f32.to(x.dtype)

        with torch.no_grad():
            self.last_gate_mean = float(g_eff.mean().item())
            self.last_delta_rms = float(delta_f32.pow(2).mean().sqrt().item())
            su = slot_probs.mean(dim=(0, 1)).detach().cpu().tolist()
            self.last_slot_usage = [round(float(v), 4) for v in su]

        if return_aux:
            aux_out = {
                "h": h,
                "g_logit": g_logits,
                "g_act": g_eff,
                "exp_logits": exp_logits,
                "slot_logits": slot_logits,
                "delta_f32": delta_f32,
            }
            if return_state:
                return delta, aux_out, next_state
            return delta, aux_out
        if return_state:
            return delta, next_state
        return delta


# =====================================================================
# 5. Unified Wrapper: PathAContinualMoEModel (Frozen 500M + Path A)
# =====================================================================

class PathAContinualMoEModel(nn.Module):
    """Wraps ``PhilosopherV3Model`` with frozen base weights, zero-drop MoE eval & Path A memory.

    - Leaves the underlying ``v3_500m_moe_wreath`` file on disk 100% untouched.
    - Guarantees exact ``0.0`` base-weight drift whenever ``path_a_cfg.freeze_base=True``.
    - Executes frozen lower layers ``L0 .. first_hook_layer`` (including ALL Wreath gears!)
      under ``torch.no_grad()`` during plastic updates for ~2-3x speedup and <4 GB MPS VRAM.
    - Supports exact O(T) cached greedy decoding with zero-drop MoE + Path A memory!
    """

    def __init__(
        self,
        base_model: PhilosopherV3Model,
        path_a_cfg: PathAConfig | None = None,
        *,
        base_checkpoint_rel: str = "",
        base_checkpoint_sha256: str = "",
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.config = base_model.config
        self.path_a_cfg = (
            path_a_cfg
            if path_a_cfg is not None
            else PathAConfig.for_base_config(base_model.config)
        )
        self.base_checkpoint_rel = str(base_checkpoint_rel)
        self.base_checkpoint_sha256 = str(base_checkpoint_sha256)

        D = int(base_model.config.d_model)
        n_layers = int(base_model.config.n_layers)
        p_cfg = self.path_a_cfg

        # Validate attachment geometry does not exceed n_layers
        for l_idx in list(p_cfg.titans_layers) + list(p_cfg.plastic_layers):
            if not (0 <= l_idx < n_layers):
                raise ValueError(f"Path A hook layer {l_idx} out of range [0, {n_layers - 1}]")

        self.titans_blocks = nn.ModuleDict()
        if p_cfg.enable_titans:
            for l_idx in p_cfg.titans_layers:
                self.titans_blocks[str(l_idx)] = TitansMemoryBlock(
                    d_model=D,
                    d_mem=p_cfg.titans_d_mem,
                    d_hid=p_cfg.titans_d_hid,
                    max_theta=p_cfg.titans_max_theta,
                    eta_min=p_cfg.titans_eta_min,
                    eta_max=p_cfg.titans_eta_max,
                    alpha_max=p_cfg.titans_alpha_max,
                    grad_clip=p_cfg.titans_grad_clip,
                    huber_delta=p_cfg.titans_huber_delta,
                )

        self.plastic_blocks = nn.ModuleDict()
        if p_cfg.enable_plastic_moe:
            for l_idx in p_cfg.plastic_layers:
                self.plastic_blocks[str(l_idx)] = PlasticMoELoRAMemory(
                    d_model=D,
                    n_experts=p_cfg.plastic_n_experts,
                    top_k=p_cfg.plastic_top_k,
                    d_exp=p_cfg.plastic_d_exp,
                    n_lora_slots=p_cfg.plastic_n_lora_slots,
                    lora_rank=p_cfg.plastic_lora_rank,
                    gate_init_bias=p_cfg.plastic_gate_init_bias,
                )

        if p_cfg.freeze_base:
            self.freeze_base_weights_()

        # Move newly created memory modules onto base_model's device
        dev = base_model.base_emb.weight.device
        self.titans_blocks.to(dev)
        self.plastic_blocks.to(dev)

        # Transient hook aux cache populated only when collect_memory_aux=True
        self._last_memory_aux: dict[str, Any] = {}

    @property
    def first_hook_layer(self) -> int:
        idxs: list[int] = []
        if self.path_a_cfg.enable_titans:
            idxs.extend(int(k) for k in self.titans_blocks.keys())
        if self.path_a_cfg.enable_plastic_moe:
            idxs.extend(int(k) for k in self.plastic_blocks.keys())
        return min(idxs) if idxs else int(self.config.n_layers)

    def freeze_base_weights_(self) -> None:
        for p in self.base_model.parameters():
            p.requires_grad_(False)
        self.path_a_cfg.freeze_base = True

    def memory_parameters(self, *, include_titans_fast: bool = True) -> list[nn.Parameter]:
        """Returns all unique trainable Path A memory parameters (never includes frozen base!)."""
        params: list[nn.Parameter] = []
        seen: set[int] = set()
        for blk in self.titans_blocks.values():
            assert isinstance(blk, TitansMemoryBlock)
            fw_ids = {id(p) for p in blk.fast_weight_params()}
            for p in blk.parameters():
                if not include_titans_fast and id(p) in fw_ids:
                    continue
                if p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    params.append(p)
        for blk in self.plastic_blocks.values():
            for p in blk.parameters():
                if p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    params.append(p)
        return params

    def memory_state_dict(self) -> dict[str, torch.Tensor]:
        """Returns ONLY the lightweight Path A memory state dict (titans + plastic modules)."""
        sd: dict[str, torch.Tensor] = {}
        for k, v in self.titans_blocks.state_dict().items():
            sd[f"titans_blocks.{k}"] = v.detach().cpu().clone()
        for k, v in self.plastic_blocks.state_dict().items():
            sd[f"plastic_blocks.{k}"] = v.detach().cpu().clone()
        return sd

    @torch.no_grad()
    def load_memory_state_dict_(self, mem_sd: dict[str, torch.Tensor]) -> None:
        dev = self.base_model.base_emb.weight.device
        t_sd = {
            k[len("titans_blocks.") :]: v.to(dev)
            for k, v in mem_sd.items()
            if k.startswith("titans_blocks.")
        }
        p_sd = {
            k[len("plastic_blocks.") :]: v.to(dev)
            for k, v in mem_sd.items()
            if k.startswith("plastic_blocks.")
        }
        if len(self.titans_blocks) > 0:
            self.titans_blocks.load_state_dict(t_sd, strict=True)
        if len(self.plastic_blocks) > 0:
            self.plastic_blocks.load_state_dict(p_sd, strict=True)

    def count_memory_parameters(self) -> dict[str, int]:
        def _cnt(mod: nn.Module) -> int:
            seen: set[int] = set()
            tot = 0
            for p in mod.parameters():
                if id(p) not in seen:
                    seen.add(id(p))
                    tot += int(p.numel())
            return tot

        t_cnt = _cnt(self.titans_blocks)
        p_cnt = _cnt(self.plastic_blocks)
        base_tot = int(self.base_model.count_parameters())
        base_act = int(self.base_model.count_active_parameters())
        return {
            "base_total_params": base_tot,
            "base_active_params": base_act,
            "titans_params": t_cnt,
            "plastic_moe_lora_params": p_cnt,
            "path_a_addon_params": t_cnt + p_cnt,
            "addon_pct_of_base": round(100.0 * (t_cnt + p_cnt) / max(1, base_tot), 3),
        }

    def total_orthogonality_loss(self) -> torch.Tensor:
        dev = self.base_model.base_emb.weight.device
        if len(self.plastic_blocks) == 0:
            return torch.zeros((), device=dev, dtype=torch.float32)
        tot = torch.zeros((), device=dev, dtype=torch.float32)
        for blk in self.plastic_blocks.values():
            assert isinstance(blk, PlasticMoELoRAMemory)
            tot = tot + blk.orthogonality_loss()
        return tot / float(len(self.plastic_blocks))

    def _run_base_block(
        self,
        idx: int,
        x: torch.Tensor,
        pad_mask: torch.Tensor | None,
        boundary_mask: torch.Tensor | None,
        *,
        tracker_enabled: bool,
        snap_mode_override: str,
        snap_chunk: int | None,
        precision_override: str | None,
        use_zero_drop: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Runs base block ``idx``, injecting zero-drop MoE eval when requested without mutating base."""
        bm = self.base_model
        blk = bm.enc_blocks[idx]
        btype = bm.enc_block_types[idx]

        if not (use_zero_drop and (not bm.training) and isinstance(blk.mlp, SparseSwiGLUMoE)):
            return bm._run_single_block(
                idx,
                x,
                pad_mask,
                boundary_mask,
                tracker_enabled=tracker_enabled,
                snap_mode_override=snap_mode_override,
                snap_chunk=snap_chunk,
                precision_override=precision_override,
                train_overrides=None,
                deltas={},
            )

        # Zero-drop eval execution for SparseSwiGLUMoE blocks
        zero = x.new_zeros(())
        if btype == "attn":
            assert isinstance(blk, V3CausalAttentionBlock)
            B, T, D = x.shape
            h = blk.norm1(x.float()).to(x.dtype)
            q, k, v = blk.qkv(h, precision_override=precision_override).chunk(3, dim=-1)
            q = q.view(B, T, blk.n_heads, blk.d_head).transpose(1, 2)
            k = k.view(B, T, blk.n_heads, blk.d_head).transpose(1, 2)
            v = v.view(B, T, blk.n_heads, blk.d_head).transpose(1, 2)
            if blk.pos_encoding in ("rope", "rope_sliding"):
                q = apply_rope(q, base=blk.rope_base)
                k = apply_rope(k, base=blk.rope_base)
            window = blk.attn_window
            need_mask = (pad_mask is not None) or (window is not None)
            if not need_mask:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                ti = torch.arange(T, device=x.device)
                diff = ti.unsqueeze(1) - ti.unsqueeze(0)
                allowed = diff >= 0
                if window is not None:
                    allowed = allowed & (diff < int(window))
                allowed = allowed.view(1, 1, T, T).expand(B, 1, T, T)
                if pad_mask is not None:
                    kv = pad_mask.bool().view(B, 1, 1, T)
                    allowed = allowed & kv
                    eye = torch.eye(T, device=x.device, dtype=torch.bool).view(1, 1, T, T)
                    allowed = torch.where(~allowed.any(dim=-1, keepdim=True), eye, allowed)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, is_causal=False)
            y = y.to(x.dtype).transpose(1, 2).reshape(B, T, D)
            x = x + blk.out_proj(y, precision_override=precision_override)
            h2 = blk.norm2(x.float()).to(x.dtype)
            m_out, lb_l, z_l = zero_drop_sparse_moe_forward(
                blk.mlp, h2, pad_mask=pad_mask, precision_override=precision_override
            )
            return x + m_out, zero, lb_l, z_l

        if btype == "deltanet":
            assert isinstance(blk, V3DeltaNetBlock)
            B, T, D = x.shape
            h_f32 = blk.norm1(x.float())
            h_conv = F.silu(blk.conv(h_f32.transpose(1, 2))[:, :, :T].transpose(1, 2))
            q, k, v = blk.qkv(h_conv.to(x.dtype), precision_override=precision_override).chunk(3, dim=-1)
            q = F.normalize(q.view(B, T, blk.n_heads, blk.d_head).float(), dim=-1).to(x.dtype)
            k = F.normalize(k.view(B, T, blk.n_heads, blk.d_head).float(), dim=-1).to(x.dtype)
            v = v.view(B, T, blk.n_heads, blk.d_head)
            alpha = apply_alpha_gate(blk.alpha_proj(h_f32), zone=0.0, mode="none")
            if blk.std_alpha_max is not None:
                alpha = alpha.clamp(max=float(blk.std_alpha_max))
            beta = torch.sigmoid(blk.beta_proj(h_f32))
            if pad_mask is not None:
                pm = pad_mask.to(alpha.dtype).unsqueeze(-1)
                alpha = alpha * pm + (1.0 - pm)
                beta = beta * pm
            eff_prec = precision_override if precision_override is not None else blk.scan_precision
            from philosopher_v2.wreath_gears import chunk_parallel_delta_scan, sequential_delta_scan

            if eff_prec == "fp8_sim":
                y = sequential_delta_scan(k, v, q, alpha, beta, precision="fp8_sim", training=False)
            else:
                y = chunk_parallel_delta_scan(
                    k, v, q, alpha, beta, precision=eff_prec, training=False, chunk_size=blk.scan_chunk_size
                )
            y = y.to(x.dtype).reshape(B, T, D)
            x = x + blk.out_proj(y, precision_override=precision_override)
            h2 = blk.norm2(x.float()).to(x.dtype)
            m_out, lb_l, z_l = zero_drop_sparse_moe_forward(
                blk.mlp, h2, pad_mask=pad_mask, precision_override=precision_override
            )
            return x + m_out, zero, lb_l, z_l

        # WreathV2Layer with zero-drop SparseSwiGLUMoE
        assert isinstance(blk, WreathV2Layer)
        orig_mlp = blk.mlp

        class _ZeroDropAdapter(nn.Module):
            def __init__(self, inner: SparseSwiGLUMoE) -> None:
                super().__init__()
                self.inner = inner
                self.lb: torch.Tensor | None = None
                self.zl: torch.Tensor | None = None

            def forward(
                self,
                x_in: torch.Tensor,
                mlp_down_delta: Any = None,
                precision_override: str | None = None,
            ) -> torch.Tensor:
                y_m, lb_m, z_m = zero_drop_sparse_moe_forward(
                    self.inner,
                    x_in,
                    pad_mask=pad_mask,
                    mlp_down_delta=mlp_down_delta,
                    precision_override=precision_override if precision_override == "fp8_sim" else None,
                )
                self.lb = lb_m
                self.zl = z_m
                return y_m

        adapter = _ZeroDropAdapter(orig_mlp)
        blk.mlp = adapter
        try:
            x_w, reg_l, _ = blk(
                x.float(),
                tracker_enabled=tracker_enabled,
                snap_mode_override=snap_mode_override,
                snap_chunk=snap_chunk,
                pad_mask=pad_mask,
                boundary_mask=boundary_mask,
                precision_override=precision_override if precision_override == "fp8_sim" else "fp32",
                train_overrides=None,
                wreath_out_delta=None,
                mlp_down_delta=None,
            )
        finally:
            blk.mlp = orig_mlp
        lb_l = adapter.lb if adapter.lb is not None else zero
        z_l = adapter.zl if adapter.zl is not None else zero
        return x_w.to(x.dtype), reg_l.float(), lb_l.float(), z_l.float()

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        tracker_enabled: bool = True,
        snap_mode_override: str = "config",
        snap_chunk: int | None = None,
        precision_override: str | None = None,
        use_memory: bool = True,
        use_zero_drop: bool | None = None,
        collect_memory_aux: bool = False,
        return_probes: bool = False,
        return_hidden: bool = True,
    ) -> ForwardOutput:
        bm = self.base_model
        cfg = self.config
        p_cfg = self.path_a_cfg
        eff_zd = p_cfg.enable_zero_drop_moe if use_zero_drop is None else bool(use_zero_drop)
        eff_mem = bool(use_memory and (len(self.titans_blocks) > 0 or len(self.plastic_blocks) > 0))

        pad_mask = (
            attention_mask.bool()
            if attention_mask is not None
            else (input_ids != cfg.pad_token_id)
        )
        boundary_mask = bm._build_boundary_mask(input_ids)

        # Optimization: when base is frozen, run L0..first_hook_layer under no_grad() (skips Wreath backward!)
        fast_frozen_prefix = bool(p_cfg.freeze_base and eff_mem and torch.is_grad_enabled())
        first_hook = self.first_hook_layer

        if fast_frozen_prefix:
            with torch.no_grad():
                x = bm.base_emb(input_ids)
                if pad_mask is not None:
                    x = x * pad_mask.to(x.dtype).unsqueeze(-1)
                if cfg.use_bf16_weights and precision_override != "fp32":
                    x = x.to(torch.bfloat16)
        else:
            x = bm.base_emb(input_ids)
            if pad_mask is not None:
                x = x * pad_mask.to(x.dtype).unsqueeze(-1)
            if cfg.use_bf16_weights and precision_override != "fp32":
                x = x.to(torch.bfloat16)

        zero_f = torch.zeros((), device=input_ids.device, dtype=torch.float32)
        total_wreath_reg = zero_f
        total_moe_lb = zero_f
        total_moe_z = zero_f
        n_moe_layers = 0

        use_ckpt = bool(cfg.gradient_checkpointing and self.training and torch.is_grad_enabled())
        mem_aux: dict[str, Any] = {"titans": {}, "plastic": {}}

        for idx in range(cfg.n_layers):
            if fast_frozen_prefix and idx <= first_hook:
                with torch.no_grad():
                    x, r_l, lb_l, z_l = self._run_base_block(
                        idx,
                        x,
                        pad_mask,
                        boundary_mask,
                        tracker_enabled=tracker_enabled,
                        snap_mode_override=snap_mode_override,
                        snap_chunk=snap_chunk,
                        precision_override=precision_override,
                        use_zero_drop=eff_zd,
                    )
                if idx == first_hook:
                    x = x.detach()
            elif use_ckpt and x.requires_grad:
                def _ckpt_fn(x_in: torch.Tensor, _idx: int = idx):
                    return self._run_base_block(
                        _idx,
                        x_in,
                        pad_mask,
                        boundary_mask,
                        tracker_enabled=tracker_enabled,
                        snap_mode_override=snap_mode_override,
                        snap_chunk=snap_chunk,
                        precision_override=precision_override,
                        use_zero_drop=eff_zd,
                    )

                x, r_l, lb_l, z_l = _torch_checkpoint(_ckpt_fn, x, use_reentrant=False)
            else:
                x, r_l, lb_l, z_l = self._run_base_block(
                    idx,
                    x,
                    pad_mask,
                    boundary_mask,
                    tracker_enabled=tracker_enabled,
                    snap_mode_override=snap_mode_override,
                    snap_chunk=snap_chunk,
                    precision_override=precision_override,
                    use_zero_drop=eff_zd,
                )

            total_wreath_reg = total_wreath_reg + r_l
            if cfg.use_moe:
                total_moe_lb = total_moe_lb + lb_l
                total_moe_z = total_moe_z + z_l
                n_moe_layers += 1

            if eff_mem:
                s_idx = str(idx)
                # Run Plastic BEFORE Titans on shared layers so Titans fast-weight shifts never perturb Plastic slot routing!
                if s_idx in self.plastic_blocks:
                    p_blk = self.plastic_blocks[s_idx]
                    assert isinstance(p_blk, PlasticMoELoRAMemory)
                    if collect_memory_aux:
                        p_delta, p_aux = p_blk(x, pad_mask=pad_mask, return_aux=True)
                        mem_aux["plastic"][idx] = p_aux
                    else:
                        p_delta = p_blk(x, pad_mask=pad_mask, return_aux=False)
                    x = x + p_delta
                if s_idx in self.titans_blocks:
                    t_blk = self.titans_blocks[s_idx]
                    assert isinstance(t_blk, TitansMemoryBlock)
                    if collect_memory_aux:
                        t_delta, t_aux = t_blk(x, return_aux=True)
                        mem_aux["titans"][idx] = t_aux
                    else:
                        t_delta = t_blk(x, return_aux=False)
                    x = x + t_delta

        if collect_memory_aux:
            self._last_memory_aux = mem_aux

        h_enc = bm.enc_norm_f(x.float())
        last_h, mean_h = bm._pool_last_valid(h_enc, pad_mask)
        h_out = bm.out_norm(h_enc)
        logits = bm.base_head(h_out)

        probes = None
        if return_probes and cfg.enable_probes and bm.probe_a is not None:
            probes = {
                "a": bm.probe_a(h_enc),
                "b": bm.probe_b(h_enc),
                "c": bm.probe_c(h_enc),
                "t": bm.probe_t(h_enc),
            }

        conf_logit = bm.conf_head(mean_h, last_h) if bm.conf_head is not None else None
        abstain_logit = bm.abstain_head(mean_h, last_h) if bm.abstain_head is not None else None

        moe_lb_mean = total_moe_lb / float(max(1, n_moe_layers))
        moe_z_mean = total_moe_z / float(max(1, n_moe_layers))
        moe_aux_loss = (
            cfg.moe_aux_lb_weight * moe_lb_mean + cfg.moe_z_loss_weight * moe_z_mean
            if cfg.use_moe
            else zero_f
        )

        # Aggregate Path A memory telemetry
        t_gates = [b.last_gate_mean for b in self.titans_blocks.values()]
        p_gates = [b.last_gate_mean for b in self.plastic_blocks.values()]
        t_rms = [b.last_delta_rms for b in self.titans_blocks.values()]
        p_rms = [b.last_delta_rms for b in self.plastic_blocks.values()]
        aux_stats: dict[str, Any] = {
            "abstain_logit": abstain_logit,
            "path_a_titans_gate_mean": round(sum(t_gates) / max(1, len(t_gates)), 4) if t_gates else 0.0,
            "path_a_plastic_gate_mean": round(sum(p_gates) / max(1, len(p_gates)), 4) if p_gates else 0.0,
            "path_a_titans_delta_rms": round(sum(t_rms) / max(1, len(t_rms)), 5) if t_rms else 0.0,
            "path_a_plastic_delta_rms": round(sum(p_rms) / max(1, len(p_rms)), 5) if p_rms else 0.0,
        }
        reg_components = {
            "wreath_reg": total_wreath_reg,
            "moe_lb": moe_lb_mean,
            "moe_z": moe_z_mean,
            "moe_aux": moe_aux_loss,
        }
        return ForwardOutput(
            logits=logits,
            mod_logits=None,
            pass_logits=None,
            hidden=h_out if return_hidden else h_out.detach(),
            confidence_logit=conf_logit,
            reg_loss=total_wreath_reg,
            reg_components=reg_components,
            probes=probes,
            aux_stats=aux_stats,
            prompt_state=last_h,
        )

    def compute_logprobs(
        self,
        prompt_ids: torch.Tensor,
        resp_ids: torch.Tensor,
        *,
        prompt_mask: torch.Tensor | None = None,
        resp_mask: torch.Tensor | None = None,
        prompt_mod_ids: torch.Tensor | None = None,
        resp_mod_ids: torch.Tensor | None = None,
        tracker_enabled: bool = True,
        snap_mode_override: str = "config",
        use_memory: bool = True,
        use_zero_drop: bool | None = None,
        collect_memory_aux: bool = False,
        return_hidden: bool = False,
    ) -> LogProbOutput:
        """Bucket-padded differentiable per-token logprobs (exact MPSGraph safety)."""
        cfg = self.config
        B = prompt_ids.shape[0]
        Lr = resp_ids.shape[1]
        device = prompt_ids.device

        p_mask = prompt_mask.bool() if prompt_mask is not None else (prompt_ids != cfg.pad_token_id)
        r_mask = resp_mask.bool() if resp_mask is not None else (resp_ids != cfg.pad_token_id)

        p_lens_list: list[int] = []
        real_prompts: list[torch.Tensor] = []
        for b in range(B):
            valid_idx = torch.nonzero(p_mask[b], as_tuple=False).squeeze(-1)
            rp = prompt_ids[b, :1] if valid_idx.numel() == 0 else prompt_ids[b, valid_idx]
            real_prompts.append(rp)
            p_lens_list.append(int(rp.numel()))

        max_p_real = max(p_lens_list)
        raw_total = max_p_real + Lr
        total_len = min(int(cfg.max_seq_len) + 1, max(raw_total, ((raw_total + 63) // 64) * 64 + 1))
        packed_ids = torch.full((B, total_len), cfg.pad_token_id, dtype=prompt_ids.dtype, device=device)
        packed_mask = torch.zeros((B, total_len), dtype=torch.bool, device=device)
        for b in range(B):
            pl_b = p_lens_list[b]
            end_r = min(total_len, pl_b + Lr)
            use_r = max(0, end_r - pl_b)
            packed_ids[b, :pl_b] = real_prompts[b][:total_len]
            packed_mask[b, :pl_b] = True
            if use_r > 0:
                packed_ids[b, pl_b : pl_b + use_r] = resp_ids[b, :use_r]
                packed_mask[b, pl_b : pl_b + use_r] = r_mask[b, :use_r]

        out = self.forward(
            packed_ids[:, :-1],
            attention_mask=packed_mask[:, :-1],
            tracker_enabled=tracker_enabled,
            snap_mode_override=snap_mode_override,
            use_memory=use_memory,
            use_zero_drop=use_zero_drop,
            collect_memory_aux=collect_memory_aux,
            return_hidden=True,
        )
        T_in = out.logits.shape[1]
        p_lens_t = torch.tensor(p_lens_list, dtype=torch.long, device=device)
        pos = ((p_lens_t - 1).unsqueeze(1) + torch.arange(Lr, device=device).unsqueeze(0)).clamp(0, T_in - 1)
        V = out.logits.shape[-1]
        D = out.hidden.shape[-1]
        resp_logits = out.logits.gather(1, pos.unsqueeze(-1).expand(B, Lr, V))
        log_p = F.log_softmax(resp_logits.float(), dim=-1)
        tok_lp = log_p.gather(-1, resp_ids.unsqueeze(-1)).squeeze(-1)
        probs = log_p.exp()
        tok_ent = -(probs * log_p).sum(dim=-1)

        r_f = r_mask.to(tok_lp.dtype)
        tok_lp = tok_lp * r_f
        tok_ent = tok_ent * r_f
        seq_lp = tok_lp.sum(dim=-1)

        p_state = out.hidden[torch.arange(B, device=device), (p_lens_t - 1).clamp(0, T_in - 1)]
        resp_h = out.hidden.gather(1, pos.unsqueeze(-1).expand(B, Lr, D))
        pooled_h = (resp_h * r_f.unsqueeze(-1)).sum(dim=1) / r_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        conf_logit = self.base_model.conf_head(p_state, pooled_h) if self.base_model.conf_head is not None else None

        reg_tot = out.reg_loss + out.reg_components.get("moe_aux", out.reg_loss.new_zeros(()))
        if collect_memory_aux:
            self._last_memory_aux["packed_mask"] = packed_mask[:, :-1]
            self._last_memory_aux["prompt_lens"] = p_lens_list
        return LogProbOutput(
            token_logprobs=tok_lp,
            seq_logprob=seq_lp,
            token_entropy=tok_ent,
            logits=resp_logits,
            mod_logits=None,
            reg_loss=reg_tot,
            confidence_logit=conf_logit,
            pooled_hidden=pooled_h if return_hidden else None,
            prompt_state=p_state if return_hidden else None,
        )

    @torch.no_grad()
    def greedy_decode_cached(
        self,
        tokenizer: PhilosopherV2Tokenizer,
        prompts: Sequence[str],
        device: str | torch.device,
        *,
        max_think_tokens: int = 28,
        max_ans_tokens: int = 16,
        snap_mode_override: str = "config",
        snap_chunk: int | None = None,
        use_memory: bool = True,
        use_zero_drop: bool | None = None,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> list[tuple[str, str]]:
        """Exact O(T) cached DeltaNet + Wreath v1.2 + KV decode with Zero-Drop MoE & Path A memory."""
        if not prompts:
            return []
        was_train = self.training
        self.eval()
        bm = self.base_model
        cfg = self.config
        p_cfg = self.path_a_cfg
        eff_zd = p_cfg.enable_zero_drop_moe if use_zero_drop is None else bool(use_zero_drop)
        eff_mem = bool(use_memory and (len(self.titans_blocks) > 0 or len(self.plastic_blocks) > 0))
        dev = torch.device(device)
        pad_id = cfg.pad_token_id
        max_seq = int(cfg.max_seq_len)
        x_dt = torch.bfloat16 if cfg.use_bf16_weights else torch.float32
        boundary_set = {int(tid) for tid in cfg.snap_boundary_token_ids}

        gen: torch.Generator | None = None
        if seed is not None:
            gen = torch.Generator(device="cpu" if dev.type == "mps" else dev)
            gen.manual_seed(int(seed))

        p_seqs: list[list[int]] = []
        for p in prompts:
            pb = tokenizer.encode(p, add_bos=True, add_eos=False)
            if len(pb) > max_seq - 1:
                pb = pb[-(max_seq - 1) :]
            p_seqs.append(pb)

        B = len(p_seqs)
        max_new = int(max_think_tokens + max_ans_tokens + 6)
        p_lens = [len(s) for s in p_seqs]
        min_p = min(p_lens)
        max_p = max(p_lens)
        pre_len = ((max(0, min_p - 1)) // 16) * 16
        states: list[Any] = [None] * cfg.n_layers
        plastic_states: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        def _eval_mlp(blk_mlp: nn.Module, h_in: torch.Tensor) -> torch.Tensor:
            if isinstance(blk_mlp, SparseSwiGLUMoE):
                if eff_zd:
                    return zero_drop_sparse_moe_forward(blk_mlp, h_in)[0]
                return blk_mlp.forward_with_aux(h_in)[0]
            return blk_mlp(h_in)

        def _apply_path_a_hooks(li: int, x_cur: torch.Tensor) -> torch.Tensor:
            if not eff_mem:
                return x_cur
            s_li = str(li)
            if s_li in self.plastic_blocks:
                p_delta, p_next = self.plastic_blocks[s_li](
                    x_cur, prefix_state=plastic_states.get(li), return_state=True
                )
                plastic_states[li] = p_next
                x_cur = x_cur + p_delta
            if s_li in self.titans_blocks:
                x_cur = x_cur + self.titans_blocks[s_li](x_cur)
            return x_cur

        # 1. Exact parallel prefill over shared prefix [0 : pre_len]
        if pre_len > 0:
            pre_ids = torch.tensor([s[:pre_len] for s in p_seqs], dtype=torch.long, device=dev)
            bmask_pre = bm._build_boundary_mask(pre_ids)
            x = bm.base_emb(pre_ids).to(x_dt)
            for li in range(cfg.n_layers):
                blk = bm.enc_blocks[li]
                btype = bm.enc_block_types[li]
                if btype == "attn":
                    assert isinstance(blk, V3CausalAttentionBlock)
                    h = blk.norm1(x.float()).to(x.dtype)
                    q, k, v = blk.qkv(h).chunk(3, dim=-1)
                    q = q.view(B, pre_len, blk.n_heads, blk.d_head).transpose(1, 2)
                    k = k.view(B, pre_len, blk.n_heads, blk.d_head).transpose(1, 2)
                    v = v.view(B, pre_len, blk.n_heads, blk.d_head).transpose(1, 2)
                    if blk.pos_encoding in ("rope", "rope_sliding"):
                        q = apply_rope(q, base=blk.rope_base)
                        k = apply_rope(k, base=blk.rope_base)
                    if blk.attn_window is not None:
                        idx_w = torch.arange(pre_len, device=dev)
                        diff_w = idx_w.unsqueeze(1) - idx_w.unsqueeze(0)
                        allowed_w = (diff_w >= 0) & (diff_w < int(blk.attn_window))
                        y = F.scaled_dot_product_attention(
                            q, k, v, attn_mask=allowed_w.view(1, 1, pre_len, pre_len), is_causal=False
                        )
                        keep = int(blk.attn_window)
                        states[li] = (k[:, :, -keep:].contiguous(), v[:, :, -keep:].contiguous())
                    else:
                        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                        states[li] = (k.contiguous(), v.contiguous())
                    y = y.to(x.dtype).transpose(1, 2).reshape(B, pre_len, blk.d_model)
                    x = x + blk.out_proj(y)
                    h2 = blk.norm2(x.float()).to(x.dtype)
                    x = x + _eval_mlp(blk.mlp, h2)
                elif btype == "deltanet":
                    assert isinstance(blk, V3DeltaNetBlock)
                    h_f32 = blk.norm1(x.float())
                    ks = blk.conv.kernel_size[0]
                    ht = h_f32.transpose(1, 2)
                    h_c = F.silu(blk.conv(ht)[:, :, :pre_len].transpose(1, 2))
                    cbuf = ht[:, :, -(ks - 1) :].contiguous() if pre_len >= ks - 1 else F.pad(ht, (ks - 1 - pre_len, 0))
                    q, k, v = blk.qkv(h_c.to(x.dtype)).chunk(3, dim=-1)
                    q = F.normalize(q.view(B, pre_len, blk.n_heads, blk.d_head).float(), dim=-1).to(x.dtype)
                    k = F.normalize(k.view(B, pre_len, blk.n_heads, blk.d_head).float(), dim=-1).to(x.dtype)
                    v = v.view(B, pre_len, blk.n_heads, blk.d_head)
                    alpha = apply_alpha_gate(blk.alpha_proj(h_f32), zone=0.0, mode="none")
                    if blk.std_alpha_max is not None:
                        alpha = alpha.clamp(max=float(blk.std_alpha_max))
                    beta = torch.sigmoid(blk.beta_proj(h_f32))
                    y_d, S = _delta_wy_prefill_with_state(k, v, q, alpha, beta, blk.scan_precision, chunk_size=16)
                    y = y_d.to(x.dtype).reshape(B, pre_len, blk.d_model)
                    states[li] = (cbuf, S)
                    x = x + blk.out_proj(y)
                    h2 = blk.norm2(x.float()).to(x.dtype)
                    x = x + _eval_mlp(blk.mlp, h2)
                elif btype == "clock_crt":
                    assert isinstance(blk, WreathV2Layer)
                    wcfg = blk.config
                    smode, sc = blk._resolve_snap(snap_mode_override, snap_chunk)
                    x_w = x.float()
                    h = blk.norm1(x_w)
                    C_w = blk.n_wreath_heads
                    D_d = blk.n_dials
                    th = wcfg.max_clk_angle * torch.tanh(blk.w_clk_th(h * float(wcfg.wreath_gate_scale))).view(
                        B, pre_len, C_w, D_d
                    )
                    R_clk = rot2d(th)
                    u_dials = []
                    dial_states: list[tuple[torch.Tensor, torch.Tensor, list[int]]] = []
                    for m_idx, M_val in enumerate(wcfg.clock_moduli):
                        R_m = R_clk[:, :, :, m_idx].permute(0, 2, 1, 3, 4)
                        snap_m = lambda U_in, _M=int(M_val): snap_rot2d_m(U_in, M=_M)
                        U_m, ub_m, ps_m, ls_m = _group_prefill_with_seg_state(R_m, smode, sc, bmask_pre, snap_m)
                        u_dials.append(U_m.permute(0, 2, 1, 3, 4))
                        dial_states.append((ub_m, ps_m, ls_m))
                    U_clk = torch.stack(u_dials, dim=3)
                    phi = wcfg.max_clk_angle * torch.tanh(blk.w_clk_phi(h)).view(B, pre_len, C_w, D_d)
                    c_beta = apply_deadzone_gate(
                        blk.w_clk_beta(h).view(B, pre_len, C_w, D_d),
                        zone=wcfg.clk_beta_deadzone,
                        active=(wcfg.clk_beta_deadzone > 0.0),
                    )
                    reset_hand = torch.stack([torch.cos(phi), torch.sin(phi)], dim=-1)
                    w_hand = torch.einsum("btwdji,btwdj->btwdi", U_clk, reset_hand)
                    init_hand = torch.zeros((B, C_w * D_d, 2), device=dev, dtype=torch.float32)
                    init_hand[..., 0] = 1.0
                    S_clk = chunk_parallel_scalar_affine_scan(
                        c_beta.reshape(B, pre_len, C_w * D_d),
                        w_hand.reshape(B, pre_len, C_w * D_d, 2),
                        init_hand,
                        precision="fp32",
                        training=False,
                        chunk_size=wcfg.scan_chunk_size,
                    ).view(B, pre_len, C_w, D_d, 2)
                    S_clk_end = S_clk[:, -1].contiguous()
                    cur_hand = F.normalize(torch.einsum("btwdij,btwdj->btwdi", U_clk, S_clk), dim=-1, eps=1e-6)
                    y_clk = blk.clk_out_proj(cur_hand.reshape(B, pre_len, C_w, 2 * D_d)).reshape(
                        B, pre_len, C_w * blk.d_head
                    )
                    std_state = None
                    if blk.n_std_heads > 0:
                        ks = blk.conv.kernel_size[0]
                        ht = h.transpose(1, 2)
                        h_c = F.silu(blk.conv(ht)[:, :, :pre_len].transpose(1, 2))
                        cbuf = ht[:, :, -(ks - 1) :].contiguous() if pre_len >= ks - 1 else F.pad(ht, (ks - 1 - pre_len, 0))
                        h_g = h_c if wcfg.use_conv_in_gates else h
                        q_s, k_s, v_s = blk.qkv(h_c).chunk(3, dim=-1)
                        q_s = F.normalize(q_s.view(B, pre_len, blk.n_std_heads, blk.d_head), dim=-1)
                        k_s = F.normalize(k_s.view(B, pre_len, blk.n_std_heads, blk.d_head), dim=-1)
                        v_s = v_s.view(B, pre_len, blk.n_std_heads, blk.d_head)
                        alpha_s = apply_alpha_gate(
                            blk.alpha_proj(h_g), zone=wcfg.alpha_deadzone, mode=wcfg.alpha_deadzone_mode
                        )
                        if wcfg.std_alpha_max is not None:
                            alpha_s = alpha_s.clamp(max=float(wcfg.std_alpha_max))
                        beta_s = torch.sigmoid(blk.beta_proj(h_g))
                        y_std, S_std = _delta_wy_prefill_with_state(k_s, v_s, q_s, alpha_s, beta_s, "fp32", chunk_size=16)
                        y = torch.cat([y_clk, y_std.reshape(B, pre_len, blk.n_std_heads * blk.d_head)], dim=-1)
                        std_state = (cbuf, S_std)
                    else:
                        y = y_clk
                    states[li] = (dial_states, S_clk_end, std_state)
                    x_w = x_w + blk.out_proj(y, precision_override="fp32")
                    x_w = x_w + _eval_mlp(blk.mlp, blk.norm2(x_w))
                    x = x_w.to(x_dt)
                else:  # swap_unsigned
                    assert isinstance(blk, WreathV2Layer)
                    wcfg = blk.config
                    smode, sc = blk._resolve_snap(snap_mode_override, snap_chunk)
                    x_w = x.float()
                    h = blk.norm1(x_w)
                    if blk._need_conv:
                        ks = blk.conv.kernel_size[0]
                        ht = h.transpose(1, 2)
                        h_c = F.silu(blk.conv(ht)[:, :, :pre_len].transpose(1, 2))
                        cbuf = ht[:, :, -(ks - 1) :].contiguous() if pre_len >= ks - 1 else F.pad(ht, (ks - 1 - pre_len, 0))
                    else:
                        h_c = h
                        cbuf = None
                    h_w = h_c if wcfg.use_conv_in_wreath else h
                    h_g = h_c if wcfg.use_conv_in_gates else h
                    q_u, k_u, v_u = blk.qkv(h_w).chunk(3, dim=-1)
                    q_all = q_u.view(B, pre_len, blk.n_heads, blk.d_head)
                    k_all = k_u.view(B, pre_len, blk.n_heads, blk.d_head)
                    v_all = v_u.view(B, pre_len, blk.n_heads, blk.d_head)
                    S_w = blk.n_wreath_heads
                    d_s = blk.d_swap
                    R_n = blk.n_reflections
                    if wcfg.wreath_alpha_one:
                        alpha_w = h.new_ones((B, pre_len, S_w))
                        alpha_s_raw = (
                            apply_alpha_gate(blk.alpha_proj(h_g), zone=wcfg.alpha_deadzone, mode=wcfg.alpha_deadzone_mode)
                            if blk.n_std_heads > 0
                            else None
                        )
                    else:
                        alpha_all = apply_alpha_gate(
                            blk.alpha_proj(h_g), zone=wcfg.alpha_deadzone, mode=wcfg.alpha_deadzone_mode
                        )
                        alpha_w = alpha_all[:, :, :S_w]
                        alpha_s_raw = alpha_all[:, :, S_w:] if blk.n_std_heads > 0 else None
                    beta_all = apply_deadzone_gate(
                        blk.beta_proj(h_g), zone=wcfg.beta_deadzone, active=(wcfg.beta_deadzone > 0.0)
                    )
                    k_swap = F.normalize(k_all[:, :, :S_w, :d_s], dim=-1)
                    q_swap = F.normalize(q_all[:, :, :S_w, :d_s], dim=-1)
                    if wcfg.addr_deadzone > 0.0:
                        k_swap = apply_address_deadzone(k_swap, active=True, hard_snap=wcfg.addr_hard_snap, thresh=wcfg.addr_deadzone)
                        q_swap = apply_address_deadzone(q_swap, active=True, hard_snap=wcfg.addr_hard_snap, thresh=wcfg.addr_deadzone)
                    hk = F.normalize(blk.w_hh_k(h_w).view(B, pre_len, S_w, R_n, d_s), dim=-1)
                    hb = 2.0 * apply_deadzone_gate(
                        blk.w_hh_b(h_w).view(B, pre_len, S_w, R_n), zone=wcfg.hb_deadzone, active=(wcfg.hb_deadzone > 0.0)
                    )
                    eye_s = torch.eye(d_s, device=dev, dtype=torch.float32).view(1, 1, 1, d_s, d_s)
                    G = eye_s.expand(B, pre_len, S_w, d_s, d_s)
                    for r in range(R_n):
                        hk_r = hk[..., r, :]
                        hb_r = hb[..., r].unsqueeze(-1).unsqueeze(-1)
                        H_r = eye_s - hb_r * (hk_r.unsqueeze(-1) * hk_r.unsqueeze(-2))
                        G = H_r if r == 0 else torch.matmul(H_r, G)
                    U_sw, ub_sw, ps_sw, ls_sw = _group_prefill_with_seg_state(
                        G.permute(0, 2, 1, 3, 4), smode, sc, bmask_pre, snap_to_exact_unsigned_perm
                    )
                    U_sw = U_sw.permute(0, 2, 1, 3, 4)
                    bk_eff = torch.einsum("btwij,btwi->btwj", U_sw, k_swap)
                    bq_eff = torch.einsum("btwij,btwi->btwj", U_sw, q_swap)
                    y_swap, S_swap = _delta_wy_prefill_with_state(
                        bk_eff, v_all[:, :, :S_w], bq_eff, alpha_w, beta_all[:, :, :S_w], "fp32", chunk_size=16
                    )
                    S_std = None
                    if blk.n_std_heads > 0:
                        q_c, k_c, v_c = blk.qkv(h_c).chunk(3, dim=-1)
                        q_s = F.normalize(q_c.view(B, pre_len, blk.n_heads, blk.d_head)[:, :, S_w:], dim=-1)
                        k_s = F.normalize(k_c.view(B, pre_len, blk.n_heads, blk.d_head)[:, :, S_w:], dim=-1)
                        v_s = v_c.view(B, pre_len, blk.n_heads, blk.d_head)[:, :, S_w:]
                        assert alpha_s_raw is not None
                        alpha_s = alpha_s_raw.clamp(max=float(wcfg.std_alpha_max)) if wcfg.std_alpha_max is not None else alpha_s_raw
                        y_std, S_std = _delta_wy_prefill_with_state(
                            k_s, v_s, q_s, alpha_s, beta_all[:, :, S_w:], "fp32", chunk_size=16
                        )
                        y = torch.cat([y_swap, y_std], dim=2).reshape(B, pre_len, blk.d_model)
                    else:
                        y = y_swap.reshape(B, pre_len, blk.d_model)
                    states[li] = ((ub_sw, ps_sw, ls_sw), S_swap, cbuf, S_std)
                    x_w = x_w + blk.out_proj(y, precision_override="fp32")
                    x_w = x_w + _eval_mlp(blk.mlp, blk.norm2(x_w))
                    x = x_w.to(x_dt)

                x = _apply_path_a_hooks(li, x)

        # 2. Fixed-shape (B, 1) recurrent/KV decode step
        def _step_one(tok_ids_list: list[int], t: int) -> torch.Tensor:
            tok_ids_b = torch.tensor(tok_ids_list, dtype=torch.long, device=dev)
            x_t = bm.base_emb(tok_ids_b).unsqueeze(1).to(x_dt)
            for li in range(cfg.n_layers):
                blk = bm.enc_blocks[li]
                btype = bm.enc_block_types[li]
                if btype == "attn":
                    assert isinstance(blk, V3CausalAttentionBlock)
                    h = blk.norm1(x_t.float()).to(x_t.dtype)
                    q, k, v = blk.qkv(h).chunk(3, dim=-1)
                    q = q.view(B, 1, blk.n_heads, blk.d_head).transpose(1, 2)
                    k = k.view(B, 1, blk.n_heads, blk.d_head).transpose(1, 2)
                    v = v.view(B, 1, blk.n_heads, blk.d_head).transpose(1, 2)
                    if blk.pos_encoding in ("rope", "rope_sliding"):
                        q = apply_rope(q, base=blk.rope_base, offset=t)
                        k = apply_rope(k, base=blk.rope_base, offset=t)
                    if states[li] is None:
                        k_buf, v_buf = k, v
                    else:
                        k_buf = torch.cat([states[li][0], k], dim=2)
                        v_buf = torch.cat([states[li][1], v], dim=2)
                        if blk.attn_window is not None and k_buf.shape[2] > blk.attn_window:
                            k_buf = k_buf[:, :, -blk.attn_window :]
                            v_buf = v_buf[:, :, -blk.attn_window :]
                    states[li] = (k_buf, v_buf)
                    y = F.scaled_dot_product_attention(q, k_buf, v_buf, is_causal=False)
                    y = y.to(x_t.dtype).transpose(1, 2).reshape(B, 1, blk.d_model)
                    x_t = x_t + blk.out_proj(y)
                    h2 = blk.norm2(x_t.float()).to(x_t.dtype)
                    x_t = x_t + _eval_mlp(blk.mlp, h2)
                elif btype == "deltanet":
                    assert isinstance(blk, V3DeltaNetBlock)
                    h_f32 = blk.norm1(x_t.float())
                    ks = blk.conv.kernel_size[0]
                    ht = h_f32.transpose(1, 2)
                    if states[li] is None:
                        cbuf = torch.zeros((B, blk.d_model, ks - 1), device=dev, dtype=torch.float32)
                        s_dt = _cast_scan_tensor(x_t, blk.scan_precision, False).dtype
                        S = torch.zeros((B, blk.n_heads, blk.d_head, blk.d_head), device=dev, dtype=s_dt)
                    else:
                        cbuf, S = states[li]
                    cin = torch.cat([cbuf, ht], dim=2)
                    hc_raw = (cin * blk.conv.weight.squeeze(1).unsqueeze(0)).sum(dim=2)
                    if blk.conv.bias is not None:
                        hc_raw = hc_raw + blk.conv.bias.unsqueeze(0)
                    h_c = F.silu(hc_raw).unsqueeze(1)
                    cbuf_new = cin[:, :, 1:] if ks > 1 else cbuf
                    q, k, v = blk.qkv(h_c.to(x_t.dtype)).chunk(3, dim=-1)
                    q = F.normalize(q.view(B, blk.n_heads, blk.d_head).float(), dim=-1).to(x_t.dtype)
                    k = F.normalize(k.view(B, blk.n_heads, blk.d_head).float(), dim=-1).to(x_t.dtype)
                    v = v.view(B, blk.n_heads, blk.d_head)
                    alpha = apply_alpha_gate(blk.alpha_proj(h_f32).squeeze(1), zone=0.0, mode="none")
                    if blk.std_alpha_max is not None:
                        alpha = alpha.clamp(max=float(blk.std_alpha_max))
                    beta = torch.sigmoid(blk.beta_proj(h_f32).squeeze(1))
                    y_d, S = _delta_single_step(S, k, v, q, alpha, beta, blk.scan_precision)
                    y = y_d.to(x_t.dtype).reshape(B, 1, blk.d_model)
                    states[li] = (cbuf_new, S)
                    x_t = x_t + blk.out_proj(y)
                    h2 = blk.norm2(x_t.float()).to(x_t.dtype)
                    x_t = x_t + _eval_mlp(blk.mlp, h2)
                elif btype == "clock_crt":
                    assert isinstance(blk, WreathV2Layer)
                    wcfg = blk.config
                    smode, sc = blk._resolve_snap(snap_mode_override, snap_chunk)
                    x_w = x_t.float()
                    h = blk.norm1(x_w)
                    C_w = blk.n_wreath_heads
                    D_d = blk.n_dials
                    if states[li] is None:
                        sc_init = int(sc) if (sc is not None and sc > 0) else 0
                        eye2 = torch.eye(2, device=dev, dtype=torch.float32).view(1, 1, 2, 2).expand(B, C_w, 2, 2).clone()
                        dial_states = [(eye2.clone(), eye2.clone(), [-sc_init] * B) for _ in range(D_d)]
                        S_clk_st = torch.zeros((B, C_w, D_d, 2), device=dev, dtype=torch.float32)
                        S_clk_st[..., 0] = 1.0
                        std_state = (
                            (
                                torch.zeros((B, blk.d_model, blk.conv.kernel_size[0] - 1), device=dev, dtype=torch.float32),
                                torch.zeros((B, blk.n_std_heads, blk.d_head, blk.d_head), device=dev, dtype=torch.float32),
                            )
                            if blk.n_std_heads > 0
                            else None
                        )
                    else:
                        dial_states, S_clk_st, std_state = states[li]

                    th = wcfg.max_clk_angle * torch.tanh(blk.w_clk_th(h * float(wcfg.wreath_gate_scale))).view(B, C_w, D_d)
                    R_clk = rot2d(th)
                    u_d_list = []
                    new_dial_states = []
                    for m_idx, M_val in enumerate(wcfg.clock_moduli):
                        ub_m, ps_m, ls_m = dial_states[m_idx]
                        snap_m = lambda U_in, _M=int(M_val): snap_rot2d_m(U_in, M=_M)
                        U_m, ub_m, ps_m = _group_single_step(
                            R_clk[:, :, m_idx],
                            ub_m,
                            ps_m,
                            ls_m,
                            t,
                            tok_ids_list,
                            snap_mode=smode,
                            snap_c=sc,
                            boundary_set=boundary_set,
                            snap_fn=snap_m,
                        )
                        u_d_list.append(U_m)
                        new_dial_states.append((ub_m, ps_m, ls_m))
                    U_clk_t = torch.stack(u_d_list, dim=2)
                    phi = wcfg.max_clk_angle * torch.tanh(blk.w_clk_phi(h)).view(B, C_w, D_d)
                    c_beta = apply_deadzone_gate(
                        blk.w_clk_beta(h).view(B, C_w, D_d),
                        zone=wcfg.clk_beta_deadzone,
                        active=(wcfg.clk_beta_deadzone > 0.0),
                    )
                    reset_hand = torch.stack([torch.cos(phi), torch.sin(phi)], dim=-1)
                    w_hand = torch.einsum("bwdji,bwdj->bwdi", U_clk_t, reset_hand)
                    S_clk_st = (1.0 - c_beta.unsqueeze(-1)) * S_clk_st + c_beta.unsqueeze(-1) * w_hand
                    cur_hand = F.normalize(torch.einsum("bwdij,bwdj->bwdi", U_clk_t, S_clk_st), dim=-1, eps=1e-6)
                    y_clk = blk.clk_out_proj(cur_hand.reshape(B, 1, C_w, 2 * D_d)).reshape(B, 1, C_w * blk.d_head)
                    new_std_state = None
                    if blk.n_std_heads > 0:
                        assert std_state is not None
                        cbuf, S_std = std_state
                        ks = blk.conv.kernel_size[0]
                        cin = torch.cat([cbuf, h.transpose(1, 2)], dim=2)
                        hc_raw = (cin * blk.conv.weight.squeeze(1).unsqueeze(0)).sum(dim=2)
                        if blk.conv.bias is not None:
                            hc_raw = hc_raw + blk.conv.bias.unsqueeze(0)
                        h_c = F.silu(hc_raw).unsqueeze(1)
                        cbuf_new = cin[:, :, 1:] if ks > 1 else cbuf
                        h_g = h_c if wcfg.use_conv_in_gates else h
                        q_s, k_s, v_s = blk.qkv(h_c).chunk(3, dim=-1)
                        q_s = F.normalize(q_s.view(B, blk.n_std_heads, blk.d_head), dim=-1)
                        k_s = F.normalize(k_s.view(B, blk.n_std_heads, blk.d_head), dim=-1)
                        v_s = v_s.view(B, blk.n_std_heads, blk.d_head)
                        alpha_s = apply_alpha_gate(
                            blk.alpha_proj(h_g).squeeze(1), zone=wcfg.alpha_deadzone, mode=wcfg.alpha_deadzone_mode
                        )
                        if wcfg.std_alpha_max is not None:
                            alpha_s = alpha_s.clamp(max=float(wcfg.std_alpha_max))
                        beta_s = torch.sigmoid(blk.beta_proj(h_g).squeeze(1))
                        y_std, S_std = _delta_single_step(S_std, k_s, v_s, q_s, alpha_s, beta_s, "fp32")
                        y = torch.cat([y_clk, y_std.reshape(B, 1, blk.n_std_heads * blk.d_head)], dim=-1)
                        new_std_state = (cbuf_new, S_std)
                    else:
                        y = y_clk
                    states[li] = (new_dial_states, S_clk_st, new_std_state)
                    x_w = x_w + blk.out_proj(y, precision_override="fp32")
                    x_w = x_w + _eval_mlp(blk.mlp, blk.norm2(x_w))
                    x_t = x_w.to(x_dt)
                else:  # swap_unsigned
                    assert isinstance(blk, WreathV2Layer)
                    wcfg = blk.config
                    smode, sc = blk._resolve_snap(snap_mode_override, snap_chunk)
                    x_w = x_t.float()
                    h = blk.norm1(x_w)
                    S_w = blk.n_wreath_heads
                    d_s = blk.d_swap
                    R_n = blk.n_reflections
                    if states[li] is None:
                        sc_init = int(sc) if (sc is not None and sc > 0) else 0
                        eye_sw = torch.eye(d_s, device=dev, dtype=torch.float32).view(1, 1, d_s, d_s).expand(B, S_w, d_s, d_s).clone()
                        sw_grp = (eye_sw.clone(), eye_sw.clone(), [-sc_init] * B)
                        S_swap = torch.zeros((B, S_w, blk.d_head, d_s), device=dev, dtype=torch.float32)
                        cbuf = (
                            torch.zeros((B, blk.d_model, blk.conv.kernel_size[0] - 1), device=dev, dtype=torch.float32)
                            if blk._need_conv
                            else None
                        )
                        S_std = (
                            torch.zeros((B, blk.n_std_heads, blk.d_head, blk.d_head), device=dev, dtype=torch.float32)
                            if blk.n_std_heads > 0
                            else None
                        )
                    else:
                        sw_grp, S_swap, cbuf, S_std = states[li]
                    if blk._need_conv:
                        assert cbuf is not None
                        ks = blk.conv.kernel_size[0]
                        cin = torch.cat([cbuf, h.transpose(1, 2)], dim=2)
                        hc_raw = (cin * blk.conv.weight.squeeze(1).unsqueeze(0)).sum(dim=2)
                        if blk.conv.bias is not None:
                            hc_raw = hc_raw + blk.conv.bias.unsqueeze(0)
                        h_c = F.silu(hc_raw).unsqueeze(1)
                        cbuf_new = cin[:, :, 1:] if ks > 1 else cbuf
                    else:
                        h_c = h
                        cbuf_new = None
                    h_w = h_c if wcfg.use_conv_in_wreath else h
                    h_g = h_c if wcfg.use_conv_in_gates else h
                    q_u, k_u, v_u = blk.qkv(h_w).chunk(3, dim=-1)
                    q_all = q_u.view(B, blk.n_heads, blk.d_head)
                    k_all = k_u.view(B, blk.n_heads, blk.d_head)
                    v_all = v_u.view(B, blk.n_heads, blk.d_head)
                    if wcfg.wreath_alpha_one:
                        alpha_w = h.new_ones((B, S_w))
                        alpha_s_raw = (
                            apply_alpha_gate(blk.alpha_proj(h_g).squeeze(1), zone=wcfg.alpha_deadzone, mode=wcfg.alpha_deadzone_mode)
                            if blk.n_std_heads > 0
                            else None
                        )
                    else:
                        alpha_all = apply_alpha_gate(
                            blk.alpha_proj(h_g).squeeze(1), zone=wcfg.alpha_deadzone, mode=wcfg.alpha_deadzone_mode
                        )
                        alpha_w = alpha_all[:, :S_w]
                        alpha_s_raw = alpha_all[:, S_w:] if blk.n_std_heads > 0 else None
                    beta_all = apply_deadzone_gate(
                        blk.beta_proj(h_g).squeeze(1), zone=wcfg.beta_deadzone, active=(wcfg.beta_deadzone > 0.0)
                    )
                    k_swap = F.normalize(k_all[:, :S_w, :d_s], dim=-1)
                    q_swap = F.normalize(q_all[:, :S_w, :d_s], dim=-1)
                    if wcfg.addr_deadzone > 0.0:
                        k_swap = apply_address_deadzone(k_swap, active=True, hard_snap=wcfg.addr_hard_snap, thresh=wcfg.addr_deadzone)
                        q_swap = apply_address_deadzone(q_swap, active=True, hard_snap=wcfg.addr_hard_snap, thresh=wcfg.addr_deadzone)
                    hk = F.normalize(blk.w_hh_k(h_w).view(B, S_w, R_n, d_s), dim=-1)
                    hb = 2.0 * apply_deadzone_gate(
                        blk.w_hh_b(h_w).view(B, S_w, R_n), zone=wcfg.hb_deadzone, active=(wcfg.hb_deadzone > 0.0)
                    )
                    eye_s = torch.eye(d_s, device=dev, dtype=torch.float32).view(1, 1, d_s, d_s)
                    G_t = eye_s.expand(B, S_w, d_s, d_s)
                    for r in range(R_n):
                        hk_r = hk[..., r, :]
                        hb_r = hb[..., r].unsqueeze(-1).unsqueeze(-1)
                        H_r = eye_s - hb_r * (hk_r.unsqueeze(-1) * hk_r.unsqueeze(-2))
                        G_t = H_r if r == 0 else torch.matmul(H_r, G_t)
                    ub_sw, ps_sw, ls_sw = sw_grp
                    U_sw_t, ub_sw, ps_sw = _group_single_step(
                        G_t,
                        ub_sw,
                        ps_sw,
                        ls_sw,
                        t,
                        tok_ids_list,
                        snap_mode=smode,
                        snap_c=sc,
                        boundary_set=boundary_set,
                        snap_fn=snap_to_exact_unsigned_perm,
                    )
                    bk_eff = torch.einsum("bwij,bwi->bwj", U_sw_t, k_swap)
                    bq_eff = torch.einsum("bwij,bwi->bwj", U_sw_t, q_swap)
                    y_swap, S_swap = _delta_single_step(S_swap, bk_eff, v_all[:, :S_w], bq_eff, alpha_w, beta_all[:, :S_w], "fp32")
                    if blk.n_std_heads > 0:
                        assert S_std is not None and alpha_s_raw is not None
                        q_c, k_c, v_c = blk.qkv(h_c).chunk(3, dim=-1)
                        q_s = F.normalize(q_c.view(B, blk.n_heads, blk.d_head)[:, S_w:], dim=-1)
                        k_s = F.normalize(k_c.view(B, blk.n_heads, blk.d_head)[:, S_w:], dim=-1)
                        v_s = v_c.view(B, blk.n_heads, blk.d_head)[:, S_w:]
                        alpha_s = alpha_s_raw.clamp(max=float(wcfg.std_alpha_max)) if wcfg.std_alpha_max is not None else alpha_s_raw
                        y_std, S_std = _delta_single_step(S_std, k_s, v_s, q_s, alpha_s, beta_all[:, S_w:], "fp32")
                        y = torch.cat([y_swap, y_std], dim=1).reshape(B, 1, blk.d_model)
                    else:
                        y = y_swap.reshape(B, 1, blk.d_model)
                    states[li] = ((ub_sw, ps_sw, ls_sw), S_swap, cbuf_new, S_std)
                    x_w = x_w + blk.out_proj(y, precision_override="fp32")
                    x_w = x_w + _eval_mlp(blk.mlp, blk.norm2(x_w))
                    x_t = x_w.to(x_dt)

                x_t = _apply_path_a_hooks(li, x_t)

            h_f = bm.out_norm(bm.enc_norm_f(x_t.float()))
            return bm.base_head(h_f)[:, 0, :]

        out_toks: list[list[int]] = [[pad_id] * max_new for _ in range(B)]
        gen_idx = [0] * B
        done = [False] * B
        seen_ans = [False] * B
        cur_tok = [p_seqs[b][pre_len] for b in range(B)]
        max_total_steps = (max_p - pre_len) + max_new
        for offset in range(max_total_steps):
            if all(done):
                break
            t = pre_len + offset
            logits = _step_one(cur_tok, t)
            if temperature <= 0.0:
                nxt = logits.argmax(dim=-1).tolist()
            else:
                probs = F.softmax(logits.float() / float(temperature), dim=-1)
                if gen is not None and probs.device.type == "mps":
                    nxt_t = torch.multinomial(probs.cpu(), num_samples=1, generator=gen).squeeze(-1)
                else:
                    nxt_t = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
                nxt = nxt_t.tolist()
            for b in range(B):
                if done[b]:
                    cur_tok[b] = pad_id
                elif t + 1 < p_lens[b]:
                    cur_tok[b] = p_seqs[b][t + 1]
                else:
                    tv = int(nxt[b])
                    gi = gen_idx[b]
                    if gi < max_new:
                        out_toks[b][gi] = tv
                        gen_idx[b] = gi + 1
                    if tv == cfg.ans_start_id:
                        seen_ans[b] = True
                    if (
                        tv == cfg.eos_token_id
                        or (seen_ans[b] and tv == cfg.ans_end_id)
                        or gen_idx[b] >= max_new
                        or (t + 1) >= max_seq
                    ):
                        done[b] = True
                        cur_tok[b] = pad_id
                    else:
                        cur_tok[b] = tv

        pairs = [tokenizer.decode_think_and_ans(row, None, zone_split=None) for row in out_toks]
        if was_train:
            self.train()
        return pairs


# =====================================================================
# 6. Component C: Verified Wake-Sleep Continual Memory Engine
# =====================================================================

def _format_aligned_resp(think: str, ans: str) -> str:
    """Formats AR response matching Philosopher v3 training boundary (`' <think> ... </think> <ans> ... </ans>'`)."""
    return f" <think> {think.strip()} </think> <ans> {ans.strip()} </ans>"


def _masked_nll_loss(token_logprobs: torch.Tensor, resp_mask: torch.Tensor) -> torch.Tensor:
    """Mean masked negative log-likelihood over valid response tokens."""
    T = token_logprobs.shape[1]
    m = resp_mask[:, :T].to(token_logprobs.dtype)
    return -(token_logprobs * m).sum() / m.sum().clamp(min=1.0)


def _bounded_schulman_reverse_kl(
    cur_lp: torch.Tensor,
    ref_lp: torch.Tensor,
    mask: torch.Tensor,
    *,
    max_delta: float = 3.0,
) -> torch.Tensor:
    """Numerically bounded Schulman reverse-KL ``E[exp(-d) + d - 1]`` where ``d = clamp(cur - ref)``."""
    delta = (cur_lp - ref_lp).clamp(min=-float(max_delta), max=float(max_delta))
    kl_tok = torch.exp(-delta) + delta - 1.0
    m = mask.to(kl_tok.dtype)
    return (kl_tok * m).sum() / m.sum().clamp(min=1.0)


def check_o3_and_verifier_gate(
    prompt: str,
    think: str,
    ans: str,
    *,
    known_gold: str | None = None,
    user_verified: bool = False,
    o3_enabled: bool = True,
    max_induce_depth: int = 4,
) -> dict[str, Any]:
    """3-Tier Wake Gate preventing self-poisoning and contradictory writes.

    Tier 1 (O3 Prompt-Only Ontological Consistency):
      Rejects any interaction where visible ``induce:`` demos are functionally contradictory,
      where a prompt assertion conflicts with the trace state, or where ``ans`` abstains.
    Tier 2 (Deterministic Verifier):
      For ``induce:`` / ``py:`` / ``story:``, runs strict ``verify_trace(..., mode='process_strict')``.
    Tier 3 (Explicit User Correction for Open Facts / Knowledge):
      For ``fact:`` / ``reason:`` / open user facts, requires either exact gold match via
      ``verify_trace`` OR explicit ``user_verified=True`` with non-empty non-contradictory trace.
    """
    p = prompt.strip()
    th = think.strip()
    an = ans.strip()

    # Tier 1: O3 ontological contradiction & consistency gate
    if o3_enabled:
        if an.upper() in ABSTAIN_TOKENS:
            return {"accepted": False, "reason": "o3_abstain_rejected", "o3_ok": False}
        sym = extract_symbolic_axiom_features(p, th, an)
        # sym = [induce_func_conflict, has_assert, pred_assert_conflict, sc_violation, oor_frac, unseen_ratio]
        if sym[0] > 0.5:
            return {"accepted": False, "reason": "o3_induce_contradiction", "o3_ok": False}
        if sym[2] > 0.5:
            return {"accepted": False, "reason": "o3_assert_contradiction", "o3_ok": False}
        if p.startswith(("induce:", "py:", "story:")):
            sc_ok, sc_score = verify_prompt_only_self_consistency(p, th, an, max_induce_depth=max_induce_depth)
            if not sc_ok or sc_score < 0.85:
                return {"accepted": False, "reason": "o3_self_consistency_fail", "o3_ok": False}

    # Tier 2: Deterministic symbolic verifier for formal reasoning domains
    if p.startswith(("induce:", "py:", "story:")):
        vr = verify_trace(
            p,
            th,
            an,
            known_gold=known_gold,
            mode="process_strict",
            max_induce_depth=max_induce_depth,
        )
        # Zero-oracle 4-op induce: support — when known_gold is omitted and the <=3-op
        # fallback solver cannot synthesize gold_ans (""), vr.proc_ok has ALREADY
        # deterministically verified syntax, ALL demos, ALL intermediate steps, and
        # exact think->ans alignment!
        if vr.accepted or (
            p.startswith("induce:")
            and known_gold is None
            and vr.gold_ans == ""
            and vr.proc_ok
            and not vr.abstained
        ):
            return {"accepted": True, "reason": "verified_formal", "o3_ok": True}
        return {"accepted": False, "reason": f"verifier_reject:{vr.error_type}", "o3_ok": True}

    # Tier 3: Fact / knowledge / open-domain user correction
    if known_gold is not None:
        vr = verify_trace(p, th, an, known_gold=known_gold, mode="process_strict")
        if vr.accepted:
            return {"accepted": True, "reason": "verified_fact_gold", "o3_ok": True}
        return {"accepted": False, "reason": f"verifier_reject:{vr.error_type}", "o3_ok": True}

    if user_verified and len(an) > 0 and len(th.split()) >= 2:
        # Reject obvious repetition loops or contradiction markers in user-verified claims
        low = (p + " " + th).lower()
        if "contradiction:" in low:
            return {"accepted": False, "reason": "o3_contradiction_marker", "o3_ok": False}
        return {"accepted": True, "reason": "user_verified_fact", "o3_ok": True}

    return {"accepted": False, "reason": "unverified_interaction", "o3_ok": True}


class WakeSleepMemoryEngine:
    """Interactive & benchmarkable Wake-Sleep Continual Memory Engine for Philosopher v3.5.

    Public Session API:
      - ``generate_with_memory(prompts, ...)``
      - ``learn_from_interaction(interactions, ...)``
      - ``sleep_consolidate(core_replay_records, val_exam_items, ...)``
      - ``save_memory_state(path, metadata=...)``
      - ``load_memory_state(path)``
    """

    def __init__(
        self,
        model: PathAContinualMoEModel,
        tokenizer: PhilosopherV2Tokenizer,
        device: str | torch.device,
        *,
        seed: int = 42,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.cfg = model.path_a_cfg
        self.seed = int(seed)
        self.rng = random.Random(self.seed)

        # Persistent privacy-clean episodic buffer (only verified Wake records!)
        self.episodic_buffer: list[dict[str, Any]] = []
        self.session_history: list[dict[str, Any]] = []
        self._base_fingerprint = compute_base_weight_fingerprint(self.model.base_model)

        # Optimizer for slow Path A projections + PlasticMoELoRA weights (Titans fast weights use exact Titans momentum!)
        slow_and_plastic = self.model.memory_parameters(include_titans_fast=False)
        self.optimizer: torch.optim.Optimizer | None = (
            torch.optim.AdamW(slow_and_plastic, lr=self.cfg.wake_lr, weight_decay=1e-2)
            if slow_and_plastic
            else None
        )

    def _sync_device(self) -> None:
        if self.device.type == "mps" and torch.backends.mps.is_available():
            torch.mps.synchronize()
        elif self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()

    def _clear_cache(self) -> None:
        if self.device.type == "mps" and torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def verify_zero_base_drift(self) -> dict[str, Any]:
        return verify_base_weight_drift(self.model.base_model, self._base_fingerprint)

    @torch.no_grad()
    def generate_with_memory(
        self,
        prompts: Sequence[str],
        *,
        max_think_tokens: int = 28,
        max_ans_tokens: int = 16,
        batch_size: int = 8,
        temperature: float = 0.0,
        use_memory: bool = True,
        use_zero_drop: bool | None = None,
        seed: int | None = None,
    ) -> list[dict[str, Any]]:
        """Generates responses with persistent Path A memory + zero-drop MoE + O3 consistency check."""
        if not prompts:
            return []
        self.model.eval()
        n_total = len(prompts)
        results: list[dict[str, Any] | None] = [None] * n_total
        bs = max(1, int(batch_size))
        # Sort by encoded prompt length so parallel prefill covers ~95% of every batch (bit-exact, 2-3x faster!)
        indexed = sorted(
            enumerate(prompts),
            key=lambda kv: len(self.tokenizer.encode(kv[1], add_bos=True, add_eos=False)),
        )
        self._sync_device()
        t0 = time.perf_counter()

        for st in range(0, n_total, bs):
            chunk_idx = indexed[st : st + bs]
            chunk = [p_str for _, p_str in chunk_idx]
            pairs = self.model.greedy_decode_cached(
                self.tokenizer,
                chunk,
                self.device,
                max_think_tokens=max_think_tokens,
                max_ans_tokens=max_ans_tokens,
                use_memory=use_memory,
                use_zero_drop=use_zero_drop,
                temperature=temperature,
                seed=(seed + st) if seed is not None else None,
            )
            t_gates = [b.last_gate_mean for b in self.model.titans_blocks.values()]
            p_gates = [b.last_gate_mean for b in self.model.plastic_blocks.values()]
            mean_gate = (
                sum(t_gates + p_gates) / float(len(t_gates) + len(p_gates))
                if (t_gates or p_gates)
                else 0.0
            )
            for (orig_i, p_str), (th_s, an_s) in zip(chunk_idx, pairs):
                sym = extract_symbolic_axiom_features(p_str, th_s, an_s)
                abstained = an_s.strip().upper() in ABSTAIN_TOKENS
                o3_consistent = (sym[0] <= 0.5) and (sym[2] <= 0.5) and (not abstained)
                results[orig_i] = {
                    "prompt": p_str,
                    "think": th_s,
                    "ans": an_s,
                    "abstained": abstained,
                    "o3_consistent": bool(o3_consistent),
                    "memory_gate_mean": round(float(mean_gate), 4),
                }
        self._sync_device()
        ms_per = ((time.perf_counter() - t0) * 1000.0) / max(1, n_total)
        final_res: list[dict[str, Any]] = []
        for r in results:
            assert r is not None
            r["ms_per_prompt"] = round(ms_per, 3)
            final_res.append(r)
        return final_res

    def _sanitize_record(self, rec: dict[str, Any], session_slot: int | None) -> dict[str, Any]:
        th = str(rec.get("think", "")).strip()
        an = str(rec.get("ans", "")).strip()
        return {
            "prompt": str(rec["prompt"]).strip(),
            "think": th,
            "ans": an,
            "resp_text": _format_aligned_resp(th, an),
            "domain": str(rec.get("domain", "fact")),
            "session_slot": int(session_slot) if session_slot is not None else int(rec.get("session_slot", 0)),
        }

    def _compute_memory_auxiliary_losses(
        self,
        *,
        is_episodic: bool,
        target_slot: int | None,
        collect_titans_assoc: bool = True,
    ) -> tuple[torch.Tensor, dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]]:
        """Computes gate calibration, slot routing, O-LoRA orthogonality & Titans associative surprise."""
        dev = self.device
        aux_loss = torch.zeros((), device=dev, dtype=torch.float32)
        aux = self.model._last_memory_aux
        packed_mask: torch.Tensor | None = aux.get("packed_mask")

        # 1. Plastic MoE + Orthogonal LoRA auxiliary regularization
        plastic_aux: dict[int, dict[str, torch.Tensor]] = aux.get("plastic", {})
        if plastic_aux:
            if self.cfg.plastic_ortho_weight > 0.0:
                aux_loss = aux_loss + self.cfg.plastic_ortho_weight * self.model.total_orthogonality_loss()

            for l_idx, p_d in plastic_aux.items():
                g_act = p_d["g_act"].squeeze(-1)  # [B, T]
                m_f = packed_mask.float() if packed_mask is not None else torch.ones_like(g_act)
                denom = m_f.sum().clamp(min=1.0)
                if not is_episodic:
                    # Margin-hinge gate suppression (zero grad once g <= 0.05!) + direct delta core anchoring
                    if self.cfg.wake_gate_reg_weight > 0.0:
                        g_hinge = F.relu(g_act - 0.05).pow(2)
                        aux_loss = aux_loss + (self.cfg.wake_gate_reg_weight / len(plastic_aux)) * ((g_hinge * m_f).sum() / denom)
                    if self.cfg.wake_core_anchor_weight > 0.0:
                        d_sq = p_d["delta_f32"].pow(2).mean(dim=-1)
                        aux_loss = aux_loss + (self.cfg.wake_core_anchor_weight / len(plastic_aux)) * ((d_sq * m_f).sum() / denom)

                if is_episodic and target_slot is not None and self.cfg.wake_router_slot_weight > 0.0:
                    s_idx = int(target_slot) % self.cfg.plastic_n_lora_slots
                    e_idx = int(target_slot) % self.cfg.plastic_n_experts
                    s_log = p_d["slot_logits"]  # [B, T, S]
                    e_log = p_d["exp_logits"]   # [B, T, E_p]
                    tgt_s = torch.full(s_log.shape[:-1], s_idx, dtype=torch.long, device=dev)
                    tgt_e = torch.full(e_log.shape[:-1], e_idx, dtype=torch.long, device=dev)
                    ce_s = (F.cross_entropy(s_log.reshape(-1, s_log.shape[-1]), tgt_s.reshape(-1), reduction="none").view_as(m_f) * m_f).sum() / denom
                    ce_e = (F.cross_entropy(e_log.reshape(-1, e_log.shape[-1]), tgt_e.reshape(-1), reduction="none").view_as(m_f) * m_f).sum() / denom
                    aux_loss = aux_loss + (self.cfg.wake_router_slot_weight / len(plastic_aux)) * (0.5 * ce_s + 0.5 * ce_e)

        # 2. Titans relevance gate calibration + associative Huber surprise
        titans_aux: dict[int, dict[str, torch.Tensor]] = aux.get("titans", {})
        titans_assoc_map: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        if titans_aux:
            for l_idx, t_d in titans_aux.items():
                t_blk = self.model.titans_blocks[str(l_idx)]
                assert isinstance(t_blk, TitansMemoryBlock)
                g_rel = t_d["g_rel"].squeeze(-1)
                m_f = packed_mask.float() if packed_mask is not None else torch.ones_like(g_rel)
                denom = m_f.sum().clamp(min=1.0)
                if not is_episodic:
                    if self.cfg.wake_gate_reg_weight > 0.0:
                        g_hinge_t = F.relu(g_rel - 0.05).pow(2)
                        aux_loss = aux_loss + (0.5 * self.cfg.wake_gate_reg_weight / len(titans_aux)) * ((g_hinge_t * m_f).sum() / denom)
                    if self.cfg.wake_core_anchor_weight > 0.0:
                        d_sq = t_d["delta_f32"].pow(2).mean(dim=-1)
                        aux_loss = aux_loss + (self.cfg.wake_core_anchor_weight / len(titans_aux)) * ((d_sq * m_f).sum() / denom)
                if is_episodic and collect_titans_assoc:
                    l_assoc, th_t, et_t, al_t, g_meta = t_blk.compute_associative_loss(t_d["h"], pad_mask=packed_mask)
                    titans_assoc_map[l_idx] = (l_assoc, th_t, et_t, al_t)
                    if self.cfg.titans_assoc_weight > 0.0:
                        aux_loss = aux_loss + (self.cfg.titans_assoc_weight / len(titans_aux)) * l_assoc + (0.01 / len(titans_aux)) * g_meta

        return aux_loss, titans_assoc_map

    def _run_plastic_update_step(
        self,
        ep_records: Sequence[dict[str, Any]],
        *,
        core_records: Sequence[dict[str, Any]] | None = None,
        active_slot: int | None = None,
        lr: float | None = None,
        kl_beta: float = 0.0,
        protect_old_slots: bool = True,
        titans_lr_scale: float = 1.0,
    ) -> dict[str, float]:
        """Single MPS-safe vectorized Wake or Sleep optimization step over Path A parameters ONLY."""
        if not ep_records and not core_records:
            return {"task_loss": 0.0, "aux_loss": 0.0, "kl_loss": 0.0}

        self.model.train()
        # Keep frozen base modules in eval mode (no router noise, exact deterministic base features!)
        if self.cfg.freeze_base:
            self.model.base_model.eval()

        eff_lr = float(lr if lr is not None else self.cfg.wake_lr)
        if self.optimizer is not None:
            for pg in self.optimizer.param_groups:
                pg["lr"] = eff_lr
            self.optimizer.zero_grad(set_to_none=True)

        # Clear Titans fast-weight grads cleanly
        for t_blk in self.model.titans_blocks.values():
            assert isinstance(t_blk, TitansMemoryBlock)
            for fw in t_blk.fast_weight_params():
                fw.grad = None

        total_task = 0.0
        total_aux = 0.0
        total_kl = 0.0
        titans_meta: dict[int, tuple[float, float, float, float]] = {}

        # A. Episodic learning pass
        if ep_records:
            batch_ep = collate_prompt_resp_batch(ep_records, self.tokenizer, self.model.base_model, self.device)
            lp_ep = self.model.compute_logprobs(
                batch_ep["prompt_ids"],
                batch_ep["resp_ids"],
                prompt_mask=batch_ep["prompt_mask"],
                resp_mask=batch_ep["resp_mask"],
                use_memory=True,
                use_zero_drop=self.cfg.enable_zero_drop_moe,
                collect_memory_aux=True,
            )
            loss_ep = _masked_nll_loss(lp_ep.token_logprobs, batch_ep["resp_mask"])
            aux_ep, assoc_map = self._compute_memory_auxiliary_losses(
                is_episodic=True, target_slot=active_slot, collect_titans_assoc=True
            )
            (loss_ep + aux_ep).backward()
            total_task += float(loss_ep.detach().item())
            total_aux += float(aux_ep.detach().item())

            for l_idx, (l_a, th_t, et_t, al_t) in assoc_map.items():
                titans_meta[l_idx] = (
                    float(l_a.detach().item()),
                    float(th_t.detach().item()),
                    float(et_t.detach().item()),
                    float(al_t.detach().item()),
                )

            # Update persistent prompt-mean slot prototypes (detached)
            if active_slot is not None:
                p_aux = self.model._last_memory_aux.get("plastic", {})
                pm = self.model._last_memory_aux.get("packed_mask")
                p_lens_ep = self.model._last_memory_aux.get("prompt_lens")
                if pm is not None and p_lens_ep is not None:
                    pr_mask = torch.zeros_like(pm)
                    for bi, pl_i in enumerate(p_lens_ep):
                        pr_mask[bi, : min(pl_i, pm.shape[1])] = True
                    pm_proto = pr_mask & pm
                else:
                    pm_proto = pm
                for l_idx, p_d in p_aux.items():
                    p_blk = self.model.plastic_blocks[str(l_idx)]
                    assert isinstance(p_blk, PlasticMoELoRAMemory)
                    p_blk.update_slot_prototype_(active_slot, p_d["h"], pad_mask=pm_proto)

        # B. Core anchor / Sleep replay pass (prevents forgetting & calibrates plastic gate!)
        if core_records:
            batch_c = collate_prompt_resp_batch(core_records, self.tokenizer, self.model.base_model, self.device)
            ref_lp_c: torch.Tensor | None = None
            if kl_beta > 0.0:
                with torch.no_grad():
                    ref_out = self.model.compute_logprobs(
                        batch_c["prompt_ids"],
                        batch_c["resp_ids"],
                        prompt_mask=batch_c["prompt_mask"],
                        resp_mask=batch_c["resp_mask"],
                        use_memory=False,
                        use_zero_drop=self.cfg.enable_zero_drop_moe,
                        collect_memory_aux=False,
                    )
                    ref_lp_c = ref_out.token_logprobs.detach()

            lp_c = self.model.compute_logprobs(
                batch_c["prompt_ids"],
                batch_c["resp_ids"],
                prompt_mask=batch_c["prompt_mask"],
                resp_mask=batch_c["resp_mask"],
                use_memory=True,
                use_zero_drop=self.cfg.enable_zero_drop_moe,
                collect_memory_aux=True,
            )
            aux_c, _ = self._compute_memory_auxiliary_losses(
                is_episodic=False, target_slot=None, collect_titans_assoc=False
            )
            sft_c = _masked_nll_loss(lp_c.token_logprobs, batch_c["resp_mask"])
            loss_c = aux_c + 0.5 * sft_c
            if kl_beta > 0.0 and ref_lp_c is not None:
                kl_c = _bounded_schulman_reverse_kl(
                    lp_c.token_logprobs,
                    ref_lp_c,
                    batch_c["resp_mask"],
                    max_delta=self.cfg.sleep_kl_max_delta,
                )
                loss_c = loss_c + float(kl_beta) * kl_c
                total_kl += float(kl_c.detach().item())
            loss_c.backward()
            total_aux += float(aux_c.detach().item())
            # Update persistent prompt-mean core prototype strictly from fixed_exam-disjoint core_replay
            p_aux_c = self.model._last_memory_aux.get("plastic", {})
            pm_c = self.model._last_memory_aux.get("packed_mask")
            p_lens_c = self.model._last_memory_aux.get("prompt_lens")
            if pm_c is not None and p_lens_c is not None:
                pr_mask_c = torch.zeros_like(pm_c)
                for bi, pl_i in enumerate(p_lens_c):
                    pr_mask_c[bi, : min(pl_i, pm_c.shape[1])] = True
                pm_c_proto = pr_mask_c & pm_c
            else:
                pm_c_proto = pm_c
            for l_idx, p_d in p_aux_c.items():
                p_blk = self.model.plastic_blocks[str(l_idx)]
                assert isinstance(p_blk, PlasticMoELoRAMemory)
                p_blk.update_core_prototype_(p_d["h"], pad_mask=pm_c_proto)

        # Protect consolidated plastic slots during Wake (O-LoRA + Lifelong-MoE subspace isolation)
        if protect_old_slots and active_slot is not None:
            for p_blk in self.model.plastic_blocks.values():
                assert isinstance(p_blk, PlasticMoELoRAMemory)
                p_blk.protect_consolidated_slot_grads_(
                    active_slot, old_scale=self.cfg.plastic_old_slot_grad_scale
                )

        # 1. Exact Titans surprise-gated momentum + adaptive forgetting step on fast weights M_t
        for s_idx, t_blk in self.model.titans_blocks.items():
            assert isinstance(t_blk, TitansMemoryBlock)
            l_idx = int(s_idx)
            fw = t_blk.fast_weight_params()
            grads = (fw[0].grad, fw[1].grad, fw[2].grad)
            s_val, th_v, et_v, al_v = titans_meta.get(
                l_idx,
                (float(t_blk.ema_surprise.item()), self.cfg.titans_max_theta * 0.5, 0.70, self.cfg.titans_alpha_max * 0.1),
            )
            t_blk.apply_titans_momentum_step_(
                grads,
                theta=th_v,
                eta=et_v,
                alpha=al_v,
                surprise_val=s_val,
                lr_scale=titans_lr_scale,
            )
            for p in fw:
                p.grad = None

        # 2. Slow Path A projections & Plastic MoE / LoRA AdamW step
        slow_and_plastic = self.model.memory_parameters(include_titans_fast=False)
        if slow_and_plastic and self.optimizer is not None:
            torch.nn.utils.clip_grad_norm_(slow_and_plastic, self.cfg.grad_clip)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

        self.model._last_memory_aux = {}
        self.model.eval()
        return {
            "task_loss": round(total_task, 5),
            "aux_loss": round(total_aux, 5),
            "kl_loss": round(total_kl, 5),
        }

    def learn_from_interaction(
        self,
        interactions: Sequence[dict[str, Any]],
        *,
        mode: str = "verified_wake",
        session_slot: int | None = None,
        core_anchor_records: Sequence[dict[str, Any]] | None = None,
        n_steps: int | None = None,
        batch_size: int = 8,
        lr: float | None = None,
        mark_consolidated: bool = True,
    ) -> dict[str, Any]:
        """Live Wake continual learning from verified user interactions / corrections.

        Modes:
          - ``"verified_wake"``: enforces 3-tier ``O3`` + deterministic verifier / user-verified gate.
          - ``"unverified_poison"``: control mode (``M5``) that bypasses verification & ``O3`` gating
            to empirically demonstrate why unverified self-training causes collapse!
        """
        if mode not in ("verified_wake", "unverified_poison"):
            raise ValueError(f"Unknown wake mode {mode!r}")

        accepted: list[dict[str, Any]] = []
        rejected_reasons: dict[str, int] = {}
        o3_rejected = 0
        clean_in = 0
        clean_acc = 0
        clean_rej = 0
        poison_in = 0
        poison_acc = 0
        poison_rej = 0

        for it in interactions:
            # Gate decision NEVER reads `is_poison`!
            if mode == "verified_wake":
                gate_res = check_o3_and_verifier_gate(
                    str(it["prompt"]),
                    str(it.get("think", "")),
                    str(it.get("ans", "")),
                    known_gold=it.get("known_gold"),
                    user_verified=bool(it.get("user_verified", False)),
                    o3_enabled=self.cfg.o3_gate_enabled,
                )
                is_acc = bool(gate_res["accepted"])
                if not is_acc:
                    r_key = str(gate_res["reason"])
                    rejected_reasons[r_key] = rejected_reasons.get(r_key, 0) + 1
                    if not gate_res["o3_ok"]:
                        o3_rejected += 1
            else:
                is_acc = True

            # Post-decision audit accounting ONLY (strictly separates clean vs poison outcomes!)
            is_pois = bool(it.get("is_poison", False))
            if is_pois:
                poison_in += 1
                if is_acc:
                    poison_acc += 1
                else:
                    poison_rej += 1
            else:
                clean_in += 1
                if is_acc:
                    clean_acc += 1
                else:
                    clean_rej += 1

            if is_acc:
                accepted.append(self._sanitize_record(it, session_slot))

        if not accepted:
            return {
                "mode": mode,
                "input_count": len(interactions),
                "accepted_count": 0,
                "rejected_count": len(interactions),
                "clean_input_count": clean_in,
                "clean_accepted_count": clean_acc,
                "clean_rejected_count": clean_rej,
                "poison_input_count": poison_in,
                "poison_accepted_count": poison_acc,
                "poison_rejected_count": poison_rej,
                "o3_rejected_count": o3_rejected,
                "rejected_reasons": rejected_reasons,
                "steps_run": 0,
                "mean_task_loss": 0.0,
                "episodic_buffer_size": len(self.episodic_buffer),
            }

        # Append accepted records to persistent privacy-clean episodic buffer (bounded FIFO)
        self.episodic_buffer.extend(accepted)
        if len(self.episodic_buffer) > self.cfg.max_episodic_buffer:
            self.episodic_buffer = self.episodic_buffer[-self.cfg.max_episodic_buffer :]

        steps = max(1, int(n_steps if n_steps is not None else self.cfg.wake_steps_per_batch))
        bs = max(1, min(int(batch_size), len(accepted)))
        core_pool = (
            [self._sanitize_record(r, None) for r in core_anchor_records]
            if core_anchor_records
            else []
        )

        losses: list[float] = []
        aux_losses: list[float] = []
        ema_loss: float | None = None
        early_stopped = False
        for step_i in range(steps):
            ep_batch = [accepted[(step_i * bs + j) % len(accepted)] for j in range(bs)]
            if len(accepted) > bs:
                ep_batch = self.rng.sample(accepted, k=bs)
            # Run core anchor on step 0 and every 2nd step (preserves fixed_exam_v1 L1-L3 & 16-op stability!)
            core_batch = (
                self.rng.sample(core_pool, k=min(4, len(core_pool)))
                if (core_pool and (step_i == 0 or step_i % 2 == 0))
                else None
            )
            st = self._run_plastic_update_step(
                ep_batch,
                core_records=core_batch,
                active_slot=session_slot,
                lr=lr,
                kl_beta=(self.cfg.wake_core_kl_beta if core_batch is not None else 0.0),
                protect_old_slots=True,
                titans_lr_scale=1.0,
            )
            losses.append(st["task_loss"])
            aux_losses.append(st["aux_loss"])
            ema_loss = st["task_loss"] if ema_loss is None else (0.65 * ema_loss + 0.35 * st["task_loss"])
            # Surprise-gated early stop: halt Wake once surprise converges below floor (prevents low-surprise overfitting!)
            if (
                mode == "verified_wake"
                and self.cfg.wake_surprise_floor > 0.0
                and (step_i + 1) >= self.cfg.wake_min_steps
                and ema_loss < self.cfg.wake_surprise_floor
            ):
                early_stopped = True
                break

        if mark_consolidated and session_slot is not None:
            for p_blk in self.model.plastic_blocks.values():
                assert isinstance(p_blk, PlasticMoELoRAMemory)
                p_blk.mark_slot_consolidated_(session_slot)

        self._clear_cache()
        summary = {
            "mode": mode,
            "session_slot": session_slot,
            "input_count": len(interactions),
            "accepted_count": len(accepted),
            "rejected_count": len(interactions) - len(accepted),
            "clean_input_count": clean_in,
            "clean_accepted_count": clean_acc,
            "clean_rejected_count": clean_rej,
            "poison_input_count": poison_in,
            "poison_accepted_count": poison_acc,
            "poison_rejected_count": poison_rej,
            "o3_rejected_count": o3_rejected,
            "rejected_reasons": rejected_reasons,
            "steps_run": len(losses),
            "early_stopped_surprise_floor": bool(early_stopped),
            "first_task_loss": round(losses[0], 5),
            "final_task_loss": round(losses[-1], 5),
            "mean_task_loss": round(sum(losses) / len(losses), 5),
            "mean_aux_loss": round(sum(aux_losses) / len(aux_losses), 5),
            "episodic_buffer_size": len(self.episodic_buffer),
        }
        self.session_history.append(summary)
        return summary

    @torch.no_grad()
    def _evaluate_val_exact(
        self,
        val_items: Sequence[dict[str, Any]],
        *,
        batch_size: int = 8,
        max_think_tokens: int = 28,
        max_ans_tokens: int = 16,
    ) -> float:
        if not val_items:
            return 0.0
        outs = self.generate_with_memory(
            [it["prompt"] for it in val_items],
            batch_size=batch_size,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
            use_memory=True,
            use_zero_drop=self.cfg.enable_zero_drop_moe,
        )
        ok = 0
        for it, res in zip(val_items, outs):
            vr = verify_trace(
                it["prompt"],
                res["think"],
                res["ans"],
                known_gold=it.get("ans"),
                mode="process_strict",
            )
            ok += int(vr.ans_ok)
        return round(100.0 * ok / max(1, len(val_items)), 2)

    def sleep_consolidate(
        self,
        core_replay_records: Sequence[dict[str, Any]],
        val_exam_items: Sequence[dict[str, Any]] = (),
        *,
        steps: int = 16,
        batch_size: int = 8,
        eval_batch_size: int | None = None,
        lr: float | None = None,
        kl_beta: float | None = None,
        max_think_tokens: int = 28,
        max_ans_tokens: int = 16,
    ) -> dict[str, Any]:
        """Offline Sleep Consolidation: 50% core replay + 50% accumulated episodic buffer + reverse-KL + rollback."""
        if not self.episodic_buffer:
            return {"ran": False, "reason": "empty_episodic_buffer", "rolled_back": False}

        val_bs = max(1, int(eval_batch_size if eval_batch_size is not None else max(batch_size, 24)))
        # 1. Snapshot lightweight Path A memory state before Sleep for automatic val_exam_v2 rollback!
        pre_mem_sd = self.model.memory_state_dict()
        pre_val_pct = (
            self._evaluate_val_exact(
                val_exam_items,
                batch_size=val_bs,
                max_think_tokens=max_think_tokens,
                max_ans_tokens=max_ans_tokens,
            )
            if val_exam_items
            else None
        )

        core_clean = [self._sanitize_record(r, None) for r in core_replay_records]
        eff_lr = float(lr if lr is not None else self.cfg.sleep_lr)
        eff_kl = float(kl_beta if kl_beta is not None else self.cfg.sleep_kl_beta)

        # Group episodic buffer by session_slot for balanced multi-session replay (prevents S4 drowning S1!)
        by_slot: dict[int, list[dict[str, Any]]] = {}
        for rec in self.episodic_buffer:
            sl = int(rec.get("session_slot", 0))
            by_slot.setdefault(sl, []).append(rec)
        slot_keys = sorted(by_slot.keys())

        ep_bs = max(1, int(round(batch_size * (1.0 - self.cfg.sleep_replay_ratio))))
        core_bs = max(1, int(batch_size) - ep_bs) if core_clean else 0

        task_losses: list[float] = []
        kl_losses: list[float] = []

        for step_i in range(max(1, int(steps))):
            # Sample balanced across ALL remembered sessions S1..S_k with per-slot gradient isolation!
            sl = slot_keys[step_i % len(slot_keys)]
            pool_sl = by_slot[sl]
            ep_batch = (
                self.rng.sample(pool_sl, k=min(ep_bs, len(pool_sl)))
                if len(pool_sl) >= ep_bs
                else [self.rng.choice(pool_sl) for _ in range(ep_bs)]
            )
            core_batch = (
                self.rng.sample(core_clean, k=min(core_bs, len(core_clean)))
                if (core_clean and core_bs > 0)
                else None
            )
            st = self._run_plastic_update_step(
                ep_batch,
                core_records=core_batch,
                active_slot=sl,
                lr=eff_lr,
                kl_beta=eff_kl,
                protect_old_slots=True,  # Isolate slot sl during Sleep so core replay never erodes un-replayed slots!
                titans_lr_scale=0.25,
            )
            task_losses.append(st["task_loss"])
            kl_losses.append(st["kl_loss"])

        # Consolidate Titans fast weights gently into anchor M_0 and reset transient momentum S_t -> 0
        for t_blk in self.model.titans_blocks.values():
            assert isinstance(t_blk, TitansMemoryBlock)
            t_blk.reanchor_m0_(blend=0.30)
            t_blk.decay_momentum_(0.0)

        self._clear_cache()

        # 2. Automatic val_exam_v2 regression rollback gate (NEVER uses fixed_exam_v1!)
        post_val_pct = (
            self._evaluate_val_exact(
                val_exam_items,
                batch_size=val_bs,
                max_think_tokens=max_think_tokens,
                max_ans_tokens=max_ans_tokens,
            )
            if val_exam_items
            else None
        )
        rolled_back = False
        if (
            pre_val_pct is not None
            and post_val_pct is not None
            and (post_val_pct < pre_val_pct - self.cfg.sleep_rollback_tolerance_pp)
        ):
            self.model.load_memory_state_dict_(pre_mem_sd)
            rolled_back = True

        return {
            "ran": True,
            "steps": int(steps),
            "episodic_slots_replayed": slot_keys,
            "episodic_buffer_size": len(self.episodic_buffer),
            "mean_task_loss": round(sum(task_losses) / max(1, len(task_losses)), 5),
            "mean_kl_loss": round(sum(kl_losses) / max(1, len(kl_losses)), 5),
            "pre_val_exact_pct": pre_val_pct,
            "post_val_exact_pct": post_val_pct,
            "rolled_back": rolled_back,
        }

    def save_memory_state(
        self,
        path: str | Path,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Persists ONLY lightweight Path A memory state (``weights_only=True`` safe, ~20-45 MB)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        mem_sd = self.model.memory_state_dict()
        cfg_clean = to_json_primitives(self.cfg.to_dict())
        meta_clean = to_json_primitives(metadata if metadata is not None else {})
        # Privacy-clean episodic summaries (prompt/think/ans strings audited strictly!)
        ep_clean = to_json_primitives(self.episodic_buffer)
        assert_privacy_clean(cfg_clean)
        assert_privacy_clean(meta_clean)
        assert_privacy_clean(ep_clean)

        payload = {
            "format_version": PATH_A_MEMORY_FORMAT_VERSION,
            "memory_state_dict": mem_sd,
            "path_a_config": cfg_clean,
            "base_checkpoint_rel": self.model.base_checkpoint_rel,
            "base_checkpoint_sha256": self.model.base_checkpoint_sha256,
            "base_weight_combined_sha256": self._base_fingerprint["combined_sha256"],
            "episodic_buffer": ep_clean,
            "metadata": meta_clean,
        }
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        torch.save(payload, tmp_path)
        tmp_path.replace(out_path)

        file_mb = round(out_path.stat().st_size / (1024.0 * 1024.0), 2)
        sidecar = {
            "format_version": PATH_A_MEMORY_FORMAT_VERSION,
            "path_a_config": cfg_clean,
            "base_checkpoint_rel": self.model.base_checkpoint_rel,
            "base_checkpoint_sha256": self.model.base_checkpoint_sha256,
            "base_weight_combined_sha256": self._base_fingerprint["combined_sha256"],
            "param_counts": self.model.count_memory_parameters(),
            "memory_state_keys_count": len(mem_sd),
            "episodic_buffer_size": len(ep_clean),
            "file_size_mb": file_mb,
            "metadata": meta_clean,
        }
        save_json_clean(out_path.with_suffix(".json"), sidecar)
        return out_path

    def load_memory_state(
        self,
        path: str | Path,
        *,
        strict_base_hash: bool = True,
    ) -> dict[str, Any]:
        """Restores lightweight Path A memory state safely via ``weights_only=True``."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        if payload.get("format_version") != PATH_A_MEMORY_FORMAT_VERSION:
            raise ValueError(f"Unsupported Path A memory format: {payload.get('format_version')!r}")

        saved_hash = str(payload.get("base_weight_combined_sha256", ""))
        if strict_base_hash and saved_hash and saved_hash != self._base_fingerprint["combined_sha256"]:
            raise ValueError(
                f"Base weight fingerprint mismatch: saved={saved_hash[:16]} vs current={self._base_fingerprint['combined_sha256'][:16]}"
            )

        self.model.load_memory_state_dict_(payload["memory_state_dict"])
        self.episodic_buffer = list(payload.get("episodic_buffer", []))
        return {
            "format_version": payload["format_version"],
            "episodic_buffer_size": len(self.episodic_buffer),
            "metadata": payload.get("metadata", {}),
            "base_weight_hash_verified": (not saved_hash) or (saved_hash == self._base_fingerprint["combined_sha256"]),
        }


# =====================================================================
# 7. Convenience Loader for Interactive Continual-Memory Sessions
# =====================================================================

def load_path_a_session(
    base_checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    *,
    memory_state_path: str | Path | None = None,
    device: str | torch.device = "cpu",
    path_a_cfg: PathAConfig | None = None,
    base_checkpoint_rel: str = "checkpoints_v2/exp9/v3_500m_moe_wreath_latest.pt",
    seed: int = 42,
) -> WakeSleepMemoryEngine:
    """Loads frozen ``v3_500m_moe_wreath`` + tokenizer + optional ``memory_state.pt`` cleanly."""
    tok = PhilosopherV2Tokenizer.load(str(tokenizer_path))
    base_path = Path(base_checkpoint_path)
    base_sha = compute_file_sha256(base_path)
    base_model, base_cfg, _ = load_v3_checkpoint(base_path, map_location=device)

    eff_cfg = path_a_cfg
    if memory_state_path is not None and eff_cfg is None:
        raw_mem = torch.load(Path(memory_state_path), map_location="cpu", weights_only=True)
        if "path_a_config" in raw_mem:
            eff_cfg = PathAConfig.from_dict(raw_mem["path_a_config"])
    if eff_cfg is None:
        eff_cfg = PathAConfig.for_base_config(base_cfg)

    wrapped = PathAContinualMoEModel(
        base_model,
        eff_cfg,
        base_checkpoint_rel=base_checkpoint_rel,
        base_checkpoint_sha256=base_sha,
    )
    engine = WakeSleepMemoryEngine(wrapped, tok, device=device, seed=seed)
    if memory_state_path is not None:
        engine.load_memory_state(memory_state_path, strict_base_hash=True)
    return engine


def verify_path_a_invariants_cpu(
    *,
    smoke_cfg: PhilosopherV3Config | None = None,
    tokenizer: PhilosopherV2Tokenizer | None = None,
    tmp_dir: str | Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Self-contained CPU invariant audit for Path A Continual Memory.

    Verifies:
      1. Step-0 exact logit preservation (`max_abs_logit_diff == 0.0` vs frozen base).
      2. Zero-drop MoE eval (`drop_rate == 0.0` at `bs=16`, exact parity vs `bs=4`).
      3. Cached O(T) decode parity vs uncached `forward()` before & after Wake.
      4. Zero dead Path A memory parameters across 2 Wake steps + exact `0.0` base drift.
      5. `weights_only=True` `memory_state.pt` save/reload exact `0.0` logit parity.
    """
    import tempfile
    from philosopher_v2.scale_500m import build_v3_config

    torch.manual_seed(int(seed))
    tok = tokenizer
    if tok is None:
        tok = PhilosopherV2Tokenizer.from_corpus(
            [
                "fact: What is the port of Project Helix? -> <think> memory recall Project Helix port is 7421 </think> <ans> 7421 </ans>",
                "py: set a= 2 ; set b= 5 ; set c= 1 ; set clk= 4 ; swap a,b -> <think> clk=4 even a=5 b=2 c=1 </think> <ans> 5,2,1,4 </ans>",
            ],
            mode="superbpe_op_atomic",
            vocab_size=512,
        )
    base_cfg = smoke_cfg or build_v3_config(
        "v3_500m_moe_wreath",
        tokenizer=tok,
        smoke=True,
        use_bf16_weights=False,
        precision="fp32",
        gradient_checkpointing=True,
    )
    base_model = PhilosopherV3Model(base_cfg).to("cpu")
    base_model.eval()
    p_cfg = PathAConfig.for_base_config(base_cfg)
    wrapped = PathAContinualMoEModel(base_model, p_cfg, base_checkpoint_rel="smoke_in_memory")
    wrapped.eval()

    # 1. Step-0 exact logit preservation
    x_test = torch.randint(8, min(tok.vocab_size, 128), (4, 24), dtype=torch.long)
    m_test = torch.ones_like(x_test, dtype=torch.bool)
    with torch.no_grad():
        raw_logits = base_model(x_test, attention_mask=m_test).logits
        wrap_nomem = wrapped(x_test, attention_mask=m_test, use_memory=False, use_zero_drop=False).logits
        wrap_mem0 = wrapped(x_test, attention_mask=m_test, use_memory=True, use_zero_drop=False).logits
        step0_vs_raw = float((raw_logits - wrap_mem0).abs().max().item())
        step0_vs_nomem = float((wrap_nomem - wrap_mem0).abs().max().item())

    # 2. Zero-drop MoE eval batch-size invariance (bs=4 vs bs=16!)
    x_16 = torch.randint(8, min(tok.vocab_size, 128), (16, 1), dtype=torch.long)
    m_16 = torch.ones_like(x_16, dtype=torch.bool)
    with torch.no_grad():
        zd_full = wrapped(x_16, attention_mask=m_16, use_memory=True, use_zero_drop=True).logits
        zd_drops = [
            blk.mlp.last_drop_rate
            for blk in base_model.enc_blocks
            if isinstance(blk.mlp, SparseSwiGLUMoE)
        ]
        zd_parts = [
            wrapped(x_16[i : i + 4], attention_mask=m_16[i : i + 4], use_memory=True, use_zero_drop=True).logits
            for i in range(0, 16, 4)
        ]
        zd_bs_diff = float((zd_full - torch.cat(zd_parts, dim=0)).abs().max().item())

    # 3. Wake learning + O3 gate rejection + 4-op induce acceptance + zero Wake MoE drops + zero base drift
    from philosopher_v2.ood_benchmarks import OOD_PARTITION_SEED, _make_disambiguated_induce_item
    from philosopher_v2.process_verifier import PRIMITIVE_KEYS

    rng_4op = random.Random(35099)
    # Construct a deterministic 4-op induce item (disambiguated tier2) to verify zero-oracle 4-op Wake acceptance!
    ops_4 = ("add1", "ev_sw", "sw01", "clk_sh")
    s2_item = _make_disambiguated_induce_item(
        rng_4op, ops_4, level=4, trace_tier="tier2", require_unique=True, seed=OOD_PARTITION_SEED
    )
    s2_item["user_verified"] = True

    engine = WakeSleepMemoryEngine(wrapped, tok, device="cpu", seed=seed)
    pre_mem_snap = {k: v.clone() for k, v in wrapped.memory_state_dict().items()}
    wake_items = [
        {
            "prompt": "fact: What is the port of Project Helix? ->",
            "think": "memory recall Project Helix port is 7421",
            "ans": "7421",
            "user_verified": True,
            "domain": "fact",
        },
        s2_item,
        {
            "prompt": "induce: [1,2,3] -> [3,2,1] ; [1,2,3] -> [2,3,1] ; [4,5,6] ->",
            "think": "rule reverse -> 6,5,4",
            "ans": "6,5,4",
            "user_verified": True,
            "is_poison": True,
            "domain": "induce",
        },
    ]
    core_items = [
        {
            "prompt": "py: set a= 2 ; set b= 5 ; set c= 1 ; set clk= 4 ; swap a,b ->",
            "think": "clk=4 even a=5 b=2 c=1",
            "ans": "5,2,1,4",
            "domain": "py",
        }
    ]
    wake_stats = engine.learn_from_interaction(
        wake_items,
        mode="verified_wake",
        session_slot=0,
        core_anchor_records=core_items,
        n_steps=3,
        batch_size=2,
    )
    wake_moe_drops = [
        blk.mlp.last_drop_rate
        for blk in base_model.enc_blocks
        if isinstance(blk.mlp, SparseSwiGLUMoE)
    ]
    drift = engine.verify_zero_base_drift()
    post_mem_snap = wrapped.memory_state_dict()
    unchanged_trainable: list[str] = []
    trainable_names = {
        f"titans_blocks.{n}" for n, p in wrapped.titans_blocks.named_parameters() if p.requires_grad
    } | {
        f"plastic_blocks.{n}" for n, p in wrapped.plastic_blocks.named_parameters() if p.requires_grad
    }
    for k in sorted(trainable_names):
        diff_k = float((post_mem_snap[k].float() - pre_mem_snap[k].float()).abs().max().item())
        if diff_k == 0.0:
            unchanged_trainable.append(k)

    # 4. Cached vs uncached greedy decode parity after Wake
    probe_prompts = [
        "fact: What is the port of Project Helix? ->",
        "py: set a= 2 ; set b= 5 ; set c= 1 ; set clk= 4 ; swap a,b ->",
    ]
    cached_pairs = wrapped.greedy_decode_cached(tok, probe_prompts, "cpu", max_think_tokens=6, max_ans_tokens=4)
    # Uncached step-by-step greedy via forward()
    uncached_pairs: list[tuple[str, str]] = []
    for pr in probe_prompts:
        ids = tok.encode(pr, add_bos=True, add_eos=False)
        gen_toks: list[int] = []
        seen_ans = False
        for _ in range(6 + 4 + 6):
            inp = torch.tensor([ids], dtype=torch.long)
            with torch.no_grad():
                lg = wrapped(inp, attention_mask=torch.ones_like(inp, dtype=torch.bool), use_memory=True, use_zero_drop=True).logits[0, -1]
            nt = int(lg.argmax().item())
            gen_toks.append(nt)
            if nt == base_cfg.ans_start_id:
                seen_ans = True
            if nt == base_cfg.eos_token_id or (seen_ans and nt == base_cfg.ans_end_id):
                break
            ids.append(nt)
        uncached_pairs.append(tok.decode_think_and_ans(gen_toks, None, zone_split=None))
    cached_parity_ok = cached_pairs == uncached_pairs

    # 5. weights_only=True save / reload exact 0.0 parity
    with tempfile.TemporaryDirectory(dir=str(tmp_dir) if tmp_dir else None) as td:
        mpath = Path(td) / "memory_state.pt"
        engine.save_memory_state(mpath, metadata={"audit": "cpu_invariants"})
        with torch.no_grad():
            logits_before = wrapped(x_test, attention_mask=m_test, use_memory=True, use_zero_drop=True).logits
        # Instantiate brand-new Path A wrapper on same base model and reload memory_state.pt
        wrapped2 = PathAContinualMoEModel(base_model, p_cfg, base_checkpoint_rel="smoke_in_memory")
        engine2 = WakeSleepMemoryEngine(wrapped2, tok, device="cpu", seed=seed)
        reload_meta = engine2.load_memory_state(mpath, strict_base_hash=True)
        with torch.no_grad():
            logits_after = wrapped2(x_test, attention_mask=m_test, use_memory=True, use_zero_drop=True).logits
        reload_max_diff = float((logits_before - logits_after).abs().max().item())

    passed = (
        step0_vs_raw == 0.0
        and step0_vs_nomem == 0.0
        and max(zd_drops or [0.0]) == 0.0
        and max(wake_moe_drops or [0.0]) == 0.0
        and zd_bs_diff < 1e-4
        and wake_stats["clean_accepted_count"] == 2
        and wake_stats["clean_rejected_count"] == 0
        and wake_stats["poison_rejected_count"] == 1
        and wake_stats["o3_rejected_count"] == 1
        and drift["exact_zero_drift"]
        and len(unchanged_trainable) == 0
        and cached_parity_ok
        and reload_max_diff == 0.0
        and bool(reload_meta["base_weight_hash_verified"])
    )
    return {
        "passed": bool(passed),
        "step0_max_logit_diff_vs_raw": step0_vs_raw,
        "step0_max_logit_diff_vs_nomem": step0_vs_nomem,
        "zero_drop_max_drop_rate_bs16": max(zd_drops or [0.0]),
        "zero_drop_max_drop_rate_wake": max(wake_moe_drops or [0.0]),
        "zero_drop_bs4_vs_bs16_max_diff": round(zd_bs_diff, 7),
        "wake_clean_accepted": wake_stats["clean_accepted_count"],
        "wake_clean_rejected": wake_stats["clean_rejected_count"],
        "wake_poison_rejected": wake_stats["poison_rejected_count"],
        "wake_o3_rejected": wake_stats["o3_rejected_count"],
        "exact_zero_base_drift": bool(drift["exact_zero_drift"]),
        "unchanged_trainable_memory_params": unchanged_trainable,
        "cached_vs_uncached_parity_ok": bool(cached_parity_ok),
        "reload_max_logit_diff": reload_max_diff,
        "base_weight_hash_verified": bool(reload_meta["base_weight_hash_verified"]),
    }

