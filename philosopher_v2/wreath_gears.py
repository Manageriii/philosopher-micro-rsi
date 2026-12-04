"""Ported Wreath-DeltaNet v1.2 Dual-Gear layers and chunk-parallel scans for philosopher_v2.

Implements clean, zero-dead-parameter role-specialized linear layers:
  - `deltanet`: fast multi-head Gated DeltaNet (`std_alpha_max`, pad-masked)
  - `clock_torus`: Maximal-Torus SO(2)^4 Clock Gear (4x2D Householder pairs in fp32,
    exact commutativity, G^12=I closure, (G^4,G^6) anti-subgroup hinge, one-shot L_reset,
    O(8) polar snap) + optional residual fast DeltaNet heads
  - `clock_crt`: Prime-Power CRT (Z_4 x Z_3) 2D Clock-Dials (init_hand=[1,0], pad-masked
    valley + one-shot L_reset, exact snap_rot2d_m) + optional residual fast DeltaNet heads
  - `swap_unsigned` / `swap_signed`: 2-reflection Householder Swap-Box (O(d) ∩ R_{>=0}^{dxd} = S_d
    via pad-masked F.relu(-G) + unsigned perm snap, 5% write/address dead-zones, wreath_alpha_one=True)
    with optional 2-pass weight-shared multi-hop conditional refinement!

Every layer supports clean same-checkpoint `tracker_enabled` and `snap_mode_override` ablations,
FP32/BF16/FP8_sim precision modes, and FastWeightLinear delta injection on `out_proj` & `mlp_down`.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from philosopher_v2.blocks import FastWeightLinear, build_ffn
from philosopher_v2.config import PhilosopherV2Config
from philosopher_v2.quantization import cast_precision, fp8_matmul, quantize_fp8_e4m3

LayerRole = Literal["deltanet", "clock_torus", "clock_crt", "swap_unsigned", "swap_signed"]


# =====================================================================
# 1. Core Algebraic Primitives (Gates, Snapping, Rotations)
# =====================================================================
def apply_deadzone_gate(
    raw_u: torch.Tensor, zone: float = 0.05, active: bool = True
) -> torch.Tensor:
    """Symmetric dead-zone gate: < zone -> 0.0, > 1 - zone -> 1.0."""
    b = torch.sigmoid(raw_u)
    if not active or zone <= 0.0:
        return b
    denom = max(1e-6, 1.0 - 2.0 * zone)
    return torch.clamp((b - zone) / denom, 0.0, 1.0)


def apply_alpha_gate(
    raw_alpha: torch.Tensor, zone: float = 0.05, mode: str = "upper"
) -> torch.Tensor:
    """Retention gate `alpha` with selectable dead-zone behavior."""
    b = torch.sigmoid(raw_alpha)
    if mode == "none" or zone <= 0.0:
        return b
    if mode == "upper":
        return torch.clamp(b / max(1e-6, 1.0 - zone), 0.0, 1.0)
    if mode == "symmetric":
        return torch.clamp((b - zone) / max(1e-6, 1.0 - 2.0 * zone), 0.0, 1.0)
    raise ValueError(f"Unknown alpha_deadzone_mode: {mode!r}")


def apply_address_deadzone(
    k_norm: torch.Tensor,
    active: bool = True,
    hard_snap: bool = False,
    thresh: float = 0.20,
) -> torch.Tensor:
    """Zeros small key/query components below `thresh` and renormalizes safely."""
    if not active or thresh <= 0.0:
        return k_norm
    trimmed = torch.where(k_norm.abs() < thresh, torch.zeros_like(k_norm), k_norm)
    norm = trimmed.norm(dim=-1, keepdim=True)
    has_nonzero = norm > 1e-6
    k_clean = torch.where(has_nonzero, trimmed / norm.clamp(min=1e-6), k_norm)
    if not hard_snap:
        return k_clean
    max_val, max_idx = k_clean.abs().max(dim=-1, keepdim=True)
    signs = torch.gather(k_clean.sign(), -1, max_idx)
    one_hot = (
        F.one_hot(max_idx.squeeze(-1), num_classes=k_norm.shape[-1]).to(k_clean.dtype) * signs
    )
    is_sharp = (max_val >= 0.70).to(k_clean.dtype)
    hard = is_sharp * one_hot + (1.0 - is_sharp) * k_clean
    return hard - k_clean.detach() + k_clean


def snap_to_exact_signed_perm(U: torch.Tensor) -> torch.Tensor:
    """Projects `[..., d, d]` matrices onto nearest signed permutation `{-1, 0, +1}` with STE."""
    orig_shape = U.shape
    orig_dtype = U.dtype
    d = orig_shape[-1]
    U_flat = U.reshape(-1, d, d).float()
    B = U_flat.shape[0]
    if B == 0:
        return U
    out = torch.zeros_like(U_flat)
    work = U_flat.abs().clone()
    signs = torch.where(U_flat >= 0, 1.0, -1.0)
    ar = torch.arange(B, device=U.device)
    for _ in range(d):
        idx = work.view(B, -1).argmax(dim=-1)
        r, c = idx // d, idx % d
        out[ar, r, c] = signs[ar, r, c]
        work[ar, r, :] = -1.0
        work[ar, :, c] = -1.0
    out = out.reshape(orig_shape).to(orig_dtype)
    if U.requires_grad and torch.is_grad_enabled():
        return U + (out - U).detach()
    return out


def snap_to_exact_unsigned_perm(U: torch.Tensor) -> torch.Tensor:
    """Projects `[..., d, d]` matrices onto nearest unsigned permutation `{0, +1}` with STE."""
    orig_shape = U.shape
    orig_dtype = U.dtype
    d = orig_shape[-1]
    U_flat = U.reshape(-1, d, d).float()
    B = U_flat.shape[0]
    if B == 0:
        return U
    out = torch.zeros_like(U_flat)
    work = U_flat.clone()
    ar = torch.arange(B, device=U.device)
    for _ in range(d):
        idx = work.view(B, -1).argmax(dim=-1)
        r, c = idx // d, idx % d
        out[ar, r, c] = 1.0
        work[ar, r, :] = -1e9
        work[ar, :, c] = -1e9
    out = out.reshape(orig_shape).to(orig_dtype)
    if U.requires_grad and torch.is_grad_enabled():
        return U + (out - U).detach()
    return out


def snap_to_orthogonal(U: torch.Tensor) -> torch.Tensor:
    """Polar orthogonal projection of `[..., d, d]` onto `O(d)` via 5-step Newton-Schulz."""
    d = U.shape[-1]
    u32 = U.float()
    norm = u32.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    max_s = (norm / math.sqrt(float(d))).clamp(min=1.0)
    X = u32 / max_s
    eye = torch.eye(d, device=U.device, dtype=torch.float32)
    for _ in range(5):
        X = 0.5 * torch.matmul(X, 3.0 * eye - torch.matmul(X.transpose(-1, -2), X))
    out = X.to(U.dtype)
    if U.requires_grad and torch.is_grad_enabled():
        return U + (out - U).detach()
    return out


def rot2d(theta: torch.Tensor) -> torch.Tensor:
    """Builds 2x2 SO(2) rotation matrices from angles `theta` of shape `[...]`."""
    c = torch.cos(theta)
    s = torch.sin(theta)
    return torch.stack(
        [torch.stack([c, -s], dim=-1), torch.stack([s, c], dim=-1)], dim=-2
    )


def snap_rot2d_m(U: torch.Tensor, M: int = 12) -> torch.Tensor:
    """Projects `[..., 2, 2]` matrices onto the nearest exact M-tick SO(2) rotation."""
    sin_e = 0.5 * (U[..., 1, 0] - U[..., 0, 1])
    cos_e = 0.5 * (U[..., 0, 0] + U[..., 1, 1])
    ang = torch.atan2(sin_e.float(), cos_e.float())
    step = 2.0 * math.pi / float(M)
    ang_s = torch.round(ang / step) * step
    out = rot2d(ang_s).to(U.dtype)
    if U.requires_grad and torch.is_grad_enabled():
        return U + (out - U).detach()
    return out


# =====================================================================
# 2. Chunk-Parallel & Sequential Scans (CPU & MPS Safe)
# =====================================================================
def _mat_mul_prec(a: torch.Tensor, b: torch.Tensor, precision: str, training: bool) -> torch.Tensor:
    if precision == "fp8_sim":
        return fp8_matmul(a, b, use_ste=training)
    return torch.matmul(a, b)


def _cast_scan_tensor(x: torch.Tensor, precision: str, training: bool) -> torch.Tensor:
    if precision == "fp32":
        return x.float()
    return cast_precision(x, precision, use_ste=training)


def _parallel_prefix_matmul(
    G: torch.Tensor,
    precision: str = "fp32",
    training: bool = False,
    snap_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Inclusive right-to-left prefix product `U[..., t] = G[..., t] @ ... @ G[..., 0]`."""
    T = G.shape[-3]
    U = _cast_scan_tensor(G, precision, training)
    step = 1
    while step < T:
        left = U[..., :-step, :, :]
        right = U[..., step:, :, :]
        merged = _mat_mul_prec(right, left, precision, training)
        if snap_fn is not None:
            merged = snap_fn(merged)
            if precision == "fp8_sim":
                merged = quantize_fp8_e4m3(merged, use_ste=training)
        U = torch.cat([U[..., :step, :, :], merged], dim=-3)
        step *= 2
    return U


def _thin_op_boundaries(boundary_mask: torch.Tensor, min_interval: int) -> torch.Tensor:
    """Keeps op boundaries spaced by at least `min_interval` tokens per batch row."""
    if min_interval <= 1:
        return boundary_mask
    B, T = boundary_mask.shape
    out = torch.zeros_like(boundary_mask)
    bm_cpu = boundary_mask.detach().cpu()
    for b in range(B):
        last = -min_interval
        idxs = torch.nonzero(bm_cpu[b], as_tuple=False).squeeze(-1).tolist()
        kept = []
        for idx in idxs:
            if idx - last >= min_interval:
                kept.append(idx)
                last = idx
        if kept:
            out[b, kept] = True
    return out


def chunk_parallel_group_scan(
    G: torch.Tensor,
    snap_chunk_size: int | None = None,
    snap_mode: str = "token",
    boundary_mask: torch.Tensor | None = None,
    snap_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    precision: str = "fp32",
    training: bool = False,
    scan_chunk_size: int = 16,
) -> torch.Tensor:
    """2-level / segmented chunk-parallel group scan on `[B, M, T, d, d]`."""
    B, M, T, d, _ = G.shape
    if T == 0:
        return _cast_scan_tensor(G, precision, training)

    use_snap = (
        snap_fn is not None
        and snap_chunk_size is not None
        and snap_chunk_size > 0
        and snap_mode != "none"
    )

    # Op-boundary-aware segmented scan
    if use_snap and snap_mode == "op_boundary" and boundary_mask is not None:
        thinned = _thin_op_boundaries(boundary_mask, int(snap_chunk_size))
        is_start = torch.zeros((B, T), dtype=torch.bool, device=G.device)
        is_start[:, 0] = True
        if T > 1:
            is_start[:, 1:] = thinned[:, :-1]
        seg_id = torch.cumsum(is_start.long(), dim=1) - 1
        pos = torch.arange(T, device=G.device).unsqueeze(0).expand(B, T)
        seg_head = torch.cummax(
            torch.where(is_start, pos, torch.full_like(pos, -1)), dim=1
        ).values
        max_seg = int((pos - seg_head).max().item()) + 1

        P = _cast_scan_tensor(G, precision, training)
        st = 1
        while st < max_seg and st < T:
            same_seg = seg_id[:, st:] == seg_id[:, :-st]
            merged = _mat_mul_prec(P[:, :, st:], P[:, :, :-st], precision, training)
            P_tail = torch.where(
                same_seg.view(B, 1, T - st, 1, 1), merged, P[:, :, st:]
            )
            P = torch.cat([P[:, :, :st], P_tail], dim=2)
            st *= 2

        b_idx, t_idx = torch.nonzero(thinned, as_tuple=True)
        if b_idx.numel() == 0:
            return P

        K_max = int(seg_id[:, -1].max().item()) + 1
        eye_d = torch.eye(d, device=G.device, dtype=P.dtype)
        seg_mats = eye_d.view(1, 1, 1, d, d).expand(B, M, K_max, d, d).clone()

        s_idx = seg_id[b_idx, t_idx]
        ends = P[b_idx, :, t_idx]
        snapped_ends = snap_fn(ends.reshape(-1, d, d)).reshape(-1, M, d, d)
        if precision == "fp8_sim":
            snapped_ends = quantize_fp8_e4m3(snapped_ends, use_ste=training)
        seg_mats[b_idx, :, s_idx] = snapped_ends

        U_inter = _parallel_prefix_matmul(
            seg_mats, precision=precision, training=training, snap_fn=snap_fn
        )
        eye_init = eye_d.view(1, 1, 1, d, d).expand(B, M, 1, d, d)
        prev_seg = torch.cat([eye_init, U_inter[:, :, :-1]], dim=2)
        prev_tok = prev_seg.gather(
            dim=2, index=seg_id.view(B, 1, T, 1, 1).expand(B, M, T, d, d)
        )
        U_full = _mat_mul_prec(P, prev_tok, precision, training)
        U_full[b_idx, :, t_idx] = U_inter[b_idx, :, s_idx]
        return U_full

    # Fixed-chunk or unsnapped 2-level chunk scan
    chunk_c = int(snap_chunk_size) if use_snap else max(1, int(scan_chunk_size))
    pad = (chunk_c - (T % chunk_c)) % chunk_c
    G_cast = _cast_scan_tensor(G, precision, training)
    eye_d = torch.eye(d, device=G.device, dtype=G_cast.dtype)
    if pad > 0:
        eye_pad = eye_d.view(1, 1, 1, d, d).expand(B, M, pad, d, d)
        Gp = torch.cat([G_cast, eye_pad], dim=2)
    else:
        Gp = G_cast

    nc = Gp.shape[2] // chunk_c
    Gc = Gp.view(B, M, nc, chunk_c, d, d)
    U_intra = _parallel_prefix_matmul(Gc, precision=precision, training=training, snap_fn=None)

    if nc > 1 or use_snap:
        totals = U_intra[:, :, :, -1]
        if use_snap:
            totals = snap_fn(totals.reshape(-1, d, d)).view(B, M, nc, d, d)
            if precision == "fp8_sim":
                totals = quantize_fp8_e4m3(totals, use_ste=training)
        U_inter = _parallel_prefix_matmul(
            totals,
            precision=precision,
            training=training,
            snap_fn=snap_fn if use_snap else None,
        )
        eye_init = eye_d.view(1, 1, 1, d, d).expand(B, M, 1, d, d)
        prev = torch.cat([eye_init, U_inter[:, :, :-1]], dim=2)
        U_full = _mat_mul_prec(U_intra, prev.unsqueeze(3), precision, training)
        if use_snap:
            U_full = torch.cat([U_full[:, :, :, :-1], U_inter.unsqueeze(3)], dim=3)
    else:
        U_full = U_intra

    return U_full.reshape(B, M, -1, d, d)[:, :, :T]


def sequential_group_scan(
    G: torch.Tensor,
    snap_chunk_size: int | None = None,
    snap_mode: str = "token",
    boundary_mask: torch.Tensor | None = None,
    snap_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    precision: str = "fp32",
    training: bool = False,
) -> torch.Tensor:
    """Reference sequential group scan on `[B, M, T, d, d]`."""
    B, M, T, d, _ = G.shape
    G_cast = _cast_scan_tensor(G, precision, training)
    U = torch.eye(d, device=G.device, dtype=G_cast.dtype).view(1, 1, d, d).expand(B, M, d, d).clone()
    use_snap = (
        snap_fn is not None
        and snap_chunk_size is not None
        and snap_chunk_size > 0
        and snap_mode != "none"
    )
    thinned = (
        _thin_op_boundaries(boundary_mask, int(snap_chunk_size))
        if (use_snap and snap_mode == "op_boundary" and boundary_mask is not None)
        else None
    )
    outs = []
    for t in range(T):
        U = _mat_mul_prec(G_cast[:, :, t], U, precision, training)
        if use_snap:
            if thinned is not None:
                bm_t = thinned[:, t]
                if bm_t.any():
                    snapped = snap_fn(U[bm_t].reshape(-1, d, d)).reshape(-1, M, d, d)
                    if precision == "fp8_sim":
                        snapped = quantize_fp8_e4m3(snapped, use_ste=training)
                    U = U.clone()
                    U[bm_t] = snapped
            elif (t + 1) % int(snap_chunk_size) == 0:
                U = snap_fn(U.reshape(-1, d, d)).view(B, M, d, d)
                if precision == "fp8_sim":
                    U = quantize_fp8_e4m3(U, use_ste=training)
        outs.append(U)
    return torch.stack(outs, dim=2)


def chunk_parallel_delta_scan(
    k: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    precision: str = "fp32",
    training: bool = False,
    chunk_size: int = 16,
) -> torch.Tensor:
    """Exact Chunkwise WY Gated DeltaNet scan (`[B, T, H, d_k/d_v]` -> `[B, T, H, d_v]`).

    Uses the exact division-free Chunkwise WY representation (Yang et al., 2024) for fp32/bf16
    (O(T*C*d_k + (T/C)*d_k^2), 8x-15x faster on Apple Silicon MPS vs O(T*log(C)*d_k^3) matrix
    doubling), while keeping the FP8 E4M3 quantized associative scan path for ``fp8_sim``.
    """
    B, T, H, d_k = k.shape
    d_v = v.shape[-1]
    if T == 0:
        return v.new_zeros((B, 0, H, d_v))

    # Fast exact Chunkwise WY path for fp32 / bf16 (C <= 16 -> exact (I + L)^{-1} in <=4 matmuls)
    if precision != "fp8_sim":
        C = min(max(1, int(chunk_size)), 16)
        pad = (C - (T % C)) % C
        if pad > 0:
            k_p = F.pad(k, (0, 0, 0, 0, 0, pad))
            v_p = F.pad(v, (0, 0, 0, 0, 0, pad))
            q_p = F.pad(q, (0, 0, 0, 0, 0, pad))
            a_p = F.pad(alpha, (0, 0, 0, pad), value=1.0)
            b_p = F.pad(beta, (0, 0, 0, pad), value=0.0)
        else:
            k_p, v_p, q_p, a_p, b_p = k, v, q, alpha, beta

        Tp = k_p.shape[1]
        nc = Tp // C
        K = _cast_scan_tensor(k_p.permute(0, 2, 1, 3), precision, training).reshape(B, H, nc, C, d_k)
        V = _cast_scan_tensor(v_p.permute(0, 2, 1, 3), precision, training).reshape(B, H, nc, C, d_v)
        Q = _cast_scan_tensor(q_p.permute(0, 2, 1, 3), precision, training).reshape(B, H, nc, C, d_k)
        A = _cast_scan_tensor(a_p.permute(0, 2, 1), precision, training).reshape(B, H, nc, C)
        Be = _cast_scan_tensor(b_p.permute(0, 2, 1), precision, training).reshape(B, H, nc, C)

        # Compute decay factors in float32 for numerical exactness, then cast back to scan dtype
        A32 = A.float()
        idx = torch.arange(C, device=k.device)
        tril_mask = idx.unsqueeze(1) >= idx.unsqueeze(0)
        strict_tril = idx.unsqueeze(1) > idx.unsqueeze(0)
        pos_mask = A32 > 1e-12
        zc = torch.cumsum((~pos_mask).to(torch.int32), dim=-1)
        no_zero = (zc.unsqueeze(-1) - zc.unsqueeze(-2)) == 0
        slog = torch.where(pos_mask, torch.log(A32.clamp(min=1e-12)), torch.zeros_like(A32))
        cs = torch.cumsum(slog, dim=-1)
        diff = (cs.unsqueeze(-1) - cs.unsqueeze(-2)).clamp(max=0.0)
        D = torch.where(tril_mask & no_zero, torch.exp(diff), torch.zeros_like(diff)).to(K.dtype)
        gamma = torch.cumprod(A32, dim=-1).to(K.dtype)

        KK = torch.matmul(K, K.transpose(-1, -2))
        L = (Be.unsqueeze(-1) * D * KK) * strict_tril.to(K.dtype)

        I_c = torch.eye(C, device=k.device, dtype=K.dtype)
        M = I_c - L
        if C > 2:
            P = torch.matmul(L, L)
            M = torch.matmul(I_c + P, M)
            if C > 4:
                P = torch.matmul(P, P)
                M = torch.matmul(I_c + P, M)
            if C > 8:
                P = torch.matmul(P, P)
                M = torch.matmul(I_c + P, M)

        U0 = torch.matmul(M, V * Be.unsqueeze(-1))
        W = torch.matmul(M, K * (Be * gamma).unsqueeze(-1))
        QK_dec = torch.matmul(Q, K.transpose(-1, -2)) * D
        Q_g = Q * gamma.unsqueeze(-1)
        K_end = K * D[..., -1, :].unsqueeze(-1)
        g_end = gamma[..., -1:].unsqueeze(-1)

        S = torch.zeros((B, H, d_v, d_k), device=k.device, dtype=K.dtype)
        outs = []
        for c in range(nc):
            St = S.transpose(-1, -2)
            Uc = U0[:, :, c] - torch.matmul(W[:, :, c], St)
            outs.append(torch.matmul(Q_g[:, :, c], St) + torch.matmul(QK_dec[:, :, c], Uc))
            S = g_end[:, :, c] * S + torch.matmul(Uc.transpose(-1, -2), K_end[:, :, c])
        out = torch.cat(outs, dim=2)[:, :, :T].permute(0, 2, 1, 3)
        return out.to(v.dtype)

    chunk_c = max(1, int(chunk_size))
    pad = (chunk_c - (T % chunk_c)) % chunk_c
    if pad > 0:
        k_p = F.pad(k, (0, 0, 0, 0, 0, pad))
        v_p = F.pad(v, (0, 0, 0, 0, 0, pad))
        alpha_p = F.pad(alpha, (0, 0, 0, pad), value=1.0)
        beta_p = F.pad(beta, (0, 0, 0, pad), value=0.0)
    else:
        k_p, v_p, alpha_p, beta_p = k, v, alpha, beta

    Tp = k_p.shape[1]
    nc = Tp // chunk_c

    kc = _cast_scan_tensor(k_p.permute(0, 2, 1, 3), precision, training).view(
        B, H, nc, chunk_c, d_k
    )
    vc = _cast_scan_tensor(v_p.permute(0, 2, 1, 3), precision, training).view(
        B, H, nc, chunk_c, d_v
    )
    ac = _cast_scan_tensor(alpha_p.permute(0, 2, 1), precision, training).view(
        B, H, nc, chunk_c, 1, 1
    )
    bc = _cast_scan_tensor(beta_p.permute(0, 2, 1), precision, training).view(
        B, H, nc, chunk_c
    )

    I_k = torch.eye(d_k, device=k.device, dtype=kc.dtype).view(1, 1, 1, 1, d_k, d_k)
    kk = kc.unsqueeze(-1) * kc.unsqueeze(-2)
    A = ac * (I_k - bc.unsqueeze(-1).unsqueeze(-1) * kk)
    B_op = (vc * bc.unsqueeze(-1)).unsqueeze(-1) * kc.unsqueeze(-2)
    if precision == "fp8_sim":
        A = quantize_fp8_e4m3(A, use_ste=training)
        B_op = quantize_fp8_e4m3(B_op, use_ste=training)

    st = 1
    while st < chunk_c:
        Al, Bl = A[:, :, :, :-st], B_op[:, :, :, :-st]
        Ar, Br = A[:, :, :, st:], B_op[:, :, :, st:]
        Am = _mat_mul_prec(Al, Ar, precision, training)
        Bm = _mat_mul_prec(Bl, Ar, precision, training) + Br
        if precision == "fp8_sim":
            Bm = quantize_fp8_e4m3(Bm, use_ste=training)
        A = torch.cat([A[:, :, :, :st], Am], dim=3)
        B_op = torch.cat([B_op[:, :, :, :st], Bm], dim=3)
        st *= 2

    if nc > 1:
        Ac, Bc = A[:, :, :, -1], B_op[:, :, :, -1]
        st = 1
        while st < nc:
            Al, Bl = Ac[:, :, :-st], Bc[:, :, :-st]
            Ar, Br = Ac[:, :, st:], Bc[:, :, st:]
            Am = _mat_mul_prec(Al, Ar, precision, training)
            Bm = _mat_mul_prec(Bl, Ar, precision, training) + Br
            if precision == "fp8_sim":
                Bm = quantize_fp8_e4m3(Bm, use_ste=training)
            Ac = torch.cat([Ac[:, :, :st], Am], dim=2)
            Bc = torch.cat([Bc[:, :, :st], Bm], dim=2)
            st *= 2

        z0 = torch.zeros((B, H, 1, d_v, d_k), device=k.device, dtype=kc.dtype)
        S_prev = torch.cat([z0, Bc[:, :, :-1]], dim=2)
        S_full = _mat_mul_prec(S_prev.unsqueeze(3), A, precision, training) + B_op
        if precision == "fp8_sim":
            S_full = quantize_fp8_e4m3(S_full, use_ste=training)
    else:
        S_full = B_op

    S_all = S_full.reshape(B, H, Tp, d_v, d_k)[:, :, :T].permute(0, 2, 1, 3, 4)
    q_c = _cast_scan_tensor(q, precision, training)
    if precision == "fp8_sim":
        out = fp8_matmul(S_all, q_c.unsqueeze(-1), use_ste=training).squeeze(-1)
    else:
        out = torch.matmul(S_all, q_c.unsqueeze(-1)).squeeze(-1)
    return out.to(v.dtype)


def sequential_delta_scan(
    k: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    precision: str = "fp32",
    training: bool = False,
) -> torch.Tensor:
    """Reference sequential Gated DeltaNet scan."""
    B, T, H, d_k = k.shape
    d_v = v.shape[-1]
    kc = _cast_scan_tensor(k, precision, training)
    vc = _cast_scan_tensor(v, precision, training)
    qc = _cast_scan_tensor(q, precision, training)
    ac = _cast_scan_tensor(alpha, precision, training)
    bc = _cast_scan_tensor(beta, precision, training)

    S = torch.zeros((B, H, d_v, d_k), device=k.device, dtype=kc.dtype)
    outs = []
    for t in range(T):
        kt, vt, qt = kc[:, t], vc[:, t], qc[:, t]
        at = ac[:, t].view(B, H, 1, 1)
        bt = bc[:, t].view(B, H, 1)
        S = at * S
        if precision == "fp8_sim":
            S = quantize_fp8_e4m3(S, use_ste=training)
            pred_v = fp8_matmul(S, kt.unsqueeze(-1), use_ste=training).squeeze(-1)
            delta = quantize_fp8_e4m3((vt - pred_v) * bt, use_ste=training)
            S = quantize_fp8_e4m3(
                S + quantize_fp8_e4m3(delta.unsqueeze(-1) * kt.unsqueeze(-2), use_ste=training),
                use_ste=training,
            )
            outs.append(fp8_matmul(S, qt.unsqueeze(-1), use_ste=training).squeeze(-1))
        else:
            pred_v = torch.einsum("bhvk,bhk->bhv", S, kt)
            delta = (vt - pred_v) * bt
            S = S + torch.einsum("bhv,bhk->bhvk", delta, kt)
            outs.append(torch.einsum("bhvk,bhk->bhv", S, qt))
    return torch.stack(outs, dim=1).to(v.dtype)


def chunk_parallel_scalar_affine_scan(
    c_beta: torch.Tensor,
    w_hand: torch.Tensor,
    init_state: torch.Tensor,
    precision: str = "fp32",
    training: bool = False,
    chunk_size: int = 16,
) -> torch.Tensor:
    """2-level chunk-parallel scan for `S_t = (1 - c_beta_t) S_{t-1} + c_beta_t w_hand_t`."""
    B, T, M = c_beta.shape
    if T == 0:
        return w_hand
    chunk_c = max(1, int(chunk_size))
    pad = (chunk_c - (T % chunk_c)) % chunk_c
    cb_p = F.pad(c_beta, (0, 0, 0, pad), value=0.0) if pad > 0 else c_beta
    wh_p = F.pad(w_hand, (0, 0, 0, 0, 0, pad), value=0.0) if pad > 0 else w_hand

    Tp = cb_p.shape[1]
    nc = Tp // chunk_c
    d_tail = w_hand.shape[-1]
    a = _cast_scan_tensor((1.0 - cb_p).unsqueeze(-1), precision, training).view(
        B, nc, chunk_c, M, 1
    )
    b = _cast_scan_tensor(cb_p.unsqueeze(-1) * wh_p, precision, training).view(
        B, nc, chunk_c, M, d_tail
    )

    st = 1
    while st < chunk_c:
        al, bl = a[:, :, :-st], b[:, :, :-st]
        ar, br = a[:, :, st:], b[:, :, st:]
        am = ar * al
        bm = ar * bl + br
        if precision == "fp8_sim":
            am = quantize_fp8_e4m3(am, use_ste=training)
            bm = quantize_fp8_e4m3(bm, use_ste=training)
        a = torch.cat([a[:, :, :st], am], dim=2)
        b = torch.cat([b[:, :, :st], bm], dim=2)
        st *= 2

    if nc > 1:
        ac, bc = a[:, :, -1], b[:, :, -1]
        st = 1
        while st < nc:
            al, bl = ac[:, :-st], bc[:, :-st]
            ar, br = ac[:, st:], bc[:, st:]
            am = ar * al
            bm = ar * bl + br
            if precision == "fp8_sim":
                am = quantize_fp8_e4m3(am, use_ste=training)
                bm = quantize_fp8_e4m3(bm, use_ste=training)
            ac = torch.cat([ac[:, :st], am], dim=1)
            bc = torch.cat([bc[:, :st], bm], dim=1)
            st *= 2

        init_c = _cast_scan_tensor(init_state, precision, training).unsqueeze(1)
        chunk_ends = ac[:, :-1] * init_c + bc[:, :-1]
        prev = torch.cat([init_c, chunk_ends], dim=1)
        s_full = a * prev.unsqueeze(2) + b
    else:
        init_c = _cast_scan_tensor(init_state, precision, training).view(B, 1, 1, M, d_tail)
        s_full = a * init_c + b

    if precision == "fp8_sim":
        s_full = quantize_fp8_e4m3(s_full, use_ste=training)
    return s_full.reshape(B, Tp, M, d_tail)[:, :T]


# =====================================================================
# 3. Role-Specialized Wreath v1.2 Layer (Zero Dead Parameters!)
# =====================================================================
class WreathV2Layer(nn.Module):
    """Role-specialized Gated DeltaNet + Wreath v1.2 linear recurrence layer."""

    def __init__(
        self,
        config: PhilosopherV2Config,
        role: LayerRole = "deltanet",
        layer_idx: int = 0,
    ) -> None:
        super().__init__()
        self.config = config
        self.role: LayerRole = role
        self.layer_idx = int(layer_idx)
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.d_head = config.d_head

        if role in ("clock_torus", "clock_crt"):
            self.n_wreath_heads = min(self.n_heads, int(config.clk_wreath_heads))
        elif role in ("swap_unsigned", "swap_signed"):
            self.n_wreath_heads = min(self.n_heads, int(config.swap_wreath_heads))
        else:
            self.n_wreath_heads = 0
        self.n_std_heads = self.n_heads - self.n_wreath_heads

        self.norm1 = nn.RMSNorm(self.d_model)
        self.out_proj = FastWeightLinear(self.d_model, self.d_model, bias=False)
        self.norm2 = nn.RMSNorm(self.d_model)
        self.mlp = build_ffn(
            self.d_model,
            ffn_type=config.ffn_type,
            mlp_mult=config.mlp_mult,
            moe_n_experts=config.moe_n_experts,
            moe_top_k=config.moe_top_k,
            moe_d_lat=config.moe_d_lat,
        )

        # Allocate standard DeltaNet projections ONLY if actually used (zero dead params!)
        need_delta_qkv = (self.n_std_heads > 0) or (role in ("swap_unsigned", "swap_signed"))
        self._need_conv = (
            (self.n_std_heads > 0)
            or (
                role in ("swap_unsigned", "swap_signed")
                and (config.use_conv_in_wreath or config.use_conv_in_gates)
            )
        )
        self._need_alpha_proj = (
            (self.n_std_heads > 0)
            or (role in ("swap_unsigned", "swap_signed") and not config.wreath_alpha_one)
        )
        if need_delta_qkv:
            self._qkv_heads = (
                self.n_heads if role in ("swap_unsigned", "swap_signed") else self.n_std_heads
            )
            qkv_dim = self._qkv_heads * self.d_head
            if self._need_conv:
                self.conv = nn.Conv1d(
                    self.d_model, self.d_model, kernel_size=4, padding=3, groups=self.d_model
                )
            self.qkv = nn.Linear(self.d_model, 3 * qkv_dim, bias=False)
            if self._need_alpha_proj:
                self._alpha_heads = (
                    self.n_std_heads
                    if (role in ("swap_unsigned", "swap_signed") and config.wreath_alpha_one)
                    else self._qkv_heads
                )
                self.alpha_proj = nn.Linear(self.d_model, self._alpha_heads)
                nn.init.constant_(self.alpha_proj.bias, config.alpha_init_bias)
            self.beta_proj = nn.Linear(self.d_model, self._qkv_heads)
            nn.init.constant_(self.beta_proj.bias, config.beta_init_bias)

        # Role-specific Wreath gear parameters (strictly zero unused parameters!)
        if role == "clock_torus":
            d_g = int(config.clk_gear_dim)
            n_h = int(config.clk_gear_reflections)
            c_v_dim = int(config.clk_gear_v_dim)
            self.clk_gear_dim = d_g
            self.clk_gear_reflections = n_h
            self.clk_gear_v_dim = c_v_dim
            self.c_hh_k = nn.Linear(self.d_model, n_h * d_g, bias=False)
            self.c_hh_b = nn.Linear(self.d_model, n_h)
            nn.init.constant_(self.c_hh_b.bias, float(config.clk_hh_b_init_bias))
            self.c_k = nn.Linear(self.d_model, d_g)
            self.c_v = nn.Linear(self.d_model, c_v_dim)
            self.c_beta = nn.Linear(self.d_model, 1)
            nn.init.constant_(self.c_beta.bias, float(config.clk_beta_init_bias))
            self.c_probes = nn.Parameter(torch.eye(d_g))
            clk_out_dim = self.n_wreath_heads * self.d_head
            if config.clk_c_out_silu:
                self.c_out = nn.Sequential(
                    nn.LayerNorm(d_g * c_v_dim),
                    nn.Linear(d_g * c_v_dim, max(64, clk_out_dim)),
                    nn.SiLU(),
                    nn.Linear(max(64, clk_out_dim), clk_out_dim, bias=False),
                )
            else:
                self.c_out = nn.Sequential(
                    nn.LayerNorm(d_g * c_v_dim),
                    nn.Linear(d_g * c_v_dim, clk_out_dim, bias=False),
                )

        elif role == "clock_crt":
            self.n_dials = len(config.clock_moduli)
            C_w = self.n_wreath_heads
            self.w_clk_th = nn.Linear(self.d_model, C_w * self.n_dials)
            nn.init.normal_(self.w_clk_th.weight, std=float(config.clk_th_init_std))
            nn.init.zeros_(self.w_clk_th.bias)
            self.w_clk_phi = nn.Linear(self.d_model, C_w * self.n_dials)
            self.w_clk_beta = nn.Linear(self.d_model, C_w * self.n_dials)
            nn.init.constant_(self.w_clk_beta.bias, float(config.clk_beta_init_bias))
            hid_clk = max(32, 2 * self.d_head)
            self.clk_out_proj = nn.Sequential(
                nn.LayerNorm(2 * self.n_dials),
                nn.Linear(2 * self.n_dials, hid_clk),
                nn.SiLU(),
                nn.Linear(hid_clk, self.d_head, bias=False),
            )

        elif role in ("swap_unsigned", "swap_signed"):
            self.d_swap = int(config.d_swap)
            self.n_reflections = int(config.n_swap_reflections)
            S_w = self.n_wreath_heads
            self.w_hh_k = nn.Linear(
                self.d_model, S_w * self.n_reflections * self.d_swap, bias=False
            )
            self.w_hh_b = nn.Linear(self.d_model, S_w * self.n_reflections)
            nn.init.constant_(self.w_hh_b.bias, float(config.hb_init_bias))
            if config.wreath_refine_passes > 1:
                self.refine_fuse = nn.Sequential(
                    nn.RMSNorm(self.d_model + S_w * self.d_head),
                    nn.Linear(self.d_model + S_w * self.d_head, self.d_model),
                    nn.SiLU(),
                )

        # Latest diagnostic tensors (detached scalars for telemetry)
        self.last_metrics: dict[str, float] = {}

    def _run_group_scan(
        self,
        G: torch.Tensor,
        snap_c: int | None,
        snap_mode: str,
        boundary_mask: torch.Tensor | None,
        snap_fn: Callable[[torch.Tensor], torch.Tensor],
        eff_prec: str,
    ) -> torch.Tensor:
        if self.config.use_chunk_parallel_scan:
            return chunk_parallel_group_scan(
                G,
                snap_chunk_size=snap_c,
                snap_mode=snap_mode,
                boundary_mask=boundary_mask,
                snap_fn=snap_fn,
                precision=eff_prec,
                training=self.training,
                scan_chunk_size=self.config.scan_chunk_size,
            )
        return sequential_group_scan(
            G,
            snap_chunk_size=snap_c,
            snap_mode=snap_mode,
            boundary_mask=boundary_mask,
            snap_fn=snap_fn,
            precision=eff_prec,
            training=self.training,
        )

    def _run_delta_scan(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        q: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        eff_prec: str,
    ) -> torch.Tensor:
        if self.config.use_chunk_parallel_scan:
            return chunk_parallel_delta_scan(
                k, v, q, alpha, beta,
                precision=eff_prec,
                training=self.training,
                chunk_size=self.config.scan_chunk_size,
            )
        return sequential_delta_scan(
            k, v, q, alpha, beta, precision=eff_prec, training=self.training
        )

    def _resolve_snap(
        self, snap_mode_override: str, snap_chunk: int | None
    ) -> tuple[str, int | None]:
        cfg = self.config
        if snap_mode_override == "unsnapped":
            return "none", None
        if snap_mode_override == "snapped":
            mode = "fixed_chunk" if cfg.snap_mode == "none" else cfg.snap_mode
            chunk = snap_chunk if snap_chunk is not None else (cfg.snap_chunk_size or 8)
            return mode, chunk
        # "config"
        chunk = cfg.snap_chunk_size if snap_chunk is None else snap_chunk
        return cfg.snap_mode, chunk

    def _run_clock_torus(
        self,
        h: torch.Tensor,
        pad_mask: torch.Tensor | None,
        boundary_mask: torch.Tensor | None,
        snap_mode: str,
        snap_c: int | None,
        tracker_enabled: bool,
        eff_prec: str,
        ov: dict[str, Any],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        B, T, _ = h.shape
        cfg = self.config
        clk_out_dim = self.n_wreath_heads * self.d_head
        zero = h.new_zeros(())
        regs = {"reg_clk": zero, "reg_ortho": zero, "reg_o12": zero, "reg_cbeta": zero}

        if not tracker_enabled:
            return h.new_zeros((B, T, clk_out_dim)), regs

        ns = float(ov.get("clk_noise_std", 0.0))
        hb_dz = float(ov.get("clk_hb_deadzone", 0.0))
        cb_dz = float(ov.get("clk_beta_deadzone", cfg.clk_beta_deadzone))
        o12_w = float(ov.get("clk_o12_weight", cfg.clk_o12_weight))
        trap_w = float(ov.get("clk_anti_trap_weight", cfg.clk_anti_trap_weight))
        cbeta_sp_w = float(ov.get("clk_beta_sparsity_weight", cfg.clk_beta_sparsity_weight))
        max1_w = float(ov.get("clk_beta_max1_weight", cfg.clk_beta_max1_weight))
        reset_w = float(ov.get("clk_beta_beyond_first_weight", cfg.clk_beta_beyond_first_weight))

        # Maximal-Torus SO(2)^4 via disjoint 2D Householder pairs in float32
        raw_k = self.c_hh_k(h).float().view(B, T, self.clk_gear_reflections, self.clk_gear_dim)
        raw_b = self.c_hh_b(h).float()
        if self.training and ns > 0.0:
            raw_k = raw_k + torch.randn_like(raw_k) * ns
            raw_b = raw_b + torch.randn_like(raw_b) * ns

        n_blocks = self.clk_gear_dim // 2
        rk_blk = raw_k.reshape(B, T, n_blocks, -1, 2)
        half_k = max(1, rk_blk.shape[3] // 2)
        u_2d = F.normalize(rk_blk[:, :, :, :half_k].sum(dim=3), dim=-1, eps=1e-6)
        v_2d = F.normalize(rk_blk[:, :, :, half_k:].sum(dim=3), dim=-1, eps=1e-6)
        u_perp = torch.stack([-u_2d[..., 1], u_2d[..., 0]], dim=-1)
        alpha_2d = torch.atan2((v_2d * u_perp).sum(dim=-1), (v_2d * u_2d).sum(dim=-1))

        rb_extra = raw_b[:, :, n_blocks:].mean(dim=-1, keepdim=True) if raw_b.shape[-1] > n_blocks else None
        g_in = raw_b[:, :, :n_blocks] + (0.5 * rb_extra if rb_extra is not None else 0.0)
        g_blk = apply_deadzone_gate(g_in, zone=hb_dz, active=(hb_dz > 0.0))
        if pad_mask is not None:
            g_blk = g_blk * pad_mask.to(g_blk.dtype).view(B, T, 1)

        phi = g_blk * alpha_2d
        v_eff = torch.cos(phi).unsqueeze(-1) * u_2d + torch.sin(phi).unsqueeze(-1) * u_perp
        eye2 = torch.eye(2, device=h.device, dtype=torch.float32).view(1, 1, 1, 2, 2)
        Hu = eye2 - 2.0 * (u_2d.unsqueeze(-1) * u_2d.unsqueeze(-2))
        Hv = eye2 - 2.0 * (v_eff.unsqueeze(-1) * v_eff.unsqueeze(-2))
        R_blk = torch.matmul(Hv, Hu)  # Exact SO(2) per 2D plane

        eye = torch.eye(self.clk_gear_dim, device=h.device, dtype=torch.float32).view(
            1, 1, self.clk_gear_dim, self.clk_gear_dim
        )
        G = eye.expand(B, T, self.clk_gear_dim, self.clk_gear_dim).clone()
        for bm in range(n_blocks):
            s0 = 2 * bm
            G[:, :, s0 : s0 + 2, s0 : s0 + 2] = R_blk[:, :, bm]

        # Exact algebraic regularizers: ortho, G^12 = I closure, (G^4, G^6) anti-subgroup hinge
        gtg = torch.matmul(G.transpose(-1, -2), G)
        ortho = ((gtg - eye) ** 2).mean(dim=(-2, -1))
        G2 = torch.matmul(G, G)
        G4 = torch.matmul(G2, G2)
        G6 = torch.matmul(G4, G2)
        G12 = torch.matmul(G6, G6)
        dg = float(self.clk_gear_dim)
        diff1 = ((G - eye) ** 2).sum(dim=(-2, -1)) / dg
        o4 = ((G4 - eye) ** 2).sum(dim=(-2, -1)) / dg
        o6 = ((G6 - eye) ** 2).sum(dim=(-2, -1)) / dg
        o12 = ((G12 - eye) ** 2).sum(dim=(-2, -1)) / dg
        w_mv = (diff1 > 0.25).to(G.dtype)

        if pad_mask is not None:
            m_f = pad_mask.to(G.dtype)
            denom = m_f.sum().clamp(min=1.0)
            reg_clk = (ortho * m_f).sum() / denom
            ortho_m = ortho * m_f
            reg_ortho = ortho_m.sum(dim=1).mean() + ortho_m.amax(dim=1).mean()
            o12_m = o12 * m_f
            o12_loss = o12_m.sum(dim=1).mean() + o12_m.amax(dim=1).mean()
            w_mv = w_mv * m_f
            hb_mean = (g_blk * m_f.unsqueeze(-1)).sum() / (denom * float(n_blocks))
        else:
            reg_clk = ortho.mean()
            reg_ortho = ortho.sum(dim=1).mean() + ortho.amax(dim=1).mean()
            o12_loss = o12.sum(dim=1).mean() + o12.amax(dim=1).mean()
            hb_mean = g_blk.mean()

        reg_o12 = zero
        if o12_w > 0.0:
            reg_o12 = reg_o12 + o12_w * o12_loss
        if trap_w > 0.0:
            has_mv = (w_mv.sum() > 0.5).to(G.dtype)
            anti_o4_tok = F.relu(0.55 - o4) * w_mv
            anti_o4 = anti_o4_tok.sum(dim=1).mean() + anti_o4_tok.amax(dim=1).mean()
            o6_mv = torch.where(w_mv > 0.5, o6, o6.new_full((), -1.0))
            o6_sorted, _ = torch.sort(o6_mv, dim=1, descending=True)
            k_seq = (0.58 * w_mv.sum(dim=1, keepdim=True)).clamp(min=1.0)
            t_idx = torch.arange(T, device=o6.device, dtype=torch.float32).view(1, T)
            keep_top = ((t_idx < k_seq) & (o6_sorted >= 0.0)).to(torch.float32)
            anti_o6_tok = F.relu(0.55 - o6_sorted.clamp(min=0.0)) * keep_top
            anti_o6 = anti_o6_tok.sum(dim=1).mean() + anti_o6_tok.amax(dim=1).mean()
            reg_o12 = reg_o12 + trap_w * (has_mv * (anti_o4 + anti_o6)) + 0.015 * hb_mean

        Uc = self._run_group_scan(
            G.unsqueeze(1), snap_c, snap_mode, boundary_mask, snap_to_orthogonal, eff_prec
        ).squeeze(1)  # [B, T, d_g, d_g]

        k = F.normalize(self.c_k(h), dim=-1)
        v = self.c_v(h)
        bt = apply_deadzone_gate(self.c_beta(h).float(), zone=cb_dz, active=(cb_dz > 0.0))
        if pad_mask is not None:
            bt = bt * pad_mask.to(bt.dtype).unsqueeze(-1)

        # One-shot L_reset penalty
        cum_prev = (torch.cumsum(bt.detach(), dim=1) - bt.detach()).clamp(0.0, 1.0)
        rp = bt * cum_prev
        if pad_mask is not None:
            bt_m = bt * pad_mask.to(bt.dtype).unsqueeze(-1)
            rp = rp * pad_mask.to(rp.dtype).unsqueeze(-1)
            sp_mean = (bt_m.sum(dim=1) - bt_m.amax(dim=1)).mean()
        else:
            sp_mean = (bt.sum(dim=1) - bt.amax(dim=1)).mean()
        reg_cbeta = reset_w * (rp.sum(dim=1).mean() + rp.amax(dim=1).mean())
        if max1_w > 0.0:
            bt_rst = bt[:, 1:] if T > 1 else bt
            reg_cbeta = reg_cbeta + max1_w * ((1.0 - bt_rst.amax(dim=1)) ** 2).mean()
        if cbeta_sp_w > 0.0:
            reg_cbeta = reg_cbeta + cbeta_sp_w * sp_mean

        # Parallel scalar-affine clock state scan: S_t = (1-b_t) S_{t-1} + b_t (v_t ⊗ (U_t^T k_t))
        probes_norm = F.normalize(self.c_probes, dim=-1)
        Uc_f = Uc.to(h.dtype)
        k_eff = torch.einsum("btij,bti->btj", Uc_f, k)  # [B, T, d_g]
        w_flat = (v.unsqueeze(-1) * k_eff.unsqueeze(-2)).reshape(
            B, T, 1, self.clk_gear_v_dim * self.clk_gear_dim
        )
        init_s = h.new_zeros((B, 1, self.clk_gear_v_dim * self.clk_gear_dim))
        S_all = chunk_parallel_scalar_affine_scan(
            bt, w_flat, init_s,
            precision=eff_prec,
            training=self.training,
            chunk_size=cfg.scan_chunk_size,
        ).view(B, T, self.clk_gear_v_dim, self.clk_gear_dim).to(h.dtype)

        p_eff = torch.einsum("btij,ri->btrj", Uc_f, probes_norm.to(h.dtype))
        readout = torch.einsum("btvg,btrg->btrv", S_all, p_eff).reshape(B, T, -1)
        y_clk = self.c_out(readout)

        regs = {
            "reg_clk": reg_clk.to(h.dtype),
            "reg_ortho": (cfg.clk_ortho_weight * reg_ortho).to(h.dtype),
            "reg_o12": reg_o12.to(h.dtype),
            "reg_cbeta": reg_cbeta.to(h.dtype),
        }
        self.last_metrics = {
            "clk_o12_mean": float(o12.mean().detach().item()),
            "clk_ortho_mean": float(ortho.mean().detach().item()),
            "clk_cbeta_sum": float(bt.sum(dim=1).mean().detach().item()),
        }
        return y_clk, regs

    def _run_clock_crt(
        self,
        h: torch.Tensor,
        pad_mask: torch.Tensor | None,
        boundary_mask: torch.Tensor | None,
        snap_mode: str,
        snap_c: int | None,
        tracker_enabled: bool,
        eff_prec: str,
        ov: dict[str, Any],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        B, T, _ = h.shape
        cfg = self.config
        C_w = self.n_wreath_heads
        D_dials = self.n_dials
        zero = h.new_zeros(())
        regs = {"reg_clk": zero, "reg_ortho": zero, "reg_o12": zero, "reg_cbeta": zero}

        if not tracker_enabled:
            return h.new_zeros((B, T, C_w * self.d_head)), regs

        h_th = h * float(cfg.wreath_gate_scale)
        th = cfg.max_clk_angle * torch.tanh(self.w_clk_th(h_th)).view(B, T, C_w, D_dials)
        if pad_mask is not None:
            th = th * pad_mask.to(th.dtype).view(B, T, 1, 1)

        M_vec = torch.tensor(cfg.clock_moduli, device=h.device, dtype=th.dtype).view(1, 1, 1, D_dials)
        clk_tok = 0.5 * (1.0 - torch.cos(M_vec * th))
        if pad_mask is not None:
            m_f = pad_mask.to(clk_tok.dtype).view(B, T, 1, 1)
            reg_th = (clk_tok * m_f).sum() / (m_f.sum().clamp(min=1.0) * float(C_w * D_dials))
        else:
            reg_th = clk_tok.mean()

        R_clk = rot2d(th)  # [B, T, C_w, D_dials, 2, 2]
        u_dials = []
        for m_idx, M_val in enumerate(cfg.clock_moduli):
            R_m = R_clk[:, :, :, m_idx].permute(0, 2, 1, 3, 4)  # [B, C_w, T, 2, 2]
            snap_m = lambda U_in, _M=int(M_val): snap_rot2d_m(U_in, M=_M)
            U_m = self._run_group_scan(R_m, snap_c, snap_mode, boundary_mask, snap_m, eff_prec)
            u_dials.append(U_m.permute(0, 2, 1, 3, 4))
        U_clk = torch.stack(u_dials, dim=3).to(h.dtype)

        phi = cfg.max_clk_angle * torch.tanh(self.w_clk_phi(h)).view(B, T, C_w, D_dials)
        cb_dz = float(ov.get("clk_beta_deadzone", cfg.clk_beta_deadzone))
        c_beta = apply_deadzone_gate(
            self.w_clk_beta(h).view(B, T, C_w, D_dials), zone=cb_dz, active=(cb_dz > 0.0)
        )
        if pad_mask is not None:
            c_beta = c_beta * pad_mask.to(c_beta.dtype).view(B, T, 1, 1)

        phi_tok = c_beta.detach() * 0.5 * (1.0 - torch.cos(M_vec * phi))
        if pad_mask is not None:
            m_f = pad_mask.to(phi_tok.dtype).view(B, T, 1, 1)
            reg_phi = (phi_tok * m_f).sum() / (m_f.sum().clamp(min=1.0) * float(C_w * D_dials))
        else:
            reg_phi = phi_tok.mean()

        # One-shot L_reset penalty
        cum_prev = (torch.cumsum(c_beta.detach(), dim=1) - c_beta.detach()).clamp(0.0, 1.0)
        rp = c_beta * cum_prev
        if pad_mask is not None:
            rp = rp * pad_mask.to(rp.dtype).view(B, T, 1, 1)
        reg_cbeta = cfg.clk_beta_beyond_first_weight * (rp.sum(dim=1).mean() + rp.amax(dim=1).mean())

        reset_hand = torch.stack([torch.cos(phi), torch.sin(phi)], dim=-1)
        w_hand = torch.einsum("btwdji,btwdj->btwdi", U_clk, reset_hand)
        # Fixed [1, 0] initial dial hand (fixes v1.0 zero-init bug!)
        init_hand = torch.zeros((B, C_w * D_dials, 2), device=h.device, dtype=h.dtype)
        init_hand[..., 0] = 1.0
        S_clk = chunk_parallel_scalar_affine_scan(
            c_beta.reshape(B, T, C_w * D_dials),
            w_hand.reshape(B, T, C_w * D_dials, 2),
            init_hand,
            precision=eff_prec,
            training=self.training,
            chunk_size=cfg.scan_chunk_size,
        ).view(B, T, C_w, D_dials, 2).to(h.dtype)
        cur_hand = F.normalize(torch.einsum("btwdij,btwdj->btwdi", U_clk, S_clk), dim=-1, eps=1e-6)
        y_clk = self.clk_out_proj(cur_hand.reshape(B, T, C_w, 2 * D_dials)).reshape(
            B, T, C_w * self.d_head
        )
        regs = {"reg_clk": reg_th + reg_phi, "reg_ortho": zero, "reg_o12": zero, "reg_cbeta": reg_cbeta}
        self.last_metrics = {
            "crt_valley": float((reg_th + reg_phi).detach().item()),
            "crt_cbeta_sum": float(c_beta.sum(dim=1).mean().detach().item()),
        }
        return y_clk, regs

    def _run_swap_pass(
        self,
        h_swap: torch.Tensor,
        k_w_raw: torch.Tensor,
        q_w_raw: torch.Tensor,
        v_w: torch.Tensor,
        alpha_w: torch.Tensor,
        beta_w: torch.Tensor,
        pad_mask: torch.Tensor | None,
        boundary_mask: torch.Tensor | None,
        snap_mode: str,
        snap_c: int | None,
        tracker_enabled: bool,
        eff_prec: str,
        ov: dict[str, Any],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        B, T, _ = h_swap.shape
        cfg = self.config
        S_w = self.n_wreath_heads
        d_s = self.d_swap
        R = self.n_reflections
        zero = h_swap.new_zeros(())
        regs = {"reg_swap": zero, "reg_addr": zero, "swap_neg_mean": zero}

        k_swap = F.normalize(k_w_raw[:, :, :, :d_s], dim=-1)
        q_swap = F.normalize(q_w_raw[:, :, :, :d_s], dim=-1)

        if tracker_enabled:
            if cfg.addr_deadzone > 0.0:
                k_swap = apply_address_deadzone(
                    k_swap, active=True, hard_snap=cfg.addr_hard_snap, thresh=cfg.addr_deadzone
                )
                q_swap = apply_address_deadzone(
                    q_swap, active=True, hard_snap=cfg.addr_hard_snap, thresh=cfg.addr_deadzone
                )
            reg_addr = zero
            if cfg.use_addr_valley:
                k_u = F.normalize(k_w_raw[:, :, :, :d_s], dim=-1)
                addr_tok = beta_w.detach() * (1.0 - (k_u**4).sum(dim=-1))
                if pad_mask is not None:
                    m_f = pad_mask.to(addr_tok.dtype).unsqueeze(-1)
                    reg_addr = (addr_tok * m_f).sum() / (m_f.sum().clamp(min=1.0) * float(S_w))
                else:
                    reg_addr = addr_tok.mean()

            hb_dz = float(ov.get("hb_deadzone", cfg.hb_deadzone))
            raw_k = self.w_hh_k(h_swap).view(B, T, S_w, R, d_s)
            raw_b = self.w_hh_b(h_swap).view(B, T, S_w, R)
            hk = F.normalize(raw_k, dim=-1)
            hb = 2.0 * apply_deadzone_gate(raw_b, zone=hb_dz, active=(hb_dz > 0.0))
            if pad_mask is not None:
                hb = hb * pad_mask.to(hb.dtype).view(B, T, 1, 1)

            eye_s = torch.eye(d_s, device=h_swap.device, dtype=h_swap.dtype).view(1, 1, 1, d_s, d_s)
            G = eye_s.expand(B, T, S_w, d_s, d_s)
            for r in range(R):
                hk_r = hk[..., r, :]
                hb_r = hb[..., r].unsqueeze(-1).unsqueeze(-1)
                H_r = eye_s - hb_r * (hk_r.unsqueeze(-1) * hk_r.unsqueeze(-2))
                G = H_r if r == 0 else torch.matmul(H_r, G)

            neg_tok = F.relu(-G).mean(dim=(-2, -1))
            if pad_mask is not None:
                m_f = pad_mask.to(neg_tok.dtype).unsqueeze(-1)
                neg_masked = neg_tok * m_f
                swap_neg_mean = neg_masked.sum() / (m_f.sum().clamp(min=1.0) * float(S_w))
            else:
                neg_masked = neg_tok
                swap_neg_mean = neg_tok.mean()

            pm1_tok = (d_s - (G**4).sum(dim=(-2, -1))) / float(d_s)
            if cfg.use_ortho_valley:
                ortho_tok = (((G**2).sum(dim=-1) - 1.0) ** 2).mean(dim=-1)
                swap_tok = ortho_tok + pm1_tok
            else:
                swap_tok = pm1_tok
            if pad_mask is not None:
                m_f = pad_mask.to(swap_tok.dtype).unsqueeze(-1)
                reg_swap = (swap_tok * m_f).sum() / (m_f.sum().clamp(min=1.0) * float(S_w))
            else:
                reg_swap = swap_tok.mean()

            is_unsigned = self.role == "swap_unsigned"
            eff_nonneg_w = float(ov.get("swap_nonneg_weight", cfg.swap_nonneg_weight)) if is_unsigned else 0.0
            if eff_nonneg_w > 0.0:
                reg_neg_loss = neg_masked.sum(dim=1).mean() + neg_masked.amax(dim=1).mean()
                reg_swap = reg_swap + eff_nonneg_w * reg_neg_loss

            eff_pull_w = float(ov.get("swap_snap_pull_weight", cfg.swap_snap_pull_weight))
            if eff_pull_w > 0.0:
                G_snap = (
                    snap_to_exact_unsigned_perm(G) if is_unsigned else snap_to_exact_signed_perm(G)
                ).detach()
                pull_tok = ((G - G_snap) ** 2).mean(dim=(-2, -1)) + 2.0 * (G - G_snap).abs().mean(dim=(-2, -1))
                if pad_mask is not None:
                    pull_tok = pull_tok * pad_mask.to(pull_tok.dtype).unsqueeze(-1)
                reg_swap = reg_swap + eff_pull_w * (
                    pull_tok.sum(dim=1).mean() + pull_tok.amax(dim=1).mean()
                )

            eff_sbeta_w = float(ov.get("swap_beta_sparsity_weight", cfg.swap_beta_sparsity_weight))
            if eff_sbeta_w > 0.0:
                if pad_mask is not None:
                    m_f = pad_mask.to(beta_w.dtype).unsqueeze(-1)
                    reg_sb = (beta_w * m_f).sum() / (m_f.sum().clamp(min=1.0) * float(S_w))
                else:
                    reg_sb = beta_w.mean()
                reg_swap = reg_swap + eff_sbeta_w * reg_sb

            snap_fn = snap_to_exact_unsigned_perm if is_unsigned else snap_to_exact_signed_perm
            U_swap = self._run_group_scan(
                G.permute(0, 2, 1, 3, 4), snap_c, snap_mode, boundary_mask, snap_fn, eff_prec
            ).permute(0, 2, 1, 3, 4).to(h_swap.dtype)

            bk_eff = torch.einsum("btwij,btwi->btwj", U_swap, k_swap)
            bq_eff = torch.einsum("btwij,btwi->btwj", U_swap, q_swap)
            regs = {
                "reg_swap": cfg.swap_reg_weight * reg_swap,
                "reg_addr": cfg.swap_reg_weight * reg_addr,
                "swap_neg_mean": swap_neg_mean.detach(),
            }
            self.last_metrics = {
                "swap_valley": float(reg_swap.detach().item()),
                "swap_neg_mean": float(swap_neg_mean.detach().item()),
            }
        else:
            bk_eff, bq_eff = k_swap, q_swap

        y_swap = self._run_delta_scan(bk_eff, v_w, bq_eff, alpha_w, beta_w, eff_prec)
        return y_swap, regs

    def forward(
        self,
        x: torch.Tensor,
        *,
        tracker_enabled: bool = True,
        snap_mode_override: str = "config",
        snap_chunk: int | None = None,
        pad_mask: torch.Tensor | None = None,
        boundary_mask: torch.Tensor | None = None,
        precision_override: str | None = None,
        train_overrides: dict[str, Any] | None = None,
        wreath_out_delta: tuple[torch.Tensor, torch.Tensor] | None = None,
        mlp_down_delta: tuple[torch.Tensor, torch.Tensor] | None = None,
        depth_vec: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        B, T, D = x.shape
        cfg = self.config
        ov = train_overrides or {}
        eff_prec = str(precision_override or ov.get("precision", cfg.precision))
        snap_mode, snap_c = self._resolve_snap(snap_mode_override, snap_chunk)

        h = self.norm1(x + depth_vec if depth_vec is not None else x)
        if pad_mask is not None:
            h = h * pad_mask.to(h.dtype).unsqueeze(-1)

        zero = x.new_zeros(())
        reg_dict: dict[str, torch.Tensor] = {
            "reg_clk": zero,
            "reg_ortho": zero,
            "reg_o12": zero,
            "reg_cbeta": zero,
            "reg_swap": zero,
            "reg_addr": zero,
            "swap_neg_mean": zero,
        }

        if self.role == "deltanet":
            h_c = F.silu(self.conv(h.transpose(1, 2))[:, :, :T].transpose(1, 2))
            h_g = h_c if cfg.use_conv_in_gates else h
            q, k, v = self.qkv(h_c).chunk(3, dim=-1)
            q = F.normalize(q.view(B, T, self.n_heads, self.d_head), dim=-1)
            k = F.normalize(k.view(B, T, self.n_heads, self.d_head), dim=-1)
            v = v.view(B, T, self.n_heads, self.d_head)
            alpha = apply_alpha_gate(
                self.alpha_proj(h_g), zone=cfg.alpha_deadzone, mode=cfg.alpha_deadzone_mode
            )
            if cfg.std_alpha_max is not None:
                alpha = alpha.clamp(max=float(cfg.std_alpha_max))
            beta = torch.sigmoid(self.beta_proj(h_g))
            if pad_mask is not None:
                beta = beta * pad_mask.to(beta.dtype).unsqueeze(-1)
                alpha = torch.where(pad_mask.unsqueeze(-1), alpha, torch.ones_like(alpha))
            y = self._run_delta_scan(k, v, q, alpha, beta, eff_prec).reshape(B, T, D)

        elif self.role in ("clock_torus", "clock_crt"):
            if self.role == "clock_torus":
                y_clk, clk_regs = self._run_clock_torus(
                    h, pad_mask, boundary_mask, snap_mode, snap_c, tracker_enabled, eff_prec, ov
                )
            else:
                y_clk, clk_regs = self._run_clock_crt(
                    h, pad_mask, boundary_mask, snap_mode, snap_c, tracker_enabled, eff_prec, ov
                )
            reg_dict.update(clk_regs)

            if self.n_std_heads > 0:
                h_c = F.silu(self.conv(h.transpose(1, 2))[:, :, :T].transpose(1, 2))
                h_g = h_c if cfg.use_conv_in_gates else h
                q_s, k_s, v_s = self.qkv(h_c).chunk(3, dim=-1)
                q_s = F.normalize(q_s.view(B, T, self.n_std_heads, self.d_head), dim=-1)
                k_s = F.normalize(k_s.view(B, T, self.n_std_heads, self.d_head), dim=-1)
                v_s = v_s.view(B, T, self.n_std_heads, self.d_head)
                alpha_s = apply_alpha_gate(
                    self.alpha_proj(h_g), zone=cfg.alpha_deadzone, mode=cfg.alpha_deadzone_mode
                )
                if cfg.std_alpha_max is not None:
                    alpha_s = alpha_s.clamp(max=float(cfg.std_alpha_max))
                beta_s = torch.sigmoid(self.beta_proj(h_g))
                if pad_mask is not None:
                    beta_s = beta_s * pad_mask.to(beta_s.dtype).unsqueeze(-1)
                    alpha_s = torch.where(pad_mask.unsqueeze(-1), alpha_s, torch.ones_like(alpha_s))
                y_std = self._run_delta_scan(k_s, v_s, q_s, alpha_s, beta_s, eff_prec).reshape(
                    B, T, self.n_std_heads * self.d_head
                )
                y = torch.cat([y_clk, y_std], dim=-1)
            else:
                y = y_clk

        else:  # swap_unsigned | swap_signed
            h_c = (
                F.silu(self.conv(h.transpose(1, 2))[:, :, :T].transpose(1, 2))
                if self._need_conv
                else h
            )
            h_w = h_c if cfg.use_conv_in_wreath else h
            h_g = h_c if cfg.use_conv_in_gates else h
            q_u, k_u, v_u = self.qkv(h_w).chunk(3, dim=-1)
            q_all = q_u.view(B, T, self.n_heads, self.d_head)
            k_all = k_u.view(B, T, self.n_heads, self.d_head)
            v_all = v_u.view(B, T, self.n_heads, self.d_head)

            S_w = self.n_wreath_heads
            if cfg.wreath_alpha_one:
                alpha_w = h.new_ones((B, T, S_w))
                alpha_s_raw = (
                    apply_alpha_gate(
                        self.alpha_proj(h_g), zone=cfg.alpha_deadzone, mode=cfg.alpha_deadzone_mode
                    )
                    if self.n_std_heads > 0
                    else None
                )
            else:
                alpha_all = apply_alpha_gate(
                    self.alpha_proj(h_g), zone=cfg.alpha_deadzone, mode=cfg.alpha_deadzone_mode
                )
                alpha_w = alpha_all[:, :, :S_w]
                alpha_s_raw = alpha_all[:, :, S_w:] if self.n_std_heads > 0 else None

            eff_beta_dz = float(ov.get("beta_deadzone", cfg.beta_deadzone))
            beta_all = apply_deadzone_gate(
                self.beta_proj(h_g), zone=eff_beta_dz, active=(eff_beta_dz > 0.0)
            )
            if pad_mask is not None:
                beta_all = beta_all * pad_mask.to(beta_all.dtype).unsqueeze(-1)
                alpha_w = torch.where(pad_mask.unsqueeze(-1), alpha_w, torch.ones_like(alpha_w))
            beta_w = beta_all[:, :, :S_w]

            # Pass 1 (and optional Pass 2 shared multi-hop conditional refinement!)
            h_sw_in = h_w
            y_swap, sw_regs = self._run_swap_pass(
                h_sw_in,
                k_all[:, :, :S_w],
                q_all[:, :, :S_w],
                v_all[:, :, :S_w],
                alpha_w,
                beta_w,
                pad_mask,
                boundary_mask,
                snap_mode,
                snap_c,
                tracker_enabled,
                eff_prec,
                ov,
            )
            for _rp in range(1, cfg.wreath_refine_passes):
                # Shift previous-pass state by 1 token to preserve strict causality!
                y_prev = F.pad(y_swap.reshape(B, T, S_w * self.d_head)[:, :-1], (0, 0, 1, 0))
                h_sw_in = h_w + 0.5 * self.refine_fuse(torch.cat([h_w, y_prev], dim=-1))
                if pad_mask is not None:
                    h_sw_in = h_sw_in * pad_mask.to(h_sw_in.dtype).unsqueeze(-1)
                y_swap, sw_regs_p = self._run_swap_pass(
                    h_sw_in,
                    k_all[:, :, :S_w],
                    q_all[:, :, :S_w],
                    v_all[:, :, :S_w],
                    alpha_w,
                    beta_w,
                    pad_mask,
                    boundary_mask,
                    snap_mode,
                    snap_c,
                    tracker_enabled,
                    eff_prec,
                    ov,
                )
                sw_regs = {
                    k_r: 0.5 * (sw_regs[k_r] + sw_regs_p[k_r]) for k_r in sw_regs
                }
            reg_dict.update(sw_regs)

            if self.n_std_heads > 0:
                q_c, k_c, v_c = self.qkv(h_c).chunk(3, dim=-1)
                q_s = F.normalize(q_c.view(B, T, self.n_heads, self.d_head)[:, :, S_w:], dim=-1)
                k_s = F.normalize(k_c.view(B, T, self.n_heads, self.d_head)[:, :, S_w:], dim=-1)
                v_s = v_c.view(B, T, self.n_heads, self.d_head)[:, :, S_w:]
                assert alpha_s_raw is not None
                alpha_s = alpha_s_raw
                if cfg.std_alpha_max is not None:
                    alpha_s = alpha_s.clamp(max=float(cfg.std_alpha_max))
                if pad_mask is not None:
                    alpha_s = torch.where(pad_mask.unsqueeze(-1), alpha_s, torch.ones_like(alpha_s))
                y_std = self._run_delta_scan(
                    k_s, v_s, q_s, alpha_s, beta_all[:, :, S_w:], eff_prec
                )
                y = torch.cat([y_swap, y_std], dim=2).reshape(B, T, D)
            else:
                y = y_swap.reshape(B, T, D)

        reg_loss = (
            reg_dict["reg_clk"]
            + reg_dict["reg_ortho"]
            + reg_dict["reg_o12"]
            + reg_dict["reg_cbeta"]
            + reg_dict["reg_swap"]
            + reg_dict["reg_addr"]
        )

        x = x + self.out_proj(y, delta=wreath_out_delta, precision_override=eff_prec)
        x = x + self.mlp(
            self.norm2(x),
            mlp_down_delta=mlp_down_delta,
            precision_override=eff_prec,
        )
        return x, reg_loss, reg_dict
