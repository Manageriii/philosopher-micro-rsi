"""Composable neural building blocks and MPS-safe FastWeightLinear hooks for philosopher_v2."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from philosopher_v2.quantization import cast_precision, fp8_linear


class FastWeightLinear(nn.Module):
    """Linear layer with MPS-safe functional low-rank fast-weight delta injection.

    Supports:
      - Standard linear forward (`delta=None`)
      - Shared low-rank delta `delta = (A, B)` with `A: [r, in]`, `B: [out, r]`
      - Per-batch-item low-rank delta `A: [B, r, in]`, `B: [B, out, r]` with full
        end-to-end meta-gradients (zero `torch.func` MPS hazards!)
      - In-place persistent merge `apply_delta_(A, B, alpha)` and `revert_delta_()`.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = False) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.linear = nn.Linear(self.in_features, self.out_features, bias=bias)
        self._backup_weight: torch.Tensor | None = None

    @property
    def weight(self) -> nn.Parameter:
        return self.linear.weight

    @property
    def bias(self) -> nn.Parameter | None:
        return self.linear.bias

    def forward(
        self,
        x: torch.Tensor,
        delta: tuple[torch.Tensor, torch.Tensor] | None = None,
        precision_override: str | None = None,
    ) -> torch.Tensor:
        if precision_override == "fp8_sim":
            y = fp8_linear(x, self.linear.weight, self.linear.bias, use_ste=self.training)
        elif precision_override == "bf16":
            y = F.linear(
                x.to(torch.bfloat16),
                self.linear.weight.to(torch.bfloat16),
                self.linear.bias.to(torch.bfloat16) if self.linear.bias is not None else None,
            ).to(x.dtype)
        else:
            y = self.linear(x)

        if delta is None:
            return y

        A, B_mat = delta
        if A.ndim == 2 and B_mat.ndim == 2:
            # Shared delta: A [r, in], B [out, r]
            low = F.linear(x, A.to(x.dtype))
            upd = F.linear(low, B_mat.to(x.dtype))
            return y + upd

        if A.ndim == 3 and B_mat.ndim == 3:
            # Per-batch-item delta: A [B, r, in], B [B, out, r]
            B_sz = x.shape[0]
            if A.shape[0] != B_sz or B_mat.shape[0] != B_sz:
                raise ValueError(
                    f"Batched fast_delta batch size mismatch: x={B_sz}, A={A.shape[0]}, B={B_mat.shape[0]}"
                )
            orig_shape = x.shape
            x_2d = x.reshape(B_sz, -1, self.in_features)
            low = torch.bmm(x_2d, A.to(x.dtype).transpose(1, 2))  # [B, N, r]
            upd = torch.bmm(low, B_mat.to(x.dtype).transpose(1, 2))  # [B, N, out]
            return y + upd.reshape(*orig_shape[:-1], self.out_features)

        raise ValueError(
            f"fast_delta (A, B) must both be 2D or both be 3D; got A={tuple(A.shape)}, B={tuple(B_mat.shape)}"
        )

    @torch.no_grad()
    def apply_delta_(
        self, A: torch.Tensor, B_mat: torch.Tensor, alpha: float = 1.0
    ) -> None:
        """Permanently merges `alpha * (B @ A)` into weight (saving a revert snapshot)."""
        if self._backup_weight is None:
            self._backup_weight = self.linear.weight.detach().clone()
        if A.ndim == 3:
            # Mean across batch if a batched delta is merged persistently
            patch = torch.bmm(B_mat.float(), A.float()).mean(dim=0)
        else:
            patch = torch.matmul(B_mat.float(), A.float())
        self.linear.weight.add_(patch.to(self.linear.weight.dtype), alpha=float(alpha))

    @torch.no_grad()
    def revert_delta_(self) -> bool:
        """Restores pre-merge weight if `apply_delta_` was previously called."""
        if self._backup_weight is None:
            return False
        self.linear.weight.copy_(self._backup_weight)
        self._backup_weight = None
        return True


class SwiGLU(nn.Module):
    """Dense SwiGLU feed-forward block with FastWeightLinear down-projection."""

    def __init__(self, d_model: int, mult: float = 2.5) -> None:
        super().__init__()
        hid = max(16, int(round(d_model * mult)))
        self.w12 = nn.Linear(d_model, 2 * hid, bias=False)
        self.w3 = FastWeightLinear(hid, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        mlp_down_delta: tuple[torch.Tensor, torch.Tensor] | None = None,
        precision_override: str | None = None,
    ) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(
            F.silu(a) * b,
            delta=mlp_down_delta,
            precision_override=precision_override,
        )


class StableLatentMoE(nn.Module):
    """Shared + Top-K LatentMoE block (for exp1 Dense SwiGLU vs MoE ablation)."""

    def __init__(
        self,
        d_model: int,
        n_experts: int = 4,
        top_k: int = 2,
        d_lat: int = 64,
    ) -> None:
        super().__init__()
        self.n_experts = int(n_experts)
        self.top_k = min(int(top_k), self.n_experts)
        self.d_lat = int(d_lat)
        self.shared_up = nn.Linear(d_model, d_model * 2, bias=False)
        self.shared_down = FastWeightLinear(d_model * 2, d_model, bias=False)
        self.router = nn.Linear(d_model, self.n_experts, bias=False)
        self.exp_up = nn.Linear(d_model, self.n_experts * self.d_lat, bias=False)
        self.exp_down = FastWeightLinear(self.n_experts * self.d_lat, d_model, bias=False)
        nn.init.normal_(self.exp_down.weight, std=0.02)
        self.last_loads = torch.zeros(self.n_experts)

    def forward(
        self,
        x: torch.Tensor,
        mlp_down_delta: tuple[torch.Tensor, torch.Tensor] | None = None,
        precision_override: str | None = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        sh_out = self.shared_down(
            F.silu(self.shared_up(x)),
            delta=mlp_down_delta,
            precision_override=precision_override,
        )
        r_logits = self.router(F.normalize(x, dim=-1)) * 3.0
        probs = F.softmax(r_logits, dim=-1)
        top_w, top_idx = probs.topk(self.top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        mask = torch.zeros_like(probs).scatter_(-1, top_idx, top_w)
        with torch.no_grad():
            self.last_loads = (mask > 0).float().mean(dim=(0, 1)).detach().cpu()
        lat = F.silu(self.exp_up(x)).view(B, T, self.n_experts, self.d_lat)
        lat_gated = (lat * mask.unsqueeze(-1)).reshape(B, T, self.n_experts * self.d_lat)
        return sh_out + self.exp_down(lat_gated, precision_override=precision_override)


class TaskSpecialistBank(nn.Module):
    """Prompt-routed Top-2 specialist FFN bank (ablatable in exp1)."""

    def __init__(
        self,
        d_model: int,
        n_spec: int = 4,
        d_hid: int = 96,
        detach_router: bool = False,
    ) -> None:
        super().__init__()
        self.n_spec = int(n_spec)
        self.d_hid = int(d_hid)
        self.detach_router = bool(detach_router)
        self.norm = nn.RMSNorm(d_model)
        self.task_router = nn.Linear(d_model, self.n_spec)
        self.spec_up = nn.Linear(d_model, self.n_spec * self.d_hid)
        self.spec_down = FastWeightLinear(self.n_spec * self.d_hid, d_model, bias=False)
        nn.init.normal_(self.spec_down.weight, std=0.01)
        self.last_spec_weights = torch.zeros(self.n_spec)

    def forward(
        self,
        z: torch.Tensor,
        p_state: torch.Tensor,
        delta: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        B, T, _ = z.shape
        r_in = p_state.detach() if self.detach_router else p_state
        r_logits = self.task_router(F.normalize(r_in, dim=-1)) * 3.0
        probs = F.softmax(r_logits, dim=-1)
        top_w, top_idx = probs.topk(min(2, self.n_spec), dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        mask = torch.zeros_like(probs).scatter_(-1, top_idx, top_w)
        with torch.no_grad():
            self.last_spec_weights = mask.mean(dim=0).detach().cpu()
        h = self.norm(z)
        act = F.silu(self.spec_up(h)).view(B, T, self.n_spec, self.d_hid)
        gated = (act * mask.view(B, 1, self.n_spec, 1)).reshape(B, T, self.n_spec * self.d_hid)
        return z + self.spec_down(gated, delta=delta)


class Engram2Gram(nn.Module):
    """Pad-masked 2-gram hash memory table (ablatable in exp1)."""

    def __init__(self, d_model: int, n_buckets: int = 512) -> None:
        super().__init__()
        self.n_buckets = int(n_buckets)
        self.table = nn.Embedding(self.n_buckets, d_model)
        nn.init.normal_(self.table.weight, std=0.02)
        self.gate = nn.Parameter(torch.tensor(0.25))

    def forward(
        self,
        input_ids: torch.Tensor,
        mod_ids: torch.Tensor | None = None,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        prev_ids = F.pad(input_ids[:, :-1], (1, 0), value=0)
        m = mod_ids if mod_ids is not None else torch.zeros_like(input_ids)
        idx = (prev_ids * 37 + m * 13 + (input_ids % 31)) % self.n_buckets
        out = self.table(idx) * (0.25 * torch.tanh(self.gate))
        if pad_mask is not None:
            out = out * pad_mask.to(out.dtype).unsqueeze(-1)
        return out


class PointwiseV1Block(nn.Module):
    """Faithful pointwise-only block (used ONLY in exp1 V0 baseline to isolate fake depth)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.in_uv = nn.Linear(d_model, 2 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        nn.init.normal_(self.out_proj.weight, std=0.01)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        x: torch.Tensor,
        depth_vec: torch.Tensor | None = None,
        scale: torch.Tensor | float = 1.0,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.norm(x + depth_vec if depth_vec is not None else x)
        u, gate = self.in_uv(h).chunk(2, dim=-1)
        y = x + scale * self.out_proj(F.silu(u) * torch.sigmoid(gate))
        if pad_mask is not None:
            y = y * pad_mask.to(y.dtype).unsqueeze(-1)
        return y


def apply_rope(
    x: torch.Tensor, base: float = 10000.0, offset: int = 0
) -> torch.Tensor:
    """Applies Rotary Position Embedding to `[B, H, T, d_head]` (CPU & MPS safe)."""
    _, _, T, D = x.shape
    half = D // 2
    inv_freq = 1.0 / (
        base ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / float(half))
    )
    pos = torch.arange(offset, offset + T, device=x.device, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq).view(1, 1, T, half)
    c, s = torch.cos(angles).to(x.dtype), torch.sin(angles).to(x.dtype)
    x0, x1 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1).reshape_as(x)


def _alibi_slopes(n_heads: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    exps = torch.arange(1, n_heads + 1, device=device, dtype=torch.float32)
    slopes = torch.pow(2.0, -8.0 * exps / float(n_heads))
    return slopes.to(dtype).view(1, n_heads, 1, 1)


def build_ffn(
    d_model: int,
    ffn_type: str = "swiglu",
    mlp_mult: float = 2.5,
    moe_n_experts: int = 4,
    moe_top_k: int = 2,
    moe_d_lat: int = 64,
) -> nn.Module:
    if ffn_type == "swiglu":
        return SwiGLU(d_model, mult=mlp_mult)
    if ffn_type == "latent_moe":
        return StableLatentMoE(
            d_model, n_experts=moe_n_experts, top_k=moe_top_k, d_lat=moe_d_lat
        )
    raise ValueError(f"Unknown ffn_type: {ffn_type!r}")


class CausalAttentionBlock(nn.Module):
    """Causal Full or Sliding-Window Attention + FFN block with FastWeightLinear hooks."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        pos_encoding: str = "rope_sliding",
        rope_base: float = 10000.0,
        attn_window: int | None = 24,
        ffn_type: str = "swiglu",
        mlp_mult: float = 2.5,
        moe_n_experts: int = 4,
        moe_top_k: int = 2,
        moe_d_lat: int = 64,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.pos_encoding = pos_encoding
        self.rope_base = float(rope_base)
        self.attn_window = attn_window
        self.dropout = float(dropout)

        self.norm1 = nn.RMSNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.out_proj = FastWeightLinear(self.d_model, self.d_model, bias=False)
        self.norm2 = nn.RMSNorm(self.d_model)
        self.mlp = build_ffn(
            self.d_model,
            ffn_type=ffn_type,
            mlp_mult=mlp_mult,
            moe_n_experts=moe_n_experts,
            moe_top_k=moe_top_k,
            moe_d_lat=moe_d_lat,
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        precision_override: str | None = None,
        attn_o_delta: tuple[torch.Tensor, torch.Tensor] | None = None,
        mlp_down_delta: tuple[torch.Tensor, torch.Tensor] | None = None,
        depth_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x + depth_vec if depth_vec is not None else x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        if self.pos_encoding in ("rope", "rope_sliding"):
            q = apply_rope(q, base=self.rope_base)
            k = apply_rope(k, base=self.rope_base)
        elif self.pos_encoding in ("nope", "alibi"):
            pass
        else:
            raise ValueError(f"Unknown pos_encoding: {self.pos_encoding!r}")

        if precision_override and precision_override != "fp32":
            q = cast_precision(q, precision_override, use_ste=self.training)
            k = cast_precision(k, precision_override, use_ste=self.training)
            v = cast_precision(v, precision_override, use_ste=self.training)

        window = self.attn_window
        if self.pos_encoding == "rope_sliding" and window is None:
            window = 24

        need_explicit_mask = (
            attention_mask is not None
            or window is not None
            or self.pos_encoding == "alibi"
        )
        drop_p = self.dropout if self.training else 0.0

        if not need_explicit_mask:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=True)
        else:
            idx = torch.arange(T, device=x.device)
            diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # i - j
            allowed = diff >= 0
            if window is not None:
                allowed = allowed & (diff < int(window))
            allowed = allowed.view(1, 1, T, T).expand(B, 1, T, T)

            if attention_mask is not None:
                key_valid = attention_mask.bool().view(B, 1, 1, T)
                allowed = allowed & key_valid
                eye = torch.eye(T, device=x.device, dtype=torch.bool).view(1, 1, T, T)
                no_valid = ~allowed.any(dim=-1, keepdim=True)
                allowed = torch.where(no_valid, eye, allowed)

            if self.pos_encoding == "alibi":
                slopes = _alibi_slopes(self.n_heads, x.device, q.dtype)
                dist = diff.clamp(min=0).to(q.dtype).view(1, 1, T, T)
                bias = -slopes * dist
                neg_inf = torch.full_like(bias, -1e4 if q.dtype == torch.bfloat16 else -1e9)
                attn_mask = torch.where(allowed.expand(B, self.n_heads, T, T), bias, neg_inf)
                y = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False
                )
            else:
                y = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=allowed, dropout_p=drop_p, is_causal=False
                )

        y = y.to(x.dtype).transpose(1, 2).reshape(B, T, D)
        x = x + self.out_proj(y, delta=attn_o_delta, precision_override=precision_override)
        x = x + self.mlp(
            self.norm2(x),
            mlp_down_delta=mlp_down_delta,
            precision_override=precision_override,
        )
        return x


class DiffusionDecoderBlock(nn.Module):
    """Self-Attn + Prompt Cross-Attn + FFN block for Block-Diffusion & Semi-AR Diffusion."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        ffn_type: str = "swiglu",
        mlp_mult: float = 2.5,
        moe_n_experts: int = 4,
        moe_top_k: int = 2,
        moe_d_lat: int = 64,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads

        self.norm_self = nn.RMSNorm(self.d_model)
        self.self_qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.self_out = FastWeightLinear(self.d_model, self.d_model, bias=False)

        self.norm_cross = nn.RMSNorm(self.d_model)
        self.cross_q = nn.Linear(self.d_model, self.d_model, bias=False)
        self.cross_out = FastWeightLinear(self.d_model, self.d_model, bias=False)

        self.norm_mlp = nn.RMSNorm(self.d_model)
        self.mlp = build_ffn(
            self.d_model,
            ffn_type=ffn_type,
            mlp_mult=mlp_mult,
            moe_n_experts=moe_n_experts,
            moe_top_k=moe_top_k,
            moe_d_lat=moe_d_lat,
        )

    def forward(
        self,
        x: torch.Tensor,
        mem_k: torch.Tensor,
        mem_v: torch.Tensor,
        self_attn_mask: torch.Tensor | None = None,
        mem_valid_mask: torch.Tensor | None = None,
        precision_override: str | None = None,
        attn_o_delta: tuple[torch.Tensor, torch.Tensor] | None = None,
        mlp_down_delta: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        H, dh = self.n_heads, self.d_head
        M = mem_k.shape[1]

        # 1. Self-attention (bidirectional or block-causal zone mask)
        hs = self.norm_self(x)
        q, k, v = self.self_qkv(hs).chunk(3, dim=-1)
        q = q.view(B, T, H, dh).transpose(1, 2)
        k = k.view(B, T, H, dh).transpose(1, 2)
        v = v.view(B, T, H, dh).transpose(1, 2)
        if precision_override and precision_override != "fp32":
            q = cast_precision(q, precision_override, use_ste=self.training)
            k = cast_precision(k, precision_override, use_ste=self.training)
            v = cast_precision(v, precision_override, use_ste=self.training)
        ys = F.scaled_dot_product_attention(q, k, v, attn_mask=self_attn_mask, is_causal=False)
        ys = ys.to(x.dtype).transpose(1, 2).reshape(B, T, D)
        x = x + self.self_out(ys, delta=attn_o_delta, precision_override=precision_override)

        # 2. Cross-attention to encoder memory slots (mem_k, mem_v)
        hc = self.norm_cross(x)
        qc = self.cross_q(hc).view(B, T, H, dh).transpose(1, 2)
        kc = mem_k.view(B, M, H, dh).transpose(1, 2)
        vc = mem_v.view(B, M, H, dh).transpose(1, 2)
        if precision_override and precision_override != "fp32":
            qc = cast_precision(qc, precision_override, use_ste=self.training)
            kc = cast_precision(kc, precision_override, use_ste=self.training)
            vc = cast_precision(vc, precision_override, use_ste=self.training)
        c_mask = None
        if mem_valid_mask is not None:
            # mem_valid_mask: [B, M] bool
            c_mask = mem_valid_mask.bool().view(B, 1, 1, M).expand(B, 1, T, M)
            no_valid = ~c_mask.any(dim=-1, keepdim=True)
            if no_valid.any():
                c_mask = c_mask.clone()
                c_mask[..., 0] = c_mask[..., 0] | no_valid.squeeze(-1)
        yc = F.scaled_dot_product_attention(qc, kc, vc, attn_mask=c_mask, is_causal=False)
        yc = yc.to(x.dtype).transpose(1, 2).reshape(B, T, D)
        x = x + self.cross_out(yc, precision_override=precision_override)

        # 3. FFN
        x = x + self.mlp(
            self.norm_mlp(x),
            mlp_down_delta=mlp_down_delta,
            precision_override=precision_override,
        )
        return x


class ConfidenceHead(nn.Module):
    """Calibrated correctness-logit head reading `[prompt_state, output_summary]`."""

    def __init__(self, d_model: int, detach_backbone: bool = True) -> None:
        super().__init__()
        self.detach_backbone = bool(detach_backbone)
        hid = max(32, d_model // 2)
        self.net = nn.Sequential(
            nn.RMSNorm(2 * d_model),
            nn.Linear(2 * d_model, hid),
            nn.SiLU(),
            nn.Linear(hid, 1),
        )

    def forward(
        self,
        prompt_state: torch.Tensor,
        output_summary: torch.Tensor,
        detach_override: bool | None = None,
    ) -> torch.Tensor:
        do_detach = self.detach_backbone if detach_override is None else bool(detach_override)
        feat = torch.cat([prompt_state, output_summary], dim=-1)
        if do_detach:
            feat = feat.detach()
        return self.net(feat).squeeze(-1)  # [B]
