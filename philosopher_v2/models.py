"""Unified Philosopher v2.0 Model supporting AR, Block-Diffusion, and Semi-AR Diffusion.

Implements the exact shared contract locked with `rsi-engineer` for Phase 1 & Phase 2:
  - `forward(...) -> ForwardOutput`
  - `compute_logprobs(...) -> LogProbOutput` (and alias `compute_sequence_logprobs`)
  - `generate(...) -> GenerationOutput` (and alias `generate_rollouts`)
  - Same-checkpoint causal ablations: `tracker_enabled`, `snap_mode_override`, `think_corrupt`
  - Weight-Space Programming hooks: `editable_modules()`, `lora_target_specs()`,
    per-batch-item & shared `fast_deltas` with end-to-end meta-gradients,
    `apply_fast_deltas_()` / `revert_fast_deltas_()`, `snapshot_weights()` / `restore_weights()`,
    and `extract_diagnosis_embedding()`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from philosopher_v2.blocks import (
    CausalAttentionBlock,
    ConfidenceHead,
    DiffusionDecoderBlock,
    Engram2Gram,
    FastWeightLinear,
    PointwiseV1Block,
    TaskSpecialistBank,
)
from philosopher_v2.config import PhilosopherV2Config
from philosopher_v2.wreath_gears import LayerRole, WreathV2Layer


# =====================================================================
# 1. Shared Output Dataclasses
# =====================================================================
@dataclass
class ForwardOutput:
    logits: torch.Tensor
    mod_logits: torch.Tensor | None
    pass_logits: list[torch.Tensor] | None
    hidden: torch.Tensor
    confidence_logit: torch.Tensor | None
    reg_loss: torch.Tensor
    reg_components: dict[str, torch.Tensor]
    probes: dict[str, torch.Tensor] | None
    aux_stats: dict[str, Any] = field(default_factory=dict)
    prompt_state: torch.Tensor | None = None


@dataclass
class LogProbOutput:
    token_logprobs: torch.Tensor  # [B, T_resp]
    seq_logprob: torch.Tensor  # [B]
    token_entropy: torch.Tensor  # [B, T_resp]
    logits: torch.Tensor  # [B, T_resp, V]
    mod_logits: torch.Tensor | None
    reg_loss: torch.Tensor
    confidence_logit: torch.Tensor | None
    pooled_hidden: torch.Tensor | None = None  # [B, d_model]
    prompt_state: torch.Tensor | None = None  # [B, d_model]


@dataclass
class GenerationOutput:
    token_ids: torch.Tensor  # [B, K, T_resp]
    mod_ids: torch.Tensor | None  # [B, K, T_resp] or None
    texts: list[list[str]] | None
    think_texts: list[list[str]] | None
    ans_texts: list[list[str]] | None
    token_logprobs: torch.Tensor | None  # [B, K, T_resp]
    seq_logprobs: torch.Tensor | None  # [B, K]
    resp_mask: torch.Tensor  # [B, K, T_resp] bool
    think_mask: torch.Tensor  # [B, K, T_resp] bool
    ans_mask: torch.Tensor  # [B, K, T_resp] bool
    conf_logits: torch.Tensor | None  # [B, K]
    confidence_scores: torch.Tensor | None  # [B, K] sigmoid(conf_logits)
    token_entropies: torch.Tensor | None  # [B, K, T_resp]
    prompt_state: torch.Tensor | None  # [B, d_model]


# =====================================================================
# 2. Unified PhilosopherV2Model
# =====================================================================
class PhilosopherV2Model(nn.Module):
    """Unified Philosopher v2.0 backbone supporting AR, Block-Diffusion, and Semi-AR."""

    def __init__(self, config: PhilosopherV2Config) -> None:
        super().__init__()
        self.config = config
        D = config.d_model

        # ---- Input embeddings ----
        self.base_emb = nn.Embedding(config.vocab_size, D)
        if config.emb_init_std is not None:
            nn.init.normal_(self.base_emb.weight, std=float(config.emb_init_std))
        self.mod_emb = (
            nn.Embedding(config.mod_vocab_size, D) if config.is_dual_stream else None
        )
        if self.mod_emb is not None:
            nn.init.normal_(self.mod_emb.weight, std=0.02)
        self.engram = (
            Engram2Gram(D, n_buckets=config.engram_buckets) if config.use_engram else None
        )

        # ---- Backbone / Encoder layers ----
        self.enc_blocks = nn.ModuleList()
        self.enc_block_types: list[str] = []
        if config.enc_mixing_mode == "pointwise_v1":
            # Reproduces v1.0 pointwise-only encoder + optional disconnected h_deep
            self.v1_prompt_conv = nn.Conv1d(D, D, kernel_size=4, padding=3, groups=D)
            self.v1_prompt_conv_proj = nn.Linear(D, D)
            for _ in range(config.n_unique_blocks):
                self.enc_blocks.append(PointwiseV1Block(D))
                self.enc_block_types.append("pointwise_v1")
            # Final single Wreath/DeltaNet readout layer
            final_role: LayerRole = (
                "swap_unsigned"
                if (config.use_wreath and config.wreath_swap_mode == "unsigned_householder")
                else ("swap_signed" if config.use_wreath else "deltanet")
            )
            self.v1_readout_layer = WreathV2Layer(config, role=final_role, layer_idx=config.n_layers)
        else:
            for idx in range(config.n_unique_blocks):
                if idx in config.attn_layers:
                    blk = CausalAttentionBlock(
                        d_model=D,
                        n_heads=config.n_heads,
                        pos_encoding=config.pos_encoding,
                        rope_base=config.rope_base,
                        attn_window=config.attn_window,
                        ffn_type=config.ffn_type,
                        mlp_mult=config.mlp_mult,
                        moe_n_experts=config.moe_n_experts,
                        moe_top_k=config.moe_top_k,
                        moe_d_lat=config.moe_d_lat,
                        dropout=config.dropout,
                    )
                    self.enc_blocks.append(blk)
                    self.enc_block_types.append("attn")
                else:
                    role = self._resolve_linear_role(idx)
                    if config.enc_mixing_mode == "attn_hybrid" and role == "deltanet":
                        blk = CausalAttentionBlock(
                            d_model=D,
                            n_heads=config.n_heads,
                            pos_encoding=config.pos_encoding,
                            rope_base=config.rope_base,
                            attn_window=config.attn_window,
                            ffn_type=config.ffn_type,
                            mlp_mult=config.mlp_mult,
                            moe_n_experts=config.moe_n_experts,
                            moe_top_k=config.moe_top_k,
                            moe_d_lat=config.moe_d_lat,
                            dropout=config.dropout,
                        )
                        self.enc_blocks.append(blk)
                        self.enc_block_types.append("attn")
                    else:
                        self.enc_blocks.append(WreathV2Layer(config, role=role, layer_idx=idx))
                        self.enc_block_types.append(role)

        # Recursive depth embeddings when loop_repeats > 1 (or pointwise_v1)
        if config.loop_repeats > 1 or config.enc_mixing_mode == "pointwise_v1":
            self.enc_depth_emb = nn.Parameter(torch.randn(config.n_layers, 1, 1, D) * 0.02)
        else:
            self.enc_depth_emb = None

        if config.residual_type == "attnres_mhc":
            self.enc_mhc_scales = nn.Parameter(torch.full((config.n_layers,), 0.5))
        else:
            self.enc_mhc_scales = None

        self.enc_norm_f = nn.RMSNorm(D)

        # ---- Decoder (only allocated for block_diffusion / semi_ar_diffusion!) ----
        if config.arch_type in ("block_diffusion", "semi_ar_diffusion"):
            self.mem_kv = nn.Linear(D, 2 * D, bias=False)
            n_concepts = max(
                1,
                (config.block_len + config.diffusion_chunk_c - 1) // config.diffusion_chunk_c,
            )
            if config.lean_projections:
                self.prompt_state_proj = nn.Linear(2 * D, D)
                self.ncm_planner = nn.Linear(D, n_concepts * D)
            else:
                # v1.0-style wide projections (for exp1 ablation of projection bloat)
                self.prompt_state_proj = nn.Sequential(
                    nn.LayerNorm(2 * D),
                    nn.Linear(2 * D, 4 * D),
                    nn.SiLU(),
                    nn.Linear(4 * D, D),
                )
                self.ncm_planner = nn.Sequential(
                    nn.LayerNorm(D),
                    nn.Linear(D, n_concepts * D),
                )
            self.block_pos_emb = nn.Parameter(torch.randn(1, config.block_len, D) * 0.02)
            self.pass_emb = nn.Embedding(config.diffusion_passes, D)
            nn.init.normal_(self.pass_emb.weight, std=0.02)
            self.trm_in_norm = nn.RMSNorm(2 * D)
            self.trm_in_proj = nn.Linear(2 * D, D, bias=False)
            dec_heads = min(4, config.n_heads)
            if D % dec_heads != 0:
                dec_heads = config.n_heads
            self.dec_block = DiffusionDecoderBlock(
                d_model=D,
                n_heads=dec_heads,
                ffn_type=config.ffn_type,
                mlp_mult=config.mlp_mult,
                moe_n_experts=config.moe_n_experts,
                moe_top_k=config.moe_top_k,
                moe_d_lat=config.moe_d_lat,
            )
            if config.residual_type == "attnres_mhc":
                init_ar = torch.full((config.diffusion_passes, config.diffusion_passes), -2.0)
                for p_i in range(config.diffusion_passes):
                    init_ar[p_i, p_i] = 3.5
                self.attn_res_logits = nn.Parameter(init_ar)
            else:
                self.attn_res_logits = None

        # ---- Optional TaskSpecialistBank ----
        self.specialist_bank = (
            TaskSpecialistBank(
                d_model=D,
                n_spec=config.n_specialists,
                d_hid=config.specialist_d_hid,
                detach_router=config.specialist_detach_router,
            )
            if config.use_specialist_bank
            else None
        )

        # ---- Output heads ----
        self.out_norm = nn.RMSNorm(D)
        self.base_head = nn.Linear(D, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.base_head.weight = self.base_emb.weight
        if config.is_dual_stream:
            self.mod_head = nn.Sequential(
                nn.Linear(2 * D, D),
                nn.SiLU(),
                nn.Linear(D, config.mod_vocab_size),
            )
        else:
            self.mod_head = None

        # ---- Optional intermediate state probes (exp2 supervision density & Wreath diagnostics) ----
        if config.enable_probes:
            nv = int(config.probe_n_vals)
            self.probe_a = nn.Linear(D, nv)
            self.probe_b = nn.Linear(D, nv)
            self.probe_c = nn.Linear(D, nv)
            self.probe_t = nn.Linear(D, 12)
        else:
            self.probe_a = None

        # ---- Optional calibrated confidence head (Phase 2 abstention & calibration) ----
        self.conf_head = (
            ConfidenceHead(D, detach_backbone=config.conf_detach_backbone)
            if config.enable_confidence_head
            else None
        )

    def _resolve_linear_role(self, layer_idx: int) -> LayerRole:
        cfg = self.config
        if not cfg.use_wreath:
            return "deltanet"
        if layer_idx in cfg.wreath_clk_layers and cfg.wreath_clk_mode != "none":
            return "clock_torus" if cfg.wreath_clk_mode == "householder_torus" else "clock_crt"
        if layer_idx in cfg.wreath_swap_layers and cfg.wreath_swap_mode != "none":
            return (
                "swap_unsigned"
                if cfg.wreath_swap_mode == "unsigned_householder"
                else "swap_signed"
            )
        return "deltanet"

    def count_parameters(self, trainable_only: bool = False) -> int:
        """Counts exact unique parameters (deduplicating tied weights)."""
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if trainable_only and not p.requires_grad:
                continue
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        return total

    # =====================================================================
    # 3. Weight-Space Programming (WSP) Registry & Fast-Delta Management
    # =====================================================================
    def editable_modules(self) -> dict[str, FastWeightLinear]:
        """Canonical ordered registry of named weight-space target linear layers."""
        targets: dict[str, FastWeightLinear] = {}
        for idx, (blk, btype) in enumerate(zip(self.enc_blocks, self.enc_block_types)):
            if btype == "attn":
                assert isinstance(blk, CausalAttentionBlock)
                targets[f"enc.L{idx}.attn_o"] = blk.out_proj
                if hasattr(blk.mlp, "w3"):
                    targets[f"enc.L{idx}.mlp_down"] = blk.mlp.w3
                elif hasattr(blk.mlp, "shared_down"):
                    targets[f"enc.L{idx}.mlp_down"] = blk.mlp.shared_down
            elif btype != "pointwise_v1":
                assert isinstance(blk, WreathV2Layer)
                targets[f"enc.L{idx}.wreath_out"] = blk.out_proj
                if hasattr(blk.mlp, "w3"):
                    targets[f"enc.L{idx}.mlp_down"] = blk.mlp.w3
                elif hasattr(blk.mlp, "shared_down"):
                    targets[f"enc.L{idx}.mlp_down"] = blk.mlp.shared_down

        if hasattr(self, "dec_block"):
            targets["dec.attn_o"] = self.dec_block.self_out
            if hasattr(self.dec_block.mlp, "w3"):
                targets["dec.mlp_down"] = self.dec_block.mlp.w3
            elif hasattr(self.dec_block.mlp, "shared_down"):
                targets["dec.mlp_down"] = self.dec_block.mlp.shared_down

        return targets

    def lora_target_specs(self) -> dict[str, tuple[int, int]]:
        """Returns `{layer_name: (in_features, out_features)}` for HyperLoRAEditor."""
        return {
            name: (mod.in_features, mod.out_features)
            for name, mod in self.editable_modules().items()
        }

    @torch.no_grad()
    def apply_fast_deltas_(
        self,
        fast_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]],
        alpha: float = 1.0,
    ) -> list[str]:
        """Merges `alpha * (B @ A)` persistently into matching editable modules."""
        targets = self.editable_modules()
        applied: list[str] = []
        for name, (A, B_mat) in fast_deltas.items():
            if name in targets:
                targets[name].apply_delta_(A, B_mat, alpha=alpha)
                applied.append(name)
        return applied

    # Alias for rsi-engineer compatibility
    merge_lora_deltas = apply_fast_deltas_

    @torch.no_grad()
    def revert_fast_deltas_(self) -> int:
        """Reverts any previously applied in-place fast deltas."""
        reverted = 0
        for mod in self.editable_modules().values():
            if mod.revert_delta_():
                reverted += 1
        return reverted

    @torch.no_grad()
    def snapshot_weights(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}

    @torch.no_grad()
    def restore_weights(self, snapshot: dict[str, torch.Tensor]) -> None:
        device = self.base_emb.weight.device
        self.load_state_dict({k: v.to(device) for k, v in snapshot.items()}, strict=True)
        if self.config.tie_embeddings:
            self.base_head.weight = self.base_emb.weight

    # =====================================================================
    # 4. Encoder / Backbone Pass
    # =====================================================================
    def _embed_inputs(
        self,
        input_ids: torch.Tensor,
        mod_ids: torch.Tensor | None,
        pad_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        x = self.base_emb(input_ids)
        if self.mod_emb is not None and mod_ids is not None:
            x = x + self.mod_emb(mod_ids)
        if self.engram is not None:
            x = x + self.engram(input_ids, mod_ids=mod_ids, pad_mask=pad_mask)
        if pad_mask is not None:
            x = x * pad_mask.to(x.dtype).unsqueeze(-1)
        return x

    def _build_boundary_mask(self, input_ids: torch.Tensor) -> torch.Tensor | None:
        b_ids = self.config.snap_boundary_token_ids
        if not b_ids:
            return None
        mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for tid in b_ids:
            mask = mask | (input_ids == int(tid))
        return mask

    def _run_backbone(
        self,
        input_ids: torch.Tensor,
        *,
        mod_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        tracker_enabled: bool = True,
        snap_mode_override: str = "config",
        snap_chunk: int | None = None,
        precision_override: str | None = None,
        train_overrides: dict[str, Any] | None = None,
        fast_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
        cfg = self.config
        deltas = fast_deltas or {}
        if attention_mask is not None:
            pad_mask = attention_mask.bool()
        elif cfg.reg_mask_pad:
            pad_mask = input_ids != cfg.pad_token_id
        else:
            pad_mask = None

        boundary_mask = self._build_boundary_mask(input_ids)
        x = self._embed_inputs(input_ids, mod_ids, pad_mask)

        zero = x.new_zeros(())
        total_reg = zero
        reg_sums: dict[str, torch.Tensor] = {
            "reg_clk": zero,
            "reg_ortho": zero,
            "reg_o12": zero,
            "reg_cbeta": zero,
            "reg_swap": zero,
            "reg_addr": zero,
            "swap_neg_mean": zero,
        }
        aux_stats: dict[str, Any] = {"layer_metrics": {}}

        if cfg.enc_mixing_mode == "pointwise_v1":
            B, T, _ = x.shape
            conv = F.silu(self.v1_prompt_conv(x.transpose(1, 2))[:, :, :T].transpose(1, 2))
            h_local = x + self.v1_prompt_conv_proj(conv)
            if pad_mask is not None:
                h_local = h_local * pad_mask.to(h_local.dtype).unsqueeze(-1)
            h_deep = h_local
            inv_s = 1.0 / math.sqrt(float(max(1, cfg.n_layers)))
            for step_idx in range(cfg.n_layers):
                blk = self.enc_blocks[step_idx % cfg.n_unique_blocks]
                d_vec = self.enc_depth_emb[step_idx] if self.enc_depth_emb is not None else None
                m_scale = (
                    torch.tanh(self.enc_mhc_scales[step_idx]) * inv_s
                    if self.enc_mhc_scales is not None
                    else inv_s
                )
                h_deep = blk(h_deep, depth_vec=d_vec, scale=m_scale, pad_mask=pad_mask)
            # Reproduces v1.0 dead path when connect_h_deep=False!
            readout_in = h_deep if cfg.connect_h_deep else h_local
            x, r_l, r_d = self.v1_readout_layer(
                readout_in,
                tracker_enabled=tracker_enabled,
                snap_mode_override=snap_mode_override,
                snap_chunk=snap_chunk,
                pad_mask=pad_mask,
                boundary_mask=boundary_mask,
                precision_override=precision_override,
                train_overrides=train_overrides,
            )
            total_reg = total_reg + r_l
            for k, v in r_d.items():
                reg_sums[k] = reg_sums[k] + v
            h = self.enc_norm_f(x)
            return h, total_reg, reg_sums, aux_stats

        # Standard or Looped Hybrid Backbone
        for step_idx in range(cfg.n_layers):
            u_idx = step_idx % cfg.n_unique_blocks
            blk = self.enc_blocks[u_idx]
            btype = self.enc_block_types[u_idx]
            d_vec = self.enc_depth_emb[step_idx] if self.enc_depth_emb is not None else None

            x_prev = x
            if btype == "attn":
                assert isinstance(blk, CausalAttentionBlock)
                x = blk(
                    x,
                    attention_mask=pad_mask,
                    precision_override=precision_override,
                    attn_o_delta=deltas.get(f"enc.L{u_idx}.attn_o"),
                    mlp_down_delta=deltas.get(f"enc.L{u_idx}.mlp_down"),
                    depth_vec=d_vec,
                )
            else:
                assert isinstance(blk, WreathV2Layer)
                x, r_l, r_d = blk(
                    x,
                    tracker_enabled=tracker_enabled,
                    snap_mode_override=snap_mode_override,
                    snap_chunk=snap_chunk,
                    pad_mask=pad_mask,
                    boundary_mask=boundary_mask,
                    precision_override=precision_override,
                    train_overrides=train_overrides,
                    wreath_out_delta=deltas.get(f"enc.L{u_idx}.wreath_out"),
                    mlp_down_delta=deltas.get(f"enc.L{u_idx}.mlp_down"),
                    depth_vec=d_vec,
                )
                total_reg = total_reg + r_l
                for k, v in r_d.items():
                    if k == "swap_neg_mean":
                        reg_sums[k] = torch.maximum(reg_sums[k], v)
                    else:
                        reg_sums[k] = reg_sums[k] + v
                if blk.last_metrics:
                    aux_stats["layer_metrics"][f"L{step_idx}_{btype}"] = dict(blk.last_metrics)

            if self.enc_mhc_scales is not None:
                m_s = torch.sigmoid(self.enc_mhc_scales[step_idx])
                x = x_prev + m_s * (x - x_prev)

        h = self.enc_norm_f(x)
        return h, total_reg, reg_sums, aux_stats

    def _pool_last_valid(
        self, h: torch.Tensor, mask: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns `(last_valid_hidden [B, D], mean_valid_hidden [B, D])`."""
        B, T, _ = h.shape
        if mask is None:
            return h[:, -1], h.mean(dim=1)
        m_f = mask.to(h.dtype).unsqueeze(-1)
        mean_h = (h * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
        # Last True position per row (fallback 0)
        pos = torch.arange(T, device=h.device).unsqueeze(0).expand(B, T)
        last_idx = torch.where(mask.bool(), pos, torch.zeros_like(pos)).amax(dim=1)
        last_h = h[torch.arange(B, device=h.device), last_idx]
        return last_h, mean_h

    # =====================================================================
    # 5. Diffusion / Semi-AR Decoder Pass
    # =====================================================================
    def _corrupt_think_zone(
        self,
        y_locked: torch.Tensor,
        mask_emb: torch.Tensor,
        think_corrupt: str,
    ) -> torch.Tensor:
        """Same-checkpoint causal <think> ablation hook on Zone 0 `[0:think_len]`."""
        if think_corrupt == "none":
            return y_locked
        tl = self.config.think_len
        out = y_locked.clone()
        if think_corrupt == "zero":
            out[:, :tl] = 0.0
        elif think_corrupt == "mask":
            out[:, :tl] = mask_emb[:, :tl]
        elif think_corrupt == "shuffle":
            # Deterministic reverse-permutation across Zone 0 (no RNG drift!)
            out[:, :tl] = torch.flip(out[:, :tl], dims=[1])
        else:
            raise ValueError(
                f"Unknown think_corrupt mode: {think_corrupt!r}; expected none|zero|mask|shuffle"
            )
        return out

    def _run_diffusion_decoder(
        self,
        h_enc: torch.Tensor,
        pad_mask: torch.Tensor | None,
        *,
        explore_temp: float = 0.0,
        think_corrupt: str = "none",
        precision_override: str | None = None,
        fast_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor] | None, torch.Tensor, torch.Tensor]:
        B, Lp, D = h_enc.shape
        cfg = self.config
        deltas = fast_deltas or {}

        # Cross-attend directly to full prompt encoder states h_enc (masked by pad_mask, zero slot bottleneck!)
        last_h, mean_h = self._pool_last_valid(h_enc, pad_mask)
        p_state = self.prompt_state_proj(torch.cat([mean_h, last_h], dim=-1))

        mk, mv = self.mem_kv(h_enc).chunk(2, dim=-1)

        n_c = max(1, (cfg.block_len + cfg.diffusion_chunk_c - 1) // cfg.diffusion_chunk_c)
        coarse = self.ncm_planner(p_state).view(B, n_c, 1, D)
        z0 = coarse.expand(B, n_c, cfg.diffusion_chunk_c, D).reshape(B, -1, D)[:, : cfg.block_len]
        if explore_temp > 0.0:
            gen_dev = generator.device if generator is not None else z0.device
            noise = torch.randn(
                z0.shape, device=gen_dev, dtype=torch.float32, generator=generator
            ).to(device=z0.device, dtype=z0.dtype)
            z0 = z0 + noise * (0.15 * explore_temp)

        mask_emb = self.base_emb.weight[cfg.mask_token_id].view(1, 1, D).expand(B, cfg.block_len, D)
        tl = cfg.think_len
        blen = cfg.block_len

        # Build Zone-aware attention masks for Semi-AR vs Parallel Diffusion
        semi_ar = cfg.arch_type == "semi_ar_diffusion"
        if semi_ar:
            # Block-causal mask: Zone 0 attends only to Zone 0; Zone 1 attends to Zone 0 + Zone 1
            bc_mask = torch.zeros((blen, blen), dtype=torch.bool, device=h_enc.device)
            bc_mask[:tl, :tl] = True
            bc_mask[tl:, :] = True
            bc_mask = bc_mask.view(1, 1, blen, blen)
        else:
            bc_mask = None

        z_history: list[torch.Tensor] = [z0]
        b_logs: list[torch.Tensor] = []
        m_logs: list[torch.Tensor] | None = [] if cfg.is_dual_stream else None
        committed_think_e: torch.Tensor | None = None

        for p_idx in range(cfg.diffusion_passes):
            if p_idx == 0:
                y_in = mask_emb
            else:
                bl_prev = b_logs[-1]
                if explore_temp > 0.0 and p_idx in (1, 2):
                    scale = (0.30 if p_idx == 1 else 0.15) * explore_temp
                    gen_dev = generator.device if generator is not None else bl_prev.device
                    u_rand = (
                        torch.rand(
                            bl_prev.shape,
                            device=gen_dev,
                            dtype=torch.float32,
                            generator=generator,
                        )
                        .to(device=bl_prev.device, dtype=bl_prev.dtype)
                        .clamp(min=1e-6, max=1.0 - 1e-6)
                    )
                    gumbel = -torch.log(-torch.log(u_rand)) * scale
                    probs_b = F.softmax(bl_prev + gumbel, dim=-1)
                else:
                    probs_b = F.softmax(bl_prev, dim=-1)
                conf_b, pred_b = probs_b.max(dim=-1, keepdim=True)
                soft_e = torch.matmul(probs_b, self.base_emb.weight)
                hard_e = self.base_emb(pred_b.squeeze(-1))
                if m_logs is not None and self.mod_emb is not None:
                    probs_m = F.softmax(m_logs[-1], dim=-1)
                    pred_m = probs_m.argmax(dim=-1)
                    soft_e = soft_e + torch.matmul(probs_m, self.mod_emb.weight)
                    hard_e = hard_e + self.mod_emb(pred_m)
                draft_e = hard_e - soft_e.detach() + soft_e

                # Exact per-row PAD-excluded progressive confidence locking (MPS-safe, zero PAD skew!)
                q_frac = 0.65 if p_idx == 1 else (0.35 if p_idx == 2 else 0.15)
                conf_2d = conf_b.detach().squeeze(-1)  # [B, blen]
                is_non_pad = pred_b.squeeze(-1) != cfg.pad_token_id
                n_valid = is_non_pad.sum(dim=1)  # [B]
                masked_c = torch.where(is_non_pad, conf_2d, torch.full_like(conf_2d, -1.0))
                sorted_nonpad, _ = torch.sort(masked_c, dim=1, descending=True)
                sorted_all, _ = torch.sort(conf_2d, dim=1, descending=True)
                eff_n = torch.where(n_valid > 0, n_valid, torch.full_like(n_valid, blen))
                k_idx = (
                    ((1.0 - q_frac) * (eff_n.float() - 1.0))
                    .round()
                    .long()
                    .clamp(0, blen - 1)
                )
                ar_b = torch.arange(B, device=conf_b.device)
                thr_nonpad = sorted_nonpad[ar_b, k_idx]
                thr_all = sorted_all[ar_b, k_idx]
                dyn_thr = torch.where(n_valid > 0, thr_nonpad, thr_all).clamp(max=0.75).view(B, 1, 1)
                target_w = torch.where(conf_b >= dyn_thr, torch.ones_like(conf_b), conf_b)
                w = target_w - conf_b.detach() + conf_b
                y_in = w * draft_e + (1.0 - w) * mask_emb

                if semi_ar:
                    if p_idx == 1:
                        # Pass 1: still denoising Zone 0; keep Zone 1 masked!
                        y_in = torch.cat([y_in[:, :tl], mask_emb[:, tl:]], dim=1)
                    elif p_idx == 2:
                        # Commit hard Zone 0 <think> before Stage B (<ans> passes 2-3)!
                        committed_think_e = draft_e[:, :tl].detach()
                        y_in = torch.cat([committed_think_e, mask_emb[:, tl:]], dim=1)
                    else:
                        assert committed_think_e is not None
                        y_in = torch.cat([committed_think_e, y_in[:, tl:]], dim=1)

                # Apply causal <think> corruption on Passes 1-3 (block_diffusion) or Passes 2-3 (semi_ar)
                if (not semi_ar and p_idx >= 1) or (semi_ar and p_idx >= 2):
                    y_in = self._corrupt_think_zone(y_in, mask_emb, think_corrupt)

            # AttnRes or standard residual from previous pass
            if self.attn_res_logits is not None:
                ar_w = F.softmax(self.attn_res_logits[p_idx, : len(z_history)], dim=0)
                z_res = sum(w_i * z_i for w_i, z_i in zip(ar_w, z_history))
            else:
                z_res = z_history[-1]

            x = (
                self.trm_in_proj(self.trm_in_norm(torch.cat([y_in, z_res], dim=-1)))
                + self.block_pos_emb
                + self.pass_emb.weight[p_idx].view(1, 1, D)
            )
            z_cur = self.dec_block(
                x,
                mk,
                mv,
                self_attn_mask=bc_mask,
                mem_valid_mask=pad_mask,
                precision_override=precision_override,
                attn_o_delta=deltas.get("dec.attn_o"),
                mlp_down_delta=deltas.get("dec.mlp_down"),
            )
            if p_idx == cfg.diffusion_passes - 1 and self.specialist_bank is not None:
                z_cur = self.specialist_bank(z_cur, p_state)

            z_history.append(z_cur)
            h_out = self.out_norm(z_cur)
            bl = self.base_head(h_out)
            b_logs.append(bl)
            if m_logs is not None and self.mod_head is not None:
                pred_e = torch.matmul(F.softmax(bl, dim=-1), self.base_emb.weight)
                m_logs.append(self.mod_head(torch.cat([h_out, pred_e], dim=-1)))

        return b_logs, m_logs, h_out, p_state

    # =====================================================================
    # 6. Public Unified Forward API
    # =====================================================================
    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        mod_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        tracker_enabled: bool = True,
        snap_mode_override: str = "config",
        snap_chunk: int | None = None,
        precision_override: str | None = None,
        think_corrupt: str = "none",
        explore_temp: float = 0.0,
        fast_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        lora_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        train_overrides: dict[str, Any] | None = None,
        return_probes: bool = False,
        return_hidden: bool = True,
        generator: torch.Generator | None = None,
    ) -> ForwardOutput:
        cfg = self.config
        deltas = fast_deltas if fast_deltas is not None else lora_deltas

        h_enc, reg_loss, reg_components, aux_stats = self._run_backbone(
            input_ids,
            mod_ids=mod_ids,
            attention_mask=attention_mask,
            tracker_enabled=tracker_enabled,
            snap_mode_override=snap_mode_override,
            snap_chunk=snap_chunk,
            precision_override=precision_override,
            train_overrides=train_overrides,
            fast_deltas=deltas,
        )

        pad_mask = (
            attention_mask.bool()
            if attention_mask is not None
            else (input_ids != cfg.pad_token_id)
        )

        probes = None
        if return_probes and cfg.enable_probes and self.probe_a is not None:
            probes = {
                "a": self.probe_a(h_enc),
                "b": self.probe_b(h_enc),
                "c": self.probe_c(h_enc),
                "t": self.probe_t(h_enc),
            }

        if cfg.arch_type == "ar":
            last_h, mean_h = self._pool_last_valid(h_enc, pad_mask)
            if self.specialist_bank is not None:
                h_enc = self.specialist_bank(h_enc, last_h)
            h_out = self.out_norm(h_enc)
            logits = self.base_head(h_out)
            mod_logits = None
            if self.mod_head is not None:
                pred_e = torch.matmul(F.softmax(logits, dim=-1), self.base_emb.weight)
                mod_logits = self.mod_head(torch.cat([h_out, pred_e], dim=-1))
            conf_logit = (
                self.conf_head(mean_h, last_h) if self.conf_head is not None else None
            )
            return ForwardOutput(
                logits=logits,
                mod_logits=mod_logits,
                pass_logits=None,
                hidden=h_out if return_hidden else h_out.detach(),
                confidence_logit=conf_logit,
                reg_loss=reg_loss,
                reg_components=reg_components,
                probes=probes,
                aux_stats=aux_stats,
                prompt_state=last_h,
            )

        # block_diffusion or semi_ar_diffusion
        b_logs, m_logs, h_dec, p_state = self._run_diffusion_decoder(
            h_enc,
            pad_mask,
            explore_temp=explore_temp,
            think_corrupt=think_corrupt,
            precision_override=precision_override,
            fast_deltas=deltas,
            generator=generator,
        )
        out_summary = h_dec.mean(dim=1)
        conf_logit = (
            self.conf_head(p_state, out_summary) if self.conf_head is not None else None
        )
        return ForwardOutput(
            logits=b_logs[-1],
            mod_logits=m_logs[-1] if m_logs is not None else None,
            pass_logits=b_logs,
            hidden=h_dec if return_hidden else h_dec.detach(),
            confidence_logit=conf_logit,
            reg_loss=reg_loss,
            reg_components=reg_components,
            probes=probes,
            aux_stats=aux_stats,
            prompt_state=p_state,
        )

    # =====================================================================
    # 7. State Probe Loss Helper (exp2 Intermediate Supervision)
    # =====================================================================
    def state_probe_loss(
        self,
        probes: dict[str, torch.Tensor],
        trace_positions: list[list[int]],
        trace_states: list[list[tuple[int, int, int, int]]],
    ) -> torch.Tensor:
        """Computes per-op intermediate state CE over `(a, b, c, clk)`."""
        pa, pb, pc, pt = probes["a"], probes["b"], probes["c"], probes["t"]
        device = pa.device
        la, lb, lc, lt = [], [], [], []
        ta, tb, tc, tt = [], [], [], []
        for b, (pos_list, st_list) in enumerate(zip(trace_positions, trace_states)):
            for pos, (va, vb, vc, vt) in zip(pos_list, st_list):
                if 0 <= pos < pa.shape[1]:
                    la.append(pa[b, pos])
                    lb.append(pb[b, pos])
                    lc.append(pc[b, pos])
                    lt.append(pt[b, pos])
                    ta.append(int(va) % self.config.probe_n_vals)
                    tb.append(int(vb) % self.config.probe_n_vals)
                    tc.append(int(vc) % self.config.probe_n_vals)
                    tt.append(int(vt) % 12)
        if not la:
            return pa.new_zeros(())
        loss = (
            F.cross_entropy(torch.stack(la), torch.tensor(ta, dtype=torch.long, device=device))
            + F.cross_entropy(torch.stack(lb), torch.tensor(tb, dtype=torch.long, device=device))
            + F.cross_entropy(torch.stack(lc), torch.tensor(tc, dtype=torch.long, device=device))
            + F.cross_entropy(torch.stack(lt), torch.tensor(tt, dtype=torch.long, device=device))
        ) * 0.25
        return loss

    # =====================================================================
    # 8. Differentiable Log-Probabilities for GRPO / RLOO / DPO / SimPO / WSP
    # =====================================================================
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
        fast_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        lora_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        return_hidden: bool = False,
    ) -> LogProbOutput:
        """Computes exact differentiable per-token & sequence logprobs for RL/DPO/WSP."""
        cfg = self.config
        B, Lp = prompt_ids.shape
        Lr = resp_ids.shape[1]
        deltas = fast_deltas if fast_deltas is not None else lora_deltas

        p_mask = (
            prompt_mask.bool()
            if prompt_mask is not None
            else (prompt_ids != cfg.pad_token_id)
        )
        r_mask = (
            resp_mask.bool()
            if resp_mask is not None
            else (resp_ids != cfg.pad_token_id)
        )

        if cfg.arch_type == "ar":
            # Pack each row contiguously `[real_prompt_i, resp_i, trailing_PAD]` so heterogeneous
            # batches have ZERO interior PAD gap between prompt and response (exact B=1 parity!).
            device = prompt_ids.device
            p_lens_list: list[int] = []
            real_prompts: list[torch.Tensor] = []
            real_pmods: list[torch.Tensor] | None = (
                [] if (prompt_mod_ids is not None and resp_mod_ids is not None) else None
            )
            for b in range(B):
                valid_idx = torch.nonzero(p_mask[b], as_tuple=False).squeeze(-1)
                if valid_idx.numel() == 0:
                    rp = prompt_ids[b, :1]
                    rpm = prompt_mod_ids[b, :1] if prompt_mod_ids is not None else None
                else:
                    rp = prompt_ids[b, valid_idx]
                    rpm = prompt_mod_ids[b, valid_idx] if prompt_mod_ids is not None else None
                real_prompts.append(rp)
                p_lens_list.append(int(rp.numel()))
                if real_pmods is not None and rpm is not None:
                    real_pmods.append(rpm)

            max_p_real = max(p_lens_list)
            total_len = max_p_real + Lr
            packed_ids = torch.full((B, total_len), cfg.pad_token_id, dtype=prompt_ids.dtype, device=device)
            packed_mask = torch.zeros((B, total_len), dtype=torch.bool, device=device)
            packed_mod = (
                torch.zeros((B, total_len), dtype=prompt_ids.dtype, device=device)
                if real_pmods is not None
                else None
            )
            for b in range(B):
                pl_b = p_lens_list[b]
                packed_ids[b, :pl_b] = real_prompts[b]
                packed_mask[b, :pl_b] = True
                packed_ids[b, pl_b : pl_b + Lr] = resp_ids[b]
                packed_mask[b, pl_b : pl_b + Lr] = r_mask[b]
                if packed_mod is not None and real_pmods is not None and resp_mod_ids is not None:
                    packed_mod[b, :pl_b] = real_pmods[b]
                    packed_mod[b, pl_b : pl_b + Lr] = resp_mod_ids[b]

            in_ids = packed_ids[:, :-1]
            in_mask = packed_mask[:, :-1]
            in_mod = packed_mod[:, :-1] if packed_mod is not None else None
            out = self.forward(
                in_ids,
                mod_ids=in_mod,
                attention_mask=in_mask,
                tracker_enabled=tracker_enabled,
                snap_mode_override=snap_mode_override,
                fast_deltas=deltas,
                return_hidden=True,
            )

            # Vectorized per-row gather of response logits/hidden at `[p_len_b - 1 : p_len_b - 1 + Lr]`
            p_lens_t = torch.tensor(p_lens_list, dtype=torch.long, device=device)
            pos = (p_lens_t - 1).unsqueeze(1) + torch.arange(Lr, device=device).unsqueeze(0)  # [B, Lr]
            V = out.logits.shape[-1]
            D = out.hidden.shape[-1]
            resp_logits = out.logits.gather(1, pos.unsqueeze(-1).expand(B, Lr, V))
            resp_mod_logits = (
                out.mod_logits.gather(1, pos.unsqueeze(-1).expand(B, Lr, out.mod_logits.shape[-1]))
                if out.mod_logits is not None
                else None
            )
            log_p = F.log_softmax(resp_logits.float(), dim=-1)
            tok_lp = log_p.gather(-1, resp_ids.unsqueeze(-1)).squeeze(-1)
            if resp_mod_logits is not None and resp_mod_ids is not None:
                log_pm = F.log_softmax(resp_mod_logits.float(), dim=-1)
                tok_lp = tok_lp + 0.5 * log_pm.gather(-1, resp_mod_ids.unsqueeze(-1)).squeeze(-1)
            probs = log_p.exp()
            tok_ent = -(probs * log_p).sum(dim=-1)

            r_f = r_mask.to(tok_lp.dtype)
            tok_lp = tok_lp * r_f
            tok_ent = tok_ent * r_f
            seq_lp = tok_lp.sum(dim=-1)

            p_state = out.hidden[torch.arange(B, device=device), p_lens_t - 1]
            resp_h = out.hidden.gather(1, pos.unsqueeze(-1).expand(B, Lr, D))
            pooled_h = (resp_h * r_f.unsqueeze(-1)).sum(dim=1) / r_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            conf_logit = self.conf_head(p_state, pooled_h) if self.conf_head is not None else None

            return LogProbOutput(
                token_logprobs=tok_lp,
                seq_logprob=seq_lp,
                token_entropy=tok_ent,
                logits=resp_logits,
                mod_logits=resp_mod_logits,
                reg_loss=out.reg_loss,
                confidence_logit=conf_logit,
                pooled_hidden=pooled_h if return_hidden else None,
                prompt_state=p_state if return_hidden else None,
            )

        # block_diffusion or semi_ar_diffusion: Pass-3 conditional log-likelihood
        out = self.forward(
            prompt_ids,
            mod_ids=prompt_mod_ids,
            attention_mask=p_mask,
            tracker_enabled=tracker_enabled,
            snap_mode_override=snap_mode_override,
            fast_deltas=deltas,
            return_hidden=True,
        )
        T_use = min(Lr, out.logits.shape[1])
        r_logits = out.logits[:, :T_use]
        r_ids = resp_ids[:, :T_use]
        r_m = r_mask[:, :T_use]
        log_p = F.log_softmax(r_logits.float(), dim=-1)
        tok_lp = log_p.gather(-1, r_ids.unsqueeze(-1)).squeeze(-1)
        if out.mod_logits is not None and resp_mod_ids is not None:
            log_pm = F.log_softmax(out.mod_logits[:, :T_use].float(), dim=-1)
            tok_lp = tok_lp + 0.5 * log_pm.gather(-1, resp_mod_ids[:, :T_use].unsqueeze(-1)).squeeze(-1)
        probs = log_p.exp()
        tok_ent = -(probs * log_p).sum(dim=-1)
        r_f = r_m.to(tok_lp.dtype)
        tok_lp = tok_lp * r_f
        tok_ent = tok_ent * r_f
        seq_lp = tok_lp.sum(dim=-1)

        pooled_h = (out.hidden[:, :T_use] * r_f.unsqueeze(-1)).sum(dim=1) / r_f.sum(
            dim=1, keepdim=True
        ).clamp(min=1.0)
        return LogProbOutput(
            token_logprobs=tok_lp,
            seq_logprob=seq_lp,
            token_entropy=tok_ent,
            logits=r_logits,
            mod_logits=out.mod_logits[:, :T_use] if out.mod_logits is not None else None,
            reg_loss=out.reg_loss,
            confidence_logit=out.confidence_logit,
            pooled_hidden=pooled_h if return_hidden else None,
            prompt_state=out.prompt_state if return_hidden else None,
        )

    # Alias for rsi-engineer compatibility
    compute_sequence_logprobs = compute_logprobs

    # =====================================================================
    # 9. Diagnosis Embedding Extractor for Weight-Space Programming
    # =====================================================================
    def extract_diagnosis_embedding(
        self,
        prompt_ids: torch.Tensor,
        resp_ids: torch.Tensor,
        *,
        prompt_mask: torch.Tensor | None = None,
        resp_mask: torch.Tensor | None = None,
        prompt_mod_ids: torch.Tensor | None = None,
        resp_mod_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns pooled `[B, d_model]` diagnosis representation of a `(prompt, attempt)` pair."""
        lp_out = self.compute_logprobs(
            prompt_ids,
            resp_ids,
            prompt_mask=prompt_mask,
            resp_mask=resp_mask,
            prompt_mod_ids=prompt_mod_ids,
            resp_mod_ids=resp_mod_ids,
            return_hidden=True,
        )
        assert lp_out.pooled_hidden is not None
        return lp_out.pooled_hidden

    # =====================================================================
    # 10. Vectorized Greedy & Stochastic K-Rollout Generation
    # =====================================================================
    @staticmethod
    def _sample_from_logits(
        logits: torch.Tensor,
        temperature: float,
        top_p: float,
        generator: torch.Generator | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(next_tok, next_logprob, token_entropy)` for `[N, V]` logits."""
        log_probs = F.log_softmax(logits.float(), dim=-1)
        probs_orig = log_probs.exp()
        entropy = -(probs_orig * log_probs).sum(dim=-1)

        if temperature <= 0.0:
            next_tok = logits.argmax(dim=-1)
            next_lp = log_probs.gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)
            return next_tok, next_lp, entropy

        scaled = logits.float() / float(temperature)
        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
            cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            remove = cum_probs > float(top_p)
            remove[..., 1:] = remove[..., :-1].clone()
            remove[..., 0] = False
            sorted_logits = sorted_logits.masked_fill(remove, -1e9)
            scaled = torch.empty_like(scaled).scatter_(-1, sorted_idx, sorted_logits)
        sample_probs = F.softmax(scaled, dim=-1)
        # MPS-safe CPU multinomial when generator is passed on MPS
        if generator is not None and sample_probs.device.type == "mps":
            next_tok = torch.multinomial(
                sample_probs.cpu(), num_samples=1, generator=generator
            ).squeeze(-1).to(sample_probs.device)
        else:
            next_tok = torch.multinomial(sample_probs, num_samples=1, generator=generator).squeeze(-1)
        next_lp = log_probs.gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)
        return next_tok, next_lp, entropy

    def _compute_zone_masks_ar(
        self, token_ids: torch.Tensor, resp_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Derives exact `think_mask` and `ans_mask` from `<think>`/`<ans>` tags in AR tokens."""
        cfg = self.config
        in_think = torch.zeros_like(resp_mask)
        in_ans = torch.zeros_like(resp_mask)
        flat_ids = token_ids.reshape(-1, token_ids.shape[-1]).cpu().tolist()
        flat_m = resp_mask.reshape(-1, resp_mask.shape[-1]).cpu().tolist()
        th_flat = torch.zeros((len(flat_ids), token_ids.shape[-1]), dtype=torch.bool)
        an_flat = torch.zeros((len(flat_ids), token_ids.shape[-1]), dtype=torch.bool)
        for row_i, (seq, m_seq) in enumerate(zip(flat_ids, flat_m)):
            mode = 0  # 0=none, 1=think, 2=ans
            for t, (tid, valid) in enumerate(zip(seq, m_seq)):
                if not valid:
                    break
                if tid == cfg.think_start_id:
                    mode = 1
                    th_flat[row_i, t] = True
                elif tid == cfg.think_end_id:
                    th_flat[row_i, t] = True
                    mode = 0
                elif tid == cfg.ans_start_id:
                    mode = 2
                    an_flat[row_i, t] = True
                elif tid == cfg.ans_end_id:
                    an_flat[row_i, t] = True
                    mode = 0
                elif mode == 1:
                    th_flat[row_i, t] = True
                elif mode == 2:
                    an_flat[row_i, t] = True
        in_think = th_flat.view_as(resp_mask).to(token_ids.device)
        in_ans = an_flat.view_as(resp_mask).to(token_ids.device)
        return in_think, in_ans

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor | list[list[int]],
        *,
        prompt_mod_ids: torch.Tensor | list[list[int]] | None = None,
        tokenizer: Any | None = None,
        num_samples: int = 1,
        k: int | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_new_tokens: int | None = None,
        max_think_tokens: int = 28,
        max_ans_tokens: int = 12,
        seed: int | None = None,
        tracker_enabled: bool = True,
        snap_mode_override: str = "config",
        snap_mode: str | None = None,
        snap_chunk: int | None = None,
        precision_override: str | None = None,
        think_corrupt: str = "none",
        corrupt_think_mode: str | None = None,
        fast_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        lora_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        return_logprobs: bool = True,
        return_confidence: bool = True,
        return_conf: bool | None = None,
    ) -> GenerationOutput:
        """Vectorized greedy (`temperature=0.0`, exact batched==unbatched parity) or K-sample rollouts."""
        was_training = self.training
        self.eval()
        cfg = self.config
        device = self.base_emb.weight.device
        K = int(k if k is not None else num_samples)
        eff_snap_mode = snap_mode if snap_mode is not None else snap_mode_override
        eff_corrupt = corrupt_think_mode if corrupt_think_mode is not None else think_corrupt
        eff_ret_conf = return_confidence if return_conf is None else bool(return_conf)
        deltas = fast_deltas if fast_deltas is not None else lora_deltas

        # Deterministic generator (CPU for MPS-safe multinomial + randn!)
        gen: torch.Generator | None = None
        if seed is not None:
            gen = torch.Generator(device="cpu" if device.type == "mps" else device)
            gen.manual_seed(int(seed))

        # Normalize prompts (strip trailing PAD for exact batched == unbatched parity!)
        pad_id = cfg.pad_token_id

        def _strip_pad(seq: list[int], m_seq: list[int] | None = None):
            end = len(seq)
            while end > 1 and seq[end - 1] == pad_id:
                end -= 1
            return seq[:end], (m_seq[:end] if m_seq is not None else None)

        if isinstance(prompt_ids, torch.Tensor):
            raw_p = [prompt_ids.tolist()] if prompt_ids.dim() == 1 else prompt_ids.tolist()
        else:
            raw_p = [list(p) for p in prompt_ids]
        if prompt_mod_ids is None:
            raw_m: list[list[int] | None] = [None] * len(raw_p)
        elif isinstance(prompt_mod_ids, torch.Tensor):
            raw_m = (
                [prompt_mod_ids.tolist()]
                if prompt_mod_ids.dim() == 1
                else prompt_mod_ids.tolist()
            )
        else:
            raw_m = [list(m) for m in prompt_mod_ids]

        B = len(raw_p)
        prompts_clean: list[list[int]] = []
        mods_clean: list[list[int]] | None = [] if prompt_mod_ids is not None else None
        for p_row, m_row in zip(raw_p, raw_m):
            pc, mc = _strip_pad(p_row, m_row)
            prompts_clean.append(pc)
            if mods_clean is not None:
                mods_clean.append(mc if mc is not None else [0] * len(pc))

        # Expand batched fast_deltas from [B, ...] -> [B*K, ...] if needed
        exp_deltas = None
        if deltas is not None:
            exp_deltas = {}
            for dk, (A, B_mat) in deltas.items():
                if A.ndim == 3 and A.shape[0] == B and K > 1:
                    exp_deltas[dk] = (
                        A.repeat_interleave(K, dim=0),
                        B_mat.repeat_interleave(K, dim=0),
                    )
                else:
                    exp_deltas[dk] = (A, B_mat)

        if cfg.arch_type in ("block_diffusion", "semi_ar_diffusion"):
            max_p = max(len(p) for p in prompts_clean)
            pb = torch.full((B, max_p), pad_id, dtype=torch.long, device=device)
            p_mask = torch.zeros((B, max_p), dtype=torch.bool, device=device)
            pm = (
                torch.zeros((B, max_p), dtype=torch.long, device=device)
                if mods_clean is not None
                else None
            )
            for b, pc in enumerate(prompts_clean):
                # Right-pad consistently (with explicit attention_mask!)
                pb[b, : len(pc)] = torch.tensor(pc, dtype=torch.long, device=device)
                p_mask[b, : len(pc)] = True
                if pm is not None and mods_clean is not None:
                    pm[b, : len(pc)] = torch.tensor(mods_clean[b], dtype=torch.long, device=device)

            pb_k = pb.repeat_interleave(K, dim=0)
            p_mask_k = p_mask.repeat_interleave(K, dim=0)
            pm_k = pm.repeat_interleave(K, dim=0) if pm is not None else None

            out = self.forward(
                pb_k,
                mod_ids=pm_k,
                attention_mask=p_mask_k,
                tracker_enabled=tracker_enabled,
                snap_mode_override=eff_snap_mode,
                snap_chunk=snap_chunk,
                precision_override=precision_override,
                think_corrupt=eff_corrupt,
                explore_temp=float(temperature),
                fast_deltas=exp_deltas,
                return_hidden=True,
                generator=gen,
            )
            blen = cfg.block_len
            logits_flat = out.logits.reshape(-1, cfg.vocab_size)
            toks_flat, lps_flat, ent_flat = self._sample_from_logits(
                logits_flat, temperature=float(temperature), top_p=float(top_p), generator=gen
            )
            toks = toks_flat.view(B, K, blen)
            lps = lps_flat.view(B, K, blen)
            ents = ent_flat.view(B, K, blen)
            m_toks = out.mod_logits.argmax(dim=-1).view(B, K, blen) if out.mod_logits is not None else None

            resp_mask = toks != pad_id
            think_mask = torch.zeros_like(resp_mask)
            think_mask[:, :, : cfg.think_len] = resp_mask[:, :, : cfg.think_len]
            ans_mask = torch.zeros_like(resp_mask)
            ans_mask[:, :, cfg.think_len :] = resp_mask[:, :, cfg.think_len :]
            seq_lps = (lps * resp_mask.to(lps.dtype)).sum(dim=-1)
            conf_l = (
                out.confidence_logit.view(B, K)
                if (eff_ret_conf and out.confidence_logit is not None)
                else None
            )
            conf_s = torch.sigmoid(conf_l) if conf_l is not None else None
            p_state_b = out.prompt_state.view(B, K, -1)[:, 0] if out.prompt_state is not None else None

            texts, th_texts, an_texts = None, None, None
            if tokenizer is not None:
                texts, th_texts, an_texts = [], [], []
                for b in range(B):
                    bt, bth, ban = [], [], []
                    for ki in range(K):
                        t_row = toks[b, ki].cpu().tolist()
                        m_row = m_toks[b, ki].cpu().tolist() if m_toks is not None else None
                        th_s, an_s = tokenizer.decode_think_and_ans(
                            t_row, m_row, zone_split=cfg.think_len
                        )
                        bt.append(f"<think> {th_s} </think> <ans> {an_s} </ans>")
                        bth.append(th_s)
                        ban.append(an_s)
                    texts.append(bt)
                    th_texts.append(bth)
                    an_texts.append(ban)

            if was_training:
                self.train()
            return GenerationOutput(
                token_ids=toks,
                mod_ids=m_toks,
                texts=texts,
                think_texts=th_texts,
                ans_texts=an_texts,
                token_logprobs=lps if return_logprobs else None,
                seq_logprobs=seq_lps if return_logprobs else None,
                resp_mask=resp_mask,
                think_mask=think_mask,
                ans_mask=ans_mask,
                conf_logits=conf_l,
                confidence_scores=conf_s,
                token_entropies=ents if return_logprobs else None,
                prompt_state=p_state_b,
            )

        # ---- Autoregressive (`arch_type == "ar"`) vectorized greedy / K-sample generation ----
        max_new = (
            int(max_new_tokens)
            if max_new_tokens is not None
            else int(max_think_tokens + max_ans_tokens + 6)
        )
        lengths = [len(p) for p in prompts_clean]
        max_p = max(lengths)
        BK = B * K
        buf = torch.full((BK, max_p + max_new), pad_id, dtype=torch.long, device=device)
        buf_mask = torch.zeros((BK, max_p + max_new), dtype=torch.bool, device=device)
        buf_mod = (
            torch.zeros((BK, max_p + max_new), dtype=torch.long, device=device)
            if mods_clean is not None
            else None
        )
        cur_lens: list[int] = []
        prompt_lens_bk: list[int] = []
        for b, pc in enumerate(prompts_clean):
            p_t = torch.tensor(pc, dtype=torch.long, device=device)
            m_t = (
                torch.tensor(mods_clean[b], dtype=torch.long, device=device)
                if mods_clean is not None
                else None
            )
            for ki in range(K):
                row = b * K + ki
                buf[row, : len(pc)] = p_t
                buf_mask[row, : len(pc)] = True
                if buf_mod is not None and m_t is not None:
                    buf_mod[row, : len(pc)] = m_t
                cur_lens.append(len(pc))
                prompt_lens_bk.append(len(pc))

        out_toks = torch.full((BK, max_new), pad_id, dtype=torch.long, device=device)
        out_mods = (
            torch.zeros((BK, max_new), dtype=torch.long, device=device)
            if cfg.is_dual_stream
            else None
        )
        out_lps = torch.zeros((BK, max_new), dtype=torch.float32, device=device)
        out_ents = torch.zeros((BK, max_new), dtype=torch.float32, device=device)
        out_valid = torch.zeros((BK, max_new), dtype=torch.bool, device=device)
        done = [False] * BK
        corrupted_done = [False] * BK
        prompt_state_saved: torch.Tensor | None = None
        last_hidden_saved = torch.zeros((BK, cfg.d_model), device=device, dtype=self.base_emb.weight.dtype)
        ar_rows = torch.arange(BK, device=device)

        for step in range(max_new):
            if all(done):
                break
            cur_max = max(cur_lens)
            out = self.forward(
                buf[:, :cur_max],
                mod_ids=buf_mod[:, :cur_max] if buf_mod is not None else None,
                attention_mask=buf_mask[:, :cur_max],
                tracker_enabled=tracker_enabled,
                snap_mode_override=eff_snap_mode,
                snap_chunk=snap_chunk,
                precision_override=precision_override,
                fast_deltas=exp_deltas,
                return_hidden=True,
            )
            pos_idx = torch.tensor([cl - 1 for cl in cur_lens], dtype=torch.long, device=device)
            step_logits = out.logits[ar_rows, pos_idx]  # [BK, V]
            step_h = out.hidden[ar_rows, pos_idx]  # [BK, D]
            if step == 0:
                prompt_state_saved = step_h.detach().clone()

            nxt_tok, nxt_lp, nxt_ent = self._sample_from_logits(
                step_logits, temperature=float(temperature), top_p=float(top_p), generator=gen
            )
            nxt_mod = (
                out.mod_logits[ar_rows, pos_idx].argmax(dim=-1)
                if out.mod_logits is not None
                else None
            )

            nxt_tok_list = nxt_tok.tolist()
            for row in range(BK):
                if done[row]:
                    continue
                t_val = int(nxt_tok_list[row])
                out_toks[row, step] = t_val
                if out_mods is not None and nxt_mod is not None:
                    out_mods[row, step] = nxt_mod[row]
                out_lps[row, step] = nxt_lp[row]
                out_ents[row, step] = nxt_ent[row]
                out_valid[row, step] = True
                last_hidden_saved[row] = step_h[row]

                if t_val == cfg.eos_token_id:
                    done[row] = True
                else:
                    buf[row, cur_lens[row]] = t_val
                    buf_mask[row, cur_lens[row]] = True
                    if buf_mod is not None and nxt_mod is not None:
                        buf_mod[row, cur_lens[row]] = nxt_mod[row]
                    cur_lens[row] += 1

                    # AR causal <think> corruption hook: preserve `<think>` tag, corrupt interior span only!
                    if (
                        eff_corrupt != "none"
                        and not corrupted_done[row]
                        and t_val == cfg.think_end_id
                    ):
                        corrupted_done[row] = True
                        p0 = prompt_lens_bk[row]
                        p1 = cur_lens[row] - 1  # exclusive of </think>
                        if p1 > p0:
                            prefix_slice = buf[row, p0:p1]
                            hits = torch.nonzero(prefix_slice == cfg.think_start_id, as_tuple=False).squeeze(-1)
                            c_start = p0 + int(hits[0].item()) + 1 if hits.numel() > 0 else p0
                            if p1 > c_start:
                                span = buf[row, c_start:p1]
                                if eff_corrupt in ("mask", "zero"):
                                    buf[row, c_start:p1] = cfg.mask_token_id
                                elif eff_corrupt == "shuffle":
                                    buf[row, c_start:p1] = torch.flip(span, dims=[0])

        toks_3d = out_toks.view(B, K, max_new)
        mods_3d = out_mods.view(B, K, max_new) if out_mods is not None else None
        lps_3d = out_lps.view(B, K, max_new)
        ents_3d = out_ents.view(B, K, max_new)
        resp_mask_3d = out_valid.view(B, K, max_new)
        think_mask_3d, ans_mask_3d = self._compute_zone_masks_ar(toks_3d, resp_mask_3d)
        seq_lps_2d = (lps_3d * resp_mask_3d.to(lps_3d.dtype)).sum(dim=-1)

        conf_l, conf_s = None, None
        if eff_ret_conf and self.conf_head is not None and prompt_state_saved is not None:
            conf_l = self.conf_head(prompt_state_saved, last_hidden_saved).view(B, K)
            conf_s = torch.sigmoid(conf_l)
        p_state_b = prompt_state_saved.view(B, K, -1)[:, 0] if prompt_state_saved is not None else None

        texts, th_texts, an_texts = None, None, None
        if tokenizer is not None:
            texts, th_texts, an_texts = [], [], []
            for b in range(B):
                bt, bth, ban = [], [], []
                for ki in range(K):
                    t_row = toks_3d[b, ki].cpu().tolist()
                    m_row = mods_3d[b, ki].cpu().tolist() if mods_3d is not None else None
                    th_s, an_s = tokenizer.decode_think_and_ans(t_row, m_row, zone_split=None)
                    bt.append(tokenizer.decode(t_row, m_row, skip_special_tokens=False))
                    bth.append(th_s)
                    ban.append(an_s)
                texts.append(bt)
                th_texts.append(bth)
                an_texts.append(ban)

        if was_training:
            self.train()
        return GenerationOutput(
            token_ids=toks_3d,
            mod_ids=mods_3d,
            texts=texts,
            think_texts=th_texts,
            ans_texts=an_texts,
            token_logprobs=lps_3d if return_logprobs else None,
            seq_logprobs=seq_lps_2d if return_logprobs else None,
            resp_mask=resp_mask_3d,
            think_mask=think_mask_3d,
            ans_mask=ans_mask_3d,
            conf_logits=conf_l,
            confidence_scores=conf_s,
            token_entropies=ents_3d if return_logprobs else None,
            prompt_state=p_state_b,
        )

    # Alias for rsi-engineer compatibility
    generate_rollouts = generate
