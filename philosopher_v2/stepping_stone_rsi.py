"""High-Yield Stepping-Stone Frontier RSI Engine for Philosopher v2.0 -> v3.0.

Solves Unsolved Problem #1 from ``exp4`` & ``exp6`` Part 6B (where 6 short sessions
jumping straight from L1 to full random L2/L3 with ``K=6`` discovered only ~4.5-6
Goldilocks wins/session and failed to beat step-matched ``C0_fixed_data``):

  1. **Continuous Fine-Grained Stepping-Stone Ladder (``L1.0 -> L3.0``):**
     Per-domain curriculum cursor over granular rungs (``L1.25`` [3-op, <=1 cond] ->
     ``L1.50`` [4-op, <=1 cond / simpler 2-op induce] -> ``L1.75`` [5-op] ->
     ``L2.00`` [6-op / full 2-op induce] -> ``L2.50`` [7-8op / 3-op induce] ->
     ``L3.00`` [9-12op / full 3-op induce]) keeping active rungs in the
     ``[20%, 65%]`` Goldilocks sweet spot while L1 retention comes from bootstrap
     replay rather than wasting rollout budget on already-mastered L1 prompts.

  2. **MPSGraph-Safe Vectorized Cached ``K``-Sample Search (``K=16``):**
     Exact O(T) Chunkwise-WY prefill (run ONCE per prompt batch, then repeated Kx)
     followed by fixed-shape ``(B*K, 1)`` recurrent DeltaNet + SWA KV decode steps
     (bit-exact at ``temperature=0.0`` against ``PhilosopherV2Model.generate``, zero
     dynamic-shape ``MPSGraph`` leaks), plus bucket-64/128 training collation.

  3. **Zero-Oracle Hindsight Sub-Trajectory & Compositional Discovery:**
     - ``py:`` / ``story:`` **Hindsight Prefix Extraction**: when a rollout fails
       the full N-op prompt, checks if the model's OWN output strictly solves an
       earlier beyond-L1 prefix (``k >= 3`` ops), harvesting verified sub-trajectories
       with zero oracle labels.
     - ``induce:`` **Zero-Oracle Model-Residual Chaining**: when direct rollouts do
       not yet solve a multi-op prompt, expands the model's OWN top-M primitive
       hypotheses ``op1`` from ``P_model(op1 | prompt, "<think> rule ")``, lets the
       model itself compute intermediate ``zt`` and solve the residual prompt
       ``P_resid(op1)`` to compose 2-op / 3-op traces verified strictly WITHOUT
       ``known_gold`` (prompt-only verification) and checked for zero OOD overlap.

  4. **Strictly Step-Matched Arms from Saturated ``B0_sat``:**
     - ``C0_fixed_data``: initial L1 bootstrap pool ONLY, exact same gradient steps.
     - ``R1_stepping_stone_sft``: stepping-stone Goldilocks + high-yield beyond-L1
       frontier replay + Schulman reverse-KL anchor.
     - ``R2_stepping_stone_grpo_simpo``: stepping-stone frontier + online RLOO policy
       gradient + contrastive SimPO/DPO negative learning + Schulman reverse-KL anchor.

Strictly forbids oracle hints on L2/L3/OOD, never touches ``fixed_exam_v1``,
``ood_induce_v2``, ``long_horizon_v2``, or ``adversarial_stress_v2`` inside the RSI
loop, and contains zero ``eval()``/``exec()`` and zero hardcoded user paths.
"""

from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from philosopher_v2.blocks import CausalAttentionBlock, apply_rope
from philosopher_v2.ood_benchmarks import (
    OOD_PARTITION_SEED,
    TRAIN_FILLERS,
    _make_disambiguated_induce_item,
    collect_banned_exam_prompts,
    compute_rule_signature,
    get_induce_partition,
    is_induce_ops_ood,
    normalize_prompt,
)
from philosopher_v2.process_verifier import (
    KEY_TO_OP_NAME,
    PRIMITIVE_KEYS,
    VerificationResult,
    _find_induce_gold_fallback,
    _parse_induce_think,
    apply_composed_rule,
    format_array_csv,
    parse_induce_prompt,
    select_best_rollout,
    select_near_miss_failure,
    simulate_py_trace,
    simulate_story_trace,
    verify_prompt_only_self_consistency,
    verify_trace,
)
from philosopher_v2.quantization import cast_precision
from philosopher_v2.rsi_algorithms import (
    AdaptiveTempController,
    collate_prompt_resp_batch,
    compute_group_advantages,
    compute_rloo_grpo_loss,
    compute_sft_loss,
    compute_simpo_dpo_loss,
    encode_text_compat,
    extract_think_ans_from_gen,
    get_pad_id,
)
from philosopher_v2.wreath_gears import WreathV2Layer, _cast_scan_tensor, apply_alpha_gate

VALID_STEPPING_ARMS: frozenset[str] = frozenset(
    {
        "C0_fixed_data",
        "R1_stepping_stone_sft",
        "R2_stepping_stone_grpo_simpo",
    }
)


def format_ar_response_text(think: str, ans: str) -> str:
    """Formats AR response matching ``pretokenize_ar_pool``'s exact leading-space boundary."""
    return f" <think> {think.strip()} </think> <ans> {ans.strip()} </ans>"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class SteppingStoneRSIConfig:
    algorithm: str = "R1_stepping_stone_sft"
    seed: int = 42
    n_sessions: int = 8
    steps_per_session: int = 64
    batch_size: int = 32
    n_challenges: int = 160
    k_rollouts: int = 16
    rollout_prompt_batch: int = 8  # B * K = 8 * 16 = 128 MPS-safe!
    lr: float = 8.0e-5
    weight_decay: float = 1.0e-4
    grad_clip: float = 1.0
    trace_tier: str = "tier1"
    # Goldilocks sweet spot
    goldilocks_low: float = 0.20
    goldilocks_high: float = 0.65
    # Hindsight discovery
    enable_hindsight_prefix: bool = True
    enable_hindsight_residual: bool = True
    residual_top_m: int = 6
    max_residual_prompts_per_session: int = 24
    # Replay & KL stabilization (prevents L1 catastrophic forgetting on saturated B0_sat!)
    replay_ratio: float = 0.55
    kl_beta: float = 0.10
    reg_loss_weight: float = 0.05
    # R2 online RLOO + SimPO/DPO controls
    advantage_type: str = "rloo"
    ppo_clip_eps: float = 0.20
    max_ppo_epochs: int = 2
    rl_step_fraction: float = 0.25
    simpo_step_fraction: float = 0.20
    simpo_beta: float = 1.5
    simpo_gamma: float = 0.3
    dpo_nll_weight: float = 0.80
    use_ref_dpo: bool = True
    # Exploration temperature (stratified multi-temp fan across K rollouts!)
    base_temp: float = 1.25
    min_temp: float = 0.80
    max_temp: float = 1.90
    top_p: float = 0.96
    stratify_temperatures: bool = True
    # Sequence limits & MPSGraph bucketing
    max_think_tokens: int = 28
    max_ans_tokens: int = 12
    train_bucket: int = 64
    eval_bucket: int = 64
    frontier_buffer_cap: int = 12000
    partition_seed: int = OOD_PARTITION_SEED

    def validate(self) -> None:
        if self.algorithm not in VALID_STEPPING_ARMS:
            raise ValueError(
                f"Unknown stepping-stone arm {self.algorithm!r}; valid={sorted(VALID_STEPPING_ARMS)}"
            )
        if not (0.0 <= self.replay_ratio <= 1.0):
            raise ValueError(f"replay_ratio must be in [0, 1], got {self.replay_ratio}")
        if self.k_rollouts < 1:
            raise ValueError(f"k_rollouts must be >= 1, got {self.k_rollouts}")


def make_stepping_stone_config(
    algorithm: str, seed: int = 42, **overrides: Any
) -> SteppingStoneRSIConfig:
    """Builds canonical presets for C0_fixed_data, R1_stepping_stone_sft, and R2_stepping_stone_grpo_simpo."""
    base: dict[str, Any] = {"algorithm": algorithm, "seed": seed}
    if algorithm == "C0_fixed_data":
        base.update(replay_ratio=1.0, kl_beta=0.0)
    elif algorithm == "R1_stepping_stone_sft":
        base.update(replay_ratio=0.55, kl_beta=0.10)
    elif algorithm == "R2_stepping_stone_grpo_simpo":
        base.update(
            replay_ratio=0.50,
            kl_beta=0.10,
            rl_step_fraction=0.25,
            simpo_step_fraction=0.20,
            simpo_beta=1.5,
            simpo_gamma=0.3,
            dpo_nll_weight=0.80,
            use_ref_dpo=True,
        )
    base.update(overrides)
    cfg = SteppingStoneRSIConfig(**base)
    cfg.validate()
    return cfg


# ---------------------------------------------------------------------------
# Apple MPSGraph-Safe Bucketed Collation
# ---------------------------------------------------------------------------

def collate_prompt_resp_bucketed(
    records: Sequence[dict[str, Any]],
    tokenizer: Any,
    model: Any,
    device: str | torch.device,
    *,
    max_seq_len: int = 1024,
    bucket: int = 64,
) -> dict[str, torch.Tensor | None]:
    """Collates ``(prompt, resp)`` and pads packed ``compute_logprobs`` length to multiples of ``bucket``."""
    batch = collate_prompt_resp_batch(records, tokenizer, model, device, max_seq_len=max_seq_len)
    if bucket <= 1:
        return batch
    p_mask = batch["prompt_mask"]
    r_ids = batch["resp_ids"]
    r_mask = batch["resp_mask"]
    assert p_mask is not None and r_ids is not None and r_mask is not None
    B, Lr = r_ids.shape
    max_p_real = int(p_mask.sum(dim=1).max().clamp(min=1).item())
    cur_in_len = max_p_real + Lr - 1
    cap_in = int(getattr(model.config, "max_seq_len", max_seq_len))
    tot_bkt = min(cap_in, max(bucket, ((cur_in_len + bucket - 1) // bucket) * bucket))
    r_bkt = max(Lr, tot_bkt + 1 - max_p_real)
    pad_n = r_bkt - Lr
    if pad_n > 0:
        pad_id = get_pad_id(tokenizer, model)
        batch["resp_ids"] = torch.cat(
            [r_ids, torch.full((B, pad_n), pad_id, dtype=r_ids.dtype, device=device)], dim=1
        )
        batch["resp_mask"] = torch.cat(
            [r_mask, torch.zeros((B, pad_n), dtype=r_mask.dtype, device=device)], dim=1
        )
        if batch.get("resp_mod_ids") is not None:
            rm = batch["resp_mod_ids"]
            assert rm is not None
            batch["resp_mod_ids"] = torch.cat(
                [rm, torch.zeros((B, pad_n), dtype=rm.dtype, device=device)], dim=1
            )
    return batch


# ---------------------------------------------------------------------------
# Fast Exact O(T) Cached Vectorized K-Sample Rollout Engine (DeltaNet+SWA AR)
# ---------------------------------------------------------------------------

def can_use_cached_deltanet_ar(model: Any) -> bool:
    """True when O(T) Chunkwise-WY prefill + (BK, 1) recurrent/SWA decode is bit-exact with model.forward."""
    cfg = getattr(model, "config", None)
    if cfg is None or cfg.arch_type != "ar":
        return False
    if cfg.use_wreath or cfg.use_engram or cfg.is_dual_stream:
        return False
    if cfg.enc_mixing_mode == "pointwise_v1":
        return False
    if getattr(model, "engram", None) is not None or getattr(model, "mod_emb", None) is not None:
        return False
    if getattr(model, "mod_head", None) is not None or getattr(model, "specialist_bank", None) is not None:
        return False
    for blk, btype in zip(model.enc_blocks, model.enc_block_types):
        if btype == "attn":
            if not isinstance(blk, CausalAttentionBlock):
                return False
            if blk.pos_encoding not in ("rope", "rope_sliding", "nope"):
                return False
        elif btype == "deltanet":
            if not isinstance(blk, WreathV2Layer) or blk.role != "deltanet":
                return False
        else:
            return False
    return True


def _sample_step_logits(
    logits: torch.Tensor,
    *,
    temperature: float | torch.Tensor,
    top_p: float,
    generator: torch.Generator | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """MPS-safe token sampler supporting scalar or per-row ``[N, 1]`` temperature."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    if isinstance(temperature, (int, float)) and temperature <= 0.0:
        nxt = logits.argmax(dim=-1)
        lp = log_probs.gather(-1, nxt.unsqueeze(-1)).squeeze(-1)
        return nxt, lp

    if isinstance(temperature, torch.Tensor):
        t_div = temperature.to(device=logits.device, dtype=torch.float32).clamp(min=1e-4)
        scaled = logits.float() / t_div
    else:
        scaled = logits.float() / float(temperature)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cum_probs > float(top_p)
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, -1e9)
        scaled = torch.empty_like(scaled).scatter_(-1, sorted_idx, sorted_logits)
    probs = F.softmax(scaled, dim=-1)
    if generator is not None and probs.device.type == "mps":
        nxt = torch.multinomial(probs.cpu(), num_samples=1, generator=generator).squeeze(-1).to(probs.device)
    else:
        nxt = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
    lp = log_probs.gather(-1, nxt.unsqueeze(-1)).squeeze(-1)
    return nxt, lp


@torch.no_grad()
def _prefill_deltanet_chunkwise(
    model: Any,
    pre_ids: torch.Tensor,
) -> list[Any]:
    """Runs exact Chunkwise-WY prefill over `[B, pre_len]` (multiple of 16) returning per-layer cache states."""
    cfg = model.config
    B, pre_len = pre_ids.shape
    device = pre_ids.device
    eff_prec = cfg.precision
    n_layers = cfg.n_layers
    states: list[Any] = [None] * n_layers
    if pre_len <= 0:
        return states

    x = model.base_emb(pre_ids)
    for li in range(n_layers):
        u_idx = li % cfg.n_unique_blocks
        blk = model.enc_blocks[u_idx]
        btype = model.enc_block_types[u_idx]
        d_vec = model.enc_depth_emb[li] if model.enc_depth_emb is not None else None
        x_prev = x
        if btype == "attn":
            assert isinstance(blk, CausalAttentionBlock)
            h = blk.norm1(x + d_vec if d_vec is not None else x)
            q, k, v = blk.qkv(h).chunk(3, dim=-1)
            q = q.view(B, pre_len, blk.n_heads, blk.d_head).transpose(1, 2)
            k = k.view(B, pre_len, blk.n_heads, blk.d_head).transpose(1, 2)
            v = v.view(B, pre_len, blk.n_heads, blk.d_head).transpose(1, 2)
            if blk.pos_encoding in ("rope", "rope_sliding"):
                q = apply_rope(q, base=blk.rope_base)
                k = apply_rope(k, base=blk.rope_base)
            if eff_prec and eff_prec != "fp32":
                q = cast_precision(q, eff_prec, use_ste=False)
                k = cast_precision(k, eff_prec, use_ste=False)
                v = cast_precision(v, eff_prec, use_ste=False)
            w = blk.attn_window if blk.attn_window is not None else (24 if blk.pos_encoding == "rope_sliding" else None)
            idx = torch.arange(pre_len, device=device)
            diff = idx.unsqueeze(1) - idx.unsqueeze(0)
            allowed = diff >= 0
            if w is not None:
                allowed = allowed & (diff < int(w))
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=allowed.view(1, 1, pre_len, pre_len), is_causal=False
            )
            y = y.to(x.dtype).transpose(1, 2).reshape(B, pre_len, blk.d_model)
            x = x + blk.out_proj(y, precision_override=eff_prec)
            x = x + blk.mlp(blk.norm2(x), precision_override=eff_prec)
            keep = w if w is not None else pre_len
            states[li] = (k[:, :, -keep:].contiguous(), v[:, :, -keep:].contiguous())
        else:
            assert isinstance(blk, WreathV2Layer)
            h = blk.norm1(x + d_vec if d_vec is not None else x)
            ks = blk.conv.kernel_size[0]
            ht = h.transpose(1, 2)
            h_c = F.silu(blk.conv(ht)[:, :, :pre_len].transpose(1, 2))
            cbuf = ht[:, :, -(ks - 1) :].contiguous() if pre_len >= ks - 1 else F.pad(ht, (ks - 1 - pre_len, 0))
            h_g = h_c if cfg.use_conv_in_gates else h
            q, k, v = blk.qkv(h_c).chunk(3, dim=-1)
            q = F.normalize(q.view(B, pre_len, blk.n_heads, blk.d_head), dim=-1)
            k = F.normalize(k.view(B, pre_len, blk.n_heads, blk.d_head), dim=-1)
            v = v.view(B, pre_len, blk.n_heads, blk.d_head)
            alpha = apply_alpha_gate(blk.alpha_proj(h_g), zone=cfg.alpha_deadzone, mode=cfg.alpha_deadzone_mode)
            if cfg.std_alpha_max is not None:
                alpha = alpha.clamp(max=float(cfg.std_alpha_max))
            beta = torch.sigmoid(blk.beta_proj(h_g))
            C = 16
            nc = pre_len // C
            H_n, dh = blk.n_heads, blk.d_head
            K_t = _cast_scan_tensor(k.permute(0, 2, 1, 3), eff_prec, False).reshape(B, H_n, nc, C, dh)
            V_t = _cast_scan_tensor(v.permute(0, 2, 1, 3), eff_prec, False).reshape(B, H_n, nc, C, dh)
            Q_t = _cast_scan_tensor(q.permute(0, 2, 1, 3), eff_prec, False).reshape(B, H_n, nc, C, dh)
            A_t = _cast_scan_tensor(alpha.permute(0, 2, 1), eff_prec, False).reshape(B, H_n, nc, C)
            Be_t = _cast_scan_tensor(beta.permute(0, 2, 1), eff_prec, False).reshape(B, H_n, nc, C)
            A32 = A_t.float()
            idx_c = torch.arange(C, device=device)
            tril_m = idx_c.unsqueeze(1) >= idx_c.unsqueeze(0)
            stril_m = idx_c.unsqueeze(1) > idx_c.unsqueeze(0)
            pos_m = A32 > 1e-12
            zc = torch.cumsum((~pos_m).to(torch.int32), dim=-1)
            no_z = (zc.unsqueeze(-1) - zc.unsqueeze(-2)) == 0
            slog = torch.where(pos_m, torch.log(A32.clamp(min=1e-12)), torch.zeros_like(A32))
            cs = torch.cumsum(slog, dim=-1)
            cs_diff = (cs.unsqueeze(-1) - cs.unsqueeze(-2)).clamp(max=0.0)
            D_m = torch.where(tril_m & no_z, torch.exp(cs_diff), torch.zeros_like(cs_diff)).to(K_t.dtype)
            gam = torch.cumprod(A32, dim=-1).to(K_t.dtype)
            KK = torch.matmul(K_t, K_t.transpose(-1, -2))
            L_mat = (Be_t.unsqueeze(-1) * D_m * KK) * stril_m.to(K_t.dtype)
            I_c = torch.eye(C, device=device, dtype=K_t.dtype)
            M = I_c - L_mat
            P_mat = torch.matmul(L_mat, L_mat)
            M = torch.matmul(I_c + P_mat, M)
            P_mat = torch.matmul(P_mat, P_mat)
            M = torch.matmul(I_c + P_mat, M)
            P_mat = torch.matmul(P_mat, P_mat)
            M = torch.matmul(I_c + P_mat, M)
            U0 = torch.matmul(M, V_t * Be_t.unsqueeze(-1))
            W_mat = torch.matmul(M, K_t * (Be_t * gam).unsqueeze(-1))
            QK_d = torch.matmul(Q_t, K_t.transpose(-1, -2)) * D_m
            Q_g = Q_t * gam.unsqueeze(-1)
            K_end = K_t * D_m[..., -1, :].unsqueeze(-1)
            g_end = gam[..., -1:].unsqueeze(-1)
            S = torch.zeros((B, H_n, dh, dh), device=device, dtype=K_t.dtype)
            outs = []
            for c_i in range(nc):
                St = S.transpose(-1, -2)
                Uc = U0[:, :, c_i] - torch.matmul(W_mat[:, :, c_i], St)
                outs.append(torch.matmul(Q_g[:, :, c_i], St) + torch.matmul(QK_d[:, :, c_i], Uc))
                S = g_end[:, :, c_i] * S + torch.matmul(Uc.transpose(-1, -2), K_end[:, :, c_i])
            y = torch.cat(outs, dim=2).permute(0, 2, 1, 3).to(v.dtype).reshape(B, pre_len, blk.d_model)
            states[li] = (cbuf, S)
            x = x + blk.out_proj(y, precision_override=eff_prec)
            x = x + blk.mlp(blk.norm2(x), precision_override=eff_prec)
        if model.enc_mhc_scales is not None:
            m_s = torch.sigmoid(model.enc_mhc_scales[li])
            x = x_prev + m_s * (x - x_prev)
    return states


@torch.no_grad()
def _step_one_deltanet_ar(
    model: Any,
    tok_ids_bk: torch.Tensor,
    t: int,
    states: list[Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single fixed-shape ``(BK, 1)`` recurrent DeltaNet + SWA step returning ``(logits, last_hidden)``."""
    cfg = model.config
    BK = tok_ids_bk.shape[0]
    device = tok_ids_bk.device
    eff_prec = cfg.precision
    x_t = model.base_emb(tok_ids_bk).unsqueeze(1)

    for li in range(cfg.n_layers):
        u_idx = li % cfg.n_unique_blocks
        blk = model.enc_blocks[u_idx]
        btype = model.enc_block_types[u_idx]
        d_vec = model.enc_depth_emb[li] if model.enc_depth_emb is not None else None
        x_prev = x_t
        if btype == "attn":
            assert isinstance(blk, CausalAttentionBlock)
            h = blk.norm1(x_t + d_vec if d_vec is not None else x_t)
            q, k, v = blk.qkv(h).chunk(3, dim=-1)
            q = q.view(BK, 1, blk.n_heads, blk.d_head).transpose(1, 2)
            k = k.view(BK, 1, blk.n_heads, blk.d_head).transpose(1, 2)
            v = v.view(BK, 1, blk.n_heads, blk.d_head).transpose(1, 2)
            if blk.pos_encoding in ("rope", "rope_sliding"):
                q = apply_rope(q, base=blk.rope_base, offset=t)
                k = apply_rope(k, base=blk.rope_base, offset=t)
            if eff_prec and eff_prec != "fp32":
                q = cast_precision(q, eff_prec, use_ste=False)
                k = cast_precision(k, eff_prec, use_ste=False)
                v = cast_precision(v, eff_prec, use_ste=False)
            w = blk.attn_window if blk.attn_window is not None else (24 if blk.pos_encoding == "rope_sliding" else None)
            if states[li] is None:
                k_buf, v_buf = k, v
            else:
                k_buf = torch.cat([states[li][0], k], dim=2)
                v_buf = torch.cat([states[li][1], v], dim=2)
                if w is not None and k_buf.shape[2] > w:
                    k_buf = k_buf[:, :, -w:]
                    v_buf = v_buf[:, :, -w:]
            states[li] = (k_buf, v_buf)
            y = F.scaled_dot_product_attention(q, k_buf, v_buf, is_causal=False)
            y = y.to(x_t.dtype).transpose(1, 2).reshape(BK, 1, blk.d_model)
            x_t = x_t + blk.out_proj(y, precision_override=eff_prec)
            x_t = x_t + blk.mlp(blk.norm2(x_t), precision_override=eff_prec)
        else:
            assert isinstance(blk, WreathV2Layer)
            h = blk.norm1(x_t + d_vec if d_vec is not None else x_t)
            ks = blk.conv.kernel_size[0]
            ht = h.transpose(1, 2)
            if states[li] is None:
                cbuf = torch.zeros((BK, blk.d_model, ks - 1), device=device, dtype=h.dtype)
                s_dtype = _cast_scan_tensor(h, eff_prec, False).dtype
                S = torch.zeros((BK, blk.n_heads, blk.d_head, blk.d_head), device=device, dtype=s_dtype)
            else:
                cbuf, S = states[li]
            cin = torch.cat([cbuf, ht], dim=2)
            w_c = blk.conv.weight.squeeze(1)
            hc_raw = (cin * w_c.unsqueeze(0)).sum(dim=2)
            if blk.conv.bias is not None:
                hc_raw = hc_raw + blk.conv.bias.unsqueeze(0)
            h_c = F.silu(hc_raw).unsqueeze(1)
            cbuf_new = cin[:, :, 1:] if ks > 1 else cbuf
            h_g = h_c if cfg.use_conv_in_gates else h
            q, k, v = blk.qkv(h_c).chunk(3, dim=-1)
            q = F.normalize(q.view(BK, blk.n_heads, blk.d_head), dim=-1)
            k = F.normalize(k.view(BK, blk.n_heads, blk.d_head), dim=-1)
            v = v.view(BK, blk.n_heads, blk.d_head)
            alpha = apply_alpha_gate(
                blk.alpha_proj(h_g).squeeze(1), zone=cfg.alpha_deadzone, mode=cfg.alpha_deadzone_mode
            )
            if cfg.std_alpha_max is not None:
                alpha = alpha.clamp(max=float(cfg.std_alpha_max))
            beta = torch.sigmoid(blk.beta_proj(h_g).squeeze(1))
            kc = _cast_scan_tensor(k, eff_prec, False)
            vc = _cast_scan_tensor(v, eff_prec, False)
            qc = _cast_scan_tensor(q, eff_prec, False)
            ac = _cast_scan_tensor(alpha, eff_prec, False).view(BK, blk.n_heads, 1, 1)
            bc = _cast_scan_tensor(beta, eff_prec, False).view(BK, blk.n_heads, 1)
            S = ac * S
            pred_v = torch.matmul(S, kc.unsqueeze(-1)).squeeze(-1)
            delta = (vc - pred_v) * bc
            S = S + delta.unsqueeze(-1) * kc.unsqueeze(-2)
            y = torch.matmul(S, qc.unsqueeze(-1)).squeeze(-1).to(v.dtype).reshape(BK, 1, blk.d_model)
            states[li] = (cbuf_new, S)
            x_t = x_t + blk.out_proj(y, precision_override=eff_prec)
            x_t = x_t + blk.mlp(blk.norm2(x_t), precision_override=eff_prec)
        if model.enc_mhc_scales is not None:
            m_s = torch.sigmoid(model.enc_mhc_scales[li])
            x_t = x_prev + m_s * (x_t - x_prev)
    h_f = model.out_norm(model.enc_norm_f(x_t))
    return model.base_head(h_f)[:, 0, :], h_f[:, 0, :]


@torch.no_grad()
def cached_generate_k_rollouts(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    device: str | torch.device,
    *,
    prompt_token_ids: Sequence[Sequence[int]] | None = None,
    num_samples: int = 16,
    temperature: float = 1.25,
    top_p: float = 0.96,
    stratify_temperatures: bool = False,
    max_think_tokens: int = 28,
    max_ans_tokens: int = 12,
    prompt_batch_size: int = 8,
    seed: int | None = None,
    stop_on_ans_end: bool = True,
) -> list[dict[str, Any]]:
    """High-yield cached vectorized ``K``-sample rollout generator (MPSGraph-safe!).

    Prefills each length-sorted prompt batch ONCE, replicates recurrent/KV state ``K``x,
    and decodes at fixed shape ``(B*K, 1)``. Supports exact pre-encoded ``prompt_token_ids``
    and optional stratified multi-temperature exploration across ``K`` rollouts.
    """
    n_items = len(prompt_token_ids) if prompt_token_ids is not None else len(prompts)
    if n_items == 0:
        return []
    K = max(1, int(num_samples))
    was_train = model.training
    model.eval()
    dev = torch.device(device)

    if not can_use_cached_deltanet_ar(model):
        pad_id = get_pad_id(tokenizer, model)
        out_fb: list[dict[str, Any]] = []
        bs_fb = max(1, min(prompt_batch_size, 128 // K)) if dev.type == "mps" else max(1, prompt_batch_size)
        for st in range(0, n_items, bs_fb):
            en = min(n_items, st + bs_fb)
            if prompt_token_ids is not None:
                p_seqs = [(list(prompt_token_ids[i]), None) for i in range(st, en)]
            else:
                p_seqs = [encode_text_compat(tokenizer, prompts[i], add_bos=True, add_eos=False) for i in range(st, en)]
            max_p = max(len(s[0]) for s in p_seqs)
            p_ids = torch.full((len(p_seqs), max_p), pad_id, dtype=torch.long, device=dev)
            p_mod = (
                torch.zeros((len(p_seqs), max_p), dtype=torch.long, device=dev)
                if p_seqs[0][1] is not None
                else None
            )
            for i, (pb, pm) in enumerate(p_seqs):
                p_ids[i, : len(pb)] = torch.tensor(pb, dtype=torch.long, device=dev)
                if p_mod is not None and pm is not None:
                    p_mod[i, : len(pm)] = torch.tensor(pm, dtype=torch.long, device=dev)
            gen = model.generate(
                p_ids,
                prompt_mod_ids=p_mod,
                tokenizer=tokenizer,
                num_samples=K,
                temperature=temperature,
                top_p=top_p,
                max_think_tokens=max_think_tokens,
                max_ans_tokens=max_ans_tokens,
                seed=(seed + st) if seed is not None else None,
                return_logprobs=True,
                return_confidence=False,
            )
            for i in range(len(p_seqs)):
                ths, ans, lps = [], [], []
                for ki in range(K):
                    th, an = extract_think_ans_from_gen(gen, tokenizer, i, ki)
                    ths.append(th)
                    ans.append(an)
                    lps.append(
                        float(gen.seq_logprobs[i, ki].item())
                        if getattr(gen, "seq_logprobs", None) is not None
                        else 0.0
                    )
                out_fb.append({"thinks": ths, "answers": ans, "mean_logprobs": lps, "seq_logprobs": lps})
        if was_train:
            model.train()
        return out_fb

    cfg = model.config
    pad_id = cfg.pad_token_id
    max_seq = int(cfg.max_seq_len)
    max_new = int(max_think_tokens + max_ans_tokens + 6)

    # Encode all prompts & sort by length so shared Chunkwise-WY prefill covers ~95% of tokens!
    encoded: list[tuple[int, list[int]]] = []
    for idx in range(n_items):
        if prompt_token_ids is not None:
            pb = [int(t) for t in prompt_token_ids[idx]]
        else:
            pb, _ = encode_text_compat(tokenizer, prompts[idx], add_bos=True, add_eos=False)
        end = len(pb)
        while end > 1 and pb[end - 1] == pad_id:
            end -= 1
        pb = pb[:end]
        if len(pb) > max_seq - 1:
            pb = pb[-(max_seq - 1) :]
        encoded.append((idx, pb))
    encoded.sort(key=lambda pair: len(pair[1]))

    results: list[dict[str, Any] | None] = [None] * n_items
    eff_pbs = max(1, int(prompt_batch_size))
    if dev.type == "mps":
        eff_pbs = max(1, min(eff_pbs, 128 // K))

    for chunk_idx, st in enumerate(range(0, len(encoded), eff_pbs)):
        chunk = encoded[st : st + eff_pbs]
        B = len(chunk)
        BK = B * K
        p_seqs = [pb for _, pb in chunk]
        p_lens = [len(s) for s in p_seqs]
        min_p = min(p_lens)
        max_p = max(p_lens)
        pre_len = ((max(0, min_p - 1)) // 16) * 16

        # Stratified per-rollout temperature fan: mixes sharp exploitation + wide exploration!
        eff_temp: float | torch.Tensor = float(temperature)
        if stratify_temperatures and temperature > 0.0 and K >= 4:
            k_temps: list[float] = []
            for ki in range(K):
                frac = ki / float(max(1, K - 1))
                # Spans [0.75 * T .. 1.55 * T] smoothly across the K rollouts of each prompt
                k_temps.append(max(0.45, min(2.35, float(temperature) * (0.75 + 0.80 * frac))))
            eff_temp = torch.tensor(k_temps * B, dtype=torch.float32, device=dev).unsqueeze(-1)

        # 1. Prefill ONCE for B prompts, then replicate cache Kx!
        base_states = (
            _prefill_deltanet_chunkwise(
                model,
                torch.tensor([s[:pre_len] for s in p_seqs], dtype=torch.long, device=dev),
            )
            if pre_len > 0
            else [None] * cfg.n_layers
        )
        states: list[Any] = []
        for st_li in base_states:
            if st_li is None:
                states.append(None)
            else:
                a, b = st_li
                if K > 1:
                    states.append((a.repeat_interleave(K, dim=0).contiguous(), b.repeat_interleave(K, dim=0).contiguous()))
                else:
                    states.append((a, b))

        gen: torch.Generator | None = None
        if seed is not None:
            gen = torch.Generator(device="cpu" if dev.type == "mps" else dev)
            gen.manual_seed(int(seed) + chunk_idx * 97)

        out_toks: list[list[int]] = [[pad_id] * max_new for _ in range(BK)]
        seq_lps = [0.0] * BK
        gen_idx = [0] * BK
        done = [False] * BK
        seen_ans = [False] * BK
        cur_tok = [p_seqs[row // K][pre_len] for row in range(BK)]
        p_lens_bk = [p_lens[row // K] for row in range(BK)]
        max_total_steps = (max_p - pre_len) + max_new

        for offset in range(max_total_steps):
            if all(done):
                break
            t = pre_len + offset
            logits, _ = _step_one_deltanet_ar(
                model, torch.tensor(cur_tok, dtype=torch.long, device=dev), t, states
            )
            nxt_t, lp_t = _sample_step_logits(
                logits, temperature=eff_temp, top_p=top_p, generator=gen
            )
            nxt_list = nxt_t.tolist()
            lp_list = lp_t.tolist()

            for row in range(BK):
                if done[row]:
                    cur_tok[row] = pad_id
                elif t + 1 < p_lens_bk[row]:
                    cur_tok[row] = p_seqs[row // K][t + 1]
                else:
                    tv = int(nxt_list[row])
                    gi = gen_idx[row]
                    if gi < max_new:
                        out_toks[row][gi] = tv
                        gen_idx[row] = gi + 1
                        seq_lps[row] += float(lp_list[row])
                    if tv == cfg.ans_start_id:
                        seen_ans[row] = True
                    hit_end = (
                        tv == cfg.eos_token_id
                        or (stop_on_ans_end and seen_ans[row] and tv == cfg.ans_end_id)
                        or gen_idx[row] >= max_new
                        or (t + 1) >= max_seq
                    )
                    if hit_end:
                        done[row] = True
                        cur_tok[row] = pad_id
                    else:
                        cur_tok[row] = tv

        for bi, (orig_idx, _) in enumerate(chunk):
            ths: list[str] = []
            ans: list[str] = []
            lps: list[float] = []
            raw_ids: list[list[int]] = []
            for ki in range(K):
                row = bi * K + ki
                tok_row = out_toks[row]
                th, an = tokenizer.decode_think_and_ans(tok_row, None, zone_split=None)
                ths.append(th)
                ans.append(an)
                lps.append(seq_lps[row] / max(1, gen_idx[row]))
                raw_ids.append(tok_row[: gen_idx[row]])
            results[orig_idx] = {
                "thinks": ths,
                "answers": ans,
                "mean_logprobs": lps,
                "seq_logprobs": [seq_lps[bi * K + ki] for ki in range(K)],
                "token_ids": raw_ids,
            }

        del states, base_states
        if dev.type == "mps" and torch.backends.mps.is_available():
            torch.mps.empty_cache()

    if was_train:
        model.train()
    return [r for r in results if r is not None]


@torch.no_grad()
def cached_greedy_decode(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    device: str | torch.device,
    *,
    max_think_tokens: int = 28,
    max_ans_tokens: int = 12,
    batch_size: int = 64,
) -> list[tuple[str, str]]:
    """Fast bit-exact greedy decode returning ``[(think, ans), ...]``."""
    outs = cached_generate_k_rollouts(
        model,
        tokenizer,
        prompts,
        device,
        num_samples=1,
        temperature=0.0,
        top_p=1.0,
        max_think_tokens=max_think_tokens,
        max_ans_tokens=max_ans_tokens,
        prompt_batch_size=batch_size,
        stop_on_ans_end=True,
    )
    return [(r["thinks"][0], r["answers"][0]) for r in outs]


def evaluate_split_strict_cached(
    model: Any,
    tokenizer: Any,
    items: Sequence[dict[str, Any]],
    device: str | torch.device,
    *,
    batch_size: int = 64,
    max_think_tokens: int = 28,
    max_ans_tokens: int = 12,
    trace_tier: str = "auto",
) -> dict[str, Any]:
    """Fast exact greedy evaluation returning answer-exact, process-valid, and strict-exact accuracy."""
    if not items:
        return {"ans_exact_pct": 0.0, "proc_valid_pct": 0.0, "strict_exact_pct": 0.0, "mean_process_score": 0.0, "n": 0}
    pairs = cached_greedy_decode(
        model,
        tokenizer,
        [it["prompt"] for it in items],
        device,
        max_think_tokens=max_think_tokens,
        max_ans_tokens=max_ans_tokens,
        batch_size=batch_size,
    )
    ans_ok = 0
    proc_ok = 0
    full_ok = 0
    proc_scores: list[float] = []
    for it, (th, an) in zip(items, pairs):
        res = verify_trace(
            it["prompt"], th, an, known_gold=it.get("ans"), mode="process_strict", trace_tier=trace_tier
        )
        ans_ok += int(res.ans_ok)
        proc_ok += int(res.proc_ok)
        full_ok += int(res.accepted)
        proc_scores.append(res.process_score)
    n = len(items)
    return {
        "ans_exact_pct": round(100.0 * ans_ok / n, 2),
        "proc_valid_pct": round(100.0 * proc_ok / n, 2),
        "strict_exact_pct": round(100.0 * full_ok / n, 2),
        "mean_process_score": round(sum(proc_scores) / n, 4),
        "n": n,
    }


def evaluate_exam_levels_cached(
    model: Any,
    tokenizer: Any,
    exam_by_level: dict[str, list[dict[str, Any]]],
    device: str | torch.device,
    *,
    batch_size: int = 64,
    max_think_tokens: int = 28,
    max_ans_tokens: int = 12,
    trace_tier: str = "auto",
) -> dict[str, float]:
    out: dict[str, float] = {}
    tot_ans = 0.0
    tot_strict = 0.0
    n_lv = 0
    for lv_key in ("1", "2", "3"):
        if lv_key not in exam_by_level or not exam_by_level[lv_key]:
            continue
        sc = evaluate_split_strict_cached(
            model,
            tokenizer,
            exam_by_level[lv_key],
            device,
            batch_size=batch_size,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
            trace_tier=trace_tier,
        )
        out[f"L{lv_key}_ans_exact"] = sc["ans_exact_pct"]
        out[f"L{lv_key}_strict_exact"] = sc["strict_exact_pct"]
        out[f"L{lv_key}_proc_valid"] = sc["proc_valid_pct"]
        tot_ans += sc["ans_exact_pct"]
        tot_strict += sc["strict_exact_pct"]
        n_lv += 1
    out["mean_ans_exact"] = round(tot_ans / max(1, n_lv), 2)
    out["mean_strict_exact"] = round(tot_strict / max(1, n_lv), 2)
    return out


# ---------------------------------------------------------------------------
# Continuous Fine-Grained Stepping-Stone Frontier Challenger (Zero Leakage)
# ---------------------------------------------------------------------------

def _make_stepping_py_prompt(
    rng: random.Random,
    *,
    n_ops: int,
    max_cond: int | None,
    filler_prob: float,
    force_multihop_cond: bool,
) -> str:
    """Generates a deterministic ``py:`` prompt ONLY (zero gold trace leaked to solver)."""
    a = rng.randint(0, 7)
    b = rng.randint(0, 7)
    c = rng.randint(0, 7)
    clk = rng.randint(0, 11)
    lines = [f"py: set a= {a} ; set b= {b} ; set c= {c} ; set clk= {clk}"]
    base_ops = ["tick", "swap_ab", "swap_bc", "write"]
    cond_ops = ["if_clk_swap", "if_a_swap"]
    cond_used = 0

    multihop_starts: set[int] = set()
    if force_multihop_cond and n_ops >= 6:
        n_chains = max(1, n_ops // 8)
        cands = list(range(1, max(2, n_ops - 2), 3))
        rng.shuffle(cands)
        multihop_starts = set(cands[:n_chains])

    i = 0
    while i < n_ops:
        if i in multihop_starts and i + 1 < n_ops:
            lines.append("if clk even then swap a,b")
            lines.append("if a even then swap b,c")
            cond_used += 2
            i += 2
            continue
        if rng.random() < filler_prob:
            lines.append(rng.choice(TRAIN_FILLERS))
            i += 1
            continue
        allow_cond = (max_cond is None) or (cond_used < max_cond)
        pool = base_ops + (cond_ops if allow_cond else [])
        op = rng.choice(pool)
        if op == "tick":
            dh = rng.choice((1, 2, 5, -1))
            lines.append(f"tick clk {'+' + str(dh) if dh >= 0 else str(dh)}")
        elif op == "swap_ab":
            lines.append("swap a,b")
        elif op == "swap_bc":
            lines.append("swap b,c")
        elif op == "write":
            lines.append(f"set {rng.choice(['a', 'b', 'c'])}= {rng.randint(0, 7)}")
        elif op == "if_clk_swap":
            lines.append("if clk even then swap a,b")
            cond_used += 1
        else:
            lines.append("if a even then swap b,c")
            cond_used += 1
        i += 1
    return " ; ".join(lines) + " ->"


def _make_stepping_story_prompt(
    rng: random.Random,
    *,
    n_ev: int,
    max_cond: int | None,
    filler_prob: float,
    force_multihop_cond: bool,
) -> str:
    """Generates a deterministic ``story:`` prompt ONLY (zero gold trace leaked to solver)."""
    vals = [rng.randint(1, 7) for _ in range(3)]
    dial = rng.randint(0, 11)
    clauses = [
        f"story: set Ava= {vals[0]} , set Ben= {vals[1]} , set Zoe= {vals[2]} , set dial= {dial}."
    ]
    base_ops = ["turn", "trade01", "trade12"]
    cond_ops = ["if_ava", "if_dial"]
    cond_used = 0

    multihop_starts: set[int] = set()
    if force_multihop_cond and n_ev >= 6:
        n_chains = max(1, n_ev // 8)
        cands = list(range(1, max(2, n_ev - 2), 3))
        rng.shuffle(cands)
        multihop_starts = set(cands[:n_chains])

    i = 0
    while i < n_ev:
        if i in multihop_starts and i + 1 < n_ev:
            clauses.append("if dial even then swap Ava,Ben.")
            clauses.append("if Ava even then swap Ben,Zoe.")
            cond_used += 2
            i += 2
            continue
        if rng.random() < filler_prob:
            clauses.append(rng.choice(TRAIN_FILLERS))
            i += 1
            continue
        allow_cond = (max_cond is None) or (cond_used < max_cond)
        pool = base_ops + (cond_ops if allow_cond else [])
        ev = rng.choice(pool)
        if ev == "turn":
            st = rng.choice((1, 2, 5))
            clauses.append(f"tick dial +{st}.")
        elif ev == "trade01":
            clauses.append("swap Ava,Ben.")
        elif ev == "trade12":
            clauses.append("swap Ben,Zoe.")
        elif ev == "if_ava":
            clauses.append("if Ava even then swap Ben,Zoe.")
            cond_used += 1
        else:
            clauses.append("if dial even then swap Ava,Ben.")
            cond_used += 1
        i += 1
    return " ".join(clauses) + " query ->"


@dataclass
class RungStats:
    alpha_mean: float = 1.0
    beta_mean: float = 1.0
    alpha_any: float = 1.0
    beta_any: float = 1.0
    pulls: int = 0

    @property
    def mean_solve_rate(self) -> float:
        return self.alpha_mean / max(1e-6, self.alpha_mean + self.beta_mean)

    @property
    def pass_at_k_rate(self) -> float:
        return self.alpha_any / max(1e-6, self.alpha_any + self.beta_any)

    def update(self, solve_fraction: float, solved_any: bool, decay: float = 0.88) -> None:
        self.alpha_mean = decay * self.alpha_mean + float(solve_fraction)
        self.beta_mean = decay * self.beta_mean + float(1.0 - solve_fraction)
        self.alpha_any = decay * self.alpha_any + (1.0 if solved_any else 0.0)
        self.beta_any = decay * self.beta_any + (0.0 if solved_any else 1.0)
        self.pulls += 1


@dataclass(frozen=True)
class SteppingRungSpec:
    gene: str
    domain: str
    difficulty: float
    level_int: int
    n_ops_range: tuple[int, int]
    max_cond: int | None
    filler_prob: float
    force_multihop_cond: bool
    induce_tier: str = ""  # "", "1op", "2op_simple", "2op_full", "3op_full"


STEPPING_LADDER: tuple[SteppingRungSpec, ...] = (
    # py: fine-grained 3 -> 4 -> 5 -> 6 -> 7-8 -> 9-12 ops (realistic ID filler rates!)
    SteppingRungSpec("py:L1.25", "py", 1.25, 2, (3, 3), 1, 0.12, False),
    SteppingRungSpec("py:L1.50", "py", 1.50, 2, (4, 4), 1, 0.15, False),
    SteppingRungSpec("py:L1.75", "py", 1.75, 2, (5, 5), 2, 0.17, False),
    SteppingRungSpec("py:L2.00", "py", 2.00, 2, (6, 6), None, 0.18, False),
    SteppingRungSpec("py:L2.50", "py", 2.50, 3, (7, 8), None, 0.20, True),
    SteppingRungSpec("py:L3.00", "py", 3.00, 3, (9, 12), None, 0.22, True),
    # story: fine-grained 3 -> 4 -> 5 -> 6 -> 7-8 -> 9-12 events
    SteppingRungSpec("story:L1.25", "story", 1.25, 2, (3, 3), 1, 0.12, False),
    SteppingRungSpec("story:L1.50", "story", 1.50, 2, (4, 4), 1, 0.15, False),
    SteppingRungSpec("story:L1.75", "story", 1.75, 2, (5, 5), 2, 0.17, False),
    SteppingRungSpec("story:L2.00", "story", 2.00, 2, (6, 6), None, 0.18, False),
    SteppingRungSpec("story:L2.50", "story", 2.50, 3, (7, 8), None, 0.20, True),
    SteppingRungSpec("story:L3.00", "story", 3.00, 3, (9, 12), None, 0.22, True),
    # induce: strictly ID equivalence classes (zero OOD overlap!)
    SteppingRungSpec("induce:L1.50", "induce", 1.50, 2, (2, 2), None, 0.0, False, "2op_simple"),
    SteppingRungSpec("induce:L2.00", "induce", 2.00, 2, (2, 2), None, 0.0, False, "2op_full"),
    SteppingRungSpec("induce:L2.50", "induce", 2.50, 3, (3, 3), None, 0.0, False, "3op_full"),
    SteppingRungSpec("induce:L3.00", "induce", 3.00, 3, (3, 3), None, 0.0, False, "3op_full"),
)


class SteppingStoneChallenger:
    """Per-domain continuous stepping-stone Challenger targeting ``[20%, 65%]`` Goldilocks yield.

    Outputs ONLY prompt metadata (zero oracle ``think``/``ans``/``ops`` exposed to the solver!)
    and strictly enforces zero overlap against ``banned_prompts`` and ``ood_induce_v2``.
    """

    def __init__(
        self,
        seed: int = 42,
        *,
        goldilocks_low: float = 0.20,
        goldilocks_high: float = 0.65,
        banned_prompts: set[str] | None = None,
        partition_seed: int = OOD_PARTITION_SEED,
    ) -> None:
        self.rng = random.Random(seed)
        self.low = float(goldilocks_low)
        self.high = float(goldilocks_high)
        self.center = 0.5 * (self.low + self.high)
        self.banned_prompts = set(banned_prompts) if banned_prompts else set()
        self.partition_seed = int(partition_seed)

        self.part = get_induce_partition(self.partition_seed)
        # Simpler 2-op subset (pure permutation/add, no conditional/mod12 clock shift) strictly inside ID!
        self.id_2op_simple = tuple(
            ops for ops in self.part.id_2op_reps if ("ev_sw" not in ops and "clk_sh" not in ops)
        ) or self.part.id_2op_reps

        self.specs: dict[str, SteppingRungSpec] = {sp.gene: sp for sp in STEPPING_LADDER}
        self.by_domain: dict[str, list[SteppingRungSpec]] = {"py": [], "story": [], "induce": []}
        for sp in STEPPING_LADDER:
            self.by_domain[sp.domain].append(sp)
        self.stats: dict[str, RungStats] = {sp.gene: RungStats() for sp in STEPPING_LADDER}
        # Start each domain right at its first beyond-L1 stepping stones!
        self.domain_unlocked_idx: dict[str, int] = {
            "py": 1,      # unlocks py:L1.25 and py:L1.50 immediately
            "story": 1,   # unlocks story:L1.25 and story:L1.50 immediately
            "induce": 1,  # unlocks induce:L1.50 and induce:L2.00 immediately
        }
        self.domain_weights: dict[str, float] = {"py": 0.36, "story": 0.36, "induce": 0.28}

    def update_frontier_unlocks(self) -> dict[str, float]:
        """Advances each domain's unlocked stepping-stone cursor once current rungs enter/pass Goldilocks."""
        unlocked_diff: dict[str, float] = {}
        for dom, rungs in self.by_domain.items():
            cur_idx = self.domain_unlocked_idx[dom]
            # Check highest currently unlocked rung (or second highest) for promotion
            check_idx = min(cur_idx, len(rungs) - 1)
            st = self.stats[rungs[check_idx].gene]
            prev_st = self.stats[rungs[max(0, check_idx - 1)].gene]
            can_advance = (
                st.pulls >= 6 and (st.pass_at_k_rate >= 0.40 or st.mean_solve_rate >= 0.25)
            ) or (
                prev_st.pulls >= 8 and prev_st.mean_solve_rate >= 0.55 and st.pulls >= 4
            )
            if can_advance and cur_idx < len(rungs) - 1:
                self.domain_unlocked_idx[dom] = cur_idx + 1
            unlocked_diff[dom] = rungs[self.domain_unlocked_idx[dom]].difficulty
        return unlocked_diff

    def _rung_weight(self, sp: SteppingRungSpec, idx: int, max_idx: int) -> float:
        if idx > max_idx:
            # Tiny probe on next rung immediately above frontier so transitions stay smooth
            return 0.08 if idx == max_idx + 1 else 0.0
        st = self.stats[sp.gene]
        # Blend mean solve rate + pass@K so Goldilocks frontier rungs with strong pass@K stay hot!
        eff_p = 0.65 * st.mean_solve_rate + 0.35 * st.pass_at_k_rate
        width = max(0.12, 0.5 * (self.high - self.low))
        zpd = math.exp(-0.5 * ((eff_p - self.center) / width) ** 2)
        in_band = 1.6 if (self.low <= eff_p <= self.high) else 1.0
        ucb = 0.40 / math.sqrt(st.pulls + 1.0)
        # Push mass forward toward the highest unlocked stepping stone as lower ones saturate
        frontier_bonus = 0.35 if idx == max_idx else (0.18 if idx == max_idx - 1 else 0.08)
        if st.mean_solve_rate > 0.80 and idx < max_idx:
            # Already mastered stepping stone: retain only small anti-forgetting weight
            return max(0.08, 0.18 * (zpd + ucb))
        return max(0.05, zpd * in_band + ucb + frontier_bonus)

    def sample_batch(self, n_challenges: int) -> list[dict[str, Any]]:
        """Samples ``n_challenges`` prompt-only, strictly leakage-free beyond-L1 challenges."""
        self.update_frontier_unlocks()
        items: list[dict[str, Any]] = []
        domains = list(self.domain_weights.keys())
        dom_w = [self.domain_weights[d] for d in domains]

        for _ in range(n_challenges):
            dom = self.rng.choices(domains, weights=dom_w, k=1)[0]
            rungs = self.by_domain[dom]
            max_idx = self.domain_unlocked_idx[dom]
            weights = [self._rung_weight(sp, i, max_idx) for i, sp in enumerate(rungs)]
            sp = self.rng.choices(rungs, weights=weights, k=1)[0]

            prompt = ""
            for _retry in range(32):
                if dom == "py":
                    n_ops = self.rng.randint(sp.n_ops_range[0], sp.n_ops_range[1])
                    prompt = _make_stepping_py_prompt(
                        self.rng,
                        n_ops=n_ops,
                        max_cond=sp.max_cond,
                        filler_prob=sp.filler_prob,
                        force_multihop_cond=sp.force_multihop_cond,
                    )
                elif dom == "story":
                    n_ev = self.rng.randint(sp.n_ops_range[0], sp.n_ops_range[1])
                    prompt = _make_stepping_story_prompt(
                        self.rng,
                        n_ev=n_ev,
                        max_cond=sp.max_cond,
                        filler_prob=sp.filler_prob,
                        force_multihop_cond=sp.force_multihop_cond,
                    )
                else:
                    if sp.induce_tier == "2op_simple":
                        ops = self.rng.choice(self.id_2op_simple)
                    elif sp.induce_tier == "2op_full":
                        ops = self.rng.choice(self.part.id_2op_reps)
                    else:
                        ops = self.rng.choice(self.part.id_3op_reps)
                    assert not is_induce_ops_ood(ops, seed=self.partition_seed)
                    # Build disambiguated prompt, then IMMEDIATELY drop oracle think/ans/ops!
                    raw_it = _make_disambiguated_induce_item(
                        self.rng,
                        ops,
                        level=sp.level_int,
                        trace_tier="tier1",
                        require_unique=True,
                        seed=self.partition_seed,
                    )
                    prompt = raw_it["prompt"]
                if normalize_prompt(prompt) not in self.banned_prompts:
                    break

            # Strictly prompt-only challenge record (ZERO oracle ans/think/ops!)
            items.append(
                {
                    "prompt": prompt,
                    "domain": sp.domain,
                    "level": sp.level_int,
                    "difficulty": sp.difficulty,
                    "curriculum_gene": sp.gene,
                }
            )
        return items

    def record_outcome(self, gene: str, solve_fraction: float, solved_any: bool) -> None:
        if gene in self.stats:
            self.stats[gene].update(solve_fraction, solved_any)

    def snapshot(self) -> dict[str, Any]:
        return {
            "unlocked_difficulty": {
                dom: self.by_domain[dom][idx].difficulty
                for dom, idx in self.domain_unlocked_idx.items()
            },
            "rung_mean_rates": {g: round(st.mean_solve_rate, 4) for g, st in self.stats.items() if st.pulls > 0},
            "rung_pass_at_k": {g: round(st.pass_at_k_rate, 4) for g, st in self.stats.items() if st.pulls > 0},
        }


# ---------------------------------------------------------------------------
# Zero-Oracle Hindsight Sub-Trajectory & Residual Composition Extractors
# ---------------------------------------------------------------------------

def _build_py_prefix_prompts(prompt: str, min_ops: int = 3) -> list[tuple[int, str]]:
    """Returns ``[(k_ops, prefix_prompt), ...]`` for ``min_ops <= k < total_ops`` (descending)."""
    p = prompt.strip()
    if not p.startswith("py:") or "->" not in p:
        return []
    body = p[len("py:") :].split("->", 1)[0]
    stmts = [s.strip() for s in body.split(";") if s.strip()]
    if len(stmts) <= 4 + min_ops:
        return []
    init_stmts = stmts[:4]
    op_stmts = stmts[4:]
    prefixes: list[tuple[int, str]] = []
    # Keep prefixes strictly shorter than full prompt and >= min_ops
    for k in range(len(op_stmts) - 1, min_ops - 1, -1):
        sub_p = "py: " + " ; ".join(init_stmts + op_stmts[:k]) + " ->"
        prefixes.append((k, sub_p))
    return prefixes


def _build_story_prefix_prompts(prompt: str, min_ev: int = 3) -> list[tuple[int, str]]:
    """Returns ``[(k_ev, prefix_prompt), ...]`` for ``min_ev <= k < total_ev`` (descending)."""
    p = prompt.strip()
    if not p.startswith("story:") or "query" not in p:
        return []
    body = p[len("story:") :].split("query", 1)[0]
    clauses = [c.strip() for c in body.split(".") if c.strip()]
    if len(clauses) <= 1 + min_ev:
        return []
    init_cl = clauses[0]
    ev_cls = clauses[1:]
    prefixes: list[tuple[int, str]] = []
    for k in range(len(ev_cls) - 1, min_ev - 1, -1):
        sub_p = "story: " + ". ".join([init_cl] + ev_cls[:k]) + ". query ->"
        prefixes.append((k, sub_p))
    return prefixes


def extract_hindsight_prefix_discoveries(
    challenge: dict[str, Any],
    thinks: Sequence[str],
    answers: Sequence[str],
    results: Sequence[VerificationResult],
    *,
    banned_prompts: set[str],
    seen_prompts: set[str],
    min_prefix_ops: int = 3,
    max_per_challenge: int = 2,
) -> list[dict[str, Any]]:
    """Zero-oracle Hindsight Experience Replay: harvests verified ``k >= 3`` prefix executions.

    Never fabricates a trace: only keeps `(prefix_prompt, model_think, model_ans)` where
    the model's OWN rollout passes ``verify_trace(..., known_gold=None, mode='process_strict')``.
    """
    dom = challenge["domain"]
    if dom not in ("py", "story"):
        return []
    prefixes = (
        _build_py_prefix_prompts(challenge["prompt"], min_ops=min_prefix_ops)
        if dom == "py"
        else _build_story_prefix_prompts(challenge["prompt"], min_ev=min_prefix_ops)
    )
    if not prefixes:
        return []

    # Pre-filter candidate failed rollouts that are at least syntax & <think>/<ans> self-consistent
    cand_rollouts: list[tuple[str, str]] = []
    seen_ta: set[tuple[str, str]] = set()
    for th, an, vr in zip(thinks, answers, results):
        if vr.accepted:
            continue
        key = (th, an)
        if key in seen_ta:
            continue
        sc_ok, _ = verify_prompt_only_self_consistency(challenge["prompt"], th, an)
        if sc_ok:
            seen_ta.add(key)
            cand_rollouts.append(key)
    if not cand_rollouts:
        return []

    harvested: list[dict[str, Any]] = []
    for k_ops, sub_p in prefixes:
        if len(harvested) >= max_per_challenge:
            break
        np_sub = normalize_prompt(sub_p)
        if np_sub in banned_prompts or np_sub in seen_prompts:
            continue
        for th, an in cand_rollouts:
            vr_sub = verify_trace(sub_p, th, an, known_gold=None, mode="process_strict")
            if vr_sub.accepted:
                seen_prompts.add(np_sub)
                harvested.append(
                    {
                        "prompt": sub_p,
                        "think": vr_sub.canonical_think,
                        "ans": vr_sub.pred_ans,
                        "resp_text": format_ar_response_text(vr_sub.canonical_think, vr_sub.pred_ans),
                        "domain": dom,
                        "level": 2 if k_ops <= 6 else 3,
                        "difficulty": 1.25 if k_ops == 3 else (1.50 if k_ops == 4 else (1.75 if k_ops == 5 else (2.0 if k_ops == 6 else 2.5))),
                        "source": "hindsight_prefix",
                        "prefix_ops": k_ops,
                    }
                )
                break
    return harvested


@torch.no_grad()
def _rank_first_primitives_by_model(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    device: str | torch.device,
    *,
    top_m: int = 4,
) -> list[list[str]]:
    """Ranks the 8 primitive ``induce:`` rules strictly by the model's OWN next-token log-probabilities."""
    if not prompts:
        return []
    was_train = model.training
    model.eval()
    dev = torch.device(device)
    pad_id = get_pad_id(tokenizer, model)

    # Pre-encode the 8 primitive op names (all are single atomic tokens in superbpe_op_atomic!)
    op_tok_ids: dict[str, list[int]] = {
        k: encode_text_compat(tokenizer, KEY_TO_OP_NAME[k], add_bos=False, add_eos=False)[0]
        for k in PRIMITIVE_KEYS
    }
    first_tok_map = {k: ids[0] for k, ids in op_tok_ids.items() if ids}

    rule_prefix_ids, _ = encode_text_compat(tokenizer, " <think> rule ", add_bos=False, add_eos=False)
    pref_seqs: list[list[int]] = []
    for p in prompts:
        pb, _ = encode_text_compat(tokenizer, p, add_bos=True, add_eos=False)
        pref_seqs.append(pb + rule_prefix_ids)

    ranked_all: list[list[str]] = []
    bs = 16 if dev.type == "mps" else 32
    for st in range(0, len(pref_seqs), bs):
        sub = pref_seqs[st : st + bs]
        max_l = max(len(s) for s in sub)
        # Bucket to multiple of 16 to avoid MPSGraph dynamic shape churn
        bkt_l = max(16, ((max_l + 15) // 16) * 16)
        inp = torch.full((len(sub), bkt_l), pad_id, dtype=torch.long, device=dev)
        mask = torch.zeros((len(sub), bkt_l), dtype=torch.bool, device=dev)
        pos_idx = []
        for i, s in enumerate(sub):
            inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            mask[i, : len(s)] = True
            pos_idx.append(len(s) - 1)
        out = model(inp, attention_mask=mask, return_hidden=False)
        ar = torch.arange(len(sub), device=dev)
        pos_t = torch.tensor(pos_idx, dtype=torch.long, device=dev)
        logp = F.log_softmax(out.logits[ar, pos_t].float(), dim=-1).cpu()
        for i in range(len(sub)):
            scored = [(float(logp[i, tid].item()), k) for k, tid in first_tok_map.items()]
            scored.sort(key=lambda kv: kv[0], reverse=True)
            ranked_all.append([k for _, k in scored[: max(1, int(top_m))]])

    if was_train:
        model.train()
    return ranked_all


@torch.no_grad()
def discover_induce_residual_compositions(
    model: Any,
    tokenizer: Any,
    unsolved_groups: Sequence[dict[str, Any]],
    device: str | torch.device,
    *,
    top_m: int = 4,
    max_prompts: int = 48,
    banned_prompts: set[str],
    seen_prompts: set[str],
    partition_seed: int = OOD_PARTITION_SEED,
    max_think_tokens: int = 24,
    max_ans_tokens: int = 10,
) -> list[tuple[dict[str, Any], dict[str, Any] | None]]:
    """Zero-oracle model-residual chaining for multi-op ``induce:`` composition discovery.

    Strictly prompt-only (NEVER touches ``ops``/``think``/``ans`` ground truth):
      1. Model ranks top-``M`` first-step primitives ``op1`` from its OWN logits after
         ``<think> rule `` (unioned with any 1-op rules proposed in its K rollouts).
      2. Model ITSELF executes ``op1`` on ``tst`` (decoding ``zt`` from
         ``prompt + " <think> rule " + name(op1) + " -> "``).
      3. Applies hypothesized ``op1`` to the visible prompt demo inputs (same test-time
         primitive step used in ``verify_prompt_only_self_consistency``) to form the
         residual prompt ``P_resid(op1)``.
      4. Model ITSELF greedily solves ``P_resid(op1)`` to produce ``ops_rest`` and final
         ``ans_rest``.
      5. Composes ``ops_full = [op1] + ops_rest`` and verifies strictly WITHOUT
         ``known_gold`` via ``verify_trace(..., known_gold=None, mode='process_strict')``,
         plus asserts ``not is_induce_ops_ood(ops_full)``.

    Returns ``[(win_record, optional_near_miss_fail_record), ...]``.
    """
    cands = [
        g for g in unsolved_groups
        if g["challenge"]["domain"] == "induce"
        and normalize_prompt(g["challenge"]["prompt"]) not in banned_prompts
        and normalize_prompt(g["challenge"]["prompt"]) not in seen_prompts
    ][: max(0, int(max_prompts))]
    if not cands:
        return []

    prompts = [g["challenge"]["prompt"] for g in cands]
    ranked_ops = _rank_first_primitives_by_model(model, tokenizer, prompts, device, top_m=top_m)

    # Step 1: Collect candidate (group_idx, op1) pairs and ask model to execute op1 on tst -> zt!
    # Concatenate token IDs cleanly (encode(prompt) + encode(" <think> rule {op1} -> ")) to preserve
    # exact prompt/response token boundaries (zero `->` + ` ` merge!).
    step1_tok_seqs: list[list[int]] = []
    step1_meta: list[tuple[int, str, list[tuple[list[int], list[int]]], list[int]]] = []
    op_suffix_ids: dict[str, list[int]] = {
        k: encode_text_compat(tokenizer, f" <think> rule {KEY_TO_OP_NAME[k]} -> ", add_bos=False, add_eos=False)[0]
        for k in PRIMITIVE_KEYS
    }
    for gi, (grp, r_ops) in enumerate(zip(cands, ranked_ops)):
        parsed = parse_induce_prompt(grp["challenge"]["prompt"])
        if parsed is None:
            continue
        pairs, tst = parsed
        p_ids_base, _ = encode_text_compat(tokenizer, grp["challenge"]["prompt"], add_bos=True, add_eos=False)
        # Combine model's own rollout-proposed 1-op rules + top-M logit-ranked primitives (capped at top_m)
        op_pool: list[str] = []
        for th in grp["thinks"]:
            pth = _parse_induce_think(th)
            if pth is not None and len(pth[0]) == 1 and pth[0][0] not in op_pool:
                op_pool.append(pth[0][0])
        for k in r_ops:
            if k not in op_pool:
                op_pool.append(k)
        for op1 in op_pool[: max(1, int(top_m))]:
            step1_tok_seqs.append(p_ids_base + op_suffix_ids[op1])
            step1_meta.append((gi, op1, pairs, tst))

    if not step1_tok_seqs:
        return []

    # Fast cached short decode (model computes zt itself!)
    step1_outs = cached_generate_k_rollouts(
        model,
        tokenizer,
        [],
        device,
        prompt_token_ids=step1_tok_seqs,
        num_samples=1,
        temperature=0.0,
        top_p=1.0,
        max_think_tokens=8,
        max_ans_tokens=6,
        prompt_batch_size=32,
        stop_on_ans_end=True,
    )

    # Step 2: Build residual prompts from model's predicted zt + hypothesized op1 on visible demos
    resid_prompts: list[str] = []
    resid_meta: list[tuple[int, str, list[int]]] = []
    for (gi, op1, pairs, _tst), out1 in zip(step1_meta, step1_outs):
        # Extract model's predicted 3-int intermediate array from the continuation
        raw_th = out1["thinks"][0]
        raw_an = out1["answers"][0]
        cand_str = raw_th.split("</think>")[0].strip() if raw_th else raw_an
        cand_str = cand_str.split("->")[0].strip()
        parts = [x.strip() for x in cand_str.replace("[", "").replace("]", "").split(",") if x.strip()]
        if len(parts) < 3:
            continue
        try:
            zt = [int(parts[0]), int(parts[1]), int(parts[2])]
        except ValueError:
            continue
        z_pairs = [(apply_composed_rule(x, [op1]), y) for x, y in pairs]
        demo_s = " ; ".join(f"[{format_array_csv(z)}] -> [{format_array_csv(y)}]" for z, y in z_pairs)
        resid_p = f"induce: {demo_s} ; [{format_array_csv(zt)}] ->"
        resid_prompts.append(resid_p)
        resid_meta.append((gi, op1, zt))

    if not resid_prompts:
        return []

    # Step 3: Model solves residual prompts greedily in one fast batched cached pass!
    resid_preds = cached_greedy_decode(
        model,
        tokenizer,
        resid_prompts,
        device,
        max_think_tokens=max_think_tokens,
        max_ans_tokens=max_ans_tokens,
        batch_size=32,
    )

    discovered: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    solved_g: set[int] = set()
    for (gi, op1, zt), (th_rest, an_rest) in zip(resid_meta, resid_preds):
        if gi in solved_g:
            continue
        pth_r = _parse_induce_think(th_rest, max_depth=3)
        if pth_r is None:
            continue
        ops_rest = pth_r[0]
        ops_full = [op1] + list(ops_rest)
        if len(ops_full) < 2 or len(ops_full) > 3:
            continue
        # Strict functional-equivalence OOD safety guard!
        if is_induce_ops_ood(ops_full, seed=partition_seed):
            continue
        grp = cands[gi]
        prompt = grp["challenge"]["prompt"]
        comp_think = f"rule {' then '.join(KEY_TO_OP_NAME[k] for k in ops_full)} -> {format_array_csv(zt)}"
        # Strictly prompt-only verification (known_gold=None)!
        vr = verify_trace(prompt, comp_think, an_rest, known_gold=None, mode="process_strict")
        if not vr.accepted:
            continue
        np_p = normalize_prompt(prompt)
        if np_p in banned_prompts or np_p in seen_prompts:
            continue
        seen_prompts.add(np_p)
        solved_g.add(gi)
        win_rec = {
            "prompt": prompt,
            "think": vr.canonical_think,
            "ans": vr.pred_ans,
            "resp_text": format_ar_response_text(vr.canonical_think, vr.pred_ans),
            "domain": "induce",
            "level": len(ops_full),
            "difficulty": 2.0 if len(ops_full) == 2 else 3.0,
            "ops": list(ops_full),
            "source": "hindsight_residual_compose",
        }
        fail_idx = select_near_miss_failure(grp["results"])
        lose_rec: dict[str, Any] | None = None
        if fail_idx is not None:
            fr = grp["results"][fail_idx]
            lose_rec = {
                "prompt": prompt,
                "think": fr.canonical_think,
                "ans": fr.pred_ans,
                "resp_text": grp["resp_texts"][fail_idx],
                "domain": "induce",
                "level": len(ops_full),
            }
        discovered.append((win_rec, lose_rec))
    return discovered


# ---------------------------------------------------------------------------
# Numerically Bounded Schulman KL Losses (Prevents exp(+20) RLOO Explosions!)
# ---------------------------------------------------------------------------

def _safe_schulman_reverse_kl(
    logp_cur: torch.Tensor, logp_ref: torch.Tensor, max_delta: float = 3.0
) -> torch.Tensor:
    """Strictly non-negative Schulman k3 KL with safe outlier clamping (<= exp(3)-4 = 16.09)."""
    delta = (logp_ref - logp_cur).clamp(-max_delta, max_delta)
    return torch.exp(delta) - delta - 1.0


def _compute_safe_sft_loss(
    model: Any,
    batch: dict[str, torch.Tensor | None],
    *,
    ref_model: Any | None = None,
    kl_beta: float = 0.0,
    reg_loss_weight: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Masked token NLL with safely bounded Schulman reverse-KL anchor."""
    out = model.compute_logprobs(
        batch["prompt_ids"],
        batch["resp_ids"],
        prompt_mask=batch["prompt_mask"],
        resp_mask=batch["resp_mask"],
        prompt_mod_ids=batch["prompt_mod_ids"],
        resp_mod_ids=batch["resp_mod_ids"],
    )
    T_lp = out.token_logprobs.shape[1]
    mask = batch["resp_mask"][:, :T_lp].float()  # type: ignore[index]
    denom = mask.sum().clamp(min=1.0)
    nll = -(out.token_logprobs * mask).sum() / denom
    loss = nll + reg_loss_weight * out.reg_loss

    kl_val = 0.0
    if ref_model is not None and kl_beta > 0.0:
        with torch.no_grad():
            ref_out = ref_model.compute_logprobs(
                batch["prompt_ids"],
                batch["resp_ids"],
                prompt_mask=batch["prompt_mask"],
                resp_mask=batch["resp_mask"],
                prompt_mod_ids=batch["prompt_mod_ids"],
                resp_mod_ids=batch["resp_mod_ids"],
            )
        kl = (_safe_schulman_reverse_kl(out.token_logprobs, ref_out.token_logprobs[:, :T_lp]) * mask).sum() / denom
        loss = loss + kl_beta * kl
        kl_val = float(kl.detach().item())

    ent = float((out.token_entropy * mask).sum().detach().item() / denom.item())
    return loss, {
        "loss": float(loss.detach().item()),
        "nll": float(nll.detach().item()),
        "kl": kl_val,
        "entropy": ent,
    }


def _compute_safe_rloo_loss(
    model: Any,
    batch: dict[str, torch.Tensor | None],
    old_token_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    *,
    ref_model: Any | None = None,
    ppo_clip_eps: float = 0.20,
    kl_beta: float = 0.10,
    reg_loss_weight: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """PPO-clipped RLOO/GRPO loss with safely bounded Schulman KL (zero exp(+20) explosion!)."""
    out = model.compute_logprobs(
        batch["prompt_ids"],
        batch["resp_ids"],
        prompt_mask=batch["prompt_mask"],
        resp_mask=batch["resp_mask"],
        prompt_mod_ids=batch["prompt_mod_ids"],
        resp_mod_ids=batch["resp_mod_ids"],
    )
    T_lp = out.token_logprobs.shape[1]
    mask = batch["resp_mask"][:, :T_lp].float()  # type: ignore[index]
    denom = mask.sum().clamp(min=1.0)

    log_ratio = (out.token_logprobs - old_token_logprobs[:, :T_lp].detach()).clamp(-5.0, 5.0)
    ratio = torch.exp(log_ratio)
    adv_tok = advantages.detach().unsqueeze(-1)

    surr1 = ratio * adv_tok
    surr2 = ratio.clamp(1.0 - ppo_clip_eps, 1.0 + ppo_clip_eps) * adv_tok
    pg_loss = -(torch.minimum(surr1, surr2) * mask).sum() / denom
    loss = pg_loss + reg_loss_weight * out.reg_loss

    kl_val = 0.0
    if ref_model is not None and kl_beta > 0.0:
        with torch.no_grad():
            ref_out = ref_model.compute_logprobs(
                batch["prompt_ids"],
                batch["resp_ids"],
                prompt_mask=batch["prompt_mask"],
                resp_mask=batch["resp_mask"],
                prompt_mod_ids=batch["prompt_mod_ids"],
                resp_mod_ids=batch["resp_mod_ids"],
            )
        kl = (_safe_schulman_reverse_kl(out.token_logprobs, ref_out.token_logprobs[:, :T_lp]) * mask).sum() / denom
        loss = loss + kl_beta * kl
        kl_val = float(kl.detach().item())

    ent = float((out.token_entropy * mask).sum().detach().item() / denom.item())
    return loss, {
        "loss": float(loss.detach().item()),
        "pg_loss": float(pg_loss.detach().item()),
        "kl": kl_val,
        "entropy": ent,
    }


# ---------------------------------------------------------------------------
# Unified Step-Matched Stepping-Stone RSI Runner (C0, R1, R2)
# ---------------------------------------------------------------------------

class SteppingStoneRSIRunner:
    """Strictly step-matched stepping-stone RSI runner for ``C0``, ``R1``, and ``R2``."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        bootstrap_pool: Sequence[dict[str, Any]],
        val_exam: dict[str, list[dict[str, Any]]],
        config: SteppingStoneRSIConfig,
        device: str | torch.device,
        *,
        banned_prompts: set[str] | None = None,
        optimizer_factory: Callable[[nn.Module, float, float], torch.optim.Optimizer] | None = None,
    ) -> None:
        config.validate()
        self.model = model.to(device)
        self.tokenizer = tokenizer
        # Ensure bootstrap records use exact AR leading-space response formatting (zero token-0 KL drift!)
        self.bootstrap_pool = [
            {
                **r,
                "resp_text": format_ar_response_text(r["think"], r["ans"]),
            }
            for r in bootstrap_pool
        ]
        self.val_exam = val_exam
        self.cfg = config
        self.device = device
        self.rng = random.Random(config.seed)
        self.optimizer_factory = optimizer_factory

        self.ref_model: Any | None = None
        if config.algorithm != "C0_fixed_data" and (config.kl_beta > 0.0 or config.use_ref_dpo):
            self.ref_model = copy.deepcopy(self.model).to(device)
            self.ref_model.eval()
            for p in self.ref_model.parameters():
                p.requires_grad_(False)

        all_banned = set(banned_prompts) if banned_prompts is not None else collect_banned_exam_prompts(".")
        for v_items in val_exam.values():
            for it in v_items:
                if "prompt" in it:
                    all_banned.add(normalize_prompt(it["prompt"]))
        self.banned_prompts = all_banned

        self.challenger = SteppingStoneChallenger(
            seed=config.seed + 3001,
            goldilocks_low=config.goldilocks_low,
            goldilocks_high=config.goldilocks_high,
            banned_prompts=all_banned,
            partition_seed=config.partition_seed,
        )
        self.temp_ctrl = AdaptiveTempController(
            base_temp=config.base_temp, min_temp=config.min_temp, max_temp=config.max_temp
        )
        self.frontier_buffer: list[dict[str, Any]] = []
        self.seen_frontier_prompts: set[str] = set()
        self.induce_sig_counts: dict[Any, int] = {}
        self.total_grad_steps = 0
        self.total_rollouts = 0
        self.history: list[dict[str, Any]] = []
        self._last_post_val: dict[str, float] | None = None
        self.opt = self._make_optimizer()

    def _make_optimizer(self) -> torch.optim.Optimizer:
        if self.optimizer_factory is not None:
            return self.optimizer_factory(self.model, self.cfg.lr, self.cfg.weight_decay)
        return torch.optim.AdamW(self.model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)

    def _collect_session_discoveries(
        self,
        challenges: Sequence[dict[str, Any]],
        *,
        temperature: float,
        sess_seed: int,
        session_idx: int,
    ) -> dict[str, Any]:
        """Runs K=16 cached rollouts + zero-oracle hindsight prefix & residual discovery."""
        cfg = self.cfg
        raw_outs = cached_generate_k_rollouts(
            self.model,
            self.tokenizer,
            [c["prompt"] for c in challenges],
            self.device,
            num_samples=cfg.k_rollouts,
            temperature=temperature,
            top_p=cfg.top_p,
            stratify_temperatures=cfg.stratify_temperatures,
            max_think_tokens=cfg.max_think_tokens,
            max_ans_tokens=cfg.max_ans_tokens,
            prompt_batch_size=cfg.rollout_prompt_batch,
            seed=sess_seed,
        )
        self.total_rollouts += len(challenges) * cfg.k_rollouts

        direct_wins: list[dict[str, Any]] = []
        prefix_wins: list[dict[str, Any]] = []
        residual_wins: list[dict[str, Any]] = []
        contrastive_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        rl_groups: list[dict[str, Any]] = []
        unsolved_induce: list[dict[str, Any]] = []

        goldilocks_cnt = 0
        pass_rates: list[float] = []
        uniq_ratios: list[float] = []
        proc_among_ans = [0, 0]

        for ch, out in zip(challenges, raw_outs):
            ths: list[str] = out["thinks"]
            ans: list[str] = out["answers"]
            mean_lps: list[float] = out["mean_logprobs"]
            res_list: list[VerificationResult] = []
            resp_texts: list[str] = []
            uniq_set: set[tuple[str, str]] = set()

            # Compute prompt-only fallback gold ONCE per induce prompt (16x faster, still ZERO oracle!)
            prompt_gold_cache: str | None = None
            if ch["domain"] == "induce":
                parsed_ind = parse_induce_prompt(ch["prompt"])
                if parsed_ind is not None:
                    prompt_gold_cache = _find_induce_gold_fallback(parsed_ind[0], parsed_ind[1], max_depth=3)

            for th, an in zip(ths, ans):
                vr = verify_trace(
                    ch["prompt"],
                    th,
                    an,
                    known_gold=prompt_gold_cache,
                    mode="process_strict",
                    trace_tier=cfg.trace_tier,
                )
                res_list.append(vr)
                resp_texts.append(format_ar_response_text(th, an))
                uniq_set.add((th, an))
                if vr.ans_ok:
                    proc_among_ans[1] += 1
                    proc_among_ans[0] += int(vr.proc_ok)

            n_acc = sum(1 for r in res_list if r.accepted)
            p_rate = n_acc / max(1, len(res_list))
            pass_rates.append(p_rate)
            uniq_ratios.append(len(uniq_set) / max(1, len(res_list)))
            self.challenger.record_outcome(ch["curriculum_gene"], p_rate, n_acc > 0)

            if cfg.goldilocks_low <= p_rate <= cfg.goldilocks_high:
                goldilocks_cnt += 1

            grp = {
                "challenge": ch,
                "thinks": ths,
                "answers": ans,
                "results": res_list,
                "mean_logprobs": mean_lps,
                "resp_texts": resp_texts,
            }

            win_idx = select_best_rollout(res_list, mean_lps, allow_length_hack=False)
            if win_idx is not None:
                wr = res_list[win_idx]
                np_p = normalize_prompt(ch["prompt"])
                # Safety guard on induce OOD equivalence classes
                ind_ok = True
                if ch["domain"] == "induce":
                    pth_w = _parse_induce_think(wr.canonical_think)
                    if pth_w is not None and is_induce_ops_ood(pth_w[0], seed=cfg.partition_seed):
                        ind_ok = False
                if ind_ok and np_p not in self.banned_prompts:
                    win_rec = {
                        "prompt": ch["prompt"],
                        "think": wr.canonical_think,
                        "ans": wr.pred_ans,
                        "resp_text": resp_texts[win_idx],
                        "domain": ch["domain"],
                        "level": ch["level"],
                        "difficulty": ch["difficulty"],
                        "source": f"direct_S{session_idx}",
                    }
                    if np_p not in self.seen_frontier_prompts:
                        self.seen_frontier_prompts.add(np_p)
                        direct_wins.append(win_rec)
                    fail_idx = select_near_miss_failure(res_list)
                    if fail_idx is not None:
                        fr = res_list[fail_idx]
                        lose_rec = {
                            "prompt": ch["prompt"],
                            "think": fr.canonical_think,
                            "ans": fr.pred_ans,
                            "resp_text": resp_texts[fail_idx],
                            "domain": ch["domain"],
                            "level": ch["level"],
                        }
                        contrastive_pairs.append((win_rec, lose_rec))
            else:
                if ch["domain"] in ("py", "story") and cfg.enable_hindsight_prefix:
                    hp = extract_hindsight_prefix_discoveries(
                        ch,
                        ths,
                        ans,
                        res_list,
                        banned_prompts=self.banned_prompts,
                        seen_prompts=self.seen_frontier_prompts,
                        min_prefix_ops=3,
                        max_per_challenge=2,
                    )
                    prefix_wins.extend(hp)
                elif ch["domain"] == "induce" and cfg.enable_hindsight_residual:
                    unsolved_induce.append(grp)

            # Online RLOO mixed win/loss groups (strictly gated: >=1 win AND >=1 loss!)
            if 0 < n_acc < len(res_list):
                grp["rl_rewards"] = [1.0 if r.accepted else 0.0 for r in res_list]
                rl_groups.append(grp)

        # Zero-oracle model-residual composition discovery for unsolved induce prompts
        if cfg.enable_hindsight_residual and unsolved_induce:
            res_pairs = discover_induce_residual_compositions(
                self.model,
                self.tokenizer,
                unsolved_induce,
                self.device,
                top_m=cfg.residual_top_m,
                max_prompts=cfg.max_residual_prompts_per_session,
                banned_prompts=self.banned_prompts,
                seen_prompts=self.seen_frontier_prompts,
                partition_seed=cfg.partition_seed,
                max_think_tokens=cfg.max_think_tokens,
                max_ans_tokens=cfg.max_ans_tokens,
            )
            for w_rec, l_rec in res_pairs:
                w_rec["source"] = f"hindsight_residual_S{session_idx}"
                residual_wins.append(w_rec)
                if l_rec is not None:
                    contrastive_pairs.append((w_rec, l_rec))

        all_new = direct_wins + prefix_wins + residual_wins
        mean_uniq = sum(uniq_ratios) / max(1, len(uniq_ratios))
        mean_pr = sum(pass_rates) / max(1, len(pass_rates))
        think_faith = (
            round(100.0 * proc_among_ans[0] / proc_among_ans[1], 2)
            if proc_among_ans[1] > 0
            else 0.0
        )
        return {
            "all_new": all_new,
            "direct_wins": direct_wins,
            "prefix_wins": prefix_wins,
            "residual_wins": residual_wins,
            "contrastive_pairs": contrastive_pairs,
            "rl_groups": rl_groups,
            "goldilocks_count": goldilocks_cnt,
            "mean_unique_ratio": round(mean_uniq, 4),
            "mean_pass_rate": round(mean_pr, 4),
            "think_faithfulness_pct": think_faith,
        }

    def run_session(self, session_idx: int) -> dict[str, Any]:
        """Executes 1 strictly step-counted session (EXACTLY ``cfg.steps_per_session`` steps)."""
        t0 = time.perf_counter()
        cfg = self.cfg
        eval_bs = 4 if cfg.batch_size <= 8 else 64
        if self._last_post_val is not None:
            pre_val = dict(self._last_post_val)
        else:
            pre_val = evaluate_exam_levels_cached(
                self.model,
                self.tokenizer,
                self.val_exam,
                self.device,
                batch_size=eval_bs,
                max_think_tokens=cfg.max_think_tokens,
                max_ans_tokens=cfg.max_ans_tokens,
                trace_tier=cfg.trace_tier,
            )

        opt = self.opt

        # ---- C0_fixed_data: MANDATORY STEP-MATCHED NON-RSI CONTROL ----
        if cfg.algorithm == "C0_fixed_data":
            self.model.train()
            losses: list[float] = []
            ents: list[float] = []
            for _ in range(cfg.steps_per_session):
                recs = self.rng.choices(self.bootstrap_pool, k=cfg.batch_size)
                batch = collate_prompt_resp_bucketed(
                    recs, self.tokenizer, self.model, self.device, bucket=cfg.train_bucket
                )
                opt.zero_grad(set_to_none=True)
                loss, m = compute_sft_loss(
                    self.model, batch, reg_loss_weight=cfg.reg_loss_weight
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
                opt.step()
                self.total_grad_steps += 1
                losses.append(m["loss"])
                ents.append(m["entropy"])

            post_val = evaluate_exam_levels_cached(
                self.model,
                self.tokenizer,
                self.val_exam,
                self.device,
                batch_size=eval_bs,
                max_think_tokens=cfg.max_think_tokens,
                max_ans_tokens=cfg.max_ans_tokens,
                trace_tier=cfg.trace_tier,
            )
            self._last_post_val = dict(post_val)
            entry = {
                "session": session_idx,
                "algorithm": cfg.algorithm,
                "grad_steps_session": cfg.steps_per_session,
                "total_grad_steps": self.total_grad_steps,
                "rollouts_session": 0,
                "novel_discoveries_total": 0,
                "direct_wins": 0,
                "hindsight_prefix_wins": 0,
                "hindsight_residual_wins": 0,
                "frontier_buffer_size": 0,
                "unique_induce_equiv_classes_discovered": 0,
                "goldilocks_count": 0,
                "contrastive_pairs": 0,
                "active_rl_groups": 0,
                "rl_steps_taken": 0,
                "simpo_steps_taken": 0,
                "sft_steps_taken": cfg.steps_per_session,
                "unique_rollout_ratio": 0.0,
                "think_faithfulness_pct": 0.0,
                "temperature": 0.0,
                "mean_loss": round(sum(losses) / max(1, len(losses)), 4),
                "mean_entropy": round(sum(ents) / max(1, len(ents)), 4),
                "mean_kl": 0.0,
                "pre_val": pre_val,
                "post_val": post_val,
                "seconds": round(time.perf_counter() - t0, 2),
            }
            self.history.append(entry)
            return entry

        # ---- HIGH-YIELD STEPPING-STONE ROLLOUT & HINDSIGHT DISCOVERY PHASE ----
        sess_temp = self.temp_ctrl.temp
        challenges = self.challenger.sample_batch(cfg.n_challenges)
        disc = self._collect_session_discoveries(
            challenges,
            temperature=sess_temp,
            sess_seed=cfg.seed * 1009 + session_idx * 53,
            session_idx=session_idx,
        )
        new_wins: list[dict[str, Any]] = disc["all_new"]
        contrastive_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = disc["contrastive_pairs"]
        rl_groups: list[dict[str, Any]] = disc["rl_groups"]

        self.frontier_buffer.extend(new_wins)
        for rec in new_wins:
            if rec.get("domain") == "induce":
                ops_rec = rec.get("ops")
                if not ops_rec:
                    pth_r = _parse_induce_think(str(rec.get("think", "")))
                    if pth_r is not None:
                        ops_rec = list(pth_r[0])
                if ops_rec:
                    sig = compute_rule_signature(ops_rec)
                    self.induce_sig_counts[sig] = self.induce_sig_counts.get(sig, 0) + 1
                    rec["_induce_sig"] = sig
        if len(self.frontier_buffer) > cfg.frontier_buffer_cap:
            self.frontier_buffer = self.frontier_buffer[-cfg.frontier_buffer_cap :]

        self.temp_ctrl.update(disc["mean_unique_ratio"], disc["mean_pass_rate"])

        # Precompute old policy logprobs in eval() mode for R2 online RLOO (bucket-padded!)
        cached_rl_batches: list[tuple[dict[str, torch.Tensor | None], torch.Tensor, torch.Tensor]] = []
        if cfg.algorithm == "R2_stepping_stone_grpo_simpo" and rl_groups:
            self.model.eval()
            # Cap per-group rollouts in RL batch to min(K, 8) (balanced wins + fails) so batch stays compact & MPS-safe!
            rl_k_sub = min(cfg.k_rollouts, 8)
            groups_per_batch = max(1, cfg.batch_size // rl_k_sub)
            self.rng.shuffle(rl_groups)
            with torch.no_grad():
                for g_st in range(0, len(rl_groups), groups_per_batch):
                    sub_g = rl_groups[g_st : g_st + groups_per_batch]
                    flat_recs = []
                    rew_rows = []
                    for g_item in sub_g:
                        ch = g_item["challenge"]
                        res_l = g_item["results"]
                        win_idxs = [i for i, r in enumerate(res_l) if r.accepted]
                        fail_idxs = [i for i, r in enumerate(res_l) if not r.accepted]
                        # Balanced unique subset of wins & near-miss failures when K > rl_k_sub
                        n_w = min(len(win_idxs), max(1, rl_k_sub // 2))
                        n_f = min(len(fail_idxs), rl_k_sub - n_w)
                        chosen_i = win_idxs[:n_w] + fail_idxs[:n_f]
                        if len(chosen_i) < rl_k_sub:
                            rem_pool = [i for i in (win_idxs[n_w:] + fail_idxs[n_f:])]
                            chosen_i.extend(rem_pool[: rl_k_sub - len(chosen_i)])
                        while len(chosen_i) < rl_k_sub:
                            chosen_i.append(self.rng.choice(win_idxs + fail_idxs))
                        rew_rows.append([1.0 if res_l[i].accepted else 0.0 for i in chosen_i])
                        for i_r in chosen_i:
                            flat_recs.append(
                                {
                                    "prompt": ch["prompt"],
                                    "think": res_l[i_r].canonical_think,
                                    "ans": res_l[i_r].pred_ans,
                                    "resp_text": g_item["resp_texts"][i_r],
                                }
                            )
                    b_dict = collate_prompt_resp_bucketed(
                        flat_recs, self.tokenizer, self.model, self.device, bucket=cfg.train_bucket
                    )
                    old_out = self.model.compute_logprobs(
                        b_dict["prompt_ids"],
                        b_dict["resp_ids"],
                        prompt_mask=b_dict["prompt_mask"],
                        resp_mask=b_dict["resp_mask"],
                        prompt_mod_ids=b_dict["prompt_mod_ids"],
                        resp_mod_ids=b_dict["resp_mod_ids"],
                    )
                    rew_t = torch.tensor(rew_rows, dtype=torch.float32, device=self.device)
                    adv_t = compute_group_advantages(rew_t, advantage_type=cfg.advantage_type).reshape(-1)
                    cached_rl_batches.append((b_dict, old_out.token_logprobs.detach(), adv_t))

        # ---- TRAINING PHASE: EXACTLY cfg.steps_per_session GRADIENT STEPS ----
        self.model.train()
        losses: list[float] = []
        ents: list[float] = []
        kls: list[float] = []
        rl_steps_taken = 0
        simpo_steps_taken = 0
        sft_steps_taken = 0

        max_rl_steps = (
            min(
                int(round(cfg.steps_per_session * cfg.rl_step_fraction)),
                cfg.max_ppo_epochs * len(cached_rl_batches),
            )
            if (cfg.algorithm == "R2_stepping_stone_grpo_simpo" and cached_rl_batches)
            else 0
        )
        max_simpo_steps = (
            int(round(cfg.steps_per_session * cfg.simpo_step_fraction))
            if (cfg.algorithm == "R2_stepping_stone_grpo_simpo" and contrastive_pairs)
            else 0
        )
        dpo_bs = min(cfg.batch_size, max(4, len(contrastive_pairs))) if contrastive_pairs else cfg.batch_size

        # Build difficulty + domain-balanced + quotient-equivalence novelty weights
        def _frontier_rec_weight(rec: dict[str, Any]) -> float:
            w = float(rec.get("difficulty", 1.5)) ** 1.5
            if rec.get("domain") == "induce":
                # Keep 2-op induce residual discoveries gently weighted so 1-op induce never forgets!
                sig = rec.get("_induce_sig")
                cnt = self.induce_sig_counts.get(sig, 1) if sig is not None else 1
                w = 0.45 * w / math.sqrt(float(max(1, cnt)))
            return max(0.05, w)

        buf_weights: list[float] = [_frontier_rec_weight(rec) for rec in self.frontier_buffer]
        new_weights: list[float] = [_frontier_rec_weight(rec) for rec in new_wins]

        for step_i in range(cfg.steps_per_session):
            opt.zero_grad(set_to_none=True)
            do_rl = False
            do_simpo = False
            if cfg.algorithm == "R2_stepping_stone_grpo_simpo":
                rem = cfg.steps_per_session - step_i
                need_rl = max_rl_steps - rl_steps_taken
                need_simpo = max_simpo_steps - simpo_steps_taken
                if need_rl > 0 and (step_i % 4 == 0 or need_rl >= rem):
                    do_rl = True
                elif need_simpo > 0 and (step_i % 5 == 1 or (need_rl + need_simpo) >= rem):
                    do_simpo = True

            if do_rl:
                b_rl, old_lp, adv_t = cached_rl_batches[rl_steps_taken % len(cached_rl_batches)]
                rl_steps_taken += 1
                loss, m = _compute_safe_rloo_loss(
                    self.model,
                    b_rl,
                    old_lp,
                    adv_t,
                    ref_model=self.ref_model,
                    ppo_clip_eps=cfg.ppo_clip_eps,
                    kl_beta=cfg.kl_beta,
                    reg_loss_weight=cfg.reg_loss_weight,
                )
            elif do_simpo:
                simpo_steps_taken += 1
                chosen_pairs = self.rng.choices(contrastive_pairs, k=dpo_bs)
                w_b = collate_prompt_resp_bucketed(
                    [p[0] for p in chosen_pairs],
                    self.tokenizer,
                    self.model,
                    self.device,
                    bucket=cfg.train_bucket,
                )
                l_b = collate_prompt_resp_bucketed(
                    [p[1] for p in chosen_pairs],
                    self.tokenizer,
                    self.model,
                    self.device,
                    bucket=cfg.train_bucket,
                )
                loss, m = compute_simpo_dpo_loss(
                    self.model,
                    w_b,
                    l_b,
                    ref_model=self.ref_model,
                    beta=cfg.simpo_beta,
                    gamma=cfg.simpo_gamma,
                    nll_weight=cfg.dpo_nll_weight,
                    use_ref_dpo=cfg.use_ref_dpo,
                    reg_loss_weight=cfg.reg_loss_weight,
                )
            else:
                sft_steps_taken += 1
                n_rep = int(round(cfg.batch_size * cfg.replay_ratio))
                n_front = cfg.batch_size - n_rep
                recs: list[dict[str, Any]] = []
                if n_front > 0:
                    if new_wins and self.frontier_buffer:
                        n_cur = max(1, n_front // 2)
                        n_buf = n_front - n_cur
                        recs.extend(self.rng.choices(new_wins, weights=new_weights, k=n_cur))
                        if n_buf > 0:
                            recs.extend(self.rng.choices(self.frontier_buffer, weights=buf_weights, k=n_buf))
                    elif new_wins:
                        recs.extend(self.rng.choices(new_wins, weights=new_weights, k=n_front))
                    elif self.frontier_buffer:
                        recs.extend(self.rng.choices(self.frontier_buffer, weights=buf_weights, k=n_front))
                need_rep = max(0, cfg.batch_size - len(recs))
                if need_rep > 0:
                    recs.extend(self.rng.choices(self.bootstrap_pool, k=need_rep))
                elif not recs:
                    recs.extend(self.rng.choices(self.bootstrap_pool, k=cfg.batch_size))
                batch = collate_prompt_resp_bucketed(
                    recs, self.tokenizer, self.model, self.device, bucket=cfg.train_bucket
                )
                loss, m = _compute_safe_sft_loss(
                    self.model,
                    batch,
                    ref_model=self.ref_model,
                    kl_beta=cfg.kl_beta,
                    reg_loss_weight=cfg.reg_loss_weight,
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
            opt.step()
            self.total_grad_steps += 1
            losses.append(m["loss"])
            ents.append(m.get("entropy", 0.0))
            kls.append(m.get("kl", 0.0))

        # Release cached RL tensors before validation
        cached_rl_batches.clear()
        if str(self.device).startswith("mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()

        post_val = evaluate_exam_levels_cached(
            self.model,
            self.tokenizer,
            self.val_exam,
            self.device,
            batch_size=eval_bs,
            max_think_tokens=cfg.max_think_tokens,
            max_ans_tokens=cfg.max_ans_tokens,
            trace_tier=cfg.trace_tier,
        )
        self._last_post_val = dict(post_val)

        entry = {
            "session": session_idx,
            "algorithm": cfg.algorithm,
            "grad_steps_session": cfg.steps_per_session,
            "total_grad_steps": self.total_grad_steps,
            "rollouts_session": len(challenges) * cfg.k_rollouts,
            "novel_discoveries_total": len(new_wins),
            "direct_wins": len(disc["direct_wins"]),
            "hindsight_prefix_wins": len(disc["prefix_wins"]),
            "hindsight_residual_wins": len(disc["residual_wins"]),
            "frontier_buffer_size": len(self.frontier_buffer),
            "unique_induce_equiv_classes_discovered": len(self.induce_sig_counts),
            "goldilocks_count": disc["goldilocks_count"],
            "contrastive_pairs": len(contrastive_pairs),
            "active_rl_groups": len(rl_groups),
            "rl_steps_taken": rl_steps_taken,
            "simpo_steps_taken": simpo_steps_taken,
            "sft_steps_taken": sft_steps_taken,
            "unique_rollout_ratio": disc["mean_unique_ratio"],
            "mean_pass_rate": disc["mean_pass_rate"],
            "think_faithfulness_pct": disc["think_faithfulness_pct"],
            "temperature": round(sess_temp, 3),
            "mean_loss": round(sum(losses) / max(1, len(losses)), 4),
            "mean_entropy": round(sum(ents) / max(1, len(ents)), 4),
            "mean_kl": round(sum(kls) / max(1, len(kls)), 5),
            "pre_val": pre_val,
            "post_val": post_val,
            "challenger": self.challenger.snapshot(),
            "seconds": round(time.perf_counter() - t0, 2),
        }
        self.history.append(entry)
        return entry

    def run_all_sessions(self) -> list[dict[str, Any]]:
        for s_idx in range(1, self.cfg.n_sessions + 1):
            self.run_session(s_idx)
        return self.history
