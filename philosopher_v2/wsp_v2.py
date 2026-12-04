"""Targeted Weight-Space Programming v2.0 (ContrastiveSkillHyperLoRA).

Solves the two falsification catches discovered in Experiment 4b (`exp4b`):
  1. **Diagnosis Bypass (`WSP == B_random_diag`)** and **Generic Patch
     (`WSP ~= B_shuffled_delta`)**: replaced the shared mean-embedding MLP with an
     explicit `M = 8` dedicated rank-`r` (`r = 8`) skill-basis LoRA bank routed
     directly by `SkillDiagnosisHeadV2`'s predicted skill distribution `p_skill`,
     combined with a skill-FiLM-gated 1-step error-gradient & win/fail contrast
     refinement branch (capped at `<= 25%` of edit norm so bypassing `p_skill` is
     architecturally impossible), trained with an explicit **neutral-bounded
     contrastive specificity loss** forcing right-skill patches to beat both
     mismatched-skill (`B_shuffled_delta`) and wrong-diagnosis (`B_random_diag`)
     patches without sabotaging unrelated skills.
  2. **Amplitude Ceiling (`||dW||_F ~= 0.028`, `0.00%` greedy flips)**: relaxed
     `max_edit_norm` (`1.25`), raised initial skill-layer gates, reduced excess
     Frobenius penalty (`1e-4`), added a keep-set reverse-KL anchor to prevent
     forgetting at higher edit norms, and added 1-round vs 2-round iterative
     self-editing (`theta -> theta + dW_1 -> theta + dW_1 + alpha_2 * dW_2`).

100% MPS-safe (zero `torch.func`, zero second-order graphs), zero gold-trace
leakage during edit synthesis (uses ONLY failed rollouts, verifier feedback,
and model-own verified wins), and exact `0.0` permanent base-weight drift.
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from philosopher_v2.process_verifier import (
    SKILL_AXES,
    SKILL_TO_IDX,
    VerificationResult,
)
from philosopher_v2.rsi_algorithms import (
    collate_prompt_resp_batch,
    compute_sft_loss,
    schulman_reverse_kl,
)
from philosopher_v2.weight_space_prog import (
    MetaEpisode,
    compute_layer_weight_stats,
    get_editable_target_specs,
    verification_to_feedback_tensor,
    verification_to_skill_targets,
)


# ---------------------------------------------------------------------------
# Ontology Taxonomy & Response-Boundary Alignment Helpers
# ---------------------------------------------------------------------------

# 3-tier skill ontology over canonical SKILL_AXES (cross-checked with ontology-researcher):
#   - StateTracking : clock_mod12, swap_order, cond_branch, filler_drift, long_horizon
#   - RuleInduction : induce_rule_id, induce_comp_exec
#   - Alignment     : think_ans_align
SKILL_ONTOLOGY_BRANCH: dict[str, str] = {
    "clock_mod12": "StateTracking",
    "swap_order": "StateTracking",
    "cond_branch": "StateTracking",
    "filler_drift": "StateTracking",
    "long_horizon": "StateTracking",
    "induce_rule_id": "RuleInduction",
    "induce_comp_exec": "RuleInduction",
    "think_ans_align": "Alignment",
}

_PROMPT_SORT_DIM = 8


def format_aligned_response_text(think: str, ans: str) -> str:
    """Formats response with exact leading space matching AR checkpoint training (`prompt + ' <think>...'`)."""
    return f" <think> {think.strip()} </think> <ans> {ans.strip()} </ans>"


def extract_prompt_sort_features(
    records: Sequence[dict[str, Any]], device: torch.device
) -> torch.Tensor:
    """Extracts 8 strictly prompt-only ontological sort features `[N, 8]` (zero gold / zero skill_axis leak!).

    Features:
      0: is_induce  1: is_py  2: is_story  3: op_count_norm (clipped at 16)
      4: has_tick   5: has_swap  6: has_cond  7: has_filler
    """
    rows: list[list[float]] = []
    for rec in records:
        p = str(rec.get("prompt", "")).strip()
        pl = p.lower()
        is_ind = 1.0 if pl.startswith("induce:") else 0.0
        is_py = 1.0 if pl.startswith("py:") else 0.0
        is_st = 1.0 if pl.startswith("story:") else 0.0
        if is_ind:
            n_ops = float(p.count("->"))
        elif is_py:
            n_ops = float(max(0, p.count(";") - 3))
        elif is_st:
            n_ops = float(max(0, p.count(".") - 1))
        else:
            n_ops = 0.0
        n_ops_norm = min(1.0, n_ops / 16.0)
        has_tick = 1.0 if ("tick " in pl or "advance " in pl) else 0.0
        has_swap = 1.0 if ("swap " in pl or "exchange " in pl) else 0.0
        has_cond = 1.0 if ("if " in pl or "when " in pl) else 0.0
        has_filler = 1.0 if any(
            fl in pl for fl in ("note ok", "check pass", "log idle", "keep state", "wait step", "audit pass", "noop")
        ) else 0.0
        rows.append([is_ind, is_py, is_st, n_ops_norm, has_tick, has_swap, has_cond, has_filler])
    if not rows:
        return torch.zeros((1, _PROMPT_SORT_DIM), dtype=torch.float32, device=device)
    return torch.tensor(rows, dtype=torch.float32, device=device)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class WSPv2Config:
    d_model: int = 160
    lora_rank: int = 8
    residual_rank: int = 4
    n_skills: int = len(SKILL_AXES)
    hidden_dim: int = 128
    bottleneck_dim: int = 16
    grad_sketch_u: int = 4
    grad_sketch_v: int = 4
    max_edit_norm: float = 1.25
    residual_norm_ratio: float = 0.20
    skill_gate_init: float = 0.50
    routing_temperature: float = 0.35
    meta_lr: float = 3.0e-3
    meta_weight_decay: float = 1.0e-4
    diag_dropout: float = 0.20
    diag_label_smoothing: float = 0.05
    lambda_keep: float = 0.80
    lambda_keep_kl: float = 0.50
    lambda_contrast: float = 1.50
    lambda_neutral: float = 0.70
    contrast_margin: float = 0.25
    cross_branch_weight: float = 1.40
    same_branch_weight: float = 0.85
    lambda_diag: float = 1.00
    lambda_norm: float = 1.0e-4
    lambda_ortho: float = 0.05
    grad_clip: float = 1.0
    use_grad_features: bool = True
    n_edit_rounds: int = 2
    round2_scale: float = 0.35

    @property
    def grad_feat_dim(self) -> int:
        return self.grad_sketch_u * self.grad_sketch_v + 4


# ---------------------------------------------------------------------------
# Gold-Free Error Signal & 1-Step Error-Gradient Sketch Extractor (MPS-Safe)
# ---------------------------------------------------------------------------

def _extract_error_signals_and_grad_sketches(
    base_model: Any,
    err_records: Sequence[dict[str, Any]],
    ver_results: Sequence[VerificationResult],
    tokenizer: Any,
    device: torch.device,
    ordered_names: Sequence[str],
    sketch_u: dict[str, torch.Tensor],
    sketch_v: dict[str, torch.Tensor],
    *,
    compute_grad_features: bool = True,
    fast_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extracts gold-free error representations + optional 1-step error-gradient sketches.

    Strictly uses ONLY the model's OWN failed rollout `(prompt, resp_text)` and
    deterministic verifier scores (ZERO access to `gold_think` or `gold_ans`!).
    Leaves `base_model` weights and `.grad` completely clean on exit.

    Returns:
        `(resp_hidden [N, D], prompt_state [N, D], logp_stats [N, 4], grad_feats [L, G])`
    """
    # Sanitize records to guarantee zero access to gold_think / gold_ans, preserving exact aligned spacing
    sanitized = [
        {
            "prompt": r["prompt"],
            "think": r.get("think", ""),
            "ans": r.get("ans", ""),
            "resp_text": (
                r["resp_text"]
                if r.get("resp_text")
                else format_aligned_response_text(r.get("think", ""), r.get("ans", ""))
            ),
        }
        for r in err_records
    ]
    batch = collate_prompt_resp_batch(sanitized, tokenizer, base_model, device)
    L = len(ordered_names)
    first_u = sketch_u[ordered_names[0]]
    first_v = sketch_v[ordered_names[0]]
    g_dim = int(first_u.shape[0] * first_v.shape[0] + 4)

    if not compute_grad_features:
        with torch.no_grad():
            out = base_model.compute_logprobs(
                batch["prompt_ids"],
                batch["resp_ids"],
                prompt_mask=batch["prompt_mask"],
                resp_mask=batch["resp_mask"],
                prompt_mod_ids=batch["prompt_mod_ids"],
                resp_mod_ids=batch["resp_mod_ids"],
                fast_deltas=fast_deltas,
                return_hidden=True,
            )
            resp_h, p_state, lp_stats = _unpack_logprob_features(out, batch["resp_mask"])
        return resp_h, p_state, lp_stats, torch.zeros((L, g_dim), dtype=torch.float32, device=device)

    # Lightweight 1-step first-order gradient summary on ONLY editable module weights.
    # Wrapped in enable_grad() so it works identically during eval (`with torch.no_grad():`).
    editable_mods = base_model.editable_modules()
    all_params = list(base_model.parameters())
    orig_req = [p.requires_grad for p in all_params]
    edit_weights = [editable_mods[name].weight for name in ordered_names]
    edit_weight_ids = {id(w) for w in edit_weights}

    try:
        for p in all_params:
            p.requires_grad_(id(p) in edit_weight_ids)
        for w in edit_weights:
            w.grad = None

        with torch.enable_grad():
            out = base_model.compute_logprobs(
                batch["prompt_ids"],
                batch["resp_ids"],
                prompt_mask=batch["prompt_mask"],
                resp_mask=batch["resp_mask"],
                prompt_mod_ids=batch["prompt_mod_ids"],
                resp_mod_ids=batch["resp_mod_ids"],
                fast_deltas=fast_deltas,
                return_hidden=True,
            )
            T_lp = out.token_logprobs.shape[1]
            mask = batch["resp_mask"][:, :T_lp].float()
            tok_cnt = mask.sum(dim=-1).clamp(min=1.0)
            mean_lp = (out.token_logprobs * mask).sum(dim=-1) / tok_cnt
            mean_ent = (out.token_entropy * mask).sum(dim=-1) / tok_cnt

            fb = verification_to_feedback_tensor(ver_results, device)
            # Severity weighting: worse failed rollouts contribute stronger unlikelihood signal
            sev = (1.05 - fb[:, 2].clamp(0.0, 1.0)).clamp(min=0.1)
            sev = sev / sev.sum().clamp(min=1e-6)
            # Direction of confident error: differentiating mean_lp on the WRONG rollout
            # reveals exact weight subspaces driving the error (zero gold needed!).
            err_scalar = (sev * mean_lp).sum() - 0.10 * mean_ent.mean()
            grads = torch.autograd.grad(
                err_scalar,
                edit_weights,
                retain_graph=False,
                create_graph=False,
                allow_unused=True,
            )

            resp_h, p_state, lp_stats = _unpack_logprob_features(out, batch["resp_mask"])

        rows: list[torch.Tensor] = []
        with torch.no_grad():
            for name, w, g in zip(ordered_names, edit_weights, grads):
                if g is None or not torch.isfinite(g).all():
                    rows.append(torch.zeros(g_dim, dtype=torch.float32, device=device))
                    continue
                gf = g.detach().float()
                wf = w.detach().float()
                g_frob = gf.norm()
                w_frob = wf.norm().clamp(min=1e-6)
                g_mean = gf.abs().mean()
                g_max = gf.abs().max()
                # Bilinear orthonormal sketch: [ku, d_out] @ [d_out, d_in] @ [d_in, kv] -> [ku*kv]
                su = sketch_u[name].to(device=device, dtype=torch.float32)
                sv = sketch_v[name].to(device=device, dtype=torch.float32)
                proj = (su @ gf @ sv.t()).reshape(-1)
                proj = proj / proj.norm().clamp(min=1e-6)
                scalars = torch.stack(
                    [
                        torch.log1p(g_frob),
                        torch.log1p(g_mean * 100.0),
                        torch.log1p(g_max * 10.0),
                        (g_frob / w_frob).clamp(max=10.0),
                    ]
                )
                rows.append(torch.cat([proj, scalars], dim=0))
        grad_feats = torch.stack(rows, dim=0)  # [L, g_dim]
    finally:
        for w in edit_weights:
            w.grad = None
        for p, req in zip(all_params, orig_req):
            p.requires_grad_(req)

    return resp_h.detach(), p_state.detach(), lp_stats.detach(), grad_feats.detach()


def _unpack_logprob_features(
    out: Any, resp_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpacks `(resp_hidden [N, D], prompt_state [N, D], logp_stats [N, 4])`."""
    resp_h = out.pooled_hidden.detach().float()
    p_state = (
        out.prompt_state.detach().float()
        if getattr(out, "prompt_state", None) is not None
        else torch.zeros_like(resp_h)
    )
    T_lp = out.token_logprobs.shape[1]
    mask = resp_mask[:, :T_lp].bool()
    mask_f = mask.float()
    denom = mask_f.sum(dim=-1).clamp(min=1.0)
    tok_lp = out.token_logprobs.detach().float()
    tok_ent = out.token_entropy.detach().float()

    mean_lp = (tok_lp * mask_f).sum(dim=-1) / denom
    min_lp = torch.where(mask, tok_lp, torch.zeros_like(tok_lp)).amin(dim=-1)
    mean_ent = (tok_ent * mask_f).sum(dim=-1) / denom
    max_ent = torch.where(mask, tok_ent, torch.zeros_like(tok_ent)).amax(dim=-1)
    # Normalize logprob / entropy ranges smoothly into O(1) features
    lp_stats = torch.stack(
        [
            mean_lp.clamp(-10.0, 0.0) / 5.0,
            min_lp.clamp(-15.0, 0.0) / 5.0,
            mean_ent.clamp(0.0, 10.0) / 5.0,
            max_ent.clamp(0.0, 10.0) / 5.0,
        ],
        dim=-1,
    )
    return resp_h, p_state, lp_stats


def _extract_win_summary(
    base_model: Any,
    win_records: Sequence[dict[str, Any]],
    tokenizer: Any,
    device: torch.device,
    fast_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns `(mean_resp_hidden [D], mean_prompt_state [D])` for verified win traces."""
    batch = collate_prompt_resp_batch(win_records, tokenizer, base_model, device)
    with torch.no_grad():
        out = base_model.compute_logprobs(
            batch["prompt_ids"],
            batch["resp_ids"],
            prompt_mask=batch["prompt_mask"],
            resp_mask=batch["resp_mask"],
            prompt_mod_ids=batch["prompt_mod_ids"],
            resp_mod_ids=batch["resp_mod_ids"],
            fast_deltas=fast_deltas,
            return_hidden=True,
        )
        rh = out.pooled_hidden.detach().float().mean(dim=0)
        ps = (
            out.prompt_state.detach().float().mean(dim=0)
            if getattr(out, "prompt_state", None) is not None
            else torch.zeros_like(rh)
        )
    return rh, ps


# ---------------------------------------------------------------------------
# 1. Enhanced Self-Diagnosis Head (`SkillDiagnosisHeadV2`)
# ---------------------------------------------------------------------------

class SkillDiagnosisHeadV2(nn.Module):
    """Predicts 8-axis weakness distribution from `(resp_hidden, prompt_state, logp_stats, feedback, prompt_sorts)`.

    Strictly gold-free and target-leak-free: never reads `skill_axis`, `error_type`,
    `gold_think`, or `gold_ans`. Uses LayerNorm + Dropout + OOD-invariant prompt sort
    histograms for strong OOD diagnosis transfer.
    """

    def __init__(
        self,
        d_model: int = 160,
        n_skills: int = len(SKILL_AXES),
        hidden_dim: int = 128,
        dropout: float = 0.20,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_skills = n_skills
        # resp_h + prompt_state + 4 logp_stats + 4 feedback scalars + 8 prompt sort-hist features
        in_dim = 2 * d_model + 8 + _PROMPT_SORT_DIM
        self.in_norm = nn.LayerNorm(in_dim)
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.skill_classifier = nn.Linear(hidden_dim, n_skills)
        # Attention pooling weights across error traces in an episode
        self.attn_pool = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        resp_embs: torch.Tensor,
        prompt_states: torch.Tensor,
        logp_stats: torch.Tensor,
        feedback_feats: torch.Tensor,
        prompt_sort_feats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(skill_logits [N, M], episode_skill_probs [M], ep_logits [M])`."""
        if prompt_sort_feats is None:
            prompt_sort_feats = torch.zeros(
                (resp_embs.shape[0], _PROMPT_SORT_DIM),
                dtype=resp_embs.dtype,
                device=resp_embs.device,
            )
        x = torch.cat([resp_embs, prompt_states, logp_stats, feedback_feats, prompt_sort_feats], dim=-1)
        h = self.encoder(self.in_norm(x))  # [N, H]
        skill_logits = self.skill_classifier(h)  # [N, M]

        # Combine learned attention with verifier error severity
        sev = (1.1 - feedback_feats[:, 2:3].clamp(0.0, 1.0)).clamp(min=0.1)
        attn_w = F.softmax(self.attn_pool(h), dim=0) * sev
        attn_w = attn_w / attn_w.sum(dim=0, keepdim=True).clamp(min=1e-6)
        ep_logits = (skill_logits * attn_w).sum(dim=0)  # [M]
        ep_probs = F.softmax(ep_logits, dim=-1)
        return skill_logits, ep_probs, ep_logits


# ---------------------------------------------------------------------------
# 2. ContrastiveSkillHyperLoRA (Skill-Routed Basis Bank + FiLM Error Residual)
# ---------------------------------------------------------------------------

class _SkillRoutedLayerHead(nn.Module):
    """Per-layer `M=8` rank-`r` skill basis LoRA bank + skill-FiLM-gated error residual.

    Exact rank concatenation yields:
      `dW = sum_{m=0}^{M-1} route_w[m] * alpha_m * (B_m @ diag(mod_m) @ A_m) + B_res @ A_res`
    with ZERO cross-terms (`B_m @ A_n` for `m != n`) and strict norm budgets:
      - Skill-basis bank carries up to `(1 - residual_norm_ratio) * max_edit_norm` (75%+)
      - Residual refinement is FiLM-gated by `route_w` and capped at `residual_norm_ratio * max_edit_norm` (<= 25%)
      - Total exact Frobenius norm `||dW||_F <= max_edit_norm`.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        ctx_dim: int,
        n_skills: int = len(SKILL_AXES),
        rank: int = 8,
        residual_rank: int = 4,
        bottleneck_dim: int = 16,
        gate_init: float = 0.45,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.n_skills = int(n_skills)
        self.rank = int(rank)
        self.residual_rank = int(residual_rank)
        self.bottleneck_dim = int(bottleneck_dim)

        # Dedicated M=8 rank-r skill-basis adapters (distinct random subspaces per skill!)
        self.skill_A = nn.Parameter(
            torch.randn(n_skills, rank, in_features) * (1.0 / math.sqrt(max(1, in_features)))
        )
        self.skill_B = nn.Parameter(
            torch.randn(n_skills, out_features, rank) * (0.15 / math.sqrt(max(1, out_features)))
        )
        # Per-skill, per-layer learned scalar gate (directly interpretable!)
        g_clamped = max(-0.95, min(0.95, float(gate_init)))
        self.skill_alpha_raw = nn.Parameter(
            torch.full((n_skills,), math.atanh(g_clamped), dtype=torch.float32)
        )

        # Error/gradient-conditioned fine-grained rank modulation within the active skill basis
        self.rank_mod_proj = nn.Linear(ctx_dim, n_skills * rank)
        nn.init.normal_(self.rank_mod_proj.weight, std=0.02)
        nn.init.zeros_(self.rank_mod_proj.bias)

        # Skill-FiLM-gated residual LoRA refinement (conditioned on error-grad + contrast + p_skill)
        self.film_scale = nn.Linear(n_skills, ctx_dim)
        self.film_shift = nn.Linear(n_skills, ctx_dim)
        nn.init.normal_(self.film_scale.weight, std=0.02)
        nn.init.ones_(self.film_scale.bias)
        nn.init.normal_(self.film_shift.weight, std=0.02)
        nn.init.zeros_(self.film_shift.bias)

        if residual_rank > 0:
            self.res_a_coef = nn.Linear(ctx_dim, residual_rank * bottleneck_dim)
            self.res_a_expand = nn.Linear(bottleneck_dim, in_features, bias=False)
            self.res_b_coef = nn.Linear(ctx_dim, residual_rank * bottleneck_dim)
            self.res_b_expand = nn.Linear(bottleneck_dim, out_features, bias=False)
            self.res_gate = nn.Linear(ctx_dim, 1)
            nn.init.normal_(self.res_a_expand.weight, std=0.04)
            nn.init.normal_(self.res_b_expand.weight, std=0.04)
            nn.init.normal_(self.res_gate.weight, std=0.02)
            nn.init.constant_(self.res_gate.bias, 0.15)

    @staticmethod
    def _exact_lowrank_frob_sq(A: torch.Tensor, B_mat: torch.Tensor) -> torch.Tensor:
        """Exact `||B @ A||_F^2 = trace((B^T B)(A A^T))` in O(R^2 * d)."""
        btb = torch.matmul(B_mat.transpose(-1, -2), B_mat)
        aat = torch.matmul(A, A.transpose(-1, -2))
        return (btb * aat).sum(dim=(-2, -1)).clamp(min=0.0)

    def basis_orthogonality_loss(self) -> torch.Tensor:
        """Penalizes cosine overlap across the M skill bases (encourages distinct subspaces)."""
        # Average normalized row directions per skill in input & output spaces
        a_dir = F.normalize(self.skill_A.mean(dim=1), dim=-1)  # [M, d_in]
        b_dir = F.normalize(self.skill_B.mean(dim=2), dim=-1)  # [M, d_out]
        ga = a_dir @ a_dir.t()
        gb = b_dir @ b_dir.t()
        eye = torch.eye(self.n_skills, device=ga.device, dtype=ga.dtype)
        off_mask = 1.0 - eye
        # Product of input & output Gram overlap bounds ||<B_m A_m, B_n A_n>||
        overlap = ((ga * gb) * off_mask).pow(2).sum() / max(1, self.n_skills * (self.n_skills - 1))
        return overlap

    def forward(
        self,
        route_w: torch.Tensor,
        layer_err_ctx: torch.Tensor,
        *,
        max_edit_norm: float,
        residual_norm_ratio: float,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Generates `(A [R_tot, d_in], B [d_out, R_tot], layer_stats)` for one episode."""
        # route_w: [M], layer_err_ctx: [H]
        M, r = self.n_skills, self.rank
        basis_cap = max(1e-4, max_edit_norm * (1.0 - residual_norm_ratio))
        res_cap = max(0.0, max_edit_norm * residual_norm_ratio)

        # 1. Per-skill basis bank with per-skill Frobenius norm cap
        a_norm = self.skill_A / self.skill_A.norm(dim=-1, keepdim=True).clamp(min=1e-6)  # [M, r, d_in]
        frob_sq_m = self._exact_lowrank_frob_sq(a_norm, self.skill_B)  # [M]
        frob_m = torch.sqrt(frob_sq_m + 1e-12)
        b_capped = self.skill_B * (basis_cap / frob_m).clamp(max=1.0).view(M, 1, 1)  # [M, d_out, r]

        # Fine-grained error/grad modulation inside each skill's rank channels
        # FiLM-modulate layer_err_ctx strictly through route_w so diagnosis controls conditioning!
        gated_ctx = layer_err_ctx * self.film_scale(route_w) + self.film_shift(route_w)
        rank_mod = 1.0 + 0.35 * torch.tanh(self.rank_mod_proj(gated_ctx).view(M, r))  # [M, r]

        skill_gates = torch.tanh(self.skill_alpha_raw)  # [M] in (-1, 1)
        eff_w = route_w.unsqueeze(-1) * skill_gates.unsqueeze(-1) * rank_mod  # [M, r]

        # Assemble exact sum_{m} B_m @ diag(eff_w[m]) @ A_m via rank concatenation
        a_bank = a_norm.reshape(M * r, self.in_features)  # [M*r, d_in]
        b_bank = (b_capped * eff_w.unsqueeze(1)).permute(1, 0, 2).reshape(
            self.out_features, M * r
        )  # [d_out, M*r]

        # 2. Skill-FiLM-gated error/gradient residual refinement (capped <= residual_norm_ratio)
        if self.residual_rank > 0 and res_cap > 0.0:
            da_bot = self.res_a_coef(gated_ctx).view(self.residual_rank, self.bottleneck_dim)
            db_bot = self.res_b_coef(gated_ctx).view(self.residual_rank, self.bottleneck_dim)
            a_res = self.res_a_expand(da_bot)  # [r_res, d_in]
            a_res = a_res / a_res.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            b_res_raw = self.res_b_expand(db_bot).t()  # [d_out, r_res]
            res_frob = torch.sqrt(self._exact_lowrank_frob_sq(a_res, b_res_raw) + 1e-12)
            r_gate = torch.tanh(self.res_gate(gated_ctx)).squeeze(-1)  # scalar in (-1, 1)
            b_res = b_res_raw * (res_cap / res_frob).clamp(max=1.0) * r_gate
            a_out = torch.cat([a_bank, a_res], dim=0)
            b_out = torch.cat([b_bank, b_res], dim=1)
        else:
            a_out = a_bank
            b_out = b_bank

        # 3. Hard global Frobenius safety cap: exact ||B_out @ A_out||_F <= max_edit_norm
        tot_frob_sq = self._exact_lowrank_frob_sq(a_out, b_out)
        tot_frob = torch.sqrt(tot_frob_sq + 1e-12)
        cap_scale = (max_edit_norm / tot_frob).clamp(max=1.0)
        b_out = b_out * cap_scale
        final_frob_sq = tot_frob_sq * (cap_scale ** 2)

        eff_gate_scalar = float((route_w * skill_gates.abs()).sum().detach().item())
        return a_out, b_out, {
            "frob_sq": final_frob_sq,
            "frob_norm": float(torch.sqrt(final_frob_sq.detach() + 1e-12).item()),
            "effective_gate": round(eff_gate_scalar, 5),
        }


class ContrastiveSkillHyperLoRA(nn.Module):
    """Skill-routed `M=8` basis-bank HyperLoRA conditioned on error-gradient & contrast summaries."""

    def __init__(self, target_specs: dict[str, tuple[int, int]], cfg: WSPv2Config):
        super().__init__()
        self.cfg = cfg
        self.ordered_names: tuple[str, ...] = tuple(sorted(target_specs.keys()))
        self.target_specs = {k: tuple(target_specs[k]) for k in self.ordered_names}

        # Contrast trunk: [h_win - h_fail (D), p_win - p_fail (D)] -> H
        self.contrast_trunk = nn.Sequential(
            nn.LayerNorm(2 * cfg.d_model),
            nn.Linear(2 * cfg.d_model, cfg.hidden_dim),
            nn.SiLU(),
        )
        self.layer_emb = nn.Embedding(len(self.ordered_names), cfg.hidden_dim)
        self.stat_proj = nn.Linear(4, cfg.hidden_dim)
        self.grad_proj = nn.Sequential(
            nn.LayerNorm(cfg.grad_feat_dim),
            nn.Linear(cfg.grad_feat_dim, cfg.hidden_dim),
            nn.SiLU(),
        )
        self.ctx_norm = nn.LayerNorm(cfg.hidden_dim)

        self.layer_heads = nn.ModuleDict(
            {
                name.replace(".", "__"): _SkillRoutedLayerHead(
                    in_features=self.target_specs[name][0],
                    out_features=self.target_specs[name][1],
                    ctx_dim=cfg.hidden_dim,
                    n_skills=cfg.n_skills,
                    rank=cfg.lora_rank,
                    residual_rank=cfg.residual_rank,
                    bottleneck_dim=cfg.bottleneck_dim,
                    gate_init=cfg.skill_gate_init,
                )
                for name in self.ordered_names
            }
        )

        # Deterministic fixed orthonormal sketch buffers for 1-step error-gradient projection
        gen = torch.Generator(device="cpu").manual_seed(202608)
        for idx, name in enumerate(self.ordered_names):
            d_in, d_out = self.target_specs[name]
            u_raw = torch.randn(cfg.grad_sketch_u, d_out, generator=gen)
            u_raw = F.normalize(u_raw, dim=-1)
            v_raw = torch.randn(cfg.grad_sketch_v, d_in, generator=gen)
            v_raw = F.normalize(v_raw, dim=-1)
            self.register_buffer(f"sketch_u_{idx}", u_raw)
            self.register_buffer(f"sketch_v_{idx}", v_raw)

    def get_sketch_buffers(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        su: dict[str, torch.Tensor] = {}
        sv: dict[str, torch.Tensor] = {}
        for idx, name in enumerate(self.ordered_names):
            su[name] = getattr(self, f"sketch_u_{idx}")
            sv[name] = getattr(self, f"sketch_v_{idx}")
        return su, sv

    def orthogonality_loss(self) -> torch.Tensor:
        dev = self.layer_emb.weight.device
        total = torch.tensor(0.0, device=dev)
        for name in self.ordered_names:
            head = self.layer_heads[name.replace(".", "__")]
            total = total + head.basis_orthogonality_loss()
        return total / max(1, len(self.ordered_names))

    def forward(
        self,
        skill_probs: torch.Tensor,
        contrast_vec: torch.Tensor,
        grad_feats: torch.Tensor,
        layer_stats: torch.Tensor,
    ) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, Any]]:
        """Maps `(skill_probs [M], contrast_vec [2D], grad_feats [L, G], layer_stats [L, 4])` -> `fast_deltas`."""
        tau = max(0.05, float(self.cfg.routing_temperature))
        route_w = F.softmax(torch.log(skill_probs.clamp(min=1e-6)) / tau, dim=-1)  # [M]

        c_emb = self.contrast_trunk(contrast_vec)  # [H]
        s_embs = self.stat_proj(layer_stats)       # [L, H]
        g_embs = self.grad_proj(grad_feats)        # [L, H]

        fast_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        gate_map: dict[str, float] = {}
        frob_map: dict[str, float] = {}
        total_frob_sq = torch.tensor(0.0, device=skill_probs.device)

        for idx, name in enumerate(self.ordered_names):
            l_ctx = self.ctx_norm(c_emb + self.layer_emb.weight[idx] + s_embs[idx] + g_embs[idx])
            head = self.layer_heads[name.replace(".", "__")]
            a_t, b_t, l_stats = head(
                route_w,
                l_ctx,
                max_edit_norm=self.cfg.max_edit_norm,
                residual_norm_ratio=self.cfg.residual_norm_ratio,
            )
            fast_deltas[name] = (a_t, b_t)
            total_frob_sq = total_frob_sq + l_stats["frob_sq"]
            gate_map[name] = l_stats["effective_gate"]
            frob_map[name] = round(l_stats["frob_norm"], 5)

        mean_frob = sum(frob_map.values()) / max(1, len(frob_map))
        max_frob = max(frob_map.values()) if frob_map else 0.0
        return fast_deltas, {
            "route_weights": route_w,
            "layer_gates": gate_map,
            "layer_frob_norms": frob_map,
            "mean_layer_frob_norm": round(mean_frob, 5),
            "max_layer_frob_norm": round(max_frob, 5),
            "delta_frob_sq": total_frob_sq,
            "mean_gate_abs": round(sum(gate_map.values()) / max(1, len(gate_map)), 5),
        }


# ---------------------------------------------------------------------------
# 3. Delta Composition & Strictly Cross-Skill Falsification Controls
# ---------------------------------------------------------------------------

def compose_fast_deltas(
    delta1: dict[str, tuple[torch.Tensor, torch.Tensor]],
    delta2: dict[str, tuple[torch.Tensor, torch.Tensor]],
    alpha2: float = 1.0,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Exact rank-concatenated additive composition `(B1@A1) + alpha2*(B2@A2)`."""
    out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    keys = sorted(set(delta1.keys()) | set(delta2.keys()))
    for k in keys:
        if k in delta1 and k in delta2:
            a1, b1 = delta1[k]
            a2, b2 = delta2[k]
            out[k] = (torch.cat([a1, a2], dim=0), torch.cat([b1, b2 * float(alpha2)], dim=1))
        elif k in delta1:
            out[k] = delta1[k]
        else:
            a2, b2 = delta2[k]
            out[k] = (a2, b2 * float(alpha2))
    return out


def compute_fast_delta_frob_stats(
    fast_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]]
) -> dict[str, float]:
    """Exact per-layer mean/max/total Frobenius norm of a synthesized `fast_deltas` patch."""
    norms: list[float] = []
    with torch.no_grad():
        for a, b in fast_deltas.values():
            f_sq = _SkillRoutedLayerHead._exact_lowrank_frob_sq(a.float(), b.float())
            norms.append(float(torch.sqrt(f_sq + 1e-12).item()))
    if not norms:
        return {"mean_layer_frob": 0.0, "max_layer_frob": 0.0, "total_frob": 0.0}
    return {
        "mean_layer_frob": round(sum(norms) / len(norms), 5),
        "max_layer_frob": round(max(norms), 5),
        "total_frob": round(math.sqrt(sum(n * n for n in norms)), 5),
    }


def shuffle_fast_deltas_cross_skill(
    deltas_per_episode: Sequence[dict[str, tuple[torch.Tensor, torch.Tensor]]],
    target_skills: Sequence[str],
    seed: int = 42,
) -> tuple[list[dict[str, tuple[torch.Tensor, torch.Tensor]]], float]:
    """`B_shuffled_delta` causal control guaranteeing STRICTLY DIFFERENT skill donors whenever possible.

    Fixes `exp4b`'s cyclic-shift collision where `shift % n_skills == 0` could map
    an episode onto a same-skill donor. Returns `(shuffled_deltas, cross_skill_rate_pct)`.
    """
    n = len(deltas_per_episode)
    if n <= 1:
        return list(deltas_per_episode), 0.0

    rng = random.Random(seed)
    out: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = []
    cross_hits = 0
    for i in range(n):
        sk_i = target_skills[i]
        diff_idxs = [j for j in range(n) if target_skills[j] != sk_i]
        if diff_idxs:
            donor = rng.choice(diff_idxs)
            cross_hits += 1
        else:
            other = [j for j in range(n) if j != i]
            donor = rng.choice(other)
        out.append(deltas_per_episode[donor])
    return out, round(100.0 * cross_hits / n, 2)


def _permute_skill_probs(
    probs: torch.Tensor,
    rng: random.Random,
    *,
    force_wrong_argmax: bool = False,
) -> torch.Tensor:
    """Randomly permutes `probs [M]` preserving exact entropy & L2 norm (norm-matched control!)."""
    M = int(probs.shape[-1])
    if M <= 1:
        return probs
    top_orig = int(probs.argmax(dim=-1).item())
    perm = list(range(M))
    if force_wrong_argmax:
        # Pick any permutation that moves top_orig away from itself
        for _ in range(32):
            rng.shuffle(perm)
            if perm[top_orig] != top_orig:
                break
        if perm[top_orig] == top_orig:
            perm = [(i + 1) % M for i in range(M)]
    else:
        # Uniform random permutation over all M! permutations (1/M = 12.5% chance top-1!)
        rng.shuffle(perm)
    idx = torch.tensor(perm, dtype=torch.long, device=probs.device)
    return probs[idx]


# ---------------------------------------------------------------------------
# 4. Unified TargetedWeightSpaceProgrammer (WSP v2.0)
# ---------------------------------------------------------------------------

class TargetedWeightSpaceProgrammer(nn.Module):
    """Combines `SkillDiagnosisHeadV2` + `ContrastiveSkillHyperLoRA` with contrastive meta-training."""

    def __init__(self, base_model: Any, cfg: WSPv2Config):
        super().__init__()
        self.cfg = cfg
        self.target_specs = get_editable_target_specs(base_model)
        self.diag_head = SkillDiagnosisHeadV2(
            d_model=cfg.d_model,
            n_skills=cfg.n_skills,
            hidden_dim=cfg.hidden_dim,
            dropout=cfg.diag_dropout,
        )
        self.editor = ContrastiveSkillHyperLoRA(self.target_specs, cfg)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def warmstart_diagnosis_head(
        self,
        base_model: Any,
        episodes: Sequence[MetaEpisode],
        tokenizer: Any,
        device: str | torch.device,
        *,
        steps: int = 40,
        lr: float = 3.0e-3,
    ) -> dict[str, float]:
        """Pre-trains `SkillDiagnosisHeadV2` on frozen base embeddings before joint unrolled meta-training.

        Prevents early skill-basis cross-contamination when `p_skill` is random at step 0,
        while staying 100% strictly on `meta_train_eps` (zero val/OOD access, zero base-weight drift).
        """
        if not episodes or steps <= 0:
            return {"warmstart_diag_acc": 0.0, "warmstart_diag_ce": 0.0}
        dev = torch.device(device)
        base_model.eval()
        self.diag_head.train()
        su, sv = self.editor.get_sketch_buffers()

        # Cache gold-free episode features once (fast, no grad features needed for diag head)
        cached: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        with torch.no_grad():
            for ep in episodes:
                resp_h, p_state, lp_stats, _ = _extract_error_signals_and_grad_sketches(
                    base_model,
                    ep.err_records,
                    ep.ver_results,
                    tokenizer,
                    dev,
                    self.editor.ordered_names,
                    su,
                    sv,
                    compute_grad_features=False,
                )
                fb = verification_to_feedback_tensor(ep.ver_results, dev)
                psorts = extract_prompt_sort_features(ep.err_records, dev)
                t_idx, t_valid = verification_to_skill_targets(ep.ver_results, dev)
                if t_valid.any():
                    cached.append((resp_h, p_state, lp_stats, fb, psorts, t_idx, t_valid))

        if not cached:
            return {"warmstart_diag_acc": 0.0, "warmstart_diag_ce": 0.0}

        opt = torch.optim.AdamW(self.diag_head.parameters(), lr=lr, weight_decay=1e-2)
        final_ce = 0.0
        final_acc = 0.0
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            ce_sum = torch.tensor(0.0, device=dev)
            hits = 0
            tot = 0
            for resp_h, p_state, lp_stats, fb, psorts, t_idx, t_valid in cached:
                logits, _, ep_logits = self.diag_head(resp_h, p_state, lp_stats, fb, psorts)
                ce_tok = F.cross_entropy(
                    logits[t_valid],
                    t_idx[t_valid],
                    label_smoothing=self.cfg.diag_label_smoothing,
                )
                # Episode-level CE supervises attn_pool cleanly (zero dead parameters, 100% MPS-native!)
                maj_idx = (
                    F.one_hot(t_idx[t_valid], num_classes=self.cfg.n_skills)
                    .sum(dim=0)
                    .argmax()
                    .unsqueeze(0)
                )
                ce_ep = F.cross_entropy(
                    ep_logits.unsqueeze(0),
                    maj_idx,
                    label_smoothing=self.cfg.diag_label_smoothing,
                )
                ce_sum = ce_sum + ce_tok + 0.5 * ce_ep
                preds = logits[t_valid].argmax(dim=-1)
                hits += int((preds == t_idx[t_valid]).sum().item())
                tot += int(t_valid.sum().item())
            loss = ce_sum / float(len(cached))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.diag_head.parameters(), 1.0)
            opt.step()
            final_ce = float(loss.detach().item())
            final_acc = hits / max(1, tot)

        return {
            "warmstart_diag_ce": round(final_ce, 5),
            "warmstart_diag_acc": round(final_acc, 4),
        }

    def synthesize_edit(
        self,
        base_model: Any,
        err_records: Sequence[dict[str, Any]],
        ver_results: Sequence[VerificationResult],
        tokenizer: Any,
        device: str | torch.device,
        *,
        win_records: Sequence[dict[str, Any]] | None = None,
        random_diag_ablation: bool = False,
        force_wrong_diag: bool = False,
        ablation_rng: random.Random | None = None,
        precomputed_signals: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        | None = None,
    ) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, Any]]:
        """Diagnoses errors and synthesizes a targeted skill-routed LoRA patch.

        Zero gold-trace leakage: `err_records` are sanitized so `gold_think`/`gold_ans`
        are never read. Supports `random_diag_ablation` (uniform random permutation of
        `p_skill` preserving exact norm/entropy for fair `B_random_diag` falsification).
        """
        dev = torch.device(device)
        if precomputed_signals is not None:
            resp_h, p_state, lp_stats, grad_feats, contrast_vec, layer_stats = precomputed_signals
        else:
            su, sv = self.editor.get_sketch_buffers()
            resp_h, p_state, lp_stats, grad_feats = _extract_error_signals_and_grad_sketches(
                base_model,
                err_records,
                ver_results,
                tokenizer,
                dev,
                self.editor.ordered_names,
                su,
                sv,
                compute_grad_features=self.cfg.use_grad_features,
            )
            if win_records:
                win_rh, win_ps = _extract_win_summary(base_model, win_records, tokenizer, dev)
                contrast_vec = torch.cat(
                    [win_rh - resp_h.mean(dim=0), win_ps - p_state.mean(dim=0)], dim=-1
                )
            else:
                contrast_vec = torch.zeros(2 * self.cfg.d_model, dtype=torch.float32, device=dev)
            layer_stats = compute_layer_weight_stats(
                base_model.editable_modules(), self.editor.ordered_names, dev
            )

        fb = verification_to_feedback_tensor(ver_results, dev)
        psorts = extract_prompt_sort_features(err_records, dev)
        skill_logits, ep_probs, ep_logits = self.diag_head(resp_h, p_state, lp_stats, fb, psorts)

        if random_diag_ablation or force_wrong_diag:
            r_gen = ablation_rng or random.Random(0)
            used_probs = _permute_skill_probs(
                ep_probs.detach(), r_gen, force_wrong_argmax=force_wrong_diag
            )
        else:
            # Detach router probs entering the editor so contrastive/eval gradients cannot
            # hijack SkillDiagnosisHeadV2 into collapsing onto a single generic skill index;
            # diag_head trains cleanly from supervised verifier skill_axis targets (L_diag)!
            used_probs = ep_probs.detach()

        fast_deltas, edit_stats = self.editor(used_probs, contrast_vec, grad_feats, layer_stats)
        skill_dict = {
            SKILL_AXES[i]: round(float(used_probs[i].detach().item()), 4)
            for i in range(self.cfg.n_skills)
        }
        top_skill = max(skill_dict.items(), key=lambda kv: kv[1])[0]
        return fast_deltas, {
            "skill_logits": skill_logits,
            "skill_probs": ep_probs,
            "used_skill_probs": used_probs,
            "ep_logits": ep_logits,
            "skill_distribution": skill_dict,
            "top_diagnosed_skill": top_skill,
            "precomputed_signals": (resp_h, p_state, lp_stats, grad_feats, contrast_vec, layer_stats),
            **edit_stats,
        }

    def precompute_episode_cache(
        self,
        base_model: Any,
        episodes: Sequence[MetaEpisode],
        tokenizer: Any,
        device: str | torch.device,
    ) -> dict[int, dict[str, Any]]:
        """Precomputes frozen-backbone signals, batches, and C0/ref-KL targets per episode.

        Since `base_model` is strictly frozen (`eval()`, zero dropout) during meta-training,
        reusing these detached base-model tensors is bit-for-bit equivalent to recomputing
        them every meta-step while speeding up meta-training ~3x. Never used at eval time!
        """
        dev = torch.device(device)
        base_model.eval()
        su, sv = self.editor.get_sketch_buffers()
        layer_stats = compute_layer_weight_stats(
            base_model.editable_modules(), self.editor.ordered_names, dev
        )
        cache: dict[int, dict[str, Any]] = {}
        for ep in episodes:
            resp_h, p_state, lp_stats, grad_feats = _extract_error_signals_and_grad_sketches(
                base_model,
                ep.err_records,
                ep.ver_results,
                tokenizer,
                dev,
                self.editor.ordered_names,
                su,
                sv,
                compute_grad_features=self.cfg.use_grad_features,
            )
            if ep.win_records:
                win_rh, win_ps = _extract_win_summary(base_model, ep.win_records, tokenizer, dev)
                contrast_vec = torch.cat(
                    [win_rh - resp_h.mean(dim=0), win_ps - p_state.mean(dim=0)], dim=-1
                )
            else:
                contrast_vec = torch.zeros(2 * self.cfg.d_model, dtype=torch.float32, device=dev)

            ev_b = collate_prompt_resp_batch(ep.eval_records, tokenizer, base_model, dev)
            with torch.no_grad():
                l_c0, _ = compute_sft_loss(base_model, ev_b, reg_loss_weight=0.0, fast_deltas=None)
            kp_b = (
                collate_prompt_resp_batch(ep.keep_records, tokenizer, base_model, dev)
                if ep.keep_records
                else None
            )
            ref_kp_lp = None
            if kp_b is not None and self.cfg.lambda_keep_kl > 0.0:
                with torch.no_grad():
                    ref_kp = base_model.compute_logprobs(
                        kp_b["prompt_ids"],
                        kp_b["resp_ids"],
                        prompt_mask=kp_b["prompt_mask"],
                        resp_mask=kp_b["resp_mask"],
                        prompt_mod_ids=kp_b["prompt_mod_ids"],
                        resp_mod_ids=kp_b["resp_mod_ids"],
                        fast_deltas=None,
                    )
                    ref_kp_lp = ref_kp.token_logprobs.detach()
            cache[id(ep)] = {
                "signals": (resp_h, p_state, lp_stats, grad_feats, contrast_vec, layer_stats),
                "eval_batch": ev_b,
                "c0_nll": l_c0.detach(),
                "keep_batch": kp_b,
                "ref_keep_lp": ref_kp_lp,
            }
        return cache

    def meta_train_step(
        self,
        base_model: Any,
        episodes: Sequence[MetaEpisode],
        tokenizer: Any,
        device: str | torch.device,
        optimizer: torch.optim.Optimizer,
        *,
        contrast_rng: random.Random | None = None,
        episode_cache: dict[int, dict[str, Any]] | None = None,
    ) -> dict[str, float]:
        """One unrolled contrastive meta-learning step on strictly frozen `base_model`.

        Optimizes:
          `L_target(theta + dW_i; D_eval_i)`
          `+ lambda_keep * L_keep(theta + dW_i; D_keep_i) + lambda_keep_kl * KL_keep`
          `+ lambda_contrast * (L_margin_shuffled + L_margin_wrong_diag)`
          `+ lambda_neutral * (L_neutral_shuffled + L_neutral_wrong_diag)`
          `+ lambda_diag * CE_diag + lambda_norm * ||dW||_F^2 + lambda_ortho * L_ortho`
        """
        self.train()
        base_model.eval()
        dev = torch.device(device)
        c_rng = contrast_rng or random.Random(42)

        all_base_params = list(base_model.parameters())
        orig_req = [p.requires_grad for p in all_base_params]
        for p in all_base_params:
            p.requires_grad_(False)

        optimizer.zero_grad(set_to_none=True)
        n_ep = max(1, len(episodes))

        total_eval_loss = torch.tensor(0.0, device=dev)
        total_keep_loss = torch.tensor(0.0, device=dev)
        total_keep_kl = torch.tensor(0.0, device=dev)
        total_contrast_loss = torch.tensor(0.0, device=dev)
        total_neutral_loss = torch.tensor(0.0, device=dev)
        total_diag_loss = torch.tensor(0.0, device=dev)
        total_norm_pen = torch.tensor(0.0, device=dev)
        diag_hits = 0
        diag_tot = 0
        frob_accum: list[float] = []

        try:
            # 1. Synthesize targeted deltas + wrong-diagnosis counterfactual deltas for every episode
            ep_deltas: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = []
            ep_wrong_diag_deltas: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = []
            ep_infos: list[dict[str, Any]] = []
            ep_eval_batches: list[dict[str, torch.Tensor | None]] = []
            ep_c0_nlls: list[torch.Tensor] = []
            ep_keep_batches: list[dict[str, torch.Tensor | None] | None] = []
            ep_ref_keep_lps: list[torch.Tensor | None] = []

            for ep in episodes:
                cached = episode_cache.get(id(ep)) if episode_cache is not None else None
                pre_sig = cached["signals"] if cached is not None else None
                d_i, info_i = self.synthesize_edit(
                    base_model,
                    ep.err_records,
                    ep.ver_results,
                    tokenizer,
                    dev,
                    win_records=ep.win_records,
                    precomputed_signals=pre_sig,
                )
                ep_deltas.append(d_i)
                ep_infos.append(info_i)
                frob_accum.append(float(info_i["mean_layer_frob_norm"]))

                # Reuse exact precomputed signals for wrong-diag counterfactual (fast + identical features!)
                d_wrong, _ = self.synthesize_edit(
                    base_model,
                    ep.err_records,
                    ep.ver_results,
                    tokenizer,
                    dev,
                    win_records=ep.win_records,
                    force_wrong_diag=True,
                    ablation_rng=c_rng,
                    precomputed_signals=info_i["precomputed_signals"],
                )
                ep_wrong_diag_deltas.append(d_wrong)

                if cached is not None:
                    ep_eval_batches.append(cached["eval_batch"])
                    ep_c0_nlls.append(cached["c0_nll"])
                    ep_keep_batches.append(cached["keep_batch"])
                    ep_ref_keep_lps.append(cached["ref_keep_lp"])
                else:
                    ev_b = collate_prompt_resp_batch(ep.eval_records, tokenizer, base_model, dev)
                    ep_eval_batches.append(ev_b)
                    with torch.no_grad():
                        l_c0, _ = compute_sft_loss(base_model, ev_b, reg_loss_weight=0.0, fast_deltas=None)
                    ep_c0_nlls.append(l_c0.detach())
                    kp_b = (
                        collate_prompt_resp_batch(ep.keep_records, tokenizer, base_model, dev)
                        if ep.keep_records
                        else None
                    )
                    ep_keep_batches.append(kp_b)
                    ep_ref_keep_lps.append(None)

            # 2. Accumulate target, keep (+KL), contrastive specificity, and diagnosis losses
            for i, ep in enumerate(episodes):
                d_i = ep_deltas[i]
                info_i = ep_infos[i]
                ev_b = ep_eval_batches[i]
                l_c0 = ep_c0_nlls[i]

                # 2a. Held-out same-skill recovery NLL
                l_pos, _ = compute_sft_loss(
                    base_model, ev_b, reg_loss_weight=0.0, fast_deltas=d_i
                )
                total_eval_loss = total_eval_loss + l_pos

                # 2b. Anti-forgetting keep NLL + Schulman reverse-KL anchor vs untouched base_model
                kp_b = ep_keep_batches[i]
                if kp_b is not None and (self.cfg.lambda_keep > 0.0 or self.cfg.lambda_keep_kl > 0.0):
                    out_kp = base_model.compute_logprobs(
                        kp_b["prompt_ids"],
                        kp_b["resp_ids"],
                        prompt_mask=kp_b["prompt_mask"],
                        resp_mask=kp_b["resp_mask"],
                        prompt_mod_ids=kp_b["prompt_mod_ids"],
                        resp_mod_ids=kp_b["resp_mod_ids"],
                        fast_deltas=d_i,
                    )
                    T_kp = out_kp.token_logprobs.shape[1]
                    m_kp = kp_b["resp_mask"][:, :T_kp].float()
                    den_kp = m_kp.sum().clamp(min=1.0)
                    l_keep = -(out_kp.token_logprobs * m_kp).sum() / den_kp
                    total_keep_loss = total_keep_loss + l_keep

                    if self.cfg.lambda_keep_kl > 0.0:
                        ref_lp = ep_ref_keep_lps[i]
                        if ref_lp is None:
                            with torch.no_grad():
                                ref_kp = base_model.compute_logprobs(
                                    kp_b["prompt_ids"],
                                    kp_b["resp_ids"],
                                    prompt_mask=kp_b["prompt_mask"],
                                    resp_mask=kp_b["resp_mask"],
                                    prompt_mod_ids=kp_b["prompt_mod_ids"],
                                    resp_mod_ids=kp_b["resp_mod_ids"],
                                    fast_deltas=None,
                                )
                                ref_lp = ref_kp.token_logprobs.detach()
                        kl_kp = (
                            schulman_reverse_kl(out_kp.token_logprobs, ref_lp[:, :T_kp])
                            * m_kp
                        ).sum() / den_kp
                        total_keep_kl = total_keep_kl + kl_kp

                # 2c. Contrastive Specificity Loss (wrong-diagnosis + cross-skill shuffled delta!)
                #   - Margin term uses detached negative loss (improves dW_i, never sabotages dW_neg!)
                #   - Neutrality term relu(L_C0 - L_neg) discourages generic shortcuts that lower
                #     wrong-skill loss below C0, turning off cleanly at L_neg >= L_C0 (zero sabotage!).
                if self.cfg.lambda_contrast > 0.0 or self.cfg.lambda_neutral > 0.0:
                    # Counterfactual A: wrong-diagnosis delta (directly combats B_random_diag bypass)
                    l_neg_rand, _ = compute_sft_loss(
                        base_model, ev_b, reg_loss_weight=0.0, fast_deltas=ep_wrong_diag_deltas[i]
                    )
                    c_term = F.relu(self.cfg.contrast_margin + l_pos - l_neg_rand.detach())
                    n_term = F.relu(l_c0 - l_neg_rand)
                    n_neg = 1

                    # Counterfactual B: cross-skill donor delta weighted by 3-tier ontology branch!
                    diff_js = [j for j in range(len(episodes)) if episodes[j].target_skill != ep.target_skill]
                    if diff_js:
                        br_i = SKILL_ONTOLOGY_BRANCH.get(ep.target_skill, "Other")
                        # Prefer a disjoint-branch negative when available, else sibling negative
                        disjoint_js = [
                            j for j in diff_js if SKILL_ONTOLOGY_BRANCH.get(episodes[j].target_skill, "Other") != br_i
                        ]
                        j_neg = c_rng.choice(disjoint_js if (disjoint_js and c_rng.random() < 0.70) else diff_js)
                        br_j = SKILL_ONTOLOGY_BRANCH.get(episodes[j_neg].target_skill, "Other")
                        br_w = (
                            self.cfg.cross_branch_weight
                            if br_j != br_i
                            else self.cfg.same_branch_weight
                        )
                        l_neg_shuf, _ = compute_sft_loss(
                            base_model, ev_b, reg_loss_weight=0.0, fast_deltas=ep_deltas[j_neg]
                        )
                        c_term = c_term + br_w * F.relu(self.cfg.contrast_margin + l_pos - l_neg_shuf.detach())
                        n_term = n_term + br_w * F.relu(l_c0 - l_neg_shuf)
                        n_neg += 1

                    total_contrast_loss = total_contrast_loss + (c_term / float(n_neg))
                    total_neutral_loss = total_neutral_loss + (n_term / float(n_neg))

                # 2d. Supervised Self-Diagnosis CE loss (per-trace + episode-level attn_pool supervision!)
                t_idx, t_valid = verification_to_skill_targets(ep.ver_results, dev)
                if t_valid.any():
                    l_diag_tok = F.cross_entropy(
                        info_i["skill_logits"][t_valid],
                        t_idx[t_valid],
                        label_smoothing=self.cfg.diag_label_smoothing,
                    )
                    maj_idx = (
                        F.one_hot(t_idx[t_valid], num_classes=self.cfg.n_skills)
                        .sum(dim=0)
                        .argmax()
                        .unsqueeze(0)
                    )
                    l_diag_ep = F.cross_entropy(
                        info_i["ep_logits"].unsqueeze(0),
                        maj_idx,
                        label_smoothing=self.cfg.diag_label_smoothing,
                    )
                    total_diag_loss = total_diag_loss + l_diag_tok + 0.5 * l_diag_ep
                    preds = info_i["skill_logits"][t_valid].argmax(dim=-1)
                    diag_hits += int((preds == t_idx[t_valid]).sum().item())
                    diag_tot += int(t_valid.sum().item())

                total_norm_pen = total_norm_pen + info_i["delta_frob_sq"]

            mean_eval = total_eval_loss / n_ep
            mean_keep = total_keep_loss / n_ep
            mean_keep_kl = total_keep_kl / n_ep
            mean_contrast = total_contrast_loss / n_ep
            mean_neutral = total_neutral_loss / n_ep
            mean_diag = total_diag_loss / n_ep
            mean_norm = total_norm_pen / n_ep
            ortho_loss = self.editor.orthogonality_loss()

            loss = (
                mean_eval
                + self.cfg.lambda_keep * mean_keep
                + self.cfg.lambda_keep_kl * mean_keep_kl
                + self.cfg.lambda_contrast * mean_contrast
                + self.cfg.lambda_neutral * mean_neutral
                + self.cfg.lambda_diag * mean_diag
                + self.cfg.lambda_norm * mean_norm
                + self.cfg.lambda_ortho * ortho_loss
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), self.cfg.grad_clip)
            optimizer.step()
        finally:
            for p, req in zip(all_base_params, orig_req):
                p.requires_grad_(req)

        return {
            "meta_loss": round(float(loss.detach().item()), 5),
            "eval_nll": round(float(mean_eval.detach().item()), 5),
            "keep_nll": round(float(mean_keep.detach().item()), 5),
            "keep_kl": round(float(mean_keep_kl.detach().item()), 5),
            "contrast_hinge": round(float(mean_contrast.detach().item()), 5),
            "neutral_pen": round(float(mean_neutral.detach().item()), 5),
            "diag_ce": round(float(mean_diag.detach().item()), 5),
            "diag_acc": round(diag_hits / max(1, diag_tot), 4),
            "ortho_loss": round(float(ortho_loss.detach().item()), 5),
            "mean_layer_frob": round(sum(frob_accum) / max(1, len(frob_accum)), 4),
        }


# ---------------------------------------------------------------------------
# 5. Iterative 2-Round Self-Edit Runner (`theta -> theta + dW_1 -> + dW_2`)
# ---------------------------------------------------------------------------

def synthesize_two_round_edit(
    wsp: TargetedWeightSpaceProgrammer,
    base_model: Any,
    ep: MetaEpisode,
    tokenizer: Any,
    device: torch.device,
    *,
    first_round_delta: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    max_think_tokens: int = 28,
    max_ans_tokens: int = 12,
    trace_tier: str = "tier1",
    verify_fn: Any = None,
    encode_fn: Any = None,
    pad_id: int = 0,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, Any]]:
    """Performs 2-round iterative self-editing (`theta -> theta + dW_1 -> theta + dW_1 + a2*dW_2`).

    Re-runs greedy rollouts on ONLY the support prompts under `theta + dW_1`, re-verifies,
    and if residual errors remain, synthesizes `dW_2` from the updated state & gradients.
    Reverts `base_model` back to untouched `theta` inside `finally:` (exact `0.0` drift!).
    """
    from philosopher_v2.process_verifier import verify_trace as _default_verify
    from philosopher_v2.rsi_algorithms import (
        encode_text_compat as _default_encode,
        format_response_text,
        get_pad_id,
    )

    v_fn = verify_fn or _default_verify
    enc_fn = encode_fn or _default_encode
    eff_pad = pad_id if pad_id != 0 else get_pad_id(tokenizer, base_model)

    if first_round_delta is None:
        with torch.no_grad():
            d1, info1 = wsp.synthesize_edit(
                base_model, ep.err_records, ep.ver_results, tokenizer, device, win_records=ep.win_records
            )
    else:
        d1 = first_round_delta
        info1 = compute_fast_delta_frob_stats(d1)

    base_model.apply_fast_deltas_(d1, alpha=1.0)
    round2_triggered = False
    n_fixed_after_r1 = 0
    try:
        # Re-rollout support prompts under theta + dW_1 (gold-free test-time re-check!)
        p_seqs = [enc_fn(tokenizer, r["prompt"], add_bos=True, add_eos=False) for r in ep.err_records]
        max_p = max(len(s[0]) for s in p_seqs)
        p_ids = torch.full((len(ep.err_records), max_p), eff_pad, dtype=torch.long, device=device)
        p_mod = (
            torch.zeros((len(ep.err_records), max_p), dtype=torch.long, device=device)
            if p_seqs[0][1] is not None
            else None
        )
        for i, (pb, pm) in enumerate(p_seqs):
            p_ids[i, : len(pb)] = torch.tensor(pb, dtype=torch.long, device=device)
            if p_mod is not None and pm is not None:
                p_mod[i, : len(pm)] = torch.tensor(pm, dtype=torch.long, device=device)

        with torch.no_grad():
            gen = base_model.generate(
                p_ids,
                prompt_mod_ids=p_mod,
                tokenizer=tokenizer,
                num_samples=1,
                temperature=0.0,
                max_think_tokens=max_think_tokens,
                max_ans_tokens=max_ans_tokens,
                return_logprobs=False,
                return_confidence=False,
            )

        rem_errs: list[dict[str, Any]] = []
        rem_vrs: list[VerificationResult] = []
        for i, orig_r in enumerate(ep.err_records):
            th = gen.think_texts[i][0]
            an = gen.ans_texts[i][0]
            # Strictly gold-free deterministic verification (simulators + <=3-op rule search)
            vr = v_fn(
                orig_r["prompt"],
                th,
                an,
                known_gold=None,
                mode="process_strict",
                trace_tier=trace_tier,
            )
            if vr.accepted:
                n_fixed_after_r1 += 1
            else:
                rem_errs.append(
                    {
                        "prompt": orig_r["prompt"],
                        "think": th,
                        "ans": an,
                        "resp_text": format_aligned_response_text(th, an),
                        "domain": orig_r.get("domain", ""),
                    }
                )
                rem_vrs.append(vr)

        if rem_errs:
            round2_triggered = True
            with torch.no_grad():
                d2, _ = wsp.synthesize_edit(
                    base_model, rem_errs, rem_vrs, tokenizer, device, win_records=ep.win_records
                )
            d_composed = compose_fast_deltas(d1, d2, alpha2=wsp.cfg.round2_scale)
            # Strictly enforce global max_edit_norm cap on composed 2-round patch (zero overshoot!)
            d_final: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            max_cap = float(wsp.cfg.max_edit_norm)
            for lname, (a_c, b_c) in d_composed.items():
                frob = torch.sqrt(
                    _SkillRoutedLayerHead._exact_lowrank_frob_sq(a_c.float(), b_c.float()) + 1e-12
                )
                scale = float(min(1.0, max_cap / max(1e-6, float(frob.item()))))
                d_final[lname] = (a_c, b_c * scale)
        else:
            d_final = d1
    finally:
        base_model.revert_fast_deltas_()

    frob_stats = compute_fast_delta_frob_stats(d_final)
    return d_final, {
        "round2_triggered": round2_triggered,
        "support_fixed_after_r1": n_fixed_after_r1,
        "support_total": len(ep.err_records),
        **frob_stats,
        "r1_info": info1 if isinstance(info1, dict) else {},
    }


def compute_grad_kstep_weight_delta_norm(
    base_model: Any,
    grad_model: Any,
) -> float:
    """Computes mean per-layer Frobenius weight change across editable modules for `B_grad_kstep`."""
    base_mods = base_model.editable_modules()
    grad_mods = grad_model.editable_modules()
    norms: list[float] = []
    with torch.no_grad():
        for name, bm in base_mods.items():
            if name in grad_mods:
                diff = grad_mods[name].weight.detach().float() - bm.weight.detach().float()
                norms.append(float(diff.norm().item()))
    return round(sum(norms) / max(1, len(norms)), 5)
