"""Weight-Space Programming & Meta-Self-Improvement (WSP-MetaRSI) for Philosopher v2.0.

Implements a concrete, differentiable, MPS-safe mechanism teaching a small model:
  1. **What to improve itself on** (``SkillDiagnosisHead``): predicts an interpretable
     8-axis weakness distribution over ``SKILL_AXES`` from verified error traces and
     steers ``GoldilocksFrontierChallenger`` toward diagnosed blind spots.
  2. **Weight-Space Programming** (``HyperLoRAEditor``): reads diagnosed error context,
     win-vs-fail contrast embeddings, and current per-layer weight statistics to
     synthesize bounded low-rank weight patches ``fast_deltas[layer] = (A, B_eff)``
     with learned layer-selection gates in ONE forward pass (zero inner-loop backprop).

Trained end-to-end via unrolled functional meta-learning (using batched per-sample
``fast_deltas`` injection — zero ``torch.func`` MPS hazards!) with an explicit
retention loss on unrelated skills, and evaluated strictly against four falsification
controls: ``C0`` (fixed), ``B_grad_kstep`` (compute-matched backprop), ``B_random_diag``
(ablating self-diagnosis), and ``B_shuffled_delta`` (same-norm mismatched patch).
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
)


# ---------------------------------------------------------------------------
# Configuration & Episode Containers
# ---------------------------------------------------------------------------

@dataclass
class WSPConfig:
    d_model: int = 128
    lora_rank: int = 4
    n_skills: int = len(SKILL_AXES)
    hidden_dim: int = 128
    bottleneck_dim: int = 16
    max_edit_norm: float = 0.25
    delta_scale_init: float = 0.05
    meta_lr: float = 1.0e-3
    meta_weight_decay: float = 1.0e-4
    lambda_keep: float = 0.50
    lambda_diag: float = 0.50
    lambda_norm: float = 1.0e-2
    grad_clip: float = 1.0
    n_edit_rounds: int = 3


@dataclass
class MetaEpisode:
    """One self-programming episode: verified errors -> edit -> held-out eval + keep set."""

    target_skill: str
    err_records: list[dict[str, Any]]
    ver_results: list[VerificationResult]
    eval_records: list[dict[str, Any]]
    keep_records: list[dict[str, Any]]
    win_records: list[dict[str, Any]] | None = None


# ---------------------------------------------------------------------------
# Feature Extractors (Feedback Scalars & Layer Weight Summaries)
# ---------------------------------------------------------------------------

def verification_to_feedback_tensor(
    results: Sequence[VerificationResult], device: torch.device
) -> torch.Tensor:
    """Encodes deterministic verifier signals into a ``[N, 4]`` float feature tensor."""
    rows = []
    for r in results:
        first_err = 0.0 if r.first_error_step is None else min(1.0, float(r.first_error_step) / 8.0)
        rows.append(
            [
                1.0 if r.ans_ok else 0.0,
                1.0 if r.proc_ok else 0.0,
                float(r.process_score),
                first_err,
            ]
        )
    if not rows:
        return torch.zeros((1, 4), dtype=torch.float32, device=device)
    return torch.tensor(rows, dtype=torch.float32, device=device)


def verification_to_skill_targets(
    results: Sequence[VerificationResult], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extracts ground-truth ``skill_idx [N]`` and valid-error mask ``[N]`` from verifier results."""
    idxs = []
    valid = []
    for r in results:
        if r.skill_axis is not None and r.skill_axis in SKILL_TO_IDX:
            idxs.append(SKILL_TO_IDX[r.skill_axis])
            valid.append(True)
        else:
            idxs.append(0)
            valid.append(False)
    return (
        torch.tensor(idxs, dtype=torch.long, device=device),
        torch.tensor(valid, dtype=torch.bool, device=device),
    )


def compute_layer_weight_stats(
    editable_modules: dict[str, nn.Module],
    ordered_names: Sequence[str],
    device: torch.device,
) -> torch.Tensor:
    """Computes compact 4D weight-space summary ``[L, 4]`` for each editable linear layer."""
    rows = []
    with torch.no_grad():
        for name in ordered_names:
            mod = editable_modules[name]
            w = mod.weight.detach().float()  # [d_out, d_in]
            fro = float(w.norm().item()) / math.sqrt(max(1, w.numel()))
            mean_abs = float(w.abs().mean().item())
            row_norms = w.norm(dim=-1)
            row_std = float(row_norms.std().item()) if row_norms.numel() > 1 else 0.0
            max_abs = float(w.abs().max().item())
            rows.append([fro, mean_abs, row_std, max_abs])
    return torch.tensor(rows, dtype=torch.float32, device=device)


def extract_batch_diagnosis_embeddings(
    base_model: Any,
    records: Sequence[dict[str, Any]],
    tokenizer: Any,
    device: str | torch.device,
) -> torch.Tensor:
    """Calls ``base_model.extract_diagnosis_embedding`` with clean fallback to ``compute_logprobs``."""
    batch = collate_prompt_resp_batch(records, tokenizer, base_model, device)
    with torch.no_grad():
        if hasattr(base_model, "extract_diagnosis_embedding"):
            try:
                emb = base_model.extract_diagnosis_embedding(
                    batch["prompt_ids"],
                    batch["resp_ids"],
                    prompt_mask=batch["prompt_mask"],
                    resp_mask=batch["resp_mask"],
                    prompt_mod_ids=batch["prompt_mod_ids"],
                    resp_mod_ids=batch["resp_mod_ids"],
                )
                return emb.detach()
            except TypeError:
                emb = base_model.extract_diagnosis_embedding(
                    batch["prompt_ids"], batch["resp_ids"]
                )
                return emb.detach()
        out = base_model.compute_logprobs(
            batch["prompt_ids"],
            batch["resp_ids"],
            prompt_mask=batch["prompt_mask"],
            resp_mask=batch["resp_mask"],
            prompt_mod_ids=batch["prompt_mod_ids"],
            resp_mod_ids=batch["resp_mod_ids"],
            return_hidden=True,
        )
        if getattr(out, "pooled_hidden", None) is not None:
            return out.pooled_hidden.detach()
        raise RuntimeError("base_model must provide extract_diagnosis_embedding or pooled_hidden")


# ---------------------------------------------------------------------------
# 1. Self-Diagnosis Head ("What to Improve Itself On")
# ---------------------------------------------------------------------------

class SkillDiagnosisHead(nn.Module):
    """Predicts per-trace & episode-level weakness over ``SKILL_AXES`` from verified error traces."""

    def __init__(self, d_model: int = 128, n_skills: int = len(SKILL_AXES), hidden_dim: int = 128):
        super().__init__()
        self.d_model = d_model
        self.n_skills = n_skills
        self.in_norm = nn.LayerNorm(d_model + 4)
        self.encoder = nn.Sequential(
            nn.Linear(d_model + 4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, d_model),
            nn.SiLU(),
        )
        self.skill_classifier = nn.Linear(d_model, n_skills)

    def forward(
        self, err_embs: torch.Tensor, feedback_feats: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns ``(skill_logits [N, M], episode_skill_probs [M], diag_context [d_model])``."""
        x = torch.cat([err_embs, feedback_feats], dim=-1)
        h = self.encoder(self.in_norm(x))  # [N, d_model]
        skill_logits = self.skill_classifier(h)  # [N, M]
        # Aggregate episode-level diagnosis weighted slightly toward worse errors
        err_weight = (1.1 - feedback_feats[:, 2:3].clamp(0.0, 1.0)).clamp(min=0.1)
        err_weight = err_weight / err_weight.sum(dim=0, keepdim=True).clamp(min=1e-6)
        diag_context = (h * err_weight).sum(dim=0)  # [d_model]
        ep_logits = (skill_logits * err_weight).sum(dim=0)  # [M]
        ep_probs = F.softmax(ep_logits, dim=-1)
        return skill_logits, ep_probs, diag_context


# ---------------------------------------------------------------------------
# 2. HyperLoRA Weight-Space Programmer ("How to Edit Its Own Weights")
# ---------------------------------------------------------------------------

class _LayerLoRAHead(nn.Module):
    """Parameter-efficient conditioned low-rank delta generator for one linear layer."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        ctx_dim: int,
        rank: int = 4,
        bottleneck_dim: int = 16,
        scale_init: float = 0.05,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.bottleneck_dim = bottleneck_dim

        # Factored basis + context-conditioned modulation keeps hypernet compact (<140K total!)
        self.basis_a = nn.Parameter(torch.randn(rank, in_features) * (1.0 / math.sqrt(in_features)))
        self.basis_b = nn.Parameter(torch.randn(out_features, rank) * 0.02)

        self.ctx_to_a_coef = nn.Linear(ctx_dim, rank * bottleneck_dim)
        self.a_expand = nn.Linear(bottleneck_dim, in_features, bias=False)
        self.ctx_to_b_coef = nn.Linear(ctx_dim, rank * bottleneck_dim)
        self.b_expand = nn.Linear(bottleneck_dim, out_features, bias=False)

        # Learned per-layer selection gate (decides WHICH layers to edit and by how much!)
        self.gate_proj = nn.Linear(ctx_dim, 1)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.zeros_(self.gate_proj.bias)
        self.log_scale = nn.Parameter(torch.tensor(math.log(max(1e-4, scale_init))))

        nn.init.normal_(self.a_expand.weight, std=0.02)
        nn.init.normal_(self.b_expand.weight, std=0.02)

    def forward(
        self, layer_ctx: torch.Tensor, max_edit_norm: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generates ``(A [E, r, d_in], B_eff [E, d_out, r], gate [E])``."""
        E = layer_ctx.shape[0]
        da_bot = self.ctx_to_a_coef(layer_ctx).view(E, self.rank, self.bottleneck_dim)
        db_bot = self.ctx_to_b_coef(layer_ctx).view(E, self.rank, self.bottleneck_dim)

        a = self.basis_a.unsqueeze(0) + self.a_expand(da_bot)  # [E, r, d_in]
        b = self.basis_b.unsqueeze(0) + self.b_expand(db_bot).transpose(-1, -2)  # [E, d_out, r]

        # Bound Frobenius norm of (B @ A) smoothly to prevent destabilizing base weights
        # Note: ||B @ A||_F <= ||B||_F * ||A||_F; normalize A per-rank and bound B norm
        a_norm = a / a.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        b_frob = b.flatten(1).norm(dim=-1).view(E, 1, 1).clamp(min=1e-6)
        b_bounded = b * (max_edit_norm / b_frob).clamp(max=1.0)

        scale = self.log_scale.exp().clamp(max=1.0)
        gate = torch.tanh(self.gate_proj(layer_ctx)).squeeze(-1) * scale  # [E]
        b_eff = b_bounded * gate.view(E, 1, 1)
        return a_norm, b_eff, gate


class HyperLoRAEditor(nn.Module):
    """Synthesizes targeted low-rank weight patches across editable layers in 1 forward pass."""

    def __init__(
        self,
        target_specs: dict[str, tuple[int, int]],
        cfg: WSPConfig,
    ):
        super().__init__()
        self.cfg = cfg
        self.ordered_names: tuple[str, ...] = tuple(sorted(target_specs.keys()))
        self.target_specs = {k: tuple(target_specs[k]) for k in self.ordered_names}

        in_dim = 2 * cfg.d_model + cfg.n_skills
        self.episode_trunk = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, cfg.hidden_dim),
            nn.SiLU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.SiLU(),
        )
        self.layer_emb = nn.Embedding(len(self.ordered_names), cfg.hidden_dim)
        self.stat_proj = nn.Linear(4, cfg.hidden_dim)
        self.layer_heads = nn.ModuleDict(
            {
                name.replace(".", "__"): _LayerLoRAHead(
                    in_features=self.target_specs[name][0],
                    out_features=self.target_specs[name][1],
                    ctx_dim=cfg.hidden_dim,
                    rank=cfg.lora_rank,
                    bottleneck_dim=cfg.bottleneck_dim,
                    scale_init=cfg.delta_scale_init,
                )
                for name in self.ordered_names
            }
        )

    def forward(
        self,
        diag_ctx: torch.Tensor,
        contrast_ctx: torch.Tensor,
        skill_probs: torch.Tensor,
        layer_stats: torch.Tensor,
    ) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, Any]]:
        """Maps ``[E, d_model]`` episode contexts + ``[L, 4]`` weight stats -> ``fast_deltas``."""
        squeeze_single = diag_ctx.dim() == 1
        if squeeze_single:
            diag_ctx = diag_ctx.unsqueeze(0)
            contrast_ctx = contrast_ctx.unsqueeze(0)
            skill_probs = skill_probs.unsqueeze(0)

        E = diag_ctx.shape[0]
        base_ctx = self.episode_trunk(torch.cat([diag_ctx, contrast_ctx, skill_probs], dim=-1))  # [E, H]
        stat_embs = self.stat_proj(layer_stats)  # [L, H]

        fast_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        gate_map: dict[str, float] = {}
        total_frob_sq = torch.tensor(0.0, device=diag_ctx.device)

        for idx, name in enumerate(self.ordered_names):
            l_emb = self.layer_emb.weight[idx] + stat_embs[idx]  # [H]
            l_ctx = base_ctx + l_emb.unsqueeze(0)  # [E, H]
            head = self.layer_heads[name.replace(".", "__")]
            a_t, b_eff, gate = head(l_ctx, max_edit_norm=self.cfg.max_edit_norm)
            # Frobenius norm squared of B_eff @ A (exact via trace((B^T B)(A A^T)) in O(r^2 * d))
            btb = torch.matmul(b_eff.transpose(-1, -2), b_eff)  # [E, r, r]
            aat = torch.matmul(a_t, a_t.transpose(-1, -2))      # [E, r, r]
            frob_sq = (btb * aat).sum(dim=(-2, -1)).mean()
            total_frob_sq = total_frob_sq + frob_sq

            gate_map[name] = round(float(gate.abs().mean().detach().item()), 5)
            if squeeze_single:
                fast_deltas[name] = (a_t.squeeze(0), b_eff.squeeze(0))
            else:
                fast_deltas[name] = (a_t, b_eff)

        stats = {
            "layer_gates": gate_map,
            "delta_frob_sq": total_frob_sq,
            "mean_gate_abs": round(sum(gate_map.values()) / max(1, len(gate_map)), 5),
        }
        return fast_deltas, stats


# ---------------------------------------------------------------------------
# 3. Unified WeightSpaceProgrammer & Meta-Training / Self-Edit Runners
# ---------------------------------------------------------------------------

def get_editable_target_specs(base_model: Any) -> dict[str, tuple[int, int]]:
    """Extracts ``{name: (in_features, out_features)}`` from ``base_model.editable_modules()``."""
    mods = base_model.editable_modules()
    specs: dict[str, tuple[int, int]] = {}
    for name, mod in mods.items():
        w = mod.weight
        specs[name] = (int(w.shape[1]), int(w.shape[0]))
    if not specs:
        raise ValueError("base_model.editable_modules() returned an empty dict")
    return specs


def shuffle_fast_deltas_control(
    deltas_per_episode: Sequence[dict[str, tuple[torch.Tensor, torch.Tensor]]],
    seed: int = 42,
) -> list[dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    """``B_shuffled_delta`` causal control: cyclic derangement of exact-same-norm patches."""
    n = len(deltas_per_episode)
    if n <= 1:
        return list(deltas_per_episode)
    rng = random.Random(seed)
    shift = rng.randint(1, n - 1)
    return [deltas_per_episode[(i + shift) % n] for i in range(n)]


class WeightSpaceProgrammer(nn.Module):
    """Combines ``SkillDiagnosisHead`` (what to fix) + ``HyperLoRAEditor`` (how to edit weights)."""

    def __init__(self, base_model: Any, cfg: WSPConfig):
        super().__init__()
        self.cfg = cfg
        self.target_specs = get_editable_target_specs(base_model)
        self.diag_head = SkillDiagnosisHead(
            d_model=cfg.d_model, n_skills=cfg.n_skills, hidden_dim=cfg.hidden_dim
        )
        self.editor = HyperLoRAEditor(self.target_specs, cfg)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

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
        ablation_rng: random.Random | None = None,
    ) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, Any]]:
        """Diagnoses errors and synthesizes a weight patch ``fast_deltas`` in 1 forward pass."""
        dev = torch.device(device)
        err_embs = extract_batch_diagnosis_embeddings(base_model, err_records, tokenizer, dev)
        fb = verification_to_feedback_tensor(ver_results, dev)
        skill_logits, ep_probs, diag_ctx = self.diag_head(err_embs, fb)

        if win_records:
            win_embs = extract_batch_diagnosis_embeddings(base_model, win_records, tokenizer, dev)
            contrast_ctx = win_embs.mean(dim=0) - err_embs.mean(dim=0)
        else:
            contrast_ctx = torch.zeros_like(diag_ctx)

        if random_diag_ablation:
            # B_random_diag control: replace learned diagnosis with random simplex vector
            r_gen = ablation_rng or random.Random(0)
            raw = [r_gen.random() + 1e-3 for _ in range(self.cfg.n_skills)]
            s_raw = sum(raw)
            used_probs = torch.tensor([v / s_raw for v in raw], dtype=torch.float32, device=dev)
        else:
            used_probs = ep_probs

        layer_stats = compute_layer_weight_stats(
            base_model.editable_modules(), self.editor.ordered_names, dev
        )
        fast_deltas, edit_stats = self.editor(diag_ctx, contrast_ctx, used_probs, layer_stats)

        skill_dict = {
            SKILL_AXES[i]: round(float(used_probs[i].detach().item()), 4)
            for i in range(self.cfg.n_skills)
        }
        top_skill = max(skill_dict.items(), key=lambda kv: kv[1])[0]
        return fast_deltas, {
            "skill_logits": skill_logits,
            "skill_probs": ep_probs,
            "skill_distribution": skill_dict,
            "top_diagnosed_skill": top_skill,
            **edit_stats,
        }

    def meta_train_step(
        self,
        base_model: Any,
        episodes: Sequence[MetaEpisode],
        tokenizer: Any,
        device: str | torch.device,
        optimizer: torch.optim.Optimizer,
        *,
        random_diag_ablation: bool = False,
    ) -> dict[str, float]:
        """One unrolled meta-learning step teaching ``WeightSpaceProgrammer`` to synthesize generalizing edits."""
        self.train()
        base_model.eval()
        dev = torch.device(device)

        # Freeze base_model gradients during meta-step (only programmer weights update!)
        orig_req = [p.requires_grad for p in base_model.parameters()]
        for p in base_model.parameters():
            p.requires_grad_(False)

        optimizer.zero_grad(set_to_none=True)
        total_eval_loss = torch.tensor(0.0, device=dev)
        total_keep_loss = torch.tensor(0.0, device=dev)
        total_diag_loss = torch.tensor(0.0, device=dev)
        total_norm_pen = torch.tensor(0.0, device=dev)
        diag_hits = 0
        diag_tot = 0

        try:
            for ep in episodes:
                fast_deltas, info = self.synthesize_edit(
                    base_model,
                    ep.err_records,
                    ep.ver_results,
                    tokenizer,
                    dev,
                    win_records=ep.win_records,
                    random_diag_ablation=random_diag_ablation,
                )
                # 1. Held-out same-skill generalization loss AFTER applying synthesized weight edit
                eval_batch = collate_prompt_resp_batch(ep.eval_records, tokenizer, base_model, dev)
                l_eval, _ = compute_sft_loss(
                    base_model, eval_batch, reg_loss_weight=0.0, fast_deltas=fast_deltas
                )
                total_eval_loss = total_eval_loss + l_eval

                # 2. Retention loss on unrelated skills (prevents catastrophic forgetting!)
                if ep.keep_records and self.cfg.lambda_keep > 0.0:
                    keep_batch = collate_prompt_resp_batch(ep.keep_records, tokenizer, base_model, dev)
                    l_keep, _ = compute_sft_loss(
                        base_model, keep_batch, reg_loss_weight=0.0, fast_deltas=fast_deltas
                    )
                    total_keep_loss = total_keep_loss + l_keep

                # 3. Supervised self-diagnosis loss against deterministic verifier `skill_axis`
                t_idx, t_valid = verification_to_skill_targets(ep.ver_results, dev)
                if t_valid.any():
                    l_diag = F.cross_entropy(info["skill_logits"][t_valid], t_idx[t_valid])
                    total_diag_loss = total_diag_loss + l_diag
                    preds = info["skill_logits"][t_valid].argmax(dim=-1)
                    diag_hits += int((preds == t_idx[t_valid]).sum().item())
                    diag_tot += int(t_valid.sum().item())

                total_norm_pen = total_norm_pen + info["delta_frob_sq"]

            n_ep = max(1, len(episodes))
            mean_eval = total_eval_loss / n_ep
            mean_keep = total_keep_loss / n_ep
            mean_diag = total_diag_loss / n_ep
            mean_norm = total_norm_pen / n_ep
            loss = (
                mean_eval
                + self.cfg.lambda_keep * mean_keep
                + self.cfg.lambda_diag * mean_diag
                + self.cfg.lambda_norm * mean_norm
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), self.cfg.grad_clip)
            optimizer.step()
        finally:
            for p, req in zip(base_model.parameters(), orig_req):
                p.requires_grad_(req)

        return {
            "meta_loss": round(float(loss.detach().item()), 5),
            "eval_nll": round(float(mean_eval.detach().item()), 5),
            "keep_nll": round(float(mean_keep.detach().item()), 5),
            "diag_ce": round(float(mean_diag.detach().item()), 5),
            "diag_acc": round(diag_hits / max(1, diag_tot), 4),
            "delta_frob_sq": round(float(mean_norm.detach().item()), 6),
        }


# ---------------------------------------------------------------------------
# 4. Compute-Matched Gradient Baseline (`B_grad_kstep`) for Fair Falsification
# ---------------------------------------------------------------------------

def run_grad_kstep_control(
    base_model: Any,
    support_records: Sequence[dict[str, Any]],
    tokenizer: Any,
    device: str | torch.device,
    *,
    k_steps: int = 3,
    lr: float = 1.0e-3,
    grad_clip: float = 1.0,
) -> Any:
    """Returns a cloned model updated with ``k_steps`` standard AdamW steps on exact same traces."""
    cloned = copy.deepcopy(base_model).to(device)
    cloned.train()
    opt = torch.optim.AdamW(cloned.parameters(), lr=lr, weight_decay=1e-4)
    batch = collate_prompt_resp_batch(support_records, tokenizer, cloned, device)
    for _ in range(max(1, k_steps)):
        opt.zero_grad(set_to_none=True)
        loss, _ = compute_sft_loss(cloned, batch, reg_loss_weight=0.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(cloned.parameters(), grad_clip)
        opt.step()
    cloned.eval()
    return cloned
