"""Four-Way RSI Algorithmic Showdown, Mandatory Non-RSI Controls & Anti-Collapse Suite.

Implements strictly compute-matched & step-matched training loops for Philosopher v2.0:
  - ``C0_fixed_data``    : Mandatory non-RSI control (same birth checkpoint, exact same
                           gradient steps, bootstrap L1 pool ONLY, zero self-play).
  - ``A1_sft_v1``        : v1.0-style positive-only outcome rejection SFT with legacy
                           ``max(len)`` selection and ``val_exam_v2`` elitist ratchet.
  - ``A1_sft_proc``      : Clean isolation ablation toggling ONLY process-strict filtering
                           + parsimony selection on top of A1.
  - ``A2_goldilocks_sft``: Process-verified rejection SFT + Beta-Bernoulli Goldilocks
                           Frontier Curriculum targeting 20%-75% solve-rate tasks.
  - ``A3_grpo_rloo``     : Online GRPO / RLOO group-relative policy gradient over K
                           rollouts learning from BOTH wins and losses, with Schulman
                           reverse-KL anchor and Wreath gear regularization.
  - ``A4_simpo_dpo``     : Online contrastive SimPO / DPO pairing verified wins against
                           same-prompt near-miss failures + NLL anti-collapse anchor.

Strictly forbids touching ``vault/fixed_exam.json`` or any OOD split inside the RSI
loop (all validation/rollback gating uses disjoint ``val_exam_v2`` only), and injects
ZERO external oracle traces during self-play sessions.
"""

from __future__ import annotations

import copy
import math
import random
import statistics
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from philosopher_v2.ood_benchmarks import (
    OOD_PARTITION_SEED,
    collect_banned_exam_prompts,
    generate_id_training_item,
    get_induce_partition,
    make_py_item,
    make_story_item,
    normalize_prompt,
)
from philosopher_v2.process_verifier import (
    PRIMITIVE_KEYS,
    SKILL_AXES,
    VerificationResult,
    select_best_rollout,
    select_near_miss_failure,
    split_think_and_ans,
    verify_trace,
)

VALID_ALGORITHMS: frozenset[str] = frozenset(
    {
        "C0_fixed_data",
        "A1_sft_v1",
        "A1_sft_proc",
        "A2_goldilocks_sft",
        "A3_grpo_rloo",
        "A4_simpo_dpo",
    }
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class RSIConfig:
    algorithm: str = "A3_grpo_rloo"
    seed: int = 42
    n_sessions: int = 10
    steps_per_session: int = 150
    batch_size: int = 32
    n_challenges: int = 240
    k_rollouts: int = 8
    rollout_batch_size: int = 32
    lr: float = 5.0e-4
    weight_decay: float = 1.0e-4
    grad_clip: float = 1.0
    trace_tier: str = "tier1"
    verifier_mode: str = "process_strict"
    allow_length_hack: bool = False
    # Curriculum / Goldilocks
    use_goldilocks: bool = True
    goldilocks_low: float = 0.20
    goldilocks_high: float = 0.75
    # RL / Contrastive
    advantage_type: str = "rloo"  # "rloo" | "grpo"
    ppo_clip_eps: float = 0.20
    max_ppo_epochs: int = 2
    max_dpo_epochs: int = 4
    kl_beta: float = 0.04
    simpo_beta: float = 2.0
    simpo_gamma: float = 0.5
    dpo_nll_weight: float = 0.25
    use_ref_dpo: bool = False
    reg_loss_weight: float = 0.15
    # Anti-collapse & anti-forgetting
    replay_ratio: float = 0.50
    stabilizer: str = "kl"  # "none" | "kl" | "ewc" | "val_rollback"
    ewc_lambda: float = 20.0
    temp_schedule: str = "adaptive"  # "fixed" | "adaptive"
    base_temp: float = 0.85
    min_temp: float = 0.55
    max_temp: float = 1.25
    max_think_tokens: int = 28
    max_ans_tokens: int = 12
    partition_seed: int = OOD_PARTITION_SEED

    def validate(self) -> None:
        if self.algorithm not in VALID_ALGORITHMS:
            raise ValueError(f"Unknown algorithm {self.algorithm!r}; valid={sorted(VALID_ALGORITHMS)}")
        if self.stabilizer not in ("none", "kl", "ewc", "val_rollback"):
            raise ValueError(f"Invalid stabilizer {self.stabilizer!r}")
        if self.advantage_type not in ("rloo", "grpo"):
            raise ValueError(f"Invalid advantage_type {self.advantage_type!r}")
        if not (0.0 <= self.replay_ratio <= 1.0):
            raise ValueError(f"replay_ratio must be in [0, 1], got {self.replay_ratio}")


def make_preset_rsi_config(algorithm: str, seed: int = 42, **overrides: Any) -> RSIConfig:
    """Builds canonical hyperparameter presets for C0 and A1..A4 (strictly step-matched)."""
    base: dict[str, Any] = {"algorithm": algorithm, "seed": seed}
    if algorithm == "C0_fixed_data":
        base.update(use_goldilocks=False, stabilizer="none", replay_ratio=1.0)
    elif algorithm == "A1_sft_v1":
        base.update(
            verifier_mode="outcome_only",
            allow_length_hack=True,
            use_goldilocks=False,
            stabilizer="val_rollback",
            temp_schedule="fixed",
            base_temp=0.95,
            replay_ratio=0.50,
        )
    elif algorithm == "A1_sft_proc":
        base.update(
            verifier_mode="process_strict",
            allow_length_hack=False,
            use_goldilocks=False,
            stabilizer="val_rollback",
            temp_schedule="fixed",
            base_temp=0.85,
            replay_ratio=0.50,
        )
    elif algorithm == "A2_goldilocks_sft":
        base.update(
            verifier_mode="process_strict",
            allow_length_hack=False,
            use_goldilocks=True,
            stabilizer="kl",
            kl_beta=0.02,
            temp_schedule="adaptive",
            replay_ratio=0.50,
        )
    elif algorithm == "A3_grpo_rloo":
        base.update(
            verifier_mode="process_strict",
            allow_length_hack=False,
            use_goldilocks=True,
            advantage_type="rloo",
            stabilizer="kl",
            kl_beta=0.04,
            temp_schedule="adaptive",
            replay_ratio=0.30,
        )
    elif algorithm == "A4_simpo_dpo":
        base.update(
            verifier_mode="process_strict",
            allow_length_hack=False,
            use_goldilocks=True,
            stabilizer="kl",
            kl_beta=0.04,
            simpo_beta=1.5,
            simpo_gamma=0.3,
            dpo_nll_weight=0.60,
            use_ref_dpo=True,
            temp_schedule="adaptive",
            replay_ratio=0.40,
        )
    base.update(overrides)
    cfg = RSIConfig(**base)
    cfg.validate()
    return cfg


# ---------------------------------------------------------------------------
# Goldilocks Frontier Curriculum Challenger (Zero OOD Leakage)
# ---------------------------------------------------------------------------

@dataclass
class GeneStats:
    alpha: float = 1.0  # smoothed wins + prior
    beta: float = 1.0   # smoothed losses + prior
    pulls: int = 0

    @property
    def solve_rate(self) -> float:
        return self.alpha / max(1e-6, self.alpha + self.beta)

    def update(self, solved: bool, decay: float = 0.92) -> None:
        self.alpha = decay * self.alpha + (1.0 if solved else 0.0)
        self.beta = decay * self.beta + (0.0 if solved else 1.0)
        self.pulls += 1


class GoldilocksFrontierChallenger:
    """Beta-Bernoulli bandit Challenger targeting the 20%-75% Goldilocks solve-rate zone.

    Strictly restricted to ID equivalence classes (zero OOD leaks) and excludes all
    prompts in ``banned_prompts`` (such as ``fixed_exam_v1``). Optionally accepts
    external ``skill_focus_weights`` from ``SkillDiagHead`` so the model itself can
    direct what to practice next!
    """

    DEFAULT_GENES: tuple[tuple[str, str, int], ...] = (
        ("induce:L1", "induce", 1),
        ("induce:L2_id", "induce", 2),
        ("induce:L3_id", "induce", 3),
        ("py:L1", "py", 1),
        ("py:L2", "py", 2),
        ("py:L3", "py", 3),
        ("py:L4_12op", "py", 4),
        ("story:L1", "story", 1),
        ("story:L2", "story", 2),
        ("story:L3", "story", 3),
        ("story:L4_12op", "story", 4),
    )

    SKILL_TO_GENES: dict[str, tuple[str, ...]] = {
        "clock_mod12": ("py:L1", "py:L2", "story:L1", "story:L2"),
        "swap_order": ("py:L1", "py:L2", "story:L1", "story:L2"),
        "cond_branch": ("py:L2", "py:L3", "story:L2", "story:L3"),
        "filler_drift": ("py:L2", "story:L2"),
        "induce_rule_id": ("induce:L1", "induce:L2_id"),
        "induce_comp_exec": ("induce:L2_id", "induce:L3_id"),
        "think_ans_align": ("induce:L1", "py:L1", "story:L1"),
        "long_horizon": ("py:L3", "py:L4_12op", "story:L3", "story:L4_12op"),
    }

    def __init__(
        self,
        seed: int = 42,
        *,
        goldilocks_low: float = 0.20,
        goldilocks_high: float = 0.75,
        trace_tier: str = "tier1",
        banned_prompts: set[str] | None = None,
        partition_seed: int = OOD_PARTITION_SEED,
    ):
        self.rng = random.Random(seed)
        self.low = goldilocks_low
        self.high = goldilocks_high
        self.center = 0.5 * (goldilocks_low + goldilocks_high)
        self.trace_tier = trace_tier
        self.banned_prompts = set(banned_prompts) if banned_prompts else set()
        self.partition_seed = partition_seed
        self.gene_specs: dict[str, tuple[str, int]] = {
            g: (dom, lv) for g, dom, lv in self.DEFAULT_GENES
        }
        self.stats: dict[str, GeneStats] = {g: GeneStats() for g in self.gene_specs}
        self.total_pulls = 0

    def _goldilocks_weight(self, gene: str, max_unlocked_level: int) -> float:
        _, lv = self.gene_specs[gene]
        if lv > max_unlocked_level:
            return 0.02  # tiny frontier probe
        st = self.stats[gene]
        p = st.solve_rate
        # Smooth Gaussian peak in [low, high] + UCB exploration bonus for under-sampled genes
        width = max(0.10, 0.5 * (self.high - self.low))
        zpd = math.exp(-0.5 * ((p - self.center) / width) ** 2)
        in_band_bonus = 1.4 if (self.low <= p <= self.high) else 1.0
        ucb = 0.35 / math.sqrt(st.pulls + 1.0)
        # Keep small retention anchor on mastered L1/L2 skills so they don't vanish
        anchor = 0.12 if (lv <= 2 and p > self.high) else 0.04
        return max(0.02, zpd * in_band_bonus + ucb + anchor)

    def _current_unlocked_level(self) -> int:
        l1_rates = [self.stats[g].solve_rate for g, (_, lv) in self.gene_specs.items() if lv == 1]
        l2_rates = [self.stats[g].solve_rate for g, (_, lv) in self.gene_specs.items() if lv == 2]
        l3_rates = [self.stats[g].solve_rate for g, (_, lv) in self.gene_specs.items() if lv == 3]
        unlocked = 2  # always allow L1 + L2 frontier exploration from start
        if l1_rates and (sum(l1_rates) / len(l1_rates)) >= 0.45:
            unlocked = 3
        if l2_rates and (sum(l2_rates) / len(l2_rates)) >= 0.40 and unlocked >= 3:
            unlocked = 4
        if l3_rates and (sum(l3_rates) / len(l3_rates)) >= 0.45:
            unlocked = 4
        return unlocked

    def sample_batch(
        self,
        n_challenges: int,
        *,
        use_goldilocks: bool = True,
        fixed_level: int = 1,
        skill_focus_weights: dict[str, float] | None = None,
    ) -> list[dict[str, Any]]:
        """Samples ``n_challenges`` leakage-free prompts from the curriculum."""
        items: list[dict[str, Any]] = []
        genes = list(self.gene_specs.keys())

        if use_goldilocks:
            max_lv = self._current_unlocked_level()
            weights = [self._goldilocks_weight(g, max_lv) for g in genes]
            if skill_focus_weights:
                # Boost genes associated with model-diagnosed weakest skills
                gene_boost = {g: 1.0 for g in genes}
                for sk, w_sk in skill_focus_weights.items():
                    for g in self.SKILL_TO_GENES.get(sk, ()):
                        if g in gene_boost:
                            gene_boost[g] += 2.0 * max(0.0, float(w_sk))
                weights = [w * gene_boost[g] for w, g in zip(weights, genes)]
        else:
            # v1.0-style fixed_level schedule (50% cur_lv, 50% cur_lv+1)
            weights = []
            for g in genes:
                _, lv = self.gene_specs[g]
                if fixed_level <= 1:
                    weights.append(1.0 if lv in (1, 2) else 0.0)
                elif fixed_level == 2:
                    weights.append(0.3 if lv == 1 else (1.0 if lv in (2, 3) else 0.0))
                else:
                    weights.append(0.4 if lv == 2 else (1.0 if lv == 3 else 0.2))

        for _ in range(n_challenges):
            g = self.rng.choices(genes, weights=weights, k=1)[0]
            dom, lv = self.gene_specs[g]
            if dom == "py" and lv >= 4:
                for _retry in range(32):
                    it = make_py_item(
                        self.rng,
                        n_ops=self.rng.randint(10, 14),
                        level=4,
                        trace_tier=self.trace_tier,
                        filler_prob=0.25,
                        force_multihop_cond=True,
                    )
                    if normalize_prompt(it["prompt"]) not in self.banned_prompts:
                        break
            elif dom == "story" and lv >= 4:
                for _retry in range(32):
                    it = make_story_item(
                        self.rng,
                        n_ev=self.rng.randint(10, 14),
                        level=4,
                        trace_tier=self.trace_tier,
                        filler_prob=0.25,
                        force_multihop_cond=True,
                    )
                    if normalize_prompt(it["prompt"]) not in self.banned_prompts:
                        break
            else:
                it = generate_id_training_item(
                    self.rng,
                    lv,
                    domain=dom,
                    trace_tier=self.trace_tier,
                    banned_prompts=self.banned_prompts,
                    seed=self.partition_seed,
                )
            it["curriculum_gene"] = g
            items.append(it)
        return items

    def record_outcome(self, gene: str, solve_fraction: float) -> None:
        if gene in self.stats:
            # Fractional update preserves exact pass@K solve rate signal
            st = self.stats[gene]
            decay = 0.92
            st.alpha = decay * st.alpha + float(solve_fraction)
            st.beta = decay * st.beta + float(1.0 - solve_fraction)
            st.pulls += 1
            self.total_pulls += 1

    def snapshot_rates(self) -> dict[str, float]:
        return {g: round(st.solve_rate, 4) for g, st in self.stats.items()}


# ---------------------------------------------------------------------------
# Anti-Collapse Utilities: Adaptive Temperature & Diagonal EWC
# ---------------------------------------------------------------------------

class AdaptiveTempController:
    """Prevents mode collapse by raising temperature when rollout diversity drops."""

    def __init__(self, base_temp: float = 0.85, min_temp: float = 0.55, max_temp: float = 1.25):
        self.temp = float(base_temp)
        self.min_temp = float(min_temp)
        self.max_temp = float(max_temp)

    def update(self, unique_ratio: float, mean_pass_rate: float) -> float:
        if unique_ratio < 0.45:
            self.temp = min(self.max_temp, self.temp + 0.10)
        elif unique_ratio > 0.85 and mean_pass_rate < 0.15:
            self.temp = max(self.min_temp, self.temp - 0.08)
        elif unique_ratio > 0.75 and mean_pass_rate > 0.65:
            self.temp = max(self.min_temp, self.temp - 0.04)
        return self.temp


class DiagonalEWC:
    """Lightweight diagonal Fisher Elastic Weight Consolidation for anti-forgetting ablations."""

    def __init__(self, model: nn.Module, lam: float = 20.0):
        self.lam = float(lam)
        self.anchor: dict[str, torch.Tensor] = {}
        self.fisher: dict[str, torch.Tensor] = {}
        self.snapshot_anchor(model)

    def snapshot_anchor(self, model: nn.Module) -> None:
        self.anchor = {
            name: p.detach().clone()
            for name, p in model.named_parameters()
            if p.requires_grad
        }
        self.fisher = {name: torch.zeros_like(t) for name, t in self.anchor.items()}

    def accumulate_fisher_step(self, model: nn.Module, loss: torch.Tensor) -> None:
        model.zero_grad(set_to_none=True)
        loss.backward()
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.requires_grad and p.grad is not None and name in self.fisher:
                    self.fisher[name].add_(p.grad.detach().pow(2))

    def finalize_fisher(self, n_batches: int) -> None:
        denom = max(1, int(n_batches))
        for name in self.fisher:
            self.fisher[name].div_(denom)
            # Clamp extreme Fisher entries for numerical stability
            self.fisher[name].clamp_(max=100.0)

    def penalty(self, model: nn.Module) -> torch.Tensor:
        dev = next(model.parameters()).device
        total = torch.tensor(0.0, device=dev)
        for name, p in model.named_parameters():
            if p.requires_grad and name in self.fisher:
                diff = p - self.anchor[name].to(p.device)
                total = total + (self.fisher[name].to(p.device) * diff.pow(2)).sum()
        return 0.5 * self.lam * total


# ---------------------------------------------------------------------------
# Tokenization & Collation Bridge (Single-Stream & Dual-Stream Agnostic)
# ---------------------------------------------------------------------------

def encode_text_compat(
    tokenizer: Any, text: str, *, add_bos: bool = False, add_eos: bool = False
) -> tuple[list[int], list[int] | None]:
    """Encodes text with ``PhilosopherV2Tokenizer``, v1 ``PhilosopherTokenizer``, or generic tokenizers."""
    if hasattr(tokenizer, "encode_streams"):
        b_ids, m_ids = tokenizer.encode_streams(text, add_bos=add_bos, add_eos=add_eos)
        return [int(x) for x in b_ids], ([int(x) for x in m_ids] if m_ids is not None else None)
    if hasattr(tokenizer, "encode_span"):
        b_ids, m_ids = tokenizer.encode_span(text, add_bos=add_bos, add_eos=add_eos)
        return [int(x) for x in b_ids], [int(x) for x in m_ids]
    if hasattr(tokenizer, "encode"):
        try:
            ids = tokenizer.encode(text, add_bos=add_bos, add_eos=add_eos)
        except TypeError:
            ids = tokenizer.encode(text)
            bos_id = getattr(tokenizer, "bos_token_id", None)
            eos_id = getattr(tokenizer, "eos_token_id", None)
            if add_bos and bos_id is not None and (not ids or ids[0] != int(bos_id)):
                ids = [int(bos_id)] + list(ids)
            if add_eos and eos_id is not None and (not ids or ids[-1] != int(eos_id)):
                ids = list(ids) + [int(eos_id)]
        return [int(x) for x in ids], None
    raise TypeError(f"Unsupported tokenizer object: {type(tokenizer)}")


def get_pad_id(tokenizer: Any, model: Any) -> int:
    if hasattr(tokenizer, "pad_token_id") and tokenizer.pad_token_id is not None:
        return int(tokenizer.pad_token_id)
    if hasattr(tokenizer, "base_to_id") and "<PAD>" in tokenizer.base_to_id:
        return int(tokenizer.base_to_id["<PAD>"])
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "pad_token_id"):
        return int(cfg.pad_token_id)
    return 0


def format_response_text(think: str, ans: str) -> str:
    return f"<think> {think.strip()} </think> <ans> {ans.strip()} </ans>"


def extract_think_ans_from_gen(
    gen: Any, tokenizer: Any, batch_idx: int, sample_idx: int = 0
) -> tuple[str, str]:
    """Safely extracts ``(think, ans)`` from GenerationOutput with token-ID decode fallback."""
    if getattr(gen, "think_texts", None) is not None and getattr(gen, "ans_texts", None) is not None:
        th_row = gen.think_texts[batch_idx]
        an_row = gen.ans_texts[batch_idx]
        th = th_row[sample_idx] if isinstance(th_row, list) else str(th_row)
        an = an_row[sample_idx] if isinstance(an_row, list) else str(an_row)
        return th, an
    toks = gen.token_ids[batch_idx, sample_idx].detach().cpu().tolist()
    mods = (
        gen.mod_ids[batch_idx, sample_idx].detach().cpu().tolist()
        if getattr(gen, "mod_ids", None) is not None
        else None
    )
    if hasattr(tokenizer, "decode_think_and_ans"):
        return tokenizer.decode_think_and_ans(toks, mods, zone_split=None)
    if hasattr(tokenizer, "decode"):
        txt = tokenizer.decode(toks, mods) if mods is not None else tokenizer.decode(toks)
        return split_think_and_ans(txt)
    return "", ""


def collate_prompt_resp_batch(
    records: Sequence[dict[str, Any]],
    tokenizer: Any,
    model: Any,
    device: str | torch.device,
    *,
    max_seq_len: int = 1024,
) -> dict[str, torch.Tensor | None]:
    """Collates ``(prompt, response)`` pairs into padded tensors with exact masks (zero 112-tok truncation)."""
    pad_id = get_pad_id(tokenizer, model)
    p_seqs: list[list[int]] = []
    pm_seqs: list[list[int] | None] = []
    r_seqs: list[list[int]] = []
    rm_seqs: list[list[int] | None] = []

    for rec in records:
        pb, pm = encode_text_compat(tokenizer, rec["prompt"], add_bos=True, add_eos=False)
        resp_txt = rec.get("resp_text") or format_response_text(rec["think"], rec["ans"])
        rb, rm = encode_text_compat(tokenizer, resp_txt, add_bos=False, add_eos=True)
        # Respect max_seq_len safely without silently dropping middle tokens of normal prompts
        max_p_allow = max(64, max_seq_len - len(rb))
        if len(pb) > max_p_allow:
            pb = pb[-max_p_allow:]
            if pm is not None:
                pm = pm[-max_p_allow:]
        p_seqs.append(pb)
        pm_seqs.append(pm)
        r_seqs.append(rb)
        rm_seqs.append(rm)

    B = len(records)
    max_p = max(len(s) for s in p_seqs)
    max_r = max(len(s) for s in r_seqs)
    has_mod = pm_seqs[0] is not None

    prompt_ids = torch.full((B, max_p), pad_id, dtype=torch.long)
    prompt_mask = torch.zeros((B, max_p), dtype=torch.bool)
    resp_ids = torch.full((B, max_r), pad_id, dtype=torch.long)
    resp_mask = torch.zeros((B, max_r), dtype=torch.bool)
    prompt_mod = torch.zeros((B, max_p), dtype=torch.long) if has_mod else None
    resp_mod = torch.zeros((B, max_r), dtype=torch.long) if has_mod else None

    for i in range(B):
        lp = len(p_seqs[i])
        lr = len(r_seqs[i])
        # Right-pad prompts with explicit prompt_mask so AR/Diffusion attention masks pad cleanly
        prompt_ids[i, :lp] = torch.tensor(p_seqs[i], dtype=torch.long)
        prompt_mask[i, :lp] = True
        resp_ids[i, :lr] = torch.tensor(r_seqs[i], dtype=torch.long)
        resp_mask[i, :lr] = True
        if has_mod and prompt_mod is not None and resp_mod is not None:
            assert pm_seqs[i] is not None and rm_seqs[i] is not None
            prompt_mod[i, :lp] = torch.tensor(pm_seqs[i], dtype=torch.long)
            resp_mod[i, :lr] = torch.tensor(rm_seqs[i], dtype=torch.long)

    return {
        "prompt_ids": prompt_ids.to(device),
        "prompt_mask": prompt_mask.to(device),
        "prompt_mod_ids": prompt_mod.to(device) if prompt_mod is not None else None,
        "resp_ids": resp_ids.to(device),
        "resp_mask": resp_mask.to(device),
        "resp_mod_ids": resp_mod.to(device) if resp_mod is not None else None,
    }


# ---------------------------------------------------------------------------
# Differentiable Loss Functions (SFT, GRPO/RLOO, SimPO/DPO, Schulman KL)
# ---------------------------------------------------------------------------

def schulman_reverse_kl(logp_cur: torch.Tensor, logp_ref: torch.Tensor) -> torch.Tensor:
    """Strictly non-negative Schulman k3 KL estimator: ``exp(ref - cur) - (ref - cur) - 1``."""
    delta = (logp_ref - logp_cur).clamp(-20.0, 20.0)
    return torch.exp(delta) - delta - 1.0


def compute_sft_loss(
    model: Any,
    batch: dict[str, torch.Tensor | None],
    *,
    ref_model: Any | None = None,
    kl_beta: float = 0.0,
    reg_loss_weight: float = 0.15,
    ewc: DiagonalEWC | None = None,
    fast_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Masked token NLL loss with optional reverse-KL anchor, EWC, and Wreath reg."""
    out = model.compute_logprobs(
        batch["prompt_ids"],
        batch["resp_ids"],
        prompt_mask=batch["prompt_mask"],
        resp_mask=batch["resp_mask"],
        prompt_mod_ids=batch["prompt_mod_ids"],
        resp_mod_ids=batch["resp_mod_ids"],
        fast_deltas=fast_deltas,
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
        kl = (schulman_reverse_kl(out.token_logprobs, ref_out.token_logprobs[:, :T_lp]) * mask).sum() / denom
        loss = loss + kl_beta * kl
        kl_val = float(kl.detach().item())

    ewc_val = 0.0
    if ewc is not None:
        pen = ewc.penalty(model)
        loss = loss + pen
        ewc_val = float(pen.detach().item())

    ent = float((out.token_entropy * mask).sum().detach().item() / denom.item())
    metrics = {
        "loss": float(loss.detach().item()),
        "nll": float(nll.detach().item()),
        "kl": kl_val,
        "ewc": ewc_val,
        "reg": float(out.reg_loss.detach().item()),
        "entropy": ent,
    }
    return loss, metrics


def compute_group_advantages(
    rewards: torch.Tensor, *, advantage_type: str = "rloo"
) -> torch.Tensor:
    """Computes group-relative advantages for shape ``[G, K]`` (G prompt groups × K rollouts)."""
    G, K = rewards.shape
    if K <= 1:
        return torch.zeros_like(rewards)
    if advantage_type == "rloo":
        # Leave-one-out baseline: A_i = r_i - (sum_j r_j - r_i) / (K - 1)
        tot = rewards.sum(dim=-1, keepdim=True)
        baseline = (tot - rewards) / float(K - 1)
        adv = rewards - baseline
        # Zero out zero-variance groups explicitly
        std = rewards.std(dim=-1, keepdim=True)
        return torch.where(std > 1e-6, adv, torch.zeros_like(adv))
    # Standard GRPO z-score normalization
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, keepdim=True)
    return torch.where(std > 1e-6, (rewards - mean) / (std + 1e-4), torch.zeros_like(rewards))


def compute_rloo_grpo_loss(
    model: Any,
    batch: dict[str, torch.Tensor | None],
    old_token_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    *,
    ref_model: Any | None = None,
    ppo_clip_eps: float = 0.20,
    kl_beta: float = 0.04,
    reg_loss_weight: float = 0.15,
    ewc: DiagonalEWC | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """PPO-clipped GRPO/RLOO surrogate loss learning from BOTH wins and losses."""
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

    log_ratio = (out.token_logprobs - old_token_logprobs[:, :T_lp].detach()).clamp(-10.0, 10.0)
    ratio = torch.exp(log_ratio)
    adv_tok = advantages.detach().unsqueeze(-1)  # [B, 1]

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
        kl = (schulman_reverse_kl(out.token_logprobs, ref_out.token_logprobs[:, :T_lp]) * mask).sum() / denom
        loss = loss + kl_beta * kl
        kl_val = float(kl.detach().item())

    ewc_val = 0.0
    if ewc is not None:
        pen = ewc.penalty(model)
        loss = loss + pen
        ewc_val = float(pen.detach().item())

    clip_frac = float(((ratio - 1.0).abs() > ppo_clip_eps).float().mul(mask).sum().item() / denom.item())
    ent = float((out.token_entropy * mask).sum().detach().item() / denom.item())
    metrics = {
        "loss": float(loss.detach().item()),
        "pg_loss": float(pg_loss.detach().item()),
        "kl": kl_val,
        "ewc": ewc_val,
        "clip_frac": clip_frac,
        "entropy": ent,
    }
    return loss, metrics


def compute_simpo_dpo_loss(
    model: Any,
    win_batch: dict[str, torch.Tensor | None],
    lose_batch: dict[str, torch.Tensor | None],
    *,
    ref_model: Any | None = None,
    beta: float = 2.0,
    gamma: float = 0.5,
    nll_weight: float = 0.25,
    use_ref_dpo: bool = False,
    reg_loss_weight: float = 0.15,
    ewc: DiagonalEWC | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Contrastive SimPO or reference-anchored DPO loss on same-prompt ``(y+, y-)`` pairs."""
    out_w = model.compute_logprobs(
        win_batch["prompt_ids"],
        win_batch["resp_ids"],
        prompt_mask=win_batch["prompt_mask"],
        resp_mask=win_batch["resp_mask"],
        prompt_mod_ids=win_batch["prompt_mod_ids"],
        resp_mod_ids=win_batch["resp_mod_ids"],
    )
    out_l = model.compute_logprobs(
        lose_batch["prompt_ids"],
        lose_batch["resp_ids"],
        prompt_mask=lose_batch["prompt_mask"],
        resp_mask=lose_batch["resp_mask"],
        prompt_mod_ids=lose_batch["prompt_mod_ids"],
        resp_mod_ids=lose_batch["resp_mod_ids"],
    )
    Tw = out_w.token_logprobs.shape[1]
    Tl = out_l.token_logprobs.shape[1]
    mw = win_batch["resp_mask"][:, :Tw].float()  # type: ignore[index]
    ml = lose_batch["resp_mask"][:, :Tl].float()  # type: ignore[index]
    len_w = mw.sum(dim=-1).clamp(min=1.0)
    len_l = ml.sum(dim=-1).clamp(min=1.0)

    avg_lp_w = (out_w.token_logprobs * mw).sum(dim=-1) / len_w
    avg_lp_l = (out_l.token_logprobs * ml).sum(dim=-1) / len_l

    if use_ref_dpo and ref_model is not None:
        with torch.no_grad():
            rw = ref_model.compute_logprobs(
                win_batch["prompt_ids"],
                win_batch["resp_ids"],
                prompt_mask=win_batch["prompt_mask"],
                resp_mask=win_batch["resp_mask"],
                prompt_mod_ids=win_batch["prompt_mod_ids"],
                resp_mod_ids=win_batch["resp_mod_ids"],
            )
            rl = ref_model.compute_logprobs(
                lose_batch["prompt_ids"],
                lose_batch["resp_ids"],
                prompt_mask=lose_batch["prompt_mask"],
                resp_mask=lose_batch["resp_mask"],
                prompt_mod_ids=lose_batch["prompt_mod_ids"],
                resp_mod_ids=lose_batch["resp_mod_ids"],
            )
        ref_w = (rw.token_logprobs * mw).sum(dim=-1) / len_w
        ref_l = (rl.token_logprobs * ml).sum(dim=-1) / len_l
        margin = beta * ((avg_lp_w - ref_w) - (avg_lp_l - ref_l))
    else:
        margin = beta * (avg_lp_w - avg_lp_l) - gamma

    pref_loss = -F.logsigmoid(margin).mean()
    nll_w = -avg_lp_w.mean()
    reg = 0.5 * (out_w.reg_loss + out_l.reg_loss)
    loss = pref_loss + nll_weight * nll_w + reg_loss_weight * reg

    ewc_val = 0.0
    if ewc is not None:
        pen = ewc.penalty(model)
        loss = loss + pen
        ewc_val = float(pen.detach().item())

    pref_acc = float((margin > 0).float().mean().detach().item())
    ent = float((out_w.token_entropy * mw).sum().detach().item() / mw.sum().clamp(min=1.0).item())
    metrics = {
        "loss": float(loss.detach().item()),
        "pref_loss": float(pref_loss.detach().item()),
        "nll_win": float(nll_w.detach().item()),
        "pref_acc": pref_acc,
        "margin": float(margin.mean().detach().item()),
        "ewc": ewc_val,
        "entropy": ent,
    }
    return loss, metrics


# ---------------------------------------------------------------------------
# Unified Step-Matched RSI Session Runner (C0 + A1..A4)
# ---------------------------------------------------------------------------

def evaluate_split_strict(
    model: Any,
    tokenizer: Any,
    items: Sequence[dict[str, Any]],
    device: str | torch.device,
    *,
    batch_size: int = 32,
    max_think_tokens: int = 28,
    max_ans_tokens: int = 12,
    trace_tier: str = "auto",
) -> dict[str, float]:
    """Deterministic greedy evaluation returning BOTH answer-exact and process-strict accuracy."""
    was_train = model.training
    model.eval()
    ans_ok = 0
    proc_ok = 0
    full_ok = 0
    proc_scores: list[float] = []
    pad_id = get_pad_id(tokenizer, model)

    with torch.no_grad():
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            p_seqs: list[list[int]] = []
            pm_seqs: list[list[int] | None] = []
            for it in chunk:
                pb, pm = encode_text_compat(tokenizer, it["prompt"], add_bos=True, add_eos=False)
                p_seqs.append(pb)
                pm_seqs.append(pm)
            max_p = max(len(s) for s in p_seqs)
            p_ids = torch.full((len(chunk), max_p), pad_id, dtype=torch.long, device=device)
            p_mod = (
                torch.zeros((len(chunk), max_p), dtype=torch.long, device=device)
                if pm_seqs[0] is not None
                else None
            )
            for i, s in enumerate(p_seqs):
                p_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                if p_mod is not None and pm_seqs[i] is not None:
                    p_mod[i, : len(s)] = torch.tensor(pm_seqs[i], dtype=torch.long, device=device)

            gen = model.generate(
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
            for i, it in enumerate(chunk):
                th, an = extract_think_ans_from_gen(gen, tokenizer, i, 0)
                res = verify_trace(
                    it["prompt"],
                    th,
                    an,
                    known_gold=it.get("ans"),
                    mode="process_strict",
                    trace_tier=trace_tier,
                )
                ans_ok += int(res.ans_ok)
                proc_ok += int(res.proc_ok)
                full_ok += int(res.accepted)
                proc_scores.append(res.process_score)
            del gen, p_ids, p_mod
            if str(device).startswith("mps") and torch.backends.mps.is_available():
                torch.mps.empty_cache()

    if was_train:
        model.train()
    n = max(1, len(items))
    return {
        "ans_exact_pct": round(100.0 * ans_ok / n, 2),
        "proc_valid_pct": round(100.0 * proc_ok / n, 2),
        "strict_exact_pct": round(100.0 * full_ok / n, 2),
        "mean_process_score": round(sum(proc_scores) / n, 4),
        "n": len(items),
    }


def evaluate_exam_levels(
    model: Any,
    tokenizer: Any,
    exam_by_level: dict[str, list[dict[str, Any]]],
    device: str | torch.device,
    *,
    batch_size: int = 32,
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
        sc = evaluate_split_strict(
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


class RSISessionRunner:
    """Runs strictly step-matched & compute-matched RSI or Fixed-Data sessions."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        bootstrap_pool: Sequence[dict[str, Any]],
        val_exam: dict[str, list[dict[str, Any]]],
        config: RSIConfig,
        device: str | torch.device,
        *,
        banned_prompts: set[str] | None = None,
        optimizer_factory: Callable[[nn.Module, float, float], torch.optim.Optimizer] | None = None,
    ):
        config.validate()
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.bootstrap_pool = list(bootstrap_pool)
        self.val_exam = val_exam
        self.cfg = config
        self.device = device
        self.rng = random.Random(config.seed)
        self.optimizer_factory = optimizer_factory

        self.ref_model: Any | None = None
        if config.stabilizer == "kl" or (config.algorithm == "A4_simpo_dpo" and config.use_ref_dpo):
            self.ref_model = copy.deepcopy(self.model).to(device)
            self.ref_model.eval()
            for p in self.ref_model.parameters():
                p.requires_grad_(False)

        self.ewc: DiagonalEWC | None = None
        if config.stabilizer == "ewc":
            self.ewc = DiagonalEWC(self.model, lam=config.ewc_lambda)
            self._estimate_initial_ewc(n_batches=min(8, max(1, len(self.bootstrap_pool) // config.batch_size)))

        all_banned = set(banned_prompts) if banned_prompts is not None else collect_banned_exam_prompts(".")
        for val_items in val_exam.values():
            for it in val_items:
                if "prompt" in it:
                    all_banned.add(normalize_prompt(it["prompt"]))

        self.challenger = GoldilocksFrontierChallenger(
            seed=config.seed + 1009,
            goldilocks_low=config.goldilocks_low,
            goldilocks_high=config.goldilocks_high,
            trace_tier=config.trace_tier,
            banned_prompts=all_banned,
            partition_seed=config.partition_seed,
        )
        self.temp_ctrl = AdaptiveTempController(
            base_temp=config.base_temp, min_temp=config.min_temp, max_temp=config.max_temp
        )
        self.discovered_buffer: list[dict[str, Any]] = []
        self.current_level = 1
        self.total_grad_steps = 0
        self.total_rollouts = 0
        self.history: list[dict[str, Any]] = []
        self._last_post_val: dict[str, float] | None = None
        self.opt = self._make_optimizer()

    def _make_optimizer(self) -> torch.optim.Optimizer:
        if self.optimizer_factory is not None:
            return self.optimizer_factory(self.model, self.cfg.lr, self.cfg.weight_decay)
        return torch.optim.AdamW(self.model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)

    def _estimate_initial_ewc(self, n_batches: int) -> None:
        assert self.ewc is not None
        self.model.train()
        for b_i in range(n_batches):
            recs = self.rng.sample(self.bootstrap_pool, min(self.cfg.batch_size, len(self.bootstrap_pool)))
            batch = collate_prompt_resp_batch(recs, self.tokenizer, self.model, self.device)
            loss, _ = compute_sft_loss(self.model, batch, reg_loss_weight=0.0)
            self.ewc.accumulate_fisher_step(self.model, loss)
        self.ewc.finalize_fisher(n_batches)
        self.model.zero_grad(set_to_none=True)

    def _collect_rollouts(
        self, challenges: Sequence[dict[str, Any]], temperature: float, sess_seed: int
    ) -> list[dict[str, Any]]:
        """Generates K rollouts per challenge and verifies every trace deterministically."""
        self.model.eval()
        K = self.cfg.k_rollouts
        pad_id = get_pad_id(self.tokenizer, self.model)
        groups: list[dict[str, Any]] = []

        with torch.no_grad():
            for start in range(0, len(challenges), self.cfg.rollout_batch_size):
                sub = challenges[start : start + self.cfg.rollout_batch_size]
                p_seqs: list[list[int]] = []
                pm_seqs: list[list[int] | None] = []
                for ch in sub:
                    pb, pm = encode_text_compat(self.tokenizer, ch["prompt"], add_bos=True, add_eos=False)
                    p_seqs.append(pb)
                    pm_seqs.append(pm)
                max_p = max(len(s) for s in p_seqs)
                p_ids = torch.full((len(sub), max_p), pad_id, dtype=torch.long, device=self.device)
                p_mod = (
                    torch.zeros((len(sub), max_p), dtype=torch.long, device=self.device)
                    if pm_seqs[0] is not None
                    else None
                )
                for i, s in enumerate(p_seqs):
                    p_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)
                    if p_mod is not None and pm_seqs[i] is not None:
                        p_mod[i, : len(s)] = torch.tensor(pm_seqs[i], dtype=torch.long, device=self.device)

                gen = self.model.generate(
                    p_ids,
                    prompt_mod_ids=p_mod,
                    tokenizer=self.tokenizer,
                    num_samples=K,
                    temperature=temperature,
                    max_think_tokens=self.cfg.max_think_tokens,
                    max_ans_tokens=self.cfg.max_ans_tokens,
                    seed=sess_seed + start,
                    return_logprobs=True,
                    return_confidence=False,
                )
                self.total_rollouts += len(sub) * K

                for i, ch in enumerate(sub):
                    res_list: list[VerificationResult] = []
                    mean_lps: list[float] = []
                    resp_texts: list[str] = []
                    unique_pairs: set[tuple[str, str]] = set()
                    for k_i in range(K):
                        th, an = extract_think_ans_from_gen(gen, self.tokenizer, i, k_i)
                        res = verify_trace(
                            ch["prompt"],
                            th,
                            an,
                            known_gold=ch.get("ans"),
                            mode=self.cfg.verifier_mode,
                            trace_tier=self.cfg.trace_tier,
                        )
                        res_list.append(res)
                        resp_texts.append(format_response_text(th, an))
                        unique_pairs.add((th, an))
                        lp_val = float(gen.seq_logprobs[i, k_i].item()) if getattr(gen, "seq_logprobs", None) is not None else 0.0
                        mean_lps.append(lp_val)

                    groups.append(
                        {
                            "challenge": ch,
                            "results": res_list,
                            "mean_logprobs": mean_lps,
                            "resp_texts": resp_texts,
                            "unique_ratio": len(unique_pairs) / max(1, K),
                        }
                    )
        return groups

    def run_session(
        self,
        session_idx: int,
        *,
        skill_focus_weights: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Executes 1 strictly step-counted session of the configured algorithm."""
        t0 = time.time()
        cfg = self.cfg
        eval_bs = max(cfg.batch_size, 90)
        if self._last_post_val is not None:
            pre_val = dict(self._last_post_val)
        else:
            pre_val = evaluate_exam_levels(
                self.model,
                self.tokenizer,
                self.val_exam,
                self.device,
                batch_size=eval_bs,
                max_think_tokens=cfg.max_think_tokens,
                max_ans_tokens=cfg.max_ans_tokens,
                trace_tier=cfg.trace_tier,
            )
        prev_state = (
            {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            if cfg.stabilizer == "val_rollback"
            else None
        )

        opt = self.opt
        sess_temp = self.temp_ctrl.temp if cfg.temp_schedule == "adaptive" else cfg.base_temp

        # ---- C0: MANDATORY FIXED-DATA / NO-SELF-PLAY CONTROL ----
        if cfg.algorithm == "C0_fixed_data":
            self.model.train()
            losses: list[float] = []
            ents: list[float] = []
            for _ in range(cfg.steps_per_session):
                recs = self.rng.choices(self.bootstrap_pool, k=cfg.batch_size)
                batch = collate_prompt_resp_batch(recs, self.tokenizer, self.model, self.device)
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

            post_val = evaluate_exam_levels(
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
                "verified_wins": 0,
                "goldilocks_count": 0,
                "unique_rollout_ratio": 0.0,
                "temperature": 0.0,
                "mean_loss": round(sum(losses) / max(1, len(losses)), 4),
                "mean_entropy": round(sum(ents) / max(1, len(ents)), 4),
                "pre_val": pre_val,
                "post_val": post_val,
                "rolled_back": False,
                "seconds": round(time.time() - t0, 2),
            }
            self.history.append(entry)
            return entry

        # ---- SELF-PLAY ROLLOUT PHASE (A1, A1_proc, A2, A3, A4) ----
        challenges = self.challenger.sample_batch(
            cfg.n_challenges,
            use_goldilocks=cfg.use_goldilocks,
            fixed_level=self.current_level,
            skill_focus_weights=skill_focus_weights,
        )
        groups = self._collect_rollouts(challenges, temperature=sess_temp, sess_seed=cfg.seed * 1000 + session_idx * 37)

        new_wins: list[dict[str, Any]] = []
        contrastive_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        rl_groups: list[dict[str, Any]] = []
        goldilocks_cnt = 0
        pass_rates: list[float] = []
        uniq_ratios: list[float] = []
        proc_ok_among_ans_ok = [0, 0]

        for grp in groups:
            ch = grp["challenge"]
            res_list: list[VerificationResult] = grp["results"]
            n_acc = sum(1 for r in res_list if r.accepted)
            p_rate = n_acc / max(1, len(res_list))
            pass_rates.append(p_rate)
            uniq_ratios.append(grp["unique_ratio"])
            self.challenger.record_outcome(ch["curriculum_gene"], p_rate)

            for r in res_list:
                if r.ans_ok:
                    proc_ok_among_ans_ok[1] += 1
                    proc_ok_among_ans_ok[0] += int(r.proc_ok)

            if cfg.goldilocks_low <= p_rate <= cfg.goldilocks_high:
                goldilocks_cnt += 1

            win_idx = select_best_rollout(
                res_list, grp["mean_logprobs"], allow_length_hack=cfg.allow_length_hack
            )
            if win_idx is not None:
                wr = res_list[win_idx]
                win_rec = {
                    "prompt": ch["prompt"],
                    "think": wr.canonical_think,
                    "ans": wr.pred_ans,
                    "resp_text": grp["resp_texts"][win_idx],
                    "domain": ch["domain"],
                    "level": ch["level"],
                    "source": f"self_play_S{session_idx}",
                }
                new_wins.append(win_rec)
                fail_idx = select_near_miss_failure(res_list)
                if fail_idx is not None:
                    fr = res_list[fail_idx]
                    lose_rec = {
                        "prompt": ch["prompt"],
                        "think": fr.canonical_think,
                        "ans": fr.pred_ans,
                        "resp_text": grp["resp_texts"][fail_idx],
                        "domain": ch["domain"],
                        "level": ch["level"],
                    }
                    contrastive_pairs.append((win_rec, lose_rec))

            # Gate RL groups strictly to prompts with >= 1 verified win AND >= 1 failure
            # so zero-win prompts NEVER assign positive advantage to wrong traces!
            if cfg.verifier_mode == "process_shaped":
                rewards = [1.0 if r.accepted else min(0.25, r.reward) for r in res_list]
            else:
                rewards = [1.0 if r.accepted else 0.0 for r in res_list]
            if n_acc > 0 and n_acc < len(res_list) and (max(rewards) - min(rewards) > 1e-6):
                grp["rl_rewards"] = rewards
                rl_groups.append(grp)

        self.discovered_buffer.extend(new_wins)
        if len(self.discovered_buffer) > 8000:
            self.discovered_buffer = self.discovered_buffer[-8000:]

        mean_uniq = sum(uniq_ratios) / max(1, len(uniq_ratios))
        mean_pr = sum(pass_rates) / max(1, len(pass_rates))
        if cfg.temp_schedule == "adaptive":
            self.temp_ctrl.update(mean_uniq, mean_pr)

        # Precompute old policy token logprobs in eval() mode (exact match to rollout policy!)
        cached_rl_batches: list[tuple[dict[str, torch.Tensor | None], torch.Tensor, torch.Tensor]] = []
        if cfg.algorithm == "A3_grpo_rloo" and rl_groups:
            self.model.eval()
            groups_per_batch = max(1, cfg.batch_size // cfg.k_rollouts)
            self.rng.shuffle(rl_groups)
            with torch.no_grad():
                for g_start in range(0, len(rl_groups), groups_per_batch):
                    sub_g = rl_groups[g_start : g_start + groups_per_batch]
                    flat_recs = []
                    rew_rows = []
                    for g_item in sub_g:
                        ch = g_item["challenge"]
                        rew_rows.append(
                            g_item.get("rl_rewards") or [1.0 if r.accepted else 0.0 for r in g_item["results"]]
                        )
                        for r_txt, r_obj in zip(g_item["resp_texts"], g_item["results"]):
                            flat_recs.append(
                                {
                                    "prompt": ch["prompt"],
                                    "think": r_obj.canonical_think,
                                    "ans": r_obj.pred_ans,
                                    "resp_text": r_txt,
                                }
                            )
                    b_dict = collate_prompt_resp_batch(flat_recs, self.tokenizer, self.model, self.device)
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

        # ---- TRAINING PHASE (EXACTLY cfg.steps_per_session GRADIENT STEPS!) ----
        self.model.train()
        losses = []
        ents = []
        kls = []
        kl_beta_eff = cfg.kl_beta if cfg.stabilizer == "kl" else 0.0
        ref_eff = self.ref_model if (cfg.stabilizer == "kl" or cfg.use_ref_dpo) else None
        ewc_eff = self.ewc if cfg.stabilizer == "ewc" else None

        # Cap online RL / contrastive passes per session to avoid over-looping tiny rollout pools
        max_rl_steps = max(1, cfg.max_ppo_epochs * len(cached_rl_batches)) if cached_rl_batches else 0
        rl_steps_taken = 0
        dpo_b_sz = min(cfg.batch_size, max(4, len(contrastive_pairs))) if contrastive_pairs else cfg.batch_size
        max_dpo_steps = (
            max(1, cfg.max_dpo_epochs * max(1, math.ceil(len(contrastive_pairs) / max(1, dpo_b_sz))))
            if contrastive_pairs
            else 0
        )
        dpo_steps_taken = 0

        for step_i in range(cfg.steps_per_session):
            opt.zero_grad(set_to_none=True)
            can_rl = (
                cfg.algorithm == "A3_grpo_rloo"
                and bool(cached_rl_batches)
                and (rl_steps_taken < max_rl_steps)
            )
            can_dpo = (
                cfg.algorithm == "A4_simpo_dpo"
                and bool(contrastive_pairs)
                and (dpo_steps_taken < max_dpo_steps)
            )
            use_replay_step = (
                self.rng.random() < cfg.replay_ratio
                or (cfg.algorithm == "A3_grpo_rloo" and not can_rl)
                or (cfg.algorithm == "A4_simpo_dpo" and not can_dpo)
            )

            if can_rl and not use_replay_step:
                b_rl, old_lp, adv_t = cached_rl_batches[rl_steps_taken % len(cached_rl_batches)]
                rl_steps_taken += 1
                loss, m = compute_rloo_grpo_loss(
                    self.model,
                    b_rl,
                    old_lp,
                    adv_t,
                    ref_model=ref_eff,
                    ppo_clip_eps=cfg.ppo_clip_eps,
                    kl_beta=kl_beta_eff,
                    reg_loss_weight=cfg.reg_loss_weight,
                    ewc=ewc_eff,
                )
            elif can_dpo and not use_replay_step:
                dpo_steps_taken += 1
                chosen_pairs = self.rng.choices(contrastive_pairs, k=dpo_b_sz)
                w_batch = collate_prompt_resp_batch([p[0] for p in chosen_pairs], self.tokenizer, self.model, self.device)
                l_batch = collate_prompt_resp_batch([p[1] for p in chosen_pairs], self.tokenizer, self.model, self.device)
                loss, m = compute_simpo_dpo_loss(
                    self.model,
                    w_batch,
                    l_batch,
                    ref_model=ref_eff,
                    beta=cfg.simpo_beta,
                    gamma=cfg.simpo_gamma,
                    nll_weight=cfg.dpo_nll_weight,
                    use_ref_dpo=cfg.use_ref_dpo,
                    reg_loss_weight=cfg.reg_loss_weight,
                    ewc=ewc_eff,
                )
            else:
                # SFT step (for A1/A1_proc/A2 or replay regularization step for A3/A4)
                n_rep = int(round(cfg.batch_size * cfg.replay_ratio))
                n_new = cfg.batch_size - n_rep
                recs: list[dict[str, Any]] = []
                if n_new > 0:
                    if new_wins and self.discovered_buffer:
                        n_cur = max(1, n_new // 2)
                        n_buf = n_new - n_cur
                        recs.extend(self.rng.choices(new_wins, k=n_cur))
                        if n_buf > 0:
                            recs.extend(self.rng.choices(self.discovered_buffer, k=n_buf))
                    elif new_wins:
                        recs.extend(self.rng.choices(new_wins, k=n_new))
                    elif self.discovered_buffer:
                        recs.extend(self.rng.choices(self.discovered_buffer, k=n_new))
                need_rep = max(1, cfg.batch_size - len(recs))
                recs.extend(self.rng.choices(self.bootstrap_pool, k=need_rep))
                batch = collate_prompt_resp_batch(recs, self.tokenizer, self.model, self.device)
                loss, m = compute_sft_loss(
                    self.model,
                    batch,
                    ref_model=ref_eff,
                    kl_beta=kl_beta_eff,
                    reg_loss_weight=cfg.reg_loss_weight,
                    ewc=ewc_eff,
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
            opt.step()
            self.total_grad_steps += 1
            losses.append(m["loss"])
            ents.append(m.get("entropy", 0.0))
            kls.append(m.get("kl", 0.0))

        # ---- POST-SESSION VALIDATION ON DISJOINT `val_exam_v2` ONLY ----
        post_val = evaluate_exam_levels(
            self.model,
            self.tokenizer,
            self.val_exam,
            self.device,
            batch_size=eval_bs,
            max_think_tokens=cfg.max_think_tokens,
            max_ans_tokens=cfg.max_ans_tokens,
            trace_tier=cfg.trace_tier,
        )
        rolled_back = False
        if cfg.stabilizer == "val_rollback" and prev_state is not None:
            pre_key = pre_val["mean_ans_exact"] if cfg.algorithm == "A1_sft_v1" else pre_val["mean_strict_exact"]
            post_key = post_val["mean_ans_exact"] if cfg.algorithm == "A1_sft_v1" else post_val["mean_strict_exact"]
            if post_key < pre_key:
                self.model.load_state_dict({k: v.to(self.device) for k, v in prev_state.items()})
                post_val = pre_val
                rolled_back = True
        self._last_post_val = dict(post_val)

        # Update fixed_level gate (for A1/A1_proc) strictly from val_exam_v2
        lv_key = f"L{min(3, self.current_level)}_strict_exact"
        if post_val.get(lv_key, 0.0) >= 65.0 and self.current_level < 3:
            self.current_level += 1

        think_faith_pct = (
            round(100.0 * proc_ok_among_ans_ok[0] / proc_ok_among_ans_ok[1], 2)
            if proc_ok_among_ans_ok[1] > 0
            else 0.0
        )
        entry = {
            "session": session_idx,
            "algorithm": cfg.algorithm,
            "grad_steps_session": cfg.steps_per_session,
            "total_grad_steps": self.total_grad_steps,
            "rollouts_session": len(challenges) * cfg.k_rollouts,
            "verified_wins": len(new_wins),
            "contrastive_pairs": len(contrastive_pairs),
            "active_rl_groups": len(rl_groups),
            "goldilocks_count": goldilocks_cnt,
            "unique_rollout_ratio": round(mean_uniq, 4),
            "think_faithfulness_among_ans_ok_pct": think_faith_pct,
            "temperature": round(sess_temp, 3),
            "mean_loss": round(sum(losses) / max(1, len(losses)), 4),
            "mean_entropy": round(sum(ents) / max(1, len(ents)), 4),
            "mean_kl": round(sum(kls) / max(1, len(kls)), 5),
            "pre_val": pre_val,
            "post_val": post_val,
            "rolled_back": rolled_back,
            "curriculum_rates": self.challenger.snapshot_rates(),
            "seconds": round(time.time() - t0, 2),
        }
        self.history.append(entry)
        return entry

    def run_all_sessions(self) -> list[dict[str, Any]]:
        for s_idx in range(1, self.cfg.n_sessions + 1):
            self.run_session(s_idx)
        return self.history


# ---------------------------------------------------------------------------
# Multi-Seed Statistical Testing (Zero External Dependencies)
# ---------------------------------------------------------------------------

def summarize_seed_values(values: Sequence[float]) -> dict[str, float]:
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "n": 0}
    return {
        "mean": round(sum(vals) / n, 4),
        "std": round(statistics.stdev(vals) if n >= 2 else 0.0, 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
        "n": n,
    }


def _student_t_two_sided_p(t_abs: float, df: int) -> float:
    """Accurate pure-Python two-sided Student-t p-value via numerical integration (Simpson)."""
    if df <= 0 or math.isnan(t_abs):
        return 1.0
    if t_abs == 0.0:
        return 1.0
    if t_abs > 50.0:
        return 0.0
    # Regularized incomplete beta I_x(df/2, 1/2) with x = df / (df + t^2)
    a = 0.5 * df
    b = 0.5
    x = df / (df + t_abs * t_abs)
    # Integrate t^(a-1) (1-t)^(b-1) on [0, x] via substitution u = sqrt(1 - t) to eliminate singularity at t=1
    # Actually better: I_x(a, 0.5) = 1 - I_{1-x}(0.5, a) and for y = 1 - x in (0, 1):
    # int_0^y t^{-0.5} (1-t)^{a-1} dt = 2 * int_0^{sqrt(y)} (1 - u^2)^{a-1} du (100% smooth!)
    y_sqrt = math.sqrt(max(0.0, min(1.0, 1.0 - x)))
    n_steps = 400
    h = y_sqrt / n_steps
    s = 0.0
    for i in range(n_steps + 1):
        u = i * h
        val = (1.0 - u * u) ** (a - 1.0) if (1.0 - u * u) > 0 else 0.0
        w = 1.0 if (i == 0 or i == n_steps) else (4.0 if i % 2 == 1 else 2.0)
        s += w * val
    integral = 2.0 * (h / 3.0) * s
    beta_fn = math.exp(math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b))
    cdf_central = min(1.0, max(0.0, integral / beta_fn))
    return max(0.0, min(1.0, 1.0 - cdf_central))


def paired_rsi_vs_control_stats(
    rsi_scores: Sequence[float], control_scores: Sequence[float]
) -> dict[str, Any]:
    """Paired statistical comparison of an RSI arm against compute-matched ``C0``."""
    if len(rsi_scores) != len(control_scores) or not rsi_scores:
        raise ValueError("rsi_scores and control_scores must have equal non-empty length")
    diffs = [float(r) - float(c) for r, c in zip(rsi_scores, control_scores)]
    n = len(diffs)
    mean_d = sum(diffs) / n
    std_d = statistics.stdev(diffs) if n >= 2 else 0.0
    wins = sum(1 for d in diffs if d > 0.0)
    if n >= 2 and std_d > 1e-12:
        t_stat = mean_d / (std_d / math.sqrt(n))
        p_val = _student_t_two_sided_p(abs(t_stat), df=n - 1)
    elif mean_d > 0.0 and n >= 2:
        t_stat = float("inf")
        p_val = 0.0
    else:
        t_stat = 0.0
        p_val = 1.0
    return {
        "rsi": summarize_seed_values(rsi_scores),
        "control": summarize_seed_values(control_scores),
        "diff": summarize_seed_values(diffs),
        "paired_t": round(t_stat, 4) if math.isfinite(t_stat) else 999.0,
        "p_value_two_sided": round(p_val, 6),
        "seed_wins": f"{wins}/{n}",
        "beats_control_rigorously": bool(mean_d > 0.0 and p_val < 0.05 and wins == n and n >= 5),
    }
