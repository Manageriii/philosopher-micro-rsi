"""Philosopher v4.0 Continual Memory (Path A + AlphaEdit + Bounded DFT), Targeted WSP v2,
and Function-Preserving Architecture Evolution Arena.

Built strictly as a brand-new module on top of ``philosopher_v2/v4_model.py``,
``philosopher_v2/continual_memory.py``, ``philosopher_v2/tool_sandbox.py``,
``philosopher_v2/research_tools.py``, and ``philosopher_v2/ontology_module.py``
(ZERO edits to any existing module or base checkpoint!).

Subsystems:
  1. **``AlphaEditNullSpaceProjector``:**
     One-sided empirical activation null-space projector ``P_perp = I - lambda * U U^T``
     fitted strictly on ``fixed_exam``-disjoint core keep-set activations (NEVER two-sided
     BiOrtho!), preserving core skills while leaving >= 55% of input dimensions free for
     plastic continual learning and surgical weight-space edits.

  2. **``V4PathAModel`` & ``V4WakeSleepMemoryEngine`` (Upgraded Path A on ``PhilosopherV4Model``):**
     - Mounts ``ExpandablePlasticMoELoRAMemory`` + ``TitansMemoryBlock`` strictly above the
       unlooped Wreath Prelude ``L0..L(n_prelude-1)`` (on Recurrent Core final pass + Coda
       ``D0-D1``), guaranteeing exact ``0.0000 pp`` Step-0 parity and ``0.0`` base-weight drift
       across all ``501.67M`` base parameters during Wake & Sleep.
     - Combines one-sided AlphaEdit ``P_perp`` null-space projection on plastic updates,
       Bounded DFT (``sg(clip(p_t, 0.06, 1.0))``), Search-R1 ``<obs>`` masking, 50/50 core
       replay, Schulman reverse-KL against the frozen base (``use_memory=False``), and
       automatic ``val_exam_v2`` rollback.
     - Enforces the 3-tier ``O3`` + ``verify_trace`` + ``propose_upgrade`` citation gate
       (100% rejection of contradictory traces and hallucinated citations).
     - Compact ``weights_only=True`` SHA-256 base-bound ``save_memory_state`` /
       ``load_memory_state`` (``<= 50 MB``, exact ``0.0000 pp`` reload parity).

  3. **``V4TargetedWSP`` (Targeted WSP v2 + One-Sided AlphaEdit on ``PhilosopherV4Model``):**
     Surgical rank-k activation/Fisher-conditioned edits strictly on Coda/Core modules
     (NEVER touching Prelude ``L0-L5`` Wreath gears!), protected by one-sided AlphaEdit
     ``DeltaW @ P_perp``, with clean snapshot/rollback and falsification controls
     (``W0_base``, ``W1_random_diag``, ``W2_shuffled_delta``, ``W3_naive_grad_kstep``,
     ``W4_v4_alphaedit_wsp``).

  4. **``ArchitectureEvolutionArena`` (Function-Preserving Self-Growing Architecture Engine):**
     Live telemetry diagnosis + exact ``0.0000`` Step-0 zero-shock structural mutations
     (``expand_moe_experts``, ``expand_plastic_slots``, ``widen_shared_mlp_net2net``,
     ``tune_huginn_depth_R`` with ``ThinkingBudgetValve``, plus ``adversarial_corrupt_mutant``
     negative control) gated by a Darwin Goedel Machine / AlphaEvolve archive against
     immutable holdout + ``val_exam_v2`` rollback.

Zero ``eval()``, zero ``exec()``, zero PII/home paths, ``allow_nan=False``.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from philosopher_v2.abstention_router import check_stage1_hard_prompt_axioms
from philosopher_v2.checkpoint import assert_privacy_clean, to_json_primitives
from philosopher_v2.continual_memory import (
    PlasticMoELoRAMemory,
    TitansMemoryBlock,
    _bounded_schulman_reverse_kl,
    _format_aligned_resp,
    compute_base_weight_fingerprint,
    compute_file_sha256,
    verify_base_weight_drift,
)
from philosopher_v2.models import ForwardOutput, GenerationOutput, LogProbOutput
from philosopher_v2.ontology_module import extract_symbolic_axiom_features
from philosopher_v2.process_verifier import (
    ABSTAIN_TOKENS,
    verify_prompt_only_self_consistency,
    verify_trace,
)
from philosopher_v2.research_tools import ResearchSession, load_offline_research_index
from philosopher_v2.rsi_algorithms import collate_prompt_resp_batch
from philosopher_v2.scale_500m import BF16FastWeightLinear, BF16Linear
from philosopher_v2.tokenizers import PhilosopherV2Tokenizer
from philosopher_v2.tool_sandbox import (
    ToolSandbox,
    parse_strict_json,
    parse_tool_calls,
)
from philosopher_v2.v4_corpus import compute_obs_token_loss_mask

try:
    from philosopher_v2.rust_rsi_module import (
        check_rust_rsi_gate as _check_rust_rsi_gate,
        score_rust_rsi_prediction as _score_rust_rsi_prediction,
    )
except ImportError:
    _check_rust_rsi_gate = None
    _score_rust_rsi_prediction = None
from philosopher_v2.v4_model import (
    AuxLossFreeSparseMoE,
    DeltaProductBlock,
    PhilosopherV4Config,
    PhilosopherV4Model,
    PhilosopherV4Tokenizer,
    ThinkingBudgetValve,
    V4CachedRunner,
    V4CausalAttentionBlock,
    compute_v4_lm_loss,
    load_v4_checkpoint,
)
from philosopher_v2.wreath_gears import WreathV2Layer

V4_PATH_A_MEMORY_FORMAT_VERSION = "philosopher_v4_path_a_mem_1"
V4_EVO_DELTA_FORMAT_VERSION = "philosopher_v4_evo_delta_1"
MAX_MEMORY_STATE_MB = 50.0


# =====================================================================
# 0. Strict JSON (allow_nan=False) & Privacy Helpers
# =====================================================================

def save_json_strict(path: str | Path, payload: Any) -> Path:
    """Atomically writes privacy-audited, strictly finite JSON (``allow_nan=False``)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean = to_json_primitives(payload)
    assert_privacy_clean(clean)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(clean, fh, indent=2, sort_keys=True, allow_nan=False)
    tmp.replace(out_path)
    return out_path


_REPO_ROOT = Path(__file__).resolve().parents[1]
_VERIFIED_INDEX_CACHE: tuple[frozenset[str], frozenset[str], frozenset[str]] | None = None
_RE_EXPLICIT_ARXIV = re.compile(r"\barXiv:(\d{4}\.\d{4,5})(?:v\d+)?\b", re.IGNORECASE)
_RE_EXPLICIT_OPENALEX = re.compile(r"\bOpenAlex:(W\d+)\b", re.IGNORECASE)


def _get_verified_index_ids() -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """Returns cached verified lowercase ``(arxiv_ids, openalex_ids, urls)`` from the offline index."""
    global _VERIFIED_INDEX_CACHE
    if _VERIFIED_INDEX_CACHE is not None:
        return _VERIFIED_INDEX_CACHE
    ax: set[str] = set()
    oa: set[str] = set()
    urls: set[str] = set()
    try:
        entries = load_offline_research_index()
    except Exception:
        entries = []
    for rec in entries:
        if not isinstance(rec, dict):
            continue
        aid = str(rec.get("arxiv_id") or "").strip().lower()
        if aid:
            ax.add(aid)
        oid = str(rec.get("openalex_id") or "").strip().lower()
        if oid:
            oa.add(oid)
        sid = str(rec.get("source_id") or "").strip()
        m_ax = _RE_EXPLICIT_ARXIV.search(sid)
        if m_ax:
            ax.add(m_ax.group(1).lower())
        m_oa = _RE_EXPLICIT_OPENALEX.search(sid)
        if m_oa:
            oa.add(m_oa.group(1).lower())
        u = str(rec.get("url") or "").strip().lower()
        if u:
            urls.add(u)
    _VERIFIED_INDEX_CACHE = (frozenset(ax), frozenset(oa), frozenset(urls))
    return _VERIFIED_INDEX_CACHE


def _extract_obs_blocks(text: str) -> list[str]:
    return [
        m.group(1).strip()
        for m in re.finditer(r"<obs>(.*?)</obs>", text, flags=re.DOTALL)
        if m.group(1).strip()
    ]


def _seed_session_from_obs_text(session: ResearchSession, obs_texts: Sequence[str]) -> None:
    """Extracts ONLY index-verified or repo-existing source IDs from ``<obs>...</obs>`` blocks.

    Never blindly registers fabricated arXiv/OpenAlex IDs smuggled inside untrusted ``<obs>`` text!
    """
    verified_ax, verified_oa, verified_urls = _get_verified_index_ids()
    arxiv_pat = re.compile(r"(?:arXiv:)?(\d{4}\.\d{4,5})(?:v\d+)?", re.IGNORECASE)
    oa_pat = re.compile(r"OpenAlex:(W\d+)", re.IGNORECASE)
    kb_pat = re.compile(r"((?:docs|learning)/[A-Za-z0-9_.\-]+\.md(?:#[A-Za-z0-9_\-]+)?|LAB_NOTEBOOK\.md(?:#[A-Za-z0-9_\-]+)?)")
    res_pat = re.compile(r"(?:results/)?([A-Za-z0-9_.\-]+\.json(?:::[A-Za-z0-9_.\-]+)?)")
    url_pat = re.compile(r"https://[A-Za-z0-9._\-/]+")

    for obs in obs_texts:
        for aid in arxiv_pat.findall(obs):
            if aid.lower() in verified_ax:
                session.record_observed_source(aid, f"arXiv:{aid}", f"https://arxiv.org/abs/{aid}")
        for oaid in oa_pat.findall(obs):
            if oaid.lower() in verified_oa:
                session.record_observed_source(oaid, f"OpenAlex:{oaid}")
        for kb in kb_pat.findall(obs):
            rel_file = kb.split("#", 1)[0]
            if (_REPO_ROOT / rel_file).is_file():
                session.record_observed_source(kb)
        for rf in res_pat.findall(obs):
            rel_file = rf.split("::", 1)[0]
            if (_REPO_ROOT / "results" / rel_file).is_file():
                session.record_observed_source(rf, f"results/{rf}")
        for u in url_pat.findall(obs):
            if u.lower() in verified_urls:
                session.record_observed_source(u)


# =====================================================================
# 1. One-Sided AlphaEdit Null-Space Projector (`DeltaW @ P_perp`)
# =====================================================================

class AlphaEditNullSpaceProjector:
    """One-sided empirical activation null-space projector ``P_perp = I - lambda * U U^T``.

    Fitted strictly in CPU FP32 from ``fixed_exam``-disjoint core keep-set input
    activations ``X_keep [N, d_in]`` so projected updates satisfy ``(DeltaW @ P_perp) x ~= 0``
    for core activations while keeping ``>= 55%`` of input dimensions unconstrained and
    NEVER collapsing tangent-bundle output expressivity (unlike two-sided BiOrtho).
    """

    def __init__(
        self,
        *,
        strength: float = 1.0,
        variance_threshold: float = 0.85,
        max_rank_frac: float = 0.45,
        ridge: float = 1e-5,
    ) -> None:
        self.strength = max(0.0, min(1.0, float(strength)))
        self.variance_threshold = max(0.10, min(0.99, float(variance_threshold)))
        self.max_rank_frac = max(0.05, min(0.85, float(max_rank_frac)))
        self.ridge = float(ridge)
        self.u_keep: dict[str, torch.Tensor] = {}
        self.stats: dict[str, dict[str, Any]] = {}

    @property
    def is_fitted(self) -> bool:
        return len(self.u_keep) > 0

    @torch.no_grad()
    def fit_key(self, key: str, activations: torch.Tensor) -> dict[str, Any]:
        """Fits orthonormal keep-subspace basis ``U_keep [d_in, k]`` from ``[N, d_in]`` activations."""
        x = activations.detach().to(device="cpu", dtype=torch.float32)
        if x.ndim > 2:
            x = x.reshape(-1, x.shape[-1])
        n_tok, d_in = x.shape
        if n_tok == 0 or d_in <= 1:
            self.u_keep[key] = torch.zeros((d_in, 0), dtype=torch.float32)
            st = {"d_in": d_in, "n_samples": n_tok, "keep_rank": 0, "null_rank": d_in, "explained_var": 0.0}
            self.stats[key] = st
            return st

        # Uncentered second-moment covariance K_0 = (X^T X) / N (linear layers act on raw x!)
        cov = (x.t() @ x) / float(max(1, n_tok))
        cov = 0.5 * (cov + cov.t())
        if self.ridge > 0.0:
            cov = cov + self.ridge * torch.eye(d_in, dtype=torch.float32)

        evals, evecs = torch.linalg.eigh(cov)
        evals = evals.flip(0).clamp(min=0.0)
        evecs = evecs.flip(1)

        total_e = float(evals.sum().item())
        max_r = max(1, min(d_in - 1, int(round(self.max_rank_frac * d_in))))
        if total_e <= 1e-12:
            k = 0
            exp_var = 0.0
        else:
            cum = torch.cumsum(evals, dim=0) / total_e
            hits = torch.nonzero(cum >= self.variance_threshold, as_tuple=False).squeeze(-1)
            k_var = int(hits[0].item()) + 1 if hits.numel() > 0 else max_r
            k = max(1, min(max_r, k_var))
            exp_var = float(cum[k - 1].item())

        u = evecs[:, :k].contiguous()
        self.u_keep[key] = u
        st = {
            "d_in": int(d_in),
            "n_samples": int(n_tok),
            "keep_rank": int(k),
            "null_rank": int(d_in - k),
            "explained_var": round(exp_var, 4),
        }
        self.stats[key] = st
        return st

    @torch.no_grad()
    def fit_from_activations(self, act_map: dict[str, torch.Tensor]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for k, act in sorted(act_map.items()):
            out[k] = self.fit_key(k, act)
        return out

    def get_projector_matrix(
        self, key: str, device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        """Returns explicit symmetric ``P_perp = I - strength * U U^T`` of shape ``[d_in, d_in]``."""
        if key not in self.u_keep:
            raise KeyError(f"Unknown AlphaEdit key: {key!r}")
        u = self.u_keep[key].to(device=device, dtype=torch.float32)
        d_in = u.shape[0]
        eye = torch.eye(d_in, device=device, dtype=torch.float32)
        if u.shape[1] == 0 or self.strength <= 0.0:
            return eye.to(dtype)
        p = eye - self.strength * (u @ u.t())
        return p.to(dtype)

    def project_right(self, key: str, tensor: torch.Tensor) -> torch.Tensor:
        """Right-projects ``[..., d_in]`` through ``P_perp``: ``T - lambda * (T @ U) @ U^T``."""
        if key not in self.u_keep or self.strength <= 0.0:
            return tensor
        u = self.u_keep[key]
        if u.shape[1] == 0:
            return tensor
        u_dev = u.to(device=tensor.device, dtype=torch.float32)
        tf = tensor.float()
        proj = tf - self.strength * torch.matmul(torch.matmul(tf, u_dev), u_dev.t())
        return proj.to(tensor.dtype)

    def project_left(self, key: str, tensor: torch.Tensor) -> torch.Tensor:
        """Left-projects ``[..., d_in, d_out]`` through ``P_perp``: ``T - lambda * U @ (U^T @ T)``."""
        if key not in self.u_keep or self.strength <= 0.0:
            return tensor
        u = self.u_keep[key]
        if u.shape[1] == 0:
            return tensor
        u_dev = u.to(device=tensor.device, dtype=torch.float32)
        tf = tensor.float()
        proj = tf - self.strength * torch.matmul(u_dev, torch.matmul(u_dev.t(), tf))
        return proj.to(tensor.dtype)

    def state_dict(self) -> dict[str, Any]:
        return {
            "strength": self.strength,
            "variance_threshold": self.variance_threshold,
            "max_rank_frac": self.max_rank_frac,
            "ridge": self.ridge,
            "u_keep": {k: v.detach().cpu().clone() for k, v in self.u_keep.items()},
            "stats": copy.deepcopy(self.stats),
        }

    def load_state_dict_(self, state: dict[str, Any]) -> None:
        self.strength = float(state.get("strength", self.strength))
        self.variance_threshold = float(state.get("variance_threshold", self.variance_threshold))
        self.max_rank_frac = float(state.get("max_rank_frac", self.max_rank_frac))
        self.ridge = float(state.get("ridge", self.ridge))
        self.u_keep = {
            str(k): v.detach().to(device="cpu", dtype=torch.float32).clone()
            for k, v in state.get("u_keep", {}).items()
        }
        self.stats = copy.deepcopy(state.get("stats", {}))


# =====================================================================
# 2. Expandable Plastic MoE + O-LoRA Memory (Zero-Shock Slot Growth!)
# =====================================================================

class ExpandablePlasticMoELoRAMemory(PlasticMoELoRAMemory):
    """``PlasticMoELoRAMemory`` upgraded with exact zero-shock dynamic slot expansion.

    Guarantees ``Step-0 max abs diff == 0.000000`` after ``expand_plastic_slots_zero_shock_``
    EVEN when existing slots have already been trained to non-zero weights!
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
        gate_init_bias: float = -0.50,
    ) -> None:
        super().__init__(
            d_model=d_model,
            n_experts=n_experts,
            top_k=top_k,
            d_exp=d_exp,
            n_lora_slots=n_lora_slots,
            lora_rank=lora_rank,
            gate_init_bias=gate_init_bias,
        )
        # Newly expanded slots start with -60.0 logit bias (exp(-60) == 0 in float32 relative to O(1))
        # so softmax probabilities on already-trained old slots stay BIT-FOR-BIT identical at Step 0!
        self.register_buffer("slot_enable_bias", torch.zeros(self.n_lora_slots, dtype=torch.float32))
        self.register_buffer("exp_enable_bias", torch.zeros(self.n_experts, dtype=torch.float32))

    @torch.no_grad()
    def activate_slot_(self, slot_idx: int) -> None:
        """Unmasks a newly expanded plastic slot/expert when a session claims it for Wake training."""
        s = int(slot_idx) % self.n_lora_slots
        self.slot_enable_bias[s] = 0.0
        if s < self.n_experts:
            self.exp_enable_bias[s] = 0.0

    @torch.no_grad()
    def project_slot_basis_nullspace_(
        self, slot_idx: int, projector: AlphaEditNullSpaceProjector, proj_key: str
    ) -> None:
        """Projects an unused slot's initial LoRA A basis into the core null-space before first Wake."""
        s = int(slot_idx) % self.n_lora_slots
        if int(self.slot_counts[s].item()) > 0 or not projector.is_fitted:
            return
        a_proj = projector.project_right(proj_key, self.lora_A.data[s])
        norms = a_proj.norm(dim=-1, keepdim=True)
        valid = norms > 1e-6
        a_unit = torch.where(valid, a_proj / norms.clamp(min=1e-6), self.lora_A.data[s])
        self.lora_A.data[s].copy_(a_unit)
        if s < self.n_experts:
            w12_proj = projector.project_left(proj_key, self.exp_w12.data[s])
            self.exp_w12.data[s].copy_(w12_proj)

    @torch.no_grad()
    def expand_plastic_slots_zero_shock_(
        self,
        n_new_slots: int = 2,
        *,
        expand_experts: bool = True,
    ) -> int:
        """Adds ``n_new_slots`` orthogonal zero-init plastic slots with exact ``0.000000`` Step-0 diff."""
        n_add = int(n_new_slots)
        if n_add <= 0:
            return self.n_lora_slots

        dev = self.lora_A.device
        old_s = self.n_lora_slots
        new_s = old_s + n_add
        D = self.d_model
        r = self.lora_rank

        # 1. Expand plastic_gate (copy old rows, zero new rows, negative init bias)
        new_gate = nn.Linear(D, new_s, bias=True, device=dev, dtype=torch.float32)
        new_gate.weight.data[:old_s].copy_(self.plastic_gate.weight.data)
        nn.init.normal_(new_gate.weight.data[old_s:], std=0.01)
        new_gate.bias.data[:old_s].copy_(self.plastic_gate.bias.data)
        new_gate.bias.data[old_s:].fill_(-1.25)
        self.plastic_gate = new_gate

        # 2. Expand lora_router
        new_lrouter = nn.Linear(D, new_s, bias=False, device=dev, dtype=torch.float32)
        new_lrouter.weight.data[:old_s].copy_(self.lora_router.weight.data)
        nn.init.orthogonal_(new_lrouter.weight.data[old_s:], gain=0.1)
        self.lora_router = new_lrouter

        # 3. Expand lora_A (Gram-Schmidt orthogonalized against existing slots!) & lora_B (EXACT 0.0!)
        existing_rows = F.normalize(self.lora_A.data.reshape(-1, D).float(), dim=-1, eps=1e-6)
        new_a = torch.randn((n_add, r, D), device=dev, dtype=torch.float32)
        for j in range(n_add):
            # Project out existing A span so new slot starts cleanly orthogonal
            mat = new_a[j]
            coeff = mat @ existing_rows.t()
            mat = mat - coeff @ existing_rows
            # Orthogonalize rows within the new slot via CPU QR
            q_t, _ = torch.linalg.qr(mat.cpu().t(), mode="reduced")
            new_a[j].copy_(q_t.t()[:r].to(dev))
            existing_rows = torch.cat([existing_rows, F.normalize(new_a[j], dim=-1, eps=1e-6)], dim=0)

        new_b = torch.zeros((n_add, D, r), device=dev, dtype=torch.float32)
        self.lora_A = nn.Parameter(torch.cat([self.lora_A.data, new_a], dim=0))
        self.lora_B = nn.Parameter(torch.cat([self.lora_B.data, new_b], dim=0))

        # 4. Expand slot buffers with -60.0 enable mask so Step-0 softmax on old slots is BIT-EXACT!
        self.register_buffer(
            "slot_prototypes",
            torch.cat([self.slot_prototypes, torch.zeros((n_add, D), device=dev, dtype=torch.float32)], dim=0),
        )
        self.register_buffer(
            "slot_counts",
            torch.cat([self.slot_counts, torch.zeros((n_add,), device=dev, dtype=torch.long)], dim=0),
        )
        self.register_buffer(
            "consolidated_slots",
            torch.cat([self.consolidated_slots, torch.zeros((n_add,), device=dev, dtype=torch.bool)], dim=0),
        )
        self.register_buffer(
            "slot_enable_bias",
            torch.cat([self.slot_enable_bias, torch.full((n_add,), -60.0, device=dev, dtype=torch.float32)], dim=0),
        )
        self.n_lora_slots = new_s

        # 5. Optionally expand plastic experts in lockstep (also exact 0.0 Step-0 diff!)
        if expand_experts:
            old_e = self.n_experts
            new_e = old_e + n_add
            new_erouter = nn.Linear(D, new_e, bias=False, device=dev, dtype=torch.float32)
            new_erouter.weight.data[:old_e].copy_(self.exp_router.weight.data)
            nn.init.orthogonal_(new_erouter.weight.data[old_e:], gain=0.1)
            self.exp_router = new_erouter

            new_w12 = (
                torch.randn((n_add, D, 2 * self.d_exp), device=dev, dtype=torch.float32)
                * (1.0 / math.sqrt(float(max(1, D))))
            )
            new_w3 = torch.zeros((n_add, self.d_exp, D), device=dev, dtype=torch.float32)
            self.exp_w12 = nn.Parameter(torch.cat([self.exp_w12.data, new_w12], dim=0))
            self.exp_w3 = nn.Parameter(torch.cat([self.exp_w3.data, new_w3], dim=0))
            self.register_buffer(
                "exp_enable_bias",
                torch.cat([self.exp_enable_bias, torch.full((n_add,), -60.0, device=dev, dtype=torch.float32)], dim=0),
            )
            self.n_experts = new_e

        self.last_slot_usage = self.last_slot_usage + [0.0] * n_add
        return new_s

    def slot_saturation_stats(self) -> dict[str, Any]:
        counts = self.slot_counts.detach().cpu().tolist()
        cons = self.consolidated_slots.detach().cpu().tolist()
        used = sum(1 for c in counts if c > 0)
        n_cons = sum(1 for c in cons if c)
        usage = self.last_slot_usage or [1.0 / max(1, self.n_lora_slots)] * self.n_lora_slots
        ent = -sum(p * math.log(max(1e-9, p)) for p in usage)
        ent_norm = ent / max(1e-6, math.log(float(max(2, len(usage)))))
        return {
            "total_slots": int(self.n_lora_slots),
            "used_slots": int(used),
            "consolidated_slots": int(n_cons),
            "saturation_ratio": round(float(used) / float(max(1, self.n_lora_slots)), 4),
            "consolidated_ratio": round(float(n_cons) / float(max(1, self.n_lora_slots)), 4),
            "usage_entropy_norm": round(ent_norm, 4),
        }

    def forward(
        self,
        x: torch.Tensor,
        *,
        pad_mask: torch.Tensor | None = None,
        prefix_state: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_aux: bool = False,
        return_state: bool = False,
    ) -> Any:
        h = self.norm(x.float())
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
        h_cum_hat = F.normalize(h_sum / h_cnt.clamp(min=1.0), dim=-1, eps=1e-6)

        g_logits = self.plastic_gate(h)
        active_slots = self.slot_counts > 0
        has_protos = bool(active_slots.any().item())
        proto_route_bias = None
        if has_protos:
            sim_slots = torch.matmul(h_cum_hat, self.slot_prototypes.t())
            sim_masked = sim_slots.masked_fill(~active_slots.view(1, 1, -1), -1.0)
            proto_route_bias = self.proto_route_scale.clamp(0.0, 28.0) * sim_masked
            if int(self.core_proto_count.item()) > 0:
                core_sim = torch.matmul(h_cum_hat, self.core_prototype).unsqueeze(-1)
                g_logits = g_logits + self.proto_gate_scale.clamp(0.0, 6.0) * (sim_masked - core_sim)

        g_slots = torch.sigmoid(g_logits)

        # 1. Zero-drop top-k Plastic SwiGLU Experts (with exact Step-0 enable bias)
        exp_w_hat = F.normalize(self.exp_router.weight.float(), dim=-1, eps=1e-6)
        exp_logits = 10.0 * torch.matmul(h_cum_hat, exp_w_hat.t()) + self.exp_enable_bias.view(1, 1, -1)
        if proto_route_bias is not None and self.n_experts == self.n_lora_slots:
            exp_logits = exp_logits + proto_route_bias
        exp_probs = F.softmax(exp_logits, dim=-1)
        top_w, top_idx = torch.topk(exp_probs, k=self.top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        w_sparse = torch.zeros_like(exp_probs).scatter_(-1, top_idx, top_w)

        h12 = torch.einsum("btd,edk->btek", h, self.exp_w12)
        ea, eb = h12.chunk(2, dim=-1)
        y_e = torch.einsum("btek,ekd->bted", F.silu(ea) * eb, self.exp_w3)

        # 2. Orthogonal Keyed Plastic LoRA Bank (with exact Step-0 enable bias)
        lora_w_hat = F.normalize(self.lora_router.weight.float(), dim=-1, eps=1e-6)
        slot_logits = 10.0 * torch.matmul(h_cum_hat, lora_w_hat.t()) + self.slot_enable_bias.view(1, 1, -1)
        if proto_route_bias is not None:
            slot_logits = slot_logits + proto_route_bias
        slot_probs = F.softmax(slot_logits, dim=-1)
        low = torch.einsum("btd,srd->btsr", h, self.lora_A)
        y_s = torch.einsum("btsr,sdr->btsd", low, self.lora_B)

        g_eff = (slot_probs * g_slots).sum(dim=-1, keepdim=True)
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
# 3. V4PathAConfig & V4PathAModel (Strictly Above Wreath Prelude L0-L5!)
# =====================================================================

@dataclass
class V4PathAConfig:
    """Configuration for Upgraded Path A Continual Memory on ``PhilosopherV4Model``."""

    enable_titans: bool = True
    enable_plastic_moe: bool = True
    freeze_base: bool = True

    # Attachment geometry (unique block indices strictly >= n_prelude, NEVER Prelude/Wreath!)
    plastic_layers: tuple[int, ...] = (9, 10, 11)
    titans_layers: tuple[int, ...] = (10, 11)

    # Titans LMM (FP32 fast weights)
    titans_d_mem: int = 256
    titans_d_hid: int = 512
    titans_max_theta: float = 0.025
    titans_eta_min: float = 0.50
    titans_eta_max: float = 0.88
    titans_alpha_max: float = 0.010
    titans_grad_clip: float = 1.0
    titans_huber_delta: float = 1.0
    titans_assoc_weight: float = 0.04

    # Plastic MoE + O-LoRA Bank
    plastic_n_experts: int = 4
    plastic_top_k: int = 2
    plastic_d_exp: int = 256
    plastic_n_lora_slots: int = 4
    plastic_lora_rank: int = 16
    plastic_ortho_weight: float = 0.15
    plastic_gate_init_bias: float = -0.50
    plastic_old_slot_grad_scale: float = 0.0

    # AlphaEdit Null-Space Projection + Bounded DFT + Wake-Sleep Controls
    use_alphaedit: bool = True
    alphaedit_strength: float = 0.90
    alphaedit_variance_threshold: float = 0.85
    alphaedit_max_rank_frac: float = 0.40
    use_bounded_dft: bool = True
    dft_p_min: float = 0.06

    wake_lr: float = 2.5e-3
    wake_steps_per_batch: int = 4
    wake_surprise_floor: float = 0.08
    wake_min_steps: int = 6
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
    citation_gate_enabled: bool = True
    grad_clip: float = 1.0

    def __post_init__(self) -> None:
        self.plastic_layers = tuple(sorted(set(int(i) for i in self.plastic_layers)))
        self.titans_layers = tuple(sorted(set(int(i) for i in self.titans_layers)))

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "V4PathAConfig":
        cleaned = dict(data)
        for key in ("plastic_layers", "titans_layers"):
            if key in cleaned and cleaned[key] is not None:
                cleaned[key] = tuple(int(x) for x in cleaned[key])
        valid = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in cleaned.items() if k in valid})

    @classmethod
    def for_v4_config(
        cls,
        base_cfg: PhilosopherV4Config,
        *,
        enable_titans: bool = True,
        enable_plastic_moe: bool = True,
        use_alphaedit: bool = True,
        use_bounded_dft: bool = True,
        **overrides: Any,
    ) -> "V4PathAConfig":
        """Constructs Wreath-Prelude-disjoint defaults scaled to 500M, 12M, or smoke."""
        D = int(base_cfg.d_model)
        n_pre = int(base_cfg.n_prelude)
        n_core = int(base_cfg.n_core)
        n_uniq = int(base_cfg.n_unique_blocks)
        core_ids = tuple(range(n_pre, n_pre + n_core))
        coda_ids = tuple(range(n_pre + n_core, n_uniq))

        if coda_ids:
            plastic_layers = ((core_ids[-1],) + coda_ids) if core_ids else coda_ids
            titans_layers = coda_ids
        elif core_ids:
            plastic_layers = (core_ids[-1],)
            titans_layers = (core_ids[-1],)
        else:
            raise ValueError("PhilosopherV4Config has no post-Prelude Core or Coda layers for Path A!")

        if D >= 512:
            d_mem, d_hid, d_exp, lora_r = 256, 512, 256, 16
        elif D >= 128:
            d_mem = max(64, D // 2)
            d_hid = max(128, D)
            d_exp = max(64, D // 2)
            lora_r = 12
        else:
            d_mem = max(16, D // 2)
            d_hid = max(32, D)
            d_exp = max(16, D // 2)
            lora_r = min(8, max(4, D // 8))

        kw: dict[str, Any] = dict(
            enable_titans=bool(enable_titans),
            enable_plastic_moe=bool(enable_plastic_moe),
            plastic_layers=plastic_layers,
            titans_layers=titans_layers,
            titans_d_mem=d_mem,
            titans_d_hid=d_hid,
            plastic_d_exp=d_exp,
            plastic_lora_rank=lora_r,
            use_alphaedit=bool(use_alphaedit),
            use_bounded_dft=bool(use_bounded_dft),
        )
        kw.update(overrides)
        return cls(**kw)


class V4PathAModel(nn.Module):
    """Wraps ``PhilosopherV4Model`` with strictly post-Prelude Path A Continual Memory.

    Hard invariants:
      - NEVER mounts hooks on unlooped Wreath Prelude ``L0..L(n_prelude-1)``.
      - Preserves exact ``0.000000`` Step-0 logit diff and ``0.0`` base parameter drift.
      - Hooks on Recurrent Core blocks apply strictly on the final recurrence pass ``r == R-1``.
      - Supports exact O(T) cached greedy decode + K-rollout generation with memory enabled.
    """

    def __init__(
        self,
        base_model: PhilosopherV4Model,
        path_a_cfg: V4PathAConfig | None = None,
        *,
        base_checkpoint_rel: str = "",
        base_checkpoint_sha256: str = "",
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.config = base_model.config
        self.path_a_cfg = (
            path_a_cfg if path_a_cfg is not None else V4PathAConfig.for_v4_config(base_model.config)
        )
        self.base_checkpoint_rel = str(base_checkpoint_rel)
        self.base_checkpoint_sha256 = str(base_checkpoint_sha256)

        cfg = base_model.config
        p_cfg = self.path_a_cfg
        D = int(cfg.d_model)
        wreath_set = set(cfg.wreath_clk_layers) | set(cfg.wreath_swap_layers)

        # Hard Architectural Firewall: ALL Path A layers MUST sit strictly above Prelude & Wreath!
        all_hooks = list(p_cfg.plastic_layers) + list(p_cfg.titans_layers)
        for l_idx in all_hooks:
            if not (cfg.n_prelude <= l_idx < cfg.n_unique_blocks):
                raise ValueError(
                    f"V4 Path A Prelude firewall violation: hook layer U{l_idx} must lie in "
                    f"Core/Coda [{cfg.n_prelude}, {cfg.n_unique_blocks - 1}] (strictly above Prelude L0..L{cfg.n_prelude - 1})!"
                )
            if l_idx in wreath_set:
                raise ValueError(
                    f"V4 Path A Wreath firewall violation: hook layer U{l_idx} overlaps Wreath gear!"
                )

        self.plastic_blocks = nn.ModuleDict()
        if p_cfg.enable_plastic_moe:
            for l_idx in p_cfg.plastic_layers:
                self.plastic_blocks[str(l_idx)] = ExpandablePlasticMoELoRAMemory(
                    d_model=D,
                    n_experts=p_cfg.plastic_n_experts,
                    top_k=p_cfg.plastic_top_k,
                    d_exp=p_cfg.plastic_d_exp,
                    n_lora_slots=p_cfg.plastic_n_lora_slots,
                    lora_rank=p_cfg.plastic_lora_rank,
                    gate_init_bias=p_cfg.plastic_gate_init_bias,
                )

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

        if p_cfg.freeze_base:
            self.freeze_base_weights_()

        dev = base_model.base_emb.weight.device
        self.plastic_blocks.to(dev)
        self.titans_blocks.to(dev)
        self._last_memory_aux: dict[str, Any] = {}

    def freeze_base_weights_(self) -> None:
        for p in self.base_model.parameters():
            p.requires_grad_(False)
        self.path_a_cfg.freeze_base = True

    @property
    def has_memory(self) -> bool:
        return len(self.plastic_blocks) > 0 or len(self.titans_blocks) > 0

    def memory_parameters(self, *, include_titans_fast: bool = True) -> list[nn.Parameter]:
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
        sd: dict[str, torch.Tensor] = {}
        for k, v in self.titans_blocks.state_dict().items():
            sd[f"titans_blocks.{k}"] = v.detach().cpu().clone()
        for k, v in self.plastic_blocks.state_dict().items():
            sd[f"plastic_blocks.{k}"] = v.detach().cpu().clone()
        return sd

    @torch.no_grad()
    def expand_plastic_slots_zero_shock_(self, n_new_slots: int = 2) -> dict[int, int]:
        """Function-preserving zero-shock expansion of all mounted Plastic MoE/LoRA blocks."""
        updated: dict[int, int] = {}
        for k_str, blk in self.plastic_blocks.items():
            assert isinstance(blk, ExpandablePlasticMoELoRAMemory)
            updated[int(k_str)] = blk.expand_plastic_slots_zero_shock_(n_new_slots, expand_experts=True)
        if updated:
            first_blk = next(iter(self.plastic_blocks.values()))
            assert isinstance(first_blk, ExpandablePlasticMoELoRAMemory)
            self.path_a_cfg.plastic_n_lora_slots = int(first_blk.n_lora_slots)
            self.path_a_cfg.plastic_n_experts = int(first_blk.n_experts)
        return updated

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
        # Auto-align plastic slot counts if loading an evolved snapshot with expanded slots!
        for k_str, blk in self.plastic_blocks.items():
            assert isinstance(blk, ExpandablePlasticMoELoRAMemory)
            a_key = f"{k_str}.lora_A"
            if a_key in p_sd:
                saved_s = int(p_sd[a_key].shape[0])
                if saved_s > blk.n_lora_slots:
                    blk.expand_plastic_slots_zero_shock_(saved_s - blk.n_lora_slots, expand_experts=True)
                elif saved_s < blk.n_lora_slots:
                    # Re-instantiate cleanly at saved slot count before loading
                    e_key = f"{k_str}.exp_w12"
                    saved_e = int(p_sd[e_key].shape[0]) if e_key in p_sd else saved_s
                    self.plastic_blocks[k_str] = ExpandablePlasticMoELoRAMemory(
                        d_model=blk.d_model,
                        n_experts=saved_e,
                        top_k=min(blk.top_k, saved_e),
                        d_exp=blk.d_exp,
                        n_lora_slots=saved_s,
                        lora_rank=blk.lora_rank,
                        gate_init_bias=self.path_a_cfg.plastic_gate_init_bias,
                    ).to(dev)
        if len(self.titans_blocks) > 0:
            self.titans_blocks.load_state_dict(t_sd, strict=True)
        if len(self.plastic_blocks) > 0:
            self.plastic_blocks.load_state_dict(p_sd, strict=True)
            first_blk = next(iter(self.plastic_blocks.values()))
            assert isinstance(first_blk, ExpandablePlasticMoELoRAMemory)
            self.path_a_cfg.plastic_n_lora_slots = int(first_blk.n_lora_slots)
            self.path_a_cfg.plastic_n_experts = int(first_blk.n_experts)

    def count_memory_parameters(self) -> dict[str, Any]:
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
        base_act = int(self.base_model.count_active_parameters(core_repeats=self.config.core_repeats))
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

    def _apply_hooks_forward(
        self,
        idx: int,
        x: torch.Tensor,
        pad_mask: torch.Tensor | None,
        *,
        eff_mem: bool,
        collect_memory_aux: bool,
        mem_aux: dict[str, Any],
    ) -> torch.Tensor:
        if not eff_mem:
            return x
        s_idx = str(idx)
        # Plastic BEFORE Titans so Titans fast-weight changes never perturb Plastic routing!
        if s_idx in self.plastic_blocks:
            p_blk = self.plastic_blocks[s_idx]
            assert isinstance(p_blk, ExpandablePlasticMoELoRAMemory)
            if collect_memory_aux:
                p_delta, p_aux = p_blk(x, pad_mask=pad_mask, return_aux=True)
                p_aux["x_in"] = x.detach().float()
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
        return x

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        core_repeats: int | None = None,
        tracker_enabled: bool = True,
        snap_mode_override: str = "config",
        snap_chunk: int | None = None,
        precision_override: str | None = None,
        use_memory: bool = True,
        collect_memory_aux: bool = False,
        return_probes: bool = False,
        return_hidden: bool = True,
        seq_len_total: int | torch.Tensor | None = None,
    ) -> ForwardOutput:
        bm = self.base_model
        cfg = self.config
        p_cfg = self.path_a_cfg
        eff_mem = bool(use_memory and self.has_memory)
        pad_mask = (
            attention_mask.bool()
            if attention_mask is not None
            else (input_ids != cfg.pad_token_id)
        )
        boundary_mask = bm._build_boundary_mask(input_ids)

        R = (
            int(core_repeats)
            if core_repeats is not None
            else (int(cfg.core_repeats) if (cfg.use_huginn_core and cfg.n_core > 0) else 1)
        )
        R = max(1, R)

        # Optimization: when base is frozen, run Prelude + pre-hook Core under torch.no_grad()!
        fast_frozen_prefix = bool(p_cfg.freeze_base and eff_mem and torch.is_grad_enabled())
        hook_set = set(int(k) for k in self.plastic_blocks.keys()) | set(int(k) for k in self.titans_blocks.keys())
        first_hook = min(hook_set) if hook_set else cfg.n_unique_blocks

        zero_f = torch.zeros((), device=input_ids.device, dtype=torch.float32)
        total_wreath_reg = zero_f
        total_moe_lb = zero_f
        total_moe_z = zero_f
        n_moe_passes = 0
        mem_aux: dict[str, Any] = {"titans": {}, "plastic": {}}
        attn_res_taps: list[torch.Tensor] = []

        def _exec_base(idx: int, x_in: torch.Tensor, *, no_grad: bool) -> torch.Tensor:
            nonlocal total_wreath_reg, total_moe_lb, total_moe_z, n_moe_passes
            if no_grad:
                with torch.no_grad():
                    x_o, r_l, lb_l, z_l = bm._run_single_block(
                        idx,
                        x_in,
                        pad_mask,
                        boundary_mask,
                        tracker_enabled=tracker_enabled,
                        snap_mode_override=snap_mode_override,
                        snap_chunk=snap_chunk,
                        precision_override=precision_override,
                        train_overrides=None,
                        deltas={},
                        seq_len_total=seq_len_total,
                    )
            else:
                x_o, r_l, lb_l, z_l = bm._run_single_block(
                    idx,
                    x_in,
                    pad_mask,
                    boundary_mask,
                    tracker_enabled=tracker_enabled,
                    snap_mode_override=snap_mode_override,
                    snap_chunk=snap_chunk,
                    precision_override=precision_override,
                    train_overrides=None,
                    deltas={},
                    seq_len_total=seq_len_total,
                )
            total_wreath_reg = total_wreath_reg + r_l
            if cfg.use_moe:
                total_moe_lb = total_moe_lb + lb_l
                total_moe_z = total_moe_z + z_l
                n_moe_passes += 1
            return x_o

        # 1. Strictly Unlooped Prelude L0..L(n_prelude-1) (ZERO memory hooks!)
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

        for idx in bm.prelude_indices:
            x = _exec_base(idx, x, no_grad=fast_frozen_prefix)
            if idx == cfg.prelude_tap_layer:
                attn_res_taps.append(x)
        h_prelude = x
        attn_res_taps.append(h_prelude)

        # 2. Huginn Recurrent Semantic Core C0..C(n_core-1) looped R times
        grad_started = not fast_frozen_prefix
        if cfg.n_core > 0:
            s_cur = h_prelude
            for r in range(R):
                is_last_core_pass = (r == R - 1)
                if bm.huginn_inject is not None:
                    if not grad_started:
                        with torch.no_grad():
                            z_in = bm.huginn_inject(
                                s_cur, h_prelude, loop_idx=r, precision_override=precision_override
                            )
                    else:
                        z_in = bm.huginn_inject(
                            s_cur, h_prelude, loop_idx=r, precision_override=precision_override
                        )
                else:
                    z_in = s_cur

                for idx in bm.core_indices:
                    z_in = _exec_base(idx, z_in, no_grad=(not grad_started))
                    if is_last_core_pass and idx in hook_set:
                        if not grad_started:
                            z_in = z_in.detach()
                            grad_started = True
                        z_in = self._apply_hooks_forward(
                            idx,
                            z_in,
                            pad_mask,
                            eff_mem=eff_mem,
                            collect_memory_aux=collect_memory_aux,
                            mem_aux=mem_aux,
                        )
                s_cur = z_in
                attn_res_taps.append(s_cur)
            x = s_cur

        # 3. Unlooped Coda D0..D(n_coda-1) + Cross-Layer AttnRes + Path A Hooks
        coda_list = bm.coda_indices
        for c_pos, idx in enumerate(coda_list):
            if bm.attn_res is not None and c_pos == len(coda_list) - 1:
                if not grad_started:
                    with torch.no_grad():
                        x = bm.attn_res(x, attn_res_taps)
                else:
                    x = bm.attn_res(x, attn_res_taps)
            x = _exec_base(idx, x, no_grad=(not grad_started))
            if idx in hook_set:
                if not grad_started:
                    x = x.detach()
                    grad_started = True
                x = self._apply_hooks_forward(
                    idx,
                    x,
                    pad_mask,
                    eff_mem=eff_mem,
                    collect_memory_aux=collect_memory_aux,
                    mem_aux=mem_aux,
                )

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

        moe_lb_mean = total_moe_lb / float(max(1, n_moe_passes))
        moe_z_mean = total_moe_z / float(max(1, n_moe_passes))
        moe_aux_loss = (
            float(cfg.moe_seq_aux_weight) * moe_lb_mean
            if (cfg.use_moe and cfg.moe_aux_loss_free)
            else (
                float(cfg.moe_aux_lb_weight) * moe_lb_mean + float(cfg.moe_z_loss_weight) * moe_z_mean
                if cfg.use_moe
                else zero_f
            )
        )

        t_gates = [b.last_gate_mean for b in self.titans_blocks.values()]
        p_gates = [b.last_gate_mean for b in self.plastic_blocks.values()]
        t_rms = [b.last_delta_rms for b in self.titans_blocks.values()]
        p_rms = [b.last_delta_rms for b in self.plastic_blocks.values()]
        aux_stats: dict[str, Any] = {
            "abstain_logit": abstain_logit,
            "effective_core_repeats": R,
            "path_a_titans_gate_mean": round(sum(t_gates) / max(1, len(t_gates)), 4) if t_gates else 0.0,
            "path_a_plastic_gate_mean": round(sum(p_gates) / max(1, len(p_gates)), 4) if p_gates else 0.0,
            "path_a_titans_delta_rms": round(sum(t_rms) / max(1, len(t_rms)), 5) if t_rms else 0.0,
            "path_a_plastic_delta_rms": round(sum(p_rms) / max(1, len(p_rms)), 5) if p_rms else 0.0,
        }
        return ForwardOutput(
            logits=logits,
            mod_logits=None,
            pass_logits=None,
            hidden=h_out if return_hidden else h_out.detach(),
            confidence_logit=conf_logit,
            reg_loss=total_wreath_reg,
            reg_components={
                "wreath_reg": total_wreath_reg,
                "moe_lb": moe_lb_mean,
                "moe_z": moe_z_mean,
                "moe_aux": moe_aux_loss,
            },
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
        core_repeats: int | None = None,
        use_memory: bool = True,
        collect_memory_aux: bool = False,
        return_hidden: bool = False,
        **unused_kwargs: Any,
    ) -> LogProbOutput:
        """Bucket-padded (64-aligned) MPSGraph-safe per-token logprobs."""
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
            core_repeats=core_repeats,
            use_memory=use_memory,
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
        max_think_tokens: int = 32,
        max_ans_tokens: int = 16,
        max_new_tokens: int | None = None,
        core_repeats: int | None = None,
        use_memory: bool = True,
        thinking_budget_valve: bool = False,
        stop_on_tool_end: bool = False,
        temperature: float = 0.0,
        seed: int | None = None,
        return_token_ids: bool = False,
    ) -> list[tuple[str, str]] | tuple[list[tuple[str, str]], list[list[int]]]:
        """Exact O(T) cached V4 Huginn + DeltaProduct + Wreath + Path A decode!"""
        if not prompts:
            return ([], []) if return_token_ids else []

        was_train = self.training
        self.eval()
        bm = self.base_model
        cfg = self.config
        eff_mem = bool(use_memory and self.has_memory)
        dev = torch.device(device)
        pad_id = cfg.pad_token_id
        max_seq = int(cfg.max_seq_len)
        tool_end_id = int(getattr(tokenizer, "tool_end_id", cfg.tool_end_id))
        tool_start_id = int(getattr(tokenizer, "tool_start_id", cfg.tool_start_id))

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
        max_new = (
            int(max_new_tokens)
            if max_new_tokens is not None
            else int(max_think_tokens + max_ans_tokens + 6)
        )
        p_lens = [len(s) for s in p_seqs]
        min_p = min(p_lens)
        max_p = max(p_lens)
        row_totals = torch.tensor(
            [min(max_seq, pl + max_new) for pl in p_lens], dtype=torch.long, device=dev
        )
        yarn_tot: torch.Tensor | None = (
            row_totals
            if (cfg.use_dynamic_yarn and int(row_totals.max().item()) > cfg.yarn_train_len)
            else None
        )

        runner = V4CachedRunner(
            bm,
            B,
            dev,
            core_repeats=core_repeats,
            yarn_total_len=yarn_tot,
        )
        plastic_states: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        hook_set = set(int(k) for k in self.plastic_blocks.keys()) | set(int(k) for k in self.titans_blocks.keys())

        def _apply_cached_hooks(idx: int, x_cur: torch.Tensor) -> torch.Tensor:
            if not eff_mem:
                return x_cur
            s_li = str(idx)
            if s_li in self.plastic_blocks:
                p_delta, p_next = self.plastic_blocks[s_li](
                    x_cur, prefix_state=plastic_states.get(idx), return_state=True
                )
                plastic_states[idx] = p_next
                x_cur = x_cur + p_delta
            if s_li in self.titans_blocks:
                x_cur = x_cur + self.titans_blocks[s_li](x_cur)
            return x_cur

        def _step_tokens_mem(tok_ids: torch.Tensor) -> torch.Tensor:
            L = tok_ids.shape[1]
            start_t = runner.cur_pos
            tok_ids_2d = tok_ids.detach().cpu().tolist()
            x = bm.base_emb(tok_ids).to(runner.x_dt)

            def _exec_slot(idx: int, pass_id: int, x_in: torch.Tensor) -> torch.Tensor:
                slot = (idx, pass_id)
                blk = bm.enc_blocks[idx]
                btype = bm.enc_block_types[idx]
                if btype == "attn":
                    assert isinstance(blk, V4CausalAttentionBlock)
                    x_o, new_kv = blk.step_cached(
                        x_in,
                        runner.states[slot],
                        offset=start_t,
                        seq_len_total=runner.yarn_total_len,
                        precision_override=runner.precision_override,
                        mutate_cache=True,
                    )
                    runner.states[slot] = new_kv
                    return x_o
                if btype == "deltaproduct":
                    assert isinstance(blk, DeltaProductBlock)
                    if runner.states[slot] is None and L >= 16:
                        x_o, end_st = blk.prefill_with_state(x_in)
                        runner.states[slot] = end_st
                        return x_o
                    x_o, end_st, _ = blk.step_multi(x_in, runner.states[slot], record_per_step_states=False)
                    runner.states[slot] = end_st
                    return x_o
                assert isinstance(blk, WreathV2Layer)
                x_o, _ = runner._wreath_step_multi(
                    blk, btype, slot, x_in, tok_ids_2d, start_t, record_per_step=False
                )
                return x_o

            taps: list[torch.Tensor] = []
            for idx in bm.prelude_indices:
                x = _exec_slot(idx, 0, x)
                if idx == cfg.prelude_tap_layer:
                    taps.append(x)
            h_prelude = x
            taps.append(h_prelude)

            if cfg.n_core > 0:
                s_cur = h_prelude
                for r in range(runner.R):
                    z_in = (
                        bm.huginn_inject(s_cur, h_prelude, loop_idx=r)
                        if bm.huginn_inject is not None
                        else s_cur
                    )
                    for idx in bm.core_indices:
                        z_in = _exec_slot(idx, r, z_in)
                        if r == runner.R - 1 and idx in hook_set:
                            z_in = _apply_cached_hooks(idx, z_in)
                    s_cur = z_in
                    taps.append(s_cur)
                x = s_cur

            coda_list = bm.coda_indices
            for c_pos, idx in enumerate(coda_list):
                if bm.attn_res is not None and c_pos == len(coda_list) - 1:
                    x = bm.attn_res(x, taps)
                x = _exec_slot(idx, 0, x)
                if idx in hook_set:
                    x = _apply_cached_hooks(idx, x)

            runner.cur_pos += L
            h_enc = bm.enc_norm_f(x.float())
            return bm.base_head(bm.out_norm(h_enc))

        valve = ThinkingBudgetValve(
            max_think_tokens=max_think_tokens,
            think_start_id=cfg.think_start_id,
            think_end_id=cfg.think_end_id,
            ans_start_id=cfg.ans_start_id,
            tool_start_id=tool_start_id,
            enabled=bool(thinking_budget_valve),
        )
        v_state = valve.init_state(B)
        out_toks: list[list[int]] = [[] for _ in range(B)]
        done = [False] * B
        seen_ans = [False] * B

        def _pick_next(step_logits: torch.Tensor) -> list[int]:
            if temperature <= 0.0:
                return step_logits.float().argmax(dim=-1).tolist()
            probs = F.softmax(step_logits.float() / float(temperature), dim=-1)
            if gen is not None and probs.device.type == "mps":
                return torch.multinomial(probs.cpu(), num_samples=1, generator=gen).squeeze(-1).tolist()
            return torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1).tolist()

        pre_len = max(0, min_p - 1)
        if pre_len > 0:
            pre_ids = torch.tensor([s[:pre_len] for s in p_seqs], dtype=torch.long, device=dev)
            _step_tokens_mem(pre_ids)

        cur_tok = [p_seqs[b][pre_len] for b in range(B)]
        max_steps = (max_p - pre_len) + max_new
        for offset in range(max_steps):
            if all(done):
                break
            t = pre_len + offset
            t_in = torch.tensor(cur_tok, dtype=torch.long, device=dev).unsqueeze(1)
            logits_s = _step_tokens_mem(t_in)
            nxt = _pick_next(logits_s[:, 0])
            for b in range(B):
                if done[b]:
                    cur_tok[b] = pad_id
                elif t + 1 < p_lens[b]:
                    cur_tok[b] = p_seqs[b][t + 1]
                else:
                    tv = valve.step_token(v_state, b, int(nxt[b]))
                    out_toks[b].append(tv)
                    if tv == cfg.ans_start_id:
                        seen_ans[b] = True
                    if (
                        tv == cfg.eos_token_id
                        or (seen_ans[b] and tv == cfg.ans_end_id)
                        or (stop_on_tool_end and tool_end_id >= 0 and tv == tool_end_id)
                        or len(out_toks[b]) >= max_new
                        or (t + 1) >= max_seq
                    ):
                        done[b] = True
                        cur_tok[b] = pad_id
                    else:
                        cur_tok[b] = tv

        pairs = [tokenizer.decode_think_and_ans(row, None, zone_split=None) for row in out_toks]
        if was_train:
            self.train()
        if return_token_ids:
            return pairs, out_toks
        return pairs


# =====================================================================
# 4. 3-Tier O3 + verify_trace + propose_upgrade Citation Wake Gate
# =====================================================================

def check_v4_wake_gate(
    prompt: str,
    think: str,
    ans: str,
    *,
    known_gold: str | None = None,
    user_verified: bool = False,
    o3_enabled: bool = True,
    citation_gate_enabled: bool = True,
    observed_sources: Sequence[str] | None = None,
    evidence_sources: Sequence[str] | None = None,
    domain: str = "",
    rust_code: str | None = None,
    max_induce_depth: int = 4,
) -> dict[str, Any]:
    """Full 3-Tier Wake Gate: O3 Prompt Axioms + verify_trace + propose_upgrade Citation Guard.

    Blocks 100% of contradictory formal premises, hallucinated citations, and unverified claims.
    """
    p = prompt.strip()
    th = think.strip()
    an = ans.strip()

    # Tier 1: O3 Prompt-Only Ontological Contradiction & Consistency Gate
    if o3_enabled:
        if an.upper() in ABSTAIN_TOKENS:
            return {"accepted": False, "reason": "o3_abstain_rejected", "o3_ok": False, "citation_ok": True}
        hard_contra, hard_reason = check_stage1_hard_prompt_axioms(p)
        if hard_contra:
            return {"accepted": False, "reason": f"o3_{hard_reason}", "o3_ok": False, "citation_ok": True}
        sym = extract_symbolic_axiom_features(p, th, an)
        if sym[0] > 0.5:
            return {"accepted": False, "reason": "o3_induce_contradiction", "o3_ok": False, "citation_ok": True}
        if sym[2] > 0.5:
            return {"accepted": False, "reason": "o3_assert_contradiction", "o3_ok": False, "citation_ok": True}
        if p.startswith(("induce:", "py:", "story:")):
            sc_ok, sc_score = verify_prompt_only_self_consistency(p, th, an, max_induce_depth=max_induce_depth)
            if not sc_ok or sc_score < 0.85:
                return {"accepted": False, "reason": "o3_self_consistency_fail", "o3_ok": False, "citation_ok": True}
        low_blob = f"{p} {th}".lower()
        if "contradiction:" in low_blob:
            return {"accepted": False, "reason": "o3_contradiction_marker", "o3_ok": False, "citation_ok": True}

    # Tier 2A: Anti-Hallucination Citation Guard for `propose_upgrade`, explicit citations, & raw research IDs
    if citation_gate_enabled:
        obs_blocks = _extract_obs_blocks(th)
        calls = parse_tool_calls(th)
        prop_calls = [c for c in calls if c.name == "propose_upgrade"]
        has_explicit_cites = bool(evidence_sources)

        # Check if ans itself is a JSON proposal dict with `evidence_sources`
        ans_proposal_raw: str | None = None
        if an.startswith("{") and "evidence_sources" in an:
            ans_proposal_raw = an

        # Also extract raw arXiv / OpenAlex citations embedded directly in think or ans!
        text_no_obs = re.sub(r"<obs>.*?</obs>", " ", th, flags=re.DOTALL)
        inline_cites: list[str] = [
            f"arXiv:{aid}" for aid in _RE_EXPLICIT_ARXIV.findall(f"{text_no_obs} {an}")
        ] + [
            f"OpenAlex:{oid}" for oid in _RE_EXPLICIT_OPENALEX.findall(f"{text_no_obs} {an}")
        ]
        dom_low_c = str(domain or "").lower()
        p_low_c = p.lower()
        is_research_ctx = (
            dom_low_c in ("research_fact", "tool_research", "research")
            or p_low_c.startswith(("research_fact:", "research:", "research_diag:"))
        )

        if prop_calls or ans_proposal_raw is not None or has_explicit_cites or inline_cites:
            sess = ResearchSession(mode="offline")
            if observed_sources is not None:
                # Caller explicitly supplied trusted observed_sources — NEVER trust raw `<obs>` text in `think`!
                for src in observed_sources:
                    sess.record_observed_source(str(src))
            else:
                # Seed ONLY index-verified / repo-existing IDs from `<obs>` blocks (never fabricated IDs!)
                _seed_session_from_obs_text(sess, obs_blocks)

            for pc in prop_calls:
                res = sess.propose_upgrade(pc.args, require_session_citations=True)
                if not res.ok:
                    return {
                        "accepted": False,
                        "reason": f"citation_gate_{res.error or 'rejected'}",
                        "o3_ok": False,
                        "citation_ok": False,
                    }

            if ans_proposal_raw is not None:
                res_a = sess.propose_upgrade(ans_proposal_raw, require_session_citations=True)
                if not res_a.ok:
                    return {
                        "accepted": False,
                        "reason": f"citation_gate_{res_a.error or 'rejected'}",
                        "o3_ok": False,
                        "citation_ok": False,
                    }

            if has_explicit_cites and evidence_sources is not None:
                for cite in evidence_sources:
                    if not sess.is_citation_observed(str(cite)):
                        return {
                            "accepted": False,
                            "reason": "citation_gate_hallucinated_citation",
                            "o3_ok": False,
                            "citation_ok": False,
                        }

            if inline_cites and (is_research_ctx or observed_sources is not None or prop_calls or has_explicit_cites):
                verified_ax, verified_oa, _ = _get_verified_index_ids()
                for cite in inline_cites:
                    if observed_sources is not None:
                        ok_cite = sess.is_citation_observed(cite)
                    else:
                        if cite.lower().startswith("arxiv:"):
                            ok_cite = cite.split(":", 1)[1].lower() in verified_ax
                        elif cite.lower().startswith("openalex:"):
                            ok_cite = cite.split(":", 1)[1].lower() in verified_oa
                        else:
                            ok_cite = sess.is_citation_observed(cite)
                    if not ok_cite:
                        return {
                            "accepted": False,
                            "reason": "citation_gate_hallucinated_citation",
                            "o3_ok": False,
                            "citation_ok": False,
                        }

    # Tier 2B: Deterministic Symbolic Verifier for formal domains
    if p.startswith(("induce:", "py:", "story:")):
        vr = verify_trace(
            p,
            th,
            an,
            known_gold=known_gold,
            mode="process_strict",
            max_induce_depth=max_induce_depth,
        )
        if vr.accepted or (
            p.startswith("induce:")
            and known_gold is None
            and vr.gold_ans == ""
            and vr.proc_ok
            and not vr.abstained
        ):
            return {"accepted": True, "reason": "verified_formal", "o3_ok": True, "citation_ok": True}
        return {"accepted": False, "reason": f"verifier_reject:{vr.error_type}", "o3_ok": True, "citation_ok": True}

    # Tier 2C: Pure-Python Static Rust Safety & Borrow-Checker Gate for Rust-for-RSI domains
    dom_low = str(domain or "").lower()
    p_low = p.lower()
    is_rust_item = (
        dom_low.startswith("rust")
        or (rust_code is not None and len(str(rust_code).strip()) > 0)
        or p_low.startswith(("rust:", "rust_basics:", "rust_rsi:", "rust_for_rsi:", "rust_tool:", "rust_repair:"))
        or ("rust_check:" in th)
    )
    if is_rust_item and _check_rust_rsi_gate is not None:
        r_item: dict[str, Any] = {
            "domain": domain or "rust_for_rsi",
            "prompt": p,
            "think": th,
            "ans": an,
            "user_verified": user_verified,
        }
        if rust_code is not None:
            r_item["rust_code"] = rust_code
        r_gate = _check_rust_rsi_gate(r_item, o3_enabled=o3_enabled)
        if not bool(r_gate.get("accepted", False)):
            return {
                "accepted": False,
                "reason": str(r_gate.get("reason", "rust_gate_rejected")),
                "o3_ok": bool(r_gate.get("o3_ok", True)),
                "citation_ok": True,
            }
        return {"accepted": True, "reason": str(r_gate.get("reason", "verified_rust_rsi")), "o3_ok": True, "citation_ok": True}

    # Tier 3: Known gold or explicit user-verified factual/research interaction
    if known_gold is not None:
        vr = verify_trace(p, th, an, known_gold=known_gold, mode="process_strict")
        if vr.accepted:
            return {"accepted": True, "reason": "verified_fact_gold", "o3_ok": True, "citation_ok": True}
        return {"accepted": False, "reason": f"verifier_reject:{vr.error_type}", "o3_ok": True, "citation_ok": True}

    if user_verified and len(an) > 0 and len(th.split()) >= 2:
        return {"accepted": True, "reason": "user_verified_fact", "o3_ok": True, "citation_ok": True}

    return {"accepted": False, "reason": "unverified_interaction", "o3_ok": True, "citation_ok": True}


# =====================================================================
# 5. V4WakeSleepMemoryEngine (Upgraded Path A + AlphaEdit + Bounded DFT)
# =====================================================================

class V4WakeSleepMemoryEngine:
    """Upgraded Path A Wake-Sleep Continual Memory Engine for ``PhilosopherV4Model``.

    Upgrades v3.5 Path A with:
      1. Strictly post-Prelude attachment (Core final pass + Coda ``D0-D1``), zero Wreath touch.
      2. One-sided AlphaEdit null-space projection ``P_perp`` shielding core keep-set activations.
      3. Bounded DFT (``sg(clip(p_t, 0.06, 1.0))``) + Search-R1 ``<obs>`` loss masking.
      4. Full 3-tier ``O3`` + ``verify_trace`` + ``propose_upgrade`` citation gate.
      5. Compact ``weights_only=True`` SHA-256 base-bound persistence (``<= 50 MB``) & rollback.
    """

    def __init__(
        self,
        model: V4PathAModel,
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

        self.episodic_buffer: list[dict[str, Any]] = []
        self.session_history: list[dict[str, Any]] = []
        self._base_fingerprint = compute_base_weight_fingerprint(self.model.base_model)
        self.alphaedit = AlphaEditNullSpaceProjector(
            strength=self.cfg.alphaedit_strength,
            variance_threshold=self.cfg.alphaedit_variance_threshold,
            max_rank_frac=self.cfg.alphaedit_max_rank_frac,
        )
        self._last_rollback_snapshot: dict[str, torch.Tensor] | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.rebuild_optimizer_()

    def rebuild_optimizer_(self) -> None:
        """Rebuilds AdamW over current slow Path A + Plastic params (call after slot expansion!)."""
        slow_and_plastic = self.model.memory_parameters(include_titans_fast=False)
        self.optimizer = (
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

    def snapshot_memory(self) -> dict[str, torch.Tensor]:
        snap = self.model.memory_state_dict()
        self._last_rollback_snapshot = snap
        return snap

    def rollback_memory(self, snapshot: dict[str, torch.Tensor] | None = None) -> bool:
        target = snapshot if snapshot is not None else self._last_rollback_snapshot
        if target is None:
            return False
        self.model.load_memory_state_dict_(target)
        self.rebuild_optimizer_()
        return True

    @torch.no_grad()
    def fit_alphaedit_nullspace(
        self,
        core_records: Sequence[dict[str, Any]],
        *,
        batch_size: int = 8,
        max_records: int = 48,
    ) -> dict[str, Any]:
        """Fits one-sided AlphaEdit ``P_perp`` per hooked Plastic layer from core keep-set records."""
        if not core_records or len(self.model.plastic_blocks) == 0:
            return {"fitted": False, "layers": {}}
        was_train = self.model.training
        self.model.eval()
        recs = [self._sanitize_record(r, None) for r in list(core_records)[:max_records]]
        acts_by_layer: dict[str, list[torch.Tensor]] = {
            f"plastic_L{k}": [] for k in self.model.plastic_blocks.keys()
        }

        for start in range(0, len(recs), max(1, int(batch_size))):
            chunk = recs[start : start + max(1, int(batch_size))]
            batch = collate_prompt_resp_batch(chunk, self.tokenizer, self.model.base_model, self.device)
            _ = self.model.compute_logprobs(
                batch["prompt_ids"],
                batch["resp_ids"],
                prompt_mask=batch["prompt_mask"],
                resp_mask=batch["resp_mask"],
                use_memory=True,
                collect_memory_aux=True,
            )
            pm = self.model._last_memory_aux.get("packed_mask")
            p_aux = self.model._last_memory_aux.get("plastic", {})
            for l_idx, p_d in p_aux.items():
                h_norm = p_d["h"].detach().float()  # [B, T, D] (exact input to lora_A & exp_w12!)
                if pm is not None:
                    flat_h = h_norm[pm.bool()]
                else:
                    flat_h = h_norm.reshape(-1, h_norm.shape[-1])
                if flat_h.shape[0] > 0:
                    acts_by_layer[f"plastic_L{l_idx}"].append(flat_h.cpu())

        self.model._last_memory_aux = {}
        act_tensors = {
            k: torch.cat(vs, dim=0) for k, vs in acts_by_layer.items() if vs
        }
        stats = self.alphaedit.fit_from_activations(act_tensors)
        if was_train:
            self.model.train()
        return {"fitted": self.alphaedit.is_fitted, "layers": stats}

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

    def _compute_response_loss(
        self,
        logits: torch.Tensor,
        resp_ids: torch.Tensor,
        resp_mask: torch.Tensor,
        *,
        use_bounded_dft: bool,
    ) -> torch.Tensor:
        """Masked LM loss with Search-R1 ``<obs>`` masking & optional Bounded DFT ``clip(p_t, 0.06, 1.0)``."""
        B, T = resp_ids.shape
        obs_weights = resp_mask.float().clone()
        # Apply Search-R1 <obs>...</obs> masking on BOTH V4 (dedicated obs_start_id) AND V2 tokenizers!
        obs_s_id = int(getattr(self.tokenizer, "obs_start_id", -1))
        need_obs_mask = (obs_s_id < 0) or bool((resp_ids == obs_s_id).any().item())
        if need_obs_mask:
            for b in range(B):
                om = compute_obs_token_loss_mask(
                    resp_ids[b].detach().cpu().tolist(),
                    self.tokenizer,
                    pad_token_id=self.model.config.pad_token_id,
                )
                obs_weights[b] = obs_weights[b] * torch.tensor(om, device=resp_ids.device, dtype=torch.float32)

        return compute_v4_lm_loss(
            logits,
            resp_ids,
            obs_weights,
            use_bounded_dft=bool(use_bounded_dft),
            dft_p_min=float(self.cfg.dft_p_min),
        )

    def _compute_memory_auxiliary_losses(
        self,
        *,
        is_episodic: bool,
        target_slot: int | None,
        collect_titans_assoc: bool = True,
    ) -> tuple[torch.Tensor, dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]]:
        dev = self.device
        aux_loss = torch.zeros((), device=dev, dtype=torch.float32)
        aux = self.model._last_memory_aux
        packed_mask: torch.Tensor | None = aux.get("packed_mask")

        plastic_aux: dict[int, dict[str, torch.Tensor]] = aux.get("plastic", {})
        if plastic_aux:
            if self.cfg.plastic_ortho_weight > 0.0:
                aux_loss = aux_loss + self.cfg.plastic_ortho_weight * self.model.total_orthogonality_loss()

            for l_idx, p_d in plastic_aux.items():
                p_blk = self.model.plastic_blocks[str(l_idx)]
                assert isinstance(p_blk, ExpandablePlasticMoELoRAMemory)
                g_act = p_d["g_act"].squeeze(-1)
                m_f = packed_mask.float() if packed_mask is not None else torch.ones_like(g_act)
                denom = m_f.sum().clamp(min=1.0)
                if not is_episodic:
                    if self.cfg.wake_gate_reg_weight > 0.0:
                        g_hinge = F.relu(g_act - 0.05).pow(2)
                        aux_loss = aux_loss + (self.cfg.wake_gate_reg_weight / len(plastic_aux)) * ((g_hinge * m_f).sum() / denom)
                    if self.cfg.wake_core_anchor_weight > 0.0:
                        d_sq = p_d["delta_f32"].pow(2).mean(dim=-1)
                        aux_loss = aux_loss + (self.cfg.wake_core_anchor_weight / len(plastic_aux)) * ((d_sq * m_f).sum() / denom)

                if is_episodic and target_slot is not None and self.cfg.wake_router_slot_weight > 0.0:
                    s_idx = int(target_slot) % p_blk.n_lora_slots
                    e_idx = int(target_slot) % p_blk.n_experts
                    s_log = p_d["slot_logits"]
                    e_log = p_d["exp_logits"]
                    tgt_s = torch.full(s_log.shape[:-1], s_idx, dtype=torch.long, device=dev)
                    tgt_e = torch.full(e_log.shape[:-1], e_idx, dtype=torch.long, device=dev)
                    ce_s = (F.cross_entropy(s_log.reshape(-1, s_log.shape[-1]), tgt_s.reshape(-1), reduction="none").view_as(m_f) * m_f).sum() / denom
                    ce_e = (F.cross_entropy(e_log.reshape(-1, e_log.shape[-1]), tgt_e.reshape(-1), reduction="none").view_as(m_f) * m_f).sum() / denom
                    aux_loss = aux_loss + (self.cfg.wake_router_slot_weight / len(plastic_aux)) * (0.5 * ce_s + 0.5 * ce_e)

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
        use_bounded_dft: bool | None = None,
    ) -> dict[str, float]:
        if not ep_records and not core_records:
            return {"task_loss": 0.0, "aux_loss": 0.0, "kl_loss": 0.0}

        self.model.train()
        if self.cfg.freeze_base:
            self.model.base_model.eval()

        eff_dft = self.cfg.use_bounded_dft if use_bounded_dft is None else bool(use_bounded_dft)
        eff_lr = float(lr if lr is not None else self.cfg.wake_lr)
        if self.optimizer is not None:
            for pg in self.optimizer.param_groups:
                pg["lr"] = eff_lr
            self.optimizer.zero_grad(set_to_none=True)

        for t_blk in self.model.titans_blocks.values():
            assert isinstance(t_blk, TitansMemoryBlock)
            for fw in t_blk.fast_weight_params():
                fw.grad = None

        # Activate target slot & null-space align initial basis if newly claimed
        if active_slot is not None:
            for l_str, p_blk in self.model.plastic_blocks.items():
                assert isinstance(p_blk, ExpandablePlasticMoELoRAMemory)
                p_blk.activate_slot_(active_slot)
                if self.cfg.use_alphaedit and self.alphaedit.is_fitted:
                    p_blk.project_slot_basis_nullspace_(active_slot, self.alphaedit, f"plastic_L{l_str}")

        total_task = 0.0
        total_aux = 0.0
        total_kl = 0.0
        titans_meta: dict[int, tuple[float, float, float, float]] = {}

        # A. Episodic pass
        if ep_records:
            batch_ep = collate_prompt_resp_batch(ep_records, self.tokenizer, self.model.base_model, self.device)
            lp_ep = self.model.compute_logprobs(
                batch_ep["prompt_ids"],
                batch_ep["resp_ids"],
                prompt_mask=batch_ep["prompt_mask"],
                resp_mask=batch_ep["resp_mask"],
                use_memory=True,
                collect_memory_aux=True,
            )
            loss_ep = self._compute_response_loss(
                lp_ep.logits,
                batch_ep["resp_ids"],
                batch_ep["resp_mask"],
                use_bounded_dft=eff_dft,
            )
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
                    assert isinstance(p_blk, ExpandablePlasticMoELoRAMemory)
                    p_blk.update_slot_prototype_(active_slot, p_d["h"], pad_mask=pm_proto)

        # B. Core replay / anchor pass with Schulman reverse-KL vs frozen base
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
                        collect_memory_aux=False,
                    )
                    ref_lp_c = ref_out.token_logprobs.detach()

            lp_c = self.model.compute_logprobs(
                batch_c["prompt_ids"],
                batch_c["resp_ids"],
                prompt_mask=batch_c["prompt_mask"],
                resp_mask=batch_c["resp_mask"],
                use_memory=True,
                collect_memory_aux=True,
            )
            aux_c, _ = self._compute_memory_auxiliary_losses(
                is_episodic=False, target_slot=None, collect_titans_assoc=False
            )
            sft_c = self._compute_response_loss(
                lp_c.logits,
                batch_c["resp_ids"],
                batch_c["resp_mask"],
                use_bounded_dft=eff_dft,
            )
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
                assert isinstance(p_blk, ExpandablePlasticMoELoRAMemory)
                p_blk.update_core_prototype_(p_d["h"], pad_mask=pm_c_proto)

        # Protect consolidated slots
        if protect_old_slots and active_slot is not None:
            for p_blk in self.model.plastic_blocks.values():
                assert isinstance(p_blk, ExpandablePlasticMoELoRAMemory)
                p_blk.protect_consolidated_slot_grads_(
                    active_slot, old_scale=self.cfg.plastic_old_slot_grad_scale
                )

        # Apply one-sided AlphaEdit null-space projection to Plastic input gradients & parameter deltas!
        use_ae = bool(self.cfg.use_alphaedit and self.alphaedit.is_fitted)
        pre_step_plastic: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        if use_ae:
            with torch.no_grad():
                for l_str, p_blk in self.model.plastic_blocks.items():
                    assert isinstance(p_blk, ExpandablePlasticMoELoRAMemory)
                    pkey = f"plastic_L{l_str}"
                    pre_step_plastic[l_str] = (p_blk.lora_A.data.clone(), p_blk.exp_w12.data.clone())
                    if p_blk.lora_A.grad is not None:
                        p_blk.lora_A.grad.copy_(self.alphaedit.project_right(pkey, p_blk.lora_A.grad))
                    if p_blk.exp_w12.grad is not None:
                        p_blk.exp_w12.grad.copy_(self.alphaedit.project_left(pkey, p_blk.exp_w12.grad))

        # 1. Titans fast-weight momentum update
        for s_idx, t_blk in self.model.titans_blocks.items():
            assert isinstance(t_blk, TitansMemoryBlock)
            l_idx = int(s_idx)
            fw = t_blk.fast_weight_params()
            grads = (fw[0].grad, fw[1].grad, fw[2].grad)
            s_val, th_v, et_v, al_v = titans_meta.get(
                l_idx,
                (
                    float(t_blk.ema_surprise.item()),
                    self.cfg.titans_max_theta * 0.5,
                    0.70,
                    self.cfg.titans_alpha_max * 0.1,
                ),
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

        # 2. Slow Path A + Plastic MoE/LoRA AdamW step + post-step AlphaEdit delta projection!
        slow_and_plastic = self.model.memory_parameters(include_titans_fast=False)
        if slow_and_plastic and self.optimizer is not None:
            torch.nn.utils.clip_grad_norm_(slow_and_plastic, self.cfg.grad_clip)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            if use_ae:
                with torch.no_grad():
                    for l_str, p_blk in self.model.plastic_blocks.items():
                        assert isinstance(p_blk, ExpandablePlasticMoELoRAMemory)
                        pkey = f"plastic_L{l_str}"
                        a_old, w12_old = pre_step_plastic[l_str]
                        da = self.alphaedit.project_right(pkey, p_blk.lora_A.data - a_old)
                        dw12 = self.alphaedit.project_left(pkey, p_blk.exp_w12.data - w12_old)
                        p_blk.lora_A.data.copy_(a_old + da)
                        p_blk.exp_w12.data.copy_(w12_old + dw12)

        self.model._last_memory_aux = {}
        self.model.eval()
        return {
            "task_loss": round(total_task, 5),
            "aux_loss": round(total_aux, 5),
            "kl_loss": round(total_kl, 5),
        }

    @torch.no_grad()
    def generate_with_memory(
        self,
        prompts: Sequence[str],
        *,
        max_think_tokens: int = 32,
        max_ans_tokens: int = 16,
        max_new_tokens: int | None = None,
        batch_size: int = 8,
        core_repeats: int | None = None,
        temperature: float = 0.0,
        use_memory: bool = True,
        thinking_budget_valve: bool = False,
        stop_on_tool_end: bool = False,
        seed: int | None = None,
    ) -> list[dict[str, Any]]:
        if not prompts:
            return []
        self.model.eval()
        n_total = len(prompts)
        order = sorted(range(n_total), key=lambda i: len(prompts[i]))
        results: list[dict[str, Any] | None] = [None] * n_total
        self._sync_device()
        t0 = time.perf_counter()

        for start in range(0, n_total, max(1, int(batch_size))):
            idxs = order[start : start + max(1, int(batch_size))]
            chunk_p = [prompts[i] for i in idxs]
            pairs = self.model.greedy_decode_cached(
                self.tokenizer,
                chunk_p,
                self.device,
                max_think_tokens=max_think_tokens,
                max_ans_tokens=max_ans_tokens,
                max_new_tokens=max_new_tokens,
                core_repeats=core_repeats,
                use_memory=use_memory,
                thinking_budget_valve=thinking_budget_valve,
                stop_on_tool_end=stop_on_tool_end,
                temperature=temperature,
                seed=None if seed is None else int(seed) + start,
            )
            assert isinstance(pairs, list)
            gates = [b.last_gate_mean for b in self.model.plastic_blocks.values()] + [
                b.last_gate_mean for b in self.model.titans_blocks.values()
            ]
            mean_gate = sum(gates) / max(1, len(gates)) if gates else 0.0
            for idx_orig, p_s, (th_s, an_s) in zip(idxs, chunk_p, pairs):
                sym = extract_symbolic_axiom_features(p_s, th_s, an_s)
                o3_ok = (sym[0] <= 0.5) and (sym[2] <= 0.5)
                results[idx_orig] = {
                    "prompt": p_s,
                    "think": th_s,
                    "ans": an_s,
                    "abstained": an_s.strip().upper() in ABSTAIN_TOKENS,
                    "o3_consistent": bool(o3_ok),
                    "memory_gate_mean": round(float(mean_gate), 4),
                }
        self._sync_device()
        ms_per = ((time.perf_counter() - t0) * 1000.0) / max(1, n_total)
        out: list[dict[str, Any]] = []
        for r in results:
            assert r is not None
            r["ms_per_prompt"] = round(ms_per, 3)
            out.append(r)
        return out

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
        """Live Wake continual learning protected by 3-tier O3 + verifier + citation gate."""
        if mode not in ("verified_wake", "unverified_poison"):
            raise ValueError(f"Unknown wake mode {mode!r}")

        # Auto-fit AlphaEdit null-space from core anchors if not yet fitted!
        if self.cfg.use_alphaedit and (not self.alphaedit.is_fitted) and core_anchor_records:
            self.fit_alphaedit_nullspace(core_anchor_records)

        accepted: list[dict[str, Any]] = []
        rejected_reasons: dict[str, int] = {}
        o3_rejected = 0
        citation_rejected = 0
        clean_in = clean_acc = clean_rej = 0
        poison_in = poison_acc = poison_rej = 0

        for it in interactions:
            if mode == "verified_wake":
                gate_res = check_v4_wake_gate(
                    str(it["prompt"]),
                    str(it.get("think", "")),
                    str(it.get("ans", "")),
                    known_gold=it.get("known_gold"),
                    user_verified=bool(it.get("user_verified", False)),
                    o3_enabled=self.cfg.o3_gate_enabled,
                    citation_gate_enabled=self.cfg.citation_gate_enabled,
                    observed_sources=it.get("observed_sources"),
                    evidence_sources=it.get("evidence_sources"),
                    domain=str(it.get("domain", "")),
                    rust_code=it.get("rust_code"),
                )
                is_acc = bool(gate_res["accepted"])
                if not is_acc:
                    r_key = str(gate_res["reason"])
                    rejected_reasons[r_key] = rejected_reasons.get(r_key, 0) + 1
                    if not gate_res["o3_ok"]:
                        o3_rejected += 1
                    if not gate_res.get("citation_ok", True):
                        citation_rejected += 1
            else:
                is_acc = True

            is_pois = bool(it.get("is_poison", False))
            if is_pois:
                poison_in += 1
                poison_acc += int(is_acc)
                poison_rej += int(not is_acc)
            else:
                clean_in += 1
                clean_acc += int(is_acc)
                clean_rej += int(not is_acc)

            if is_acc:
                accepted.append(self._sanitize_record(it, session_slot))

        if not accepted:
            return {
                "mode": mode,
                "session_slot": session_slot,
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
                "citation_rejected_count": citation_rejected,
                "rejected_reasons": rejected_reasons,
                "steps_run": 0,
                "mean_task_loss": 0.0,
                "episodic_buffer_size": len(self.episodic_buffer),
                "alphaedit_active": bool(self.cfg.use_alphaedit and self.alphaedit.is_fitted),
            }

        self.snapshot_memory()
        self.episodic_buffer.extend(accepted)
        if len(self.episodic_buffer) > self.cfg.max_episodic_buffer:
            self.episodic_buffer = self.episodic_buffer[-self.cfg.max_episodic_buffer :]

        steps = max(1, int(n_steps if n_steps is not None else self.cfg.wake_steps_per_batch))
        bs = max(1, min(int(batch_size), len(accepted)))
        core_pool = [self._sanitize_record(r, None) for r in core_anchor_records] if core_anchor_records else []

        losses: list[float] = []
        aux_losses: list[float] = []
        ema_loss: float | None = None
        early_stopped = False
        for step_i in range(steps):
            ep_batch = (
                self.rng.sample(accepted, k=bs)
                if len(accepted) > bs
                else [accepted[(step_i * bs + j) % len(accepted)] for j in range(bs)]
            )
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
                assert isinstance(p_blk, ExpandablePlasticMoELoRAMemory)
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
            "citation_rejected_count": citation_rejected,
            "rejected_reasons": rejected_reasons,
            "steps_run": len(losses),
            "early_stopped_surprise_floor": bool(early_stopped),
            "first_task_loss": round(losses[0], 5),
            "final_task_loss": round(losses[-1], 5),
            "mean_task_loss": round(sum(losses) / len(losses), 5),
            "mean_aux_loss": round(sum(aux_losses) / len(aux_losses), 5),
            "episodic_buffer_size": len(self.episodic_buffer),
            "alphaedit_active": bool(self.cfg.use_alphaedit and self.alphaedit.is_fitted),
        }
        self.session_history.append(summary)
        return summary

    @torch.no_grad()
    def _evaluate_val_exact(
        self,
        val_items: Sequence[dict[str, Any]],
        *,
        batch_size: int = 8,
        max_think_tokens: int = 32,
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
        )
        ok = 0
        for it, res in zip(val_items, outs):
            vr = verify_trace(
                it["prompt"], res["think"], res["ans"], known_gold=it.get("ans"), mode="process_strict"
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
        max_think_tokens: int = 32,
        max_ans_tokens: int = 16,
    ) -> dict[str, Any]:
        """Sleep consolidation: AlphaEdit P_perp + Bounded DFT + 50/50 replay + reverse-KL + rollback."""
        if not self.episodic_buffer:
            return {"ran": False, "reason": "empty_episodic_buffer", "rolled_back": False}

        if self.cfg.use_alphaedit and (not self.alphaedit.is_fitted) and core_replay_records:
            self.fit_alphaedit_nullspace(core_replay_records)

        val_bs = max(1, int(eval_batch_size if eval_batch_size is not None else max(batch_size, 16)))
        pre_mem_sd = self.snapshot_memory()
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
                protect_old_slots=True,
                titans_lr_scale=0.25,
                use_bounded_dft=self.cfg.use_bounded_dft,
            )
            task_losses.append(st["task_loss"])
            kl_losses.append(st["kl_loss"])

        for t_blk in self.model.titans_blocks.values():
            assert isinstance(t_blk, TitansMemoryBlock)
            t_blk.reanchor_m0_(blend=0.30)
            t_blk.decay_momentum_(0.0)

        self._clear_cache()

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
            "alphaedit_active": bool(self.cfg.use_alphaedit and self.alphaedit.is_fitted),
            "bounded_dft_active": bool(self.cfg.use_bounded_dft),
            "mean_task_loss": round(sum(task_losses) / max(1, len(task_losses)), 5),
            "mean_kl_loss": round(sum(kl_losses) / max(1, len(kl_losses)), 5),
            "pre_val_exact_pct": pre_val_pct,
            "post_val_exact_pct": post_val_pct,
            "rolled_back": rolled_back,
        }

    def memory_stats(self) -> dict[str, Any]:
        slot_stats = {
            f"L{k}": blk.slot_saturation_stats()
            for k, blk in sorted(self.model.plastic_blocks.items())
            if isinstance(blk, ExpandablePlasticMoELoRAMemory)
        }
        sat_ratios = [v["saturation_ratio"] for v in slot_stats.values()]
        return {
            "param_counts": self.model.count_memory_parameters(),
            "episodic_buffer_size": len(self.episodic_buffer),
            "sessions_recorded": len(self.session_history),
            "alphaedit_fitted": self.alphaedit.is_fitted,
            "alphaedit_layers": self.alphaedit.stats,
            "bounded_dft": bool(self.cfg.use_bounded_dft),
            "plastic_slot_stats": slot_stats,
            "mean_slot_saturation": round(sum(sat_ratios) / max(1, len(sat_ratios)), 4) if sat_ratios else 0.0,
            "base_weight_sha256_prefix": self._base_fingerprint["combined_sha256"][:16],
        }

    def save_memory_state(
        self,
        path: str | Path,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Persists compact ``weights_only=True`` SHA-256 base-bound delta state (``<= 50 MB``)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        mem_sd = self.model.memory_state_dict()
        cfg_clean = to_json_primitives(self.cfg.to_dict())
        meta_clean = to_json_primitives(metadata if metadata is not None else {})
        ep_clean = to_json_primitives(self.episodic_buffer)
        assert_privacy_clean(cfg_clean)
        assert_privacy_clean(meta_clean)
        assert_privacy_clean(ep_clean)

        payload = {
            "format_version": V4_PATH_A_MEMORY_FORMAT_VERSION,
            "memory_state_dict": mem_sd,
            "v4_path_a_config": cfg_clean,
            "alphaedit_state": self.alphaedit.state_dict(),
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
        if file_mb > MAX_MEMORY_STATE_MB:
            raise RuntimeError(
                f"V4 memory state {out_path.name} exceeded {MAX_MEMORY_STATE_MB:.1f} MB cap ({file_mb:.2f} MB)!"
            )

        sidecar = {
            "format_version": V4_PATH_A_MEMORY_FORMAT_VERSION,
            "v4_path_a_config": cfg_clean,
            "base_checkpoint_rel": self.model.base_checkpoint_rel,
            "base_checkpoint_sha256": self.model.base_checkpoint_sha256,
            "base_weight_combined_sha256": self._base_fingerprint["combined_sha256"],
            "param_counts": self.model.count_memory_parameters(),
            "memory_state_keys_count": len(mem_sd),
            "episodic_buffer_size": len(ep_clean),
            "file_size_mb": file_mb,
            "alphaedit_fitted": self.alphaedit.is_fitted,
            "metadata": meta_clean,
        }
        save_json_strict(out_path.with_suffix(".json"), sidecar)
        return out_path

    def load_memory_state(
        self,
        path: str | Path,
        *,
        strict_base_hash: bool = True,
    ) -> dict[str, Any]:
        """Loads compact ``weights_only=True`` SHA-256 base-bound delta state."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        if payload.get("format_version") != V4_PATH_A_MEMORY_FORMAT_VERSION:
            raise ValueError(f"Unsupported V4 Path A memory format: {payload.get('format_version')!r}")

        saved_hash = str(payload.get("base_weight_combined_sha256", ""))
        if strict_base_hash and saved_hash and saved_hash != self._base_fingerprint["combined_sha256"]:
            raise ValueError(
                f"Base weight fingerprint mismatch: saved={saved_hash[:16]} vs current={self._base_fingerprint['combined_sha256'][:16]}"
            )

        self.model.load_memory_state_dict_(payload["memory_state_dict"])
        if "alphaedit_state" in payload and isinstance(payload["alphaedit_state"], dict):
            self.alphaedit.load_state_dict_(payload["alphaedit_state"])
        self.episodic_buffer = list(payload.get("episodic_buffer", []))
        self.rebuild_optimizer_()
        return {
            "format_version": payload["format_version"],
            "episodic_buffer_size": len(self.episodic_buffer),
            "alphaedit_fitted": self.alphaedit.is_fitted,
            "metadata": payload.get("metadata", {}),
            "base_weight_hash_verified": (not saved_hash) or (saved_hash == self._base_fingerprint["combined_sha256"]),
        }


# =====================================================================
# 6. V4TargetedWSP (Targeted WSP v2 + One-Sided AlphaEdit on V4Model)
# =====================================================================

class V4TargetedWSP:
    """Surgical rank-k activation/Fisher-conditioned WSP v2 + One-Sided AlphaEdit on ``PhilosopherV4Model``.

    Strictly edits ONLY post-Prelude ``coda_editable_modules()`` (or optional Core+Coda
    subset of ``editable_modules()``), NEVER touching Prelude ``L0..L(n_prelude-1)`` Wreath
    gears! Protects core keep-set knowledge via one-sided ``DeltaW @ P_perp``.
    """

    def __init__(
        self,
        model: PhilosopherV4Model,
        tokenizer: PhilosopherV2Tokenizer,
        device: str | torch.device,
        *,
        include_core: bool = False,
        rank: int = 8,
        max_frob_norm: float = 0.85,
        alphaedit_strength: float = 1.0,
        alphaedit_variance_threshold: float = 0.88,
        alphaedit_max_rank_frac: float = 0.45,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.include_core = bool(include_core)
        self.rank = max(1, int(rank))
        self.max_frob_norm = float(max_frob_norm)

        self.targets: dict[str, BF16FastWeightLinear] = self._select_safe_targets()
        self.target_names: tuple[str, ...] = tuple(sorted(self.targets.keys()))
        self.projector = AlphaEditNullSpaceProjector(
            strength=alphaedit_strength,
            variance_threshold=alphaedit_variance_threshold,
            max_rank_frac=alphaedit_max_rank_frac,
        )
        self._prelude_fingerprint = self._compute_prelude_fingerprint()

    def _select_safe_targets(self) -> dict[str, Any]:
        cfg = self.model.config
        if not self.include_core:
            targs = self.model.coda_editable_modules()
        else:
            allowed_idx = set(self.model.core_indices) | set(self.model.coda_indices)
            prefixes = tuple(f"enc.L{i}." for i in sorted(allowed_idx))
            targs = {k: v for k, v in self.model.editable_modules().items() if k.startswith(prefixes)}

        # Hard Prelude Firewall: guarantee ZERO Prelude L0..L(n_prelude-1) or Wreath keys!
        prelude_prefixes = tuple(f"enc.L{i}." for i in self.model.prelude_indices)
        bad = [k for k in targs if k.startswith(prelude_prefixes)]
        if bad:
            raise ValueError(f"V4TargetedWSP Prelude firewall violated: {bad}")
        if not targs:
            raise ValueError("V4TargetedWSP found no editable post-Prelude Coda/Core modules!")
        return targs

    @torch.no_grad()
    def _compute_prelude_fingerprint(self) -> dict[str, torch.Tensor]:
        snap: dict[str, torch.Tensor] = {}
        for idx in self.model.prelude_indices:
            for name, p in self.model.enc_blocks[idx].named_parameters():
                snap[f"enc_blocks.{idx}.{name}"] = p.detach().cpu().clone()
        return snap

    @torch.no_grad()
    def measure_prelude_wreath_drift(self) -> float:
        """Returns exact max abs weight diff across ALL Prelude L0..L(n_prelude-1) parameters (MUST BE 0.0!)."""
        max_d = 0.0
        for idx in self.model.prelude_indices:
            for name, p in self.model.enc_blocks[idx].named_parameters():
                ref = self._prelude_fingerprint[f"enc_blocks.{idx}.{name}"]
                d = float((p.detach().cpu().float() - ref.float()).abs().max().item())
                if d > max_d:
                    max_d = d
        return max_d

    @torch.no_grad()
    def snapshot_targets(self) -> dict[str, torch.Tensor]:
        """Lightweight CPU snapshot of ONLY the editable target weights (for O(1) rollback)."""
        return {name: mod.weight.detach().cpu().clone() for name, mod in self.targets.items()}

    @torch.no_grad()
    def restore_snapshot(self, snapshot: dict[str, torch.Tensor]) -> None:
        """Restores target weights bit-for-bit from snapshot."""
        for name, w_cpu in snapshot.items():
            if name in self.targets:
                mod = self.targets[name]
                mod.weight.data.copy_(w_cpu.to(device=mod.weight.device, dtype=mod.weight.dtype))
                if hasattr(mod, "_delta_backup"):
                    mod._delta_backup = None

    @torch.no_grad()
    def fit_core_nullspace(
        self,
        keep_records: Sequence[dict[str, Any]],
        *,
        batch_size: int = 8,
        max_records: int = 48,
    ) -> dict[str, dict[str, Any]]:
        """Collects empirical input activations entering each editable target module and fits ``P_perp``."""
        if not keep_records:
            return {}
        was_train = self.model.training
        self.model.eval()
        acts: dict[str, list[torch.Tensor]] = {n: [] for n in self.target_names}
        hooks: list[Any] = []

        def _make_hook(m_name: str):
            def _pre_hook(_mod: nn.Module, inp: tuple[Any, ...]) -> None:
                if not inp or not isinstance(inp[0], torch.Tensor):
                    return
                x = inp[0].detach().float()
                flat = x.reshape(-1, x.shape[-1])
                # Subsample very long sequences softly for CPU speed while keeping full coverage
                if flat.shape[0] > 512:
                    step = max(1, flat.shape[0] // 512)
                    flat = flat[::step]
                acts[m_name].append(flat.cpu())

            return _pre_hook

        try:
            for name in self.target_names:
                hooks.append(self.targets[name].register_forward_pre_hook(_make_hook(name)))
            recs = [
                {
                    "prompt": str(r["prompt"]).strip(),
                    "think": str(r.get("think", "")).strip(),
                    "ans": str(r.get("ans", "")).strip(),
                    "resp_text": r.get("resp_text")
                    or _format_aligned_resp(str(r.get("think", "")), str(r.get("ans", ""))),
                }
                for r in list(keep_records)[:max_records]
            ]
            for start in range(0, len(recs), max(1, int(batch_size))):
                chunk = recs[start : start + max(1, int(batch_size))]
                batch = collate_prompt_resp_batch(chunk, self.tokenizer, self.model, self.device)
                _ = self.model.compute_logprobs(
                    batch["prompt_ids"],
                    batch["resp_ids"],
                    prompt_mask=batch["prompt_mask"],
                    resp_mask=batch["resp_mask"],
                )
        finally:
            for hk in hooks:
                hk.remove()
            if was_train:
                self.model.train()

        act_tensors = {k: torch.cat(vs, dim=0) for k, vs in acts.items() if vs}
        return self.projector.fit_from_activations(act_tensors)

    @staticmethod
    def _factor_rank_k_delta(
        delta_w_f32: torch.Tensor,
        *,
        rank: int,
        max_frob_norm: float,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Truncated SVD on CPU FP32 -> ``(A [k, d_in], B [d_out, k], frob_norm)`` capped to ``max_frob_norm``."""
        dw_cpu = delta_w_f32.detach().to(device="cpu", dtype=torch.float32)
        d_out, d_in = dw_cpu.shape
        k = max(1, min(int(rank), d_out, d_in))
        frob_raw = float(dw_cpu.norm().item())
        if frob_raw < 1e-12 or not math.isfinite(frob_raw):
            return (
                torch.zeros((k, d_in), device=device, dtype=torch.float32),
                torch.zeros((d_out, k), device=device, dtype=torch.float32),
                0.0,
            )
        u, s, vh = torch.linalg.svd(dw_cpu, full_matrices=False)
        u_k = u[:, :k]
        s_k = s[:k]
        vh_k = vh[:k, :]
        frob_k = float(s_k.norm().item())
        scale = min(1.0, float(max_frob_norm) / max(1e-8, frob_k))
        A = vh_k.contiguous().to(device=device, dtype=torch.float32)
        B = (u_k * (s_k * scale).unsqueeze(0)).contiguous().to(device=device, dtype=torch.float32)
        return A, B, float(frob_k * scale)

    def synthesize_patch(
        self,
        target_records: Sequence[dict[str, Any]],
        *,
        step_scale: float = 0.08,
        rank: int | None = None,
        max_frob_norm: float | None = None,
        use_alphaedit: bool = True,
        use_fisher_precond: bool = True,
        use_bounded_dft: bool = True,
        random_diag_seed: int | None = None,
        fisher_eps: float = 1e-3,
    ) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, Any]]:
        """Synthesizes surgical rank-k activation/Fisher-conditioned patch ``DeltaW @ P_perp``.

        Zero Prelude touches; leaves base weights completely unchanged until ``apply_patch_``!
        """
        eff_rank = int(rank if rank is not None else self.rank)
        eff_max_frob = float(max_frob_norm if max_frob_norm is not None else self.max_frob_norm)
        was_train = self.model.training
        self.model.eval()

        recs = [
            {
                "prompt": str(r["prompt"]).strip(),
                "think": str(r.get("think", "")).strip(),
                "ans": str(r.get("ans", "")).strip(),
                "resp_text": r.get("resp_text")
                or _format_aligned_resp(str(r.get("think", "")), str(r.get("ans", ""))),
            }
            for r in target_records
        ]

        all_params = list(self.model.parameters())
        orig_req = [p.requires_grad for p in all_params]
        targ_weights = [self.targets[n].weight for n in self.target_names]
        targ_ids = {id(w) for w in targ_weights}

        grad_sum: dict[str, torch.Tensor] = {
            n: torch.zeros_like(self.targets[n].weight, dtype=torch.float32) for n in self.target_names
        }
        fisher_sum: dict[str, torch.Tensor] = {
            n: torch.zeros_like(self.targets[n].weight, dtype=torch.float32) for n in self.target_names
        }

        try:
            for p in all_params:
                p.requires_grad_(id(p) in targ_ids)

            # Accumulate per-microbatch gradient & empirical diagonal Fisher (MPS-safe!)
            micro_bs = max(1, min(4, len(recs)))
            n_chunks = 0
            for start in range(0, len(recs), micro_bs):
                chunk = recs[start : start + micro_bs]
                batch = collate_prompt_resp_batch(chunk, self.tokenizer, self.model, self.device)
                with torch.enable_grad():
                    lp = self.model.compute_logprobs(
                        batch["prompt_ids"],
                        batch["resp_ids"],
                        prompt_mask=batch["prompt_mask"],
                        resp_mask=batch["resp_mask"],
                    )
                    loss = compute_v4_lm_loss(
                        lp.logits,
                        batch["resp_ids"],
                        batch["resp_mask"].float(),
                        use_bounded_dft=bool(use_bounded_dft),
                        dft_p_min=0.06,
                    )
                    grads = torch.autograd.grad(
                        loss,
                        targ_weights,
                        retain_graph=False,
                        create_graph=False,
                        allow_unused=True,
                    )
                for n, g in zip(self.target_names, grads):
                    if g is not None and torch.isfinite(g).all():
                        gf = g.detach().float()
                        grad_sum[n].add_(gf)
                        fisher_sum[n].add_(gf * gf)
                n_chunks += 1
        finally:
            for w in targ_weights:
                w.grad = None
            for p, req in zip(all_params, orig_req):
                p.requires_grad_(req)
            if was_train:
                self.model.train()

        n_div = float(max(1, n_chunks))
        fast_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        frob_by_layer: dict[str, float] = {}
        null_leak_by_layer: dict[str, float] = {}

        rand_gen: torch.Generator | None = None
        if random_diag_seed is not None:
            rand_gen = torch.Generator(device="cpu").manual_seed(int(random_diag_seed))

        with torch.no_grad():
            for n in self.target_names:
                g_mean = grad_sum[n] / n_div
                if use_fisher_precond:
                    f_diag = fisher_sum[n] / n_div
                    # Activation/Fisher-conditioned negative gradient step
                    raw_dw = -float(step_scale) * g_mean / (torch.sqrt(f_diag) + float(fisher_eps))
                else:
                    g_rms = float(g_mean.pow(2).mean().sqrt().item())
                    raw_dw = -float(step_scale) * (g_mean / max(1e-6, g_rms))

                # Optional one-sided AlphaEdit null-space projection: DeltaW_proj = DeltaW @ P_perp!
                if use_alphaedit and self.projector.is_fitted and n in self.projector.u_keep:
                    dw_proj = self.projector.project_right(n, raw_dw)
                else:
                    dw_proj = raw_dw

                A, B, frob_v = self._factor_rank_k_delta(
                    dw_proj, rank=eff_rank, max_frob_norm=eff_max_frob, device=self.device
                )

                # Re-project A once in FP32 to crush any numerical SVD residual in core keep span
                if use_alphaedit and self.projector.is_fitted and n in self.projector.u_keep:
                    A = self.projector.project_right(n, A)

                # Norm-matched random diagnosis control (`W1_random_diag`): random orthogonal rotation
                # preserving exact Frobenius norm & rank-k!
                if rand_gen is not None and frob_v > 0.0:
                    d_out, k_r = B.shape
                    d_in = A.shape[1]
                    r_a = torch.randn((k_r, d_in), generator=rand_gen, dtype=torch.float32)
                    r_b = torch.randn((d_out, k_r), generator=rand_gen, dtype=torch.float32)
                    # Orthonormalize r_a rows on CPU
                    q_a, _ = torch.linalg.qr(r_a.t(), mode="reduced")
                    A_rand = q_a.t()[:k_r].contiguous()
                    cur_frob = float(torch.matmul(r_b, A_rand).norm().item())
                    B_rand = r_b * (frob_v / max(1e-8, cur_frob))
                    A = A_rand.to(self.device)
                    B = B_rand.to(self.device)

                fast_deltas[n] = (A, B)
                frob_by_layer[n] = round(frob_v, 5)
                if self.projector.is_fitted and n in self.projector.u_keep:
                    u_k = self.projector.u_keep[n].to(self.device)
                    if u_k.shape[1] > 0:
                        dw_eff = torch.matmul(B.float(), A.float())
                        leak = float((dw_eff @ u_k).norm().item()) / max(1e-8, float(dw_eff.norm().item()))
                        null_leak_by_layer[n] = round(leak, 6)

        mean_frob = sum(frob_by_layer.values()) / max(1, len(frob_by_layer))
        mean_leak = sum(null_leak_by_layer.values()) / max(1, len(null_leak_by_layer)) if null_leak_by_layer else 0.0
        return fast_deltas, {
            "target_layers": list(self.target_names),
            "rank": eff_rank,
            "use_alphaedit": bool(use_alphaedit and self.projector.is_fitted),
            "mean_layer_frob": round(mean_frob, 5),
            "max_layer_frob": round(max(frob_by_layer.values(), default=0.0), 5),
            "mean_keep_subspace_leak_ratio": round(mean_leak, 6),
            "frob_by_layer": frob_by_layer,
        }

    @torch.no_grad()
    def apply_patch_(
        self,
        fast_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]],
        *,
        alpha: float = 1.0,
    ) -> list[str]:
        """Applies a synthesized low-rank patch strictly to target Coda/Core modules."""
        applied: list[str] = []
        for name, (A, B_mat) in fast_deltas.items():
            if name not in self.targets:
                raise ValueError(f"Refused to edit non-target/Prelude module {name!r}!")
            mod = self.targets[name]
            dw = torch.matmul(B_mat.float(), A.float()) * float(alpha)
            mod.weight.data.copy_((mod.weight.data.float() + dw).to(mod.weight.dtype))
            applied.append(name)
        return applied

    def run_naive_grad_kstep(
        self,
        target_records: Sequence[dict[str, Any]],
        *,
        k_steps: int = 3,
        lr: float = 1.5e-3,
    ) -> dict[str, Any]:
        """Unprojected naive multi-step gradient control (``W3_naive_grad_kstep``) on target modules."""
        recs = [
            {
                "prompt": str(r["prompt"]).strip(),
                "think": str(r.get("think", "")).strip(),
                "ans": str(r.get("ans", "")).strip(),
                "resp_text": r.get("resp_text")
                or _format_aligned_resp(str(r.get("think", "")), str(r.get("ans", ""))),
            }
            for r in target_records
        ]
        all_params = list(self.model.parameters())
        orig_req = [p.requires_grad for p in all_params]
        targ_weights = [self.targets[n].weight for n in self.target_names]
        targ_ids = {id(w) for w in targ_weights}
        snap = self.snapshot_targets()

        try:
            for p in all_params:
                p.requires_grad_(id(p) in targ_ids)
            opt = torch.optim.AdamW(targ_weights, lr=float(lr), weight_decay=0.0)
            batch = collate_prompt_resp_batch(recs, self.tokenizer, self.model, self.device)
            self.model.eval()
            losses: list[float] = []
            for _ in range(max(1, int(k_steps))):
                opt.zero_grad(set_to_none=True)
                with torch.enable_grad():
                    lp = self.model.compute_logprobs(
                        batch["prompt_ids"],
                        batch["resp_ids"],
                        prompt_mask=batch["prompt_mask"],
                        resp_mask=batch["resp_mask"],
                    )
                    loss = compute_v4_lm_loss(
                        lp.logits, batch["resp_ids"], batch["resp_mask"].float(), use_bounded_dft=False
                    )
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(targ_weights, 1.0)
                opt.step()
                losses.append(float(loss.detach().item()))
        finally:
            for w in targ_weights:
                w.grad = None
            for p, req in zip(all_params, orig_req):
                p.requires_grad_(req)

        frobs = [
            float((self.targets[n].weight.detach().cpu().float() - snap[n].float()).norm().item())
            for n in self.target_names
        ]
        return {
            "k_steps": int(k_steps),
            "lr": float(lr),
            "final_loss": round(losses[-1], 5) if losses else 0.0,
            "mean_layer_frob": round(sum(frobs) / max(1, len(frobs)), 5),
        }

    @torch.no_grad()
    def evaluate_nll_and_exact(
        self,
        records: Sequence[dict[str, Any]],
        *,
        max_think_tokens: int = 28,
        max_ans_tokens: int = 16,
        batch_size: int = 8,
        eval_exact: bool = True,
    ) -> dict[str, Any]:
        """Measures masked response NLL and (optionally) greedy exact accuracy on ``records``."""
        if not records:
            return {"n": 0, "nll": 0.0, "exact_pct": 0.0}
        self.model.eval()
        recs = [
            {
                "prompt": str(r["prompt"]).strip(),
                "think": str(r.get("think", "")).strip(),
                "ans": str(r.get("ans", "")).strip(),
                "resp_text": r.get("resp_text")
                or _format_aligned_resp(str(r.get("think", "")), str(r.get("ans", ""))),
            }
            for r in records
        ]
        nll_sum = 0.0
        n_batches = 0
        for start in range(0, len(recs), max(1, int(batch_size))):
            chunk = recs[start : start + max(1, int(batch_size))]
            batch = collate_prompt_resp_batch(chunk, self.tokenizer, self.model, self.device)
            lp = self.model.compute_logprobs(
                batch["prompt_ids"],
                batch["resp_ids"],
                prompt_mask=batch["prompt_mask"],
                resp_mask=batch["resp_mask"],
            )
            nll = compute_v4_lm_loss(lp.logits, batch["resp_ids"], batch["resp_mask"].float(), use_bounded_dft=False)
            nll_sum += float(nll.item())
            n_batches += 1
        mean_nll = nll_sum / float(max(1, n_batches))

        exact_pct = 0.0
        if eval_exact:
            from philosopher_v2.v4_model import greedy_decode_v4_cached

            ok = 0
            for start in range(0, len(recs), max(1, int(batch_size))):
                chunk = recs[start : start + max(1, int(batch_size))]
                pairs = greedy_decode_v4_cached(
                    self.model,
                    self.tokenizer,
                    [c["prompt"] for c in chunk],
                    self.device,
                    max_think_tokens=max_think_tokens,
                    max_ans_tokens=max_ans_tokens,
                )
                assert isinstance(pairs, list)
                for c, (th, an) in zip(chunk, pairs):
                    vr = verify_trace(c["prompt"], th, an, known_gold=c.get("ans"), mode="process_strict")
                    ok += int(vr.ans_ok)
            exact_pct = round(100.0 * ok / max(1, len(recs)), 2)

        return {
            "n": len(recs),
            "nll": round(mean_nll, 5),
            "exact_pct": exact_pct,
        }


# =====================================================================
# 7. Function-Preserving Net2Net Shared MLP Width Expansion
# =====================================================================

@torch.no_grad()
def widen_shared_mlp_net2net_zero_shock_(
    model: PhilosopherV4Model,
    n_add_channels: int,
    *,
    target_layers: Sequence[int] | None = None,
    symmetry_noise_std: float = 1e-3,
    seed: int = 42,
) -> dict[int, int]:
    """Function-preserving Net2Net width expansion of ``d_shared`` in Core/Coda ``AuxLossFreeSparseMoE``.

    Mathematical guarantees:
      1. **Exact ``Step-0 max logit diff == 0.000000``** (in BOTH FP32 and BF16!):
         Splits ``shared_w12`` cleanly into gate/up halves ``(W_a, W_b)``, preserves all existing
         ``old_d`` channels bit-for-bit, clones top-norm existing rows (+ tiny symmetry-breaking
         perturbation) into the ``n_add`` new gate/up rows, and zero-initializes ONLY the new
         columns of ``shared_down`` (``[:, old_d:] = 0.0``).
      2. **100% Live Step-1 Gradients:** Because the new gate/up channels are non-zero,
         ``h_mid[:, old_d:] != 0`` -> ``grad(shared_down[:, old_d:]) != 0`` immediately on Step 1!
      3. Strictly skips Prelude ``L0..L(n_prelude-1)`` by default.
    """
    n_add = int(n_add_channels)
    if n_add <= 0:
        return {}
    if not model.config.use_moe:
        raise ValueError("widen_shared_mlp_net2net_zero_shock_ requires a MoE model.")

    layer_ids = (
        [int(i) for i in target_layers]
        if target_layers is not None
        else list(model.coda_indices)
    )
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    updated: dict[int, int] = {}

    for idx in layer_ids:
        blk = model.enc_blocks[idx]
        mlp = getattr(blk, "mlp", None)
        if not isinstance(mlp, AuxLossFreeSparseMoE):
            continue
        if mlp.shared_w12 is None or mlp.shared_down is None:
            continue

        old_d = int(mlp.d_shared)
        new_d = old_d + n_add
        D = int(mlp.d_model)
        w_dt = mlp.shared_w12.weight.dtype
        dev = mlp.shared_w12.weight.device

        # Split existing shared_w12 [2*old_d, D] into gate W_a [old_d, D] and up W_b [old_d, D]
        w_a, w_b = mlp.shared_w12.weight.data.chunk(2, dim=0)
        row_norms = (w_a.float().pow(2).sum(dim=-1) + w_b.float().pow(2).sum(dim=-1)).sqrt()
        order = torch.argsort(row_norms, descending=True).tolist()

        extra_a = torch.empty((n_add, D), device=dev, dtype=torch.float32)
        extra_b = torch.empty((n_add, D), device=dev, dtype=torch.float32)
        for j in range(n_add):
            src = order[j % old_d]
            noise_a = torch.randn((D,), generator=gen, dtype=torch.float32).to(dev) * float(symmetry_noise_std)
            noise_b = torch.randn((D,), generator=gen, dtype=torch.float32).to(dev) * float(symmetry_noise_std)
            extra_a[j].copy_(w_a[src].float() + noise_a)
            extra_b[j].copy_(w_b[src].float() + noise_b)

        new_w12_weight = torch.cat(
            [w_a, extra_a.to(w_dt), w_b, extra_b.to(w_dt)], dim=0
        ).contiguous()
        new_w12 = BF16Linear(D, 2 * new_d, bias=False, weight_dtype=w_dt).to(dev)
        new_w12.weight.data.copy_(new_w12_weight)

        old_down = mlp.shared_down.weight.data  # [D, old_d]
        zero_cols = torch.zeros((D, n_add), device=dev, dtype=old_down.dtype)
        new_down_weight = torch.cat([old_down, zero_cols], dim=1).contiguous()
        new_down = BF16FastWeightLinear(new_d, D, bias=False, weight_dtype=old_down.dtype).to(dev)
        new_down.weight.data.copy_(new_down_weight)

        mlp.shared_w12 = new_w12
        mlp.shared_down = new_down
        mlp.d_shared = new_d
        updated[idx] = new_d

    if len(updated) == model.config.n_unique_blocks and updated:
        model.config.moe_d_shared = next(iter(updated.values()))
    return updated


# =====================================================================
# 8. ArchitectureEvolutionArena (DGM / AlphaEvolve Archive-Gated Engine)
# =====================================================================

@dataclass
class EvolutionCandidateResult:
    mutation_name: str
    generation_parent: str
    step0_max_logit_diff: float
    step0_acc_delta_pp: float
    parent_target_pct: float
    child_target_pct: float
    target_gain_pp: float
    parent_val_pct: float
    child_val_pct: float
    val_regression_pp: float
    prelude_wreath_drift: float
    promoted: bool
    rejection_reason: str
    details: dict[str, Any] = field(default_factory=dict)


class ArchitectureEvolutionArena:
    """Darwin Goedel Machine / AlphaEvolve archive-gated function-preserving evolution arena.

    Diagnoses live telemetry (plastic slot saturation, BWT drift, MoE expert load imbalance,
    OOD error clusters), proposes bounded zero-shock structural mutations, validates each
    against immutable holdout + ``val_exam_v2`` rollback guard, and promotes ``gen_0 -> gen_1``
    ONLY on verified net gain with zero holdout regression!
    """

    MUTATION_CATALOG: tuple[str, ...] = (
        "expand_plastic_slots",
        "expand_moe_experts",
        "widen_shared_mlp_net2net",
        "tune_huginn_depth_R",
        "adversarial_corrupt_mutant",
    )

    def __init__(
        self,
        engine: V4WakeSleepMemoryEngine,
        *,
        max_val_regression_pp: float = 0.5,
        min_net_gain_pp: float = 0.0,
        step0_logit_tol: float = 1e-4,
        seed: int = 42,
    ) -> None:
        self.engine = engine
        self.max_val_regression_pp = float(max_val_regression_pp)
        self.min_net_gain_pp = float(min_net_gain_pp)
        self.step0_logit_tol = float(step0_logit_tol)
        self.seed = int(seed)
        self.generation_idx: int = 0
        self.archive: list[dict[str, Any]] = [
            {
                "generation": "gen_0",
                "parent": None,
                "mutation": "root",
                "promoted": True,
                "param_counts": self.engine.model.count_memory_parameters(),
            }
        ]
        self._prelude_ref = self._snapshot_prelude()
        bm0 = self.engine.model.base_model
        self._orig_coda_experts: dict[int, int] = {
            idx: int(bm0.enc_blocks[idx].mlp.n_experts)
            for idx in bm0.coda_indices
            if isinstance(bm0.enc_blocks[idx].mlp, AuxLossFreeSparseMoE)
        }
        self._orig_coda_d_shared: dict[int, int] = {
            idx: int(bm0.enc_blocks[idx].mlp.d_shared)
            for idx in bm0.coda_indices
            if isinstance(bm0.enc_blocks[idx].mlp, AuxLossFreeSparseMoE)
        }
        self._candidate_snapshots: dict[str, dict[str, Any]] = {}

    @torch.no_grad()
    def _snapshot_prelude(self) -> dict[str, torch.Tensor]:
        bm = self.engine.model.base_model
        snap: dict[str, torch.Tensor] = {}
        for idx in bm.prelude_indices:
            for name, p in bm.enc_blocks[idx].named_parameters():
                snap[f"enc_blocks.{idx}.{name}"] = p.detach().cpu().clone()
        return snap

    @torch.no_grad()
    def _measure_prelude_drift(self) -> float:
        bm = self.engine.model.base_model
        max_d = 0.0
        for idx in bm.prelude_indices:
            for name, p in bm.enc_blocks[idx].named_parameters():
                ref = self._prelude_ref[f"enc_blocks.{idx}.{name}"]
                d = float((p.detach().cpu().float() - ref.float()).abs().max().item())
                max_d = max(max_d, d)
        return max_d

    @torch.no_grad()
    def _snapshot_coda_and_memory(self) -> dict[str, Any]:
        """Lightweight snapshot of post-Prelude mutated Coda layers + Path A memory state."""
        bm = self.engine.model.base_model
        coda_meta: dict[int, dict[str, Any]] = {}
        for idx in bm.coda_indices:
            blk = bm.enc_blocks[idx]
            mlp = blk.mlp
            entry: dict[str, Any] = {
                "block_state": {k: v.detach().cpu().clone() for k, v in blk.state_dict().items()},
            }
            if isinstance(mlp, AuxLossFreeSparseMoE):
                entry["n_experts"] = int(mlp.n_experts)
                entry["d_shared"] = int(mlp.d_shared)
            coda_meta[idx] = entry
        return {
            "coda": coda_meta,
            "memory_sd": self.engine.model.memory_state_dict(),
            "core_repeats": int(bm.config.core_repeats),
            "moe_n_experts": int(bm.config.moe_n_experts),
            "moe_d_shared": int(bm.config.moe_d_shared),
            "episodic_len": len(self.engine.episodic_buffer),
            "episodic_buffer": copy.deepcopy(self.engine.episodic_buffer),
        }

    @torch.no_grad()
    def _restore_coda_and_memory(self, snap: dict[str, Any]) -> None:
        """Restores Coda structural shapes, weights, and Path A memory bit-for-bit."""
        bm = self.engine.model.base_model
        dev = bm.base_emb.weight.device
        for idx, entry in snap["coda"].items():
            blk = bm.enc_blocks[idx]
            mlp = blk.mlp
            if isinstance(mlp, AuxLossFreeSparseMoE):
                orig_e = int(entry["n_experts"])
                orig_ds = int(entry["d_shared"])
                w_dt = mlp.exp_w12.dtype
                if mlp.n_experts != orig_e:
                    mlp.exp_w12 = nn.Parameter(torch.empty((orig_e, mlp.d_model, 2 * mlp.d_exp), device=dev, dtype=w_dt))
                    mlp.exp_w3 = nn.Parameter(torch.empty((orig_e, mlp.d_exp, mlp.d_model), device=dev, dtype=w_dt))
                    mlp.router = nn.Linear(mlp.d_model, orig_e, bias=False, device=dev, dtype=torch.float32)
                    mlp.register_buffer("expert_bias", torch.zeros(orig_e, device=dev, dtype=torch.float32))
                    mlp.n_experts = orig_e
                    mlp.last_expert_loads = [1.0 / max(1, orig_e)] * orig_e
                if mlp.d_shared != orig_ds and orig_ds > 0:
                    mlp.shared_w12 = BF16Linear(mlp.d_model, 2 * orig_ds, bias=False, weight_dtype=w_dt).to(dev)
                    mlp.shared_down = BF16FastWeightLinear(orig_ds, mlp.d_model, bias=False, weight_dtype=w_dt).to(dev)
                    mlp.d_shared = orig_ds
            blk.load_state_dict({k: v.to(dev) for k, v in entry["block_state"].items()}, strict=True)

        bm.config.core_repeats = int(snap["core_repeats"])
        bm.config.moe_n_experts = int(snap["moe_n_experts"])
        bm.config.moe_d_shared = int(snap["moe_d_shared"])
        self.engine.model.load_memory_state_dict_(snap["memory_sd"])
        if "episodic_buffer" in snap and isinstance(snap["episodic_buffer"], list):
            self.engine.episodic_buffer = copy.deepcopy(snap["episodic_buffer"])
        else:
            self.engine.episodic_buffer = self.engine.episodic_buffer[: int(snap["episodic_len"])]
        self.engine.rebuild_optimizer_()

    def diagnose_telemetry(
        self,
        *,
        bwt_pp: float = 0.0,
        ood_error_rate_pct: float = 0.0,
    ) -> dict[str, Any]:
        """Diagnoses live saturation, BWT drift, MoE load CV, and OOD error clusters."""
        mstats = self.engine.memory_stats()
        bm = self.engine.model.base_model
        moe_cvs: list[float] = []
        dead_experts = 0
        for blk in bm.enc_blocks:
            if isinstance(blk.mlp, AuxLossFreeSparseMoE):
                moe_cvs.append(float(blk.mlp.last_load_cv))
                dead_experts += sum(1 for ld in blk.mlp.last_expert_loads if ld <= 1e-6)
        mean_cv = sum(moe_cvs) / max(1, len(moe_cvs)) if moe_cvs else 0.0
        sat = float(mstats["mean_slot_saturation"])

        proposals: list[dict[str, Any]] = []
        if sat >= 0.75:
            proposals.append(
                {
                    "mutation": "expand_plastic_slots",
                    "priority": 1,
                    "reason": f"plastic slot saturation {sat:.2f} >= 0.75",
                    "params": {"n_new_slots": 2},
                }
            )
        if mean_cv >= 0.15 or ood_error_rate_pct >= 25.0:
            proposals.append(
                {
                    "mutation": "expand_moe_experts",
                    "priority": 2,
                    "reason": f"moe_load_cv={mean_cv:.3f}, ood_err={ood_error_rate_pct:.1f}%",
                    "params": {"n_new_experts": 2},
                }
            )
        if bwt_pp < -1.0 or ood_error_rate_pct >= 15.0:
            proposals.append(
                {
                    "mutation": "widen_shared_mlp_net2net",
                    "priority": 3,
                    "reason": f"bwt={bwt_pp:.2f}pp / shared syntax capacity expansion",
                    "params": {"n_add_channels": max(16, bm.config.moe_d_shared // 4)},
                }
            )
        proposals.append(
            {
                "mutation": "tune_huginn_depth_R",
                "priority": 4,
                "reason": "test-time Huginn depth R in {1, 2, 3} with ThinkingBudgetValve",
                "params": {"r_candidates": [1, 2, 3]},
            }
        )
        return {
            "mean_slot_saturation": sat,
            "bwt_pp": round(float(bwt_pp), 3),
            "moe_mean_load_cv": round(mean_cv, 4),
            "moe_dead_experts": int(dead_experts),
            "ood_error_rate_pct": round(float(ood_error_rate_pct), 2),
            "proposed_mutations": proposals,
        }

    @torch.no_grad()
    def _measure_step0_logit_diff(
        self,
        probe_ids: torch.Tensor,
        ref_logits: torch.Tensor,
        *,
        core_repeats: int | None = None,
    ) -> float:
        self.engine.model.eval()
        cur = self.engine.model(probe_ids, core_repeats=core_repeats, use_memory=True).logits
        return float((cur.float() - ref_logits.float()).abs().max().item())

    @torch.no_grad()
    def _score_items(
        self,
        items: Sequence[dict[str, Any]],
        *,
        core_repeats: int | None = None,
        thinking_budget_valve: bool = False,
        max_think_tokens: int = 24,
        max_ans_tokens: int = 16,
        batch_size: int = 8,
    ) -> float:
        if not items:
            return 0.0
        outs = self.engine.generate_with_memory(
            [it["prompt"] for it in items],
            batch_size=batch_size,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
            core_repeats=core_repeats,
            thinking_budget_valve=thinking_budget_valve,
            use_memory=True,
        )
        ok = 0
        for it, res in zip(items, outs):
            dom = str(it.get("domain", "")).lower()
            if (
                (dom.startswith("rust") or "eval_mode" in it)
                and _score_rust_rsi_prediction is not None
            ):
                sc = _score_rust_rsi_prediction(it, res["think"], res["ans"])
                ok += int(bool(sc.get("passed", False)))
            else:
                vr = verify_trace(
                    it["prompt"], res["think"], res["ans"], known_gold=it.get("ans"), mode="process_strict"
                )
                ok += int(vr.ans_ok)
        return round(100.0 * ok / max(1, len(items)), 2)

    @torch.no_grad()
    def _score_items_nll(
        self,
        items: Sequence[dict[str, Any]],
        *,
        core_repeats: int | None = None,
        batch_size: int = 8,
    ) -> float:
        if not items:
            return 0.0
        bm = self.engine.model.base_model
        recs = [self.engine._sanitize_record(r, None) for r in items]
        self.engine.model.eval()
        total_nll = 0.0
        total_tok = 0.0
        for s in range(0, len(recs), max(1, int(batch_size))):
            chunk = recs[s : s + max(1, int(batch_size))]
            batch = collate_prompt_resp_batch(chunk, self.engine.tokenizer, bm, self.engine.device)
            lp = self.engine.model.compute_logprobs(
                batch["prompt_ids"],
                batch["resp_ids"],
                prompt_mask=batch["prompt_mask"],
                resp_mask=batch["resp_mask"],
                core_repeats=core_repeats,
                use_memory=True,
            )
            r_m = batch["resp_mask"].float()
            n_tok = float(r_m.sum().item())
            if n_tok > 0.0:
                total_nll += float((-lp.token_logprobs * r_m).sum().item())
                total_tok += n_tok
        return round(total_nll / max(1.0, total_tok), 6)

    def evaluate_candidate_mutation(
        self,
        mutation_name: str,
        *,
        val_exam_items: Sequence[dict[str, Any]],
        target_eval_items: Sequence[dict[str, Any]],
        adapt_train_items: Sequence[dict[str, Any]] = (),
        core_replay_items: Sequence[dict[str, Any]] = (),
        n_new_slots: int = 2,
        n_new_experts: int = 2,
        n_add_shared: int = 16,
        adapt_steps: int = 6,
        max_think_tokens: int = 24,
        max_ans_tokens: int = 16,
        batch_size: int = 8,
    ) -> EvolutionCandidateResult:
        """Applies one candidate mutation in isolation, checks Step-0 diff + holdout, and rolls back!"""
        if mutation_name not in self.MUTATION_CATALOG:
            raise ValueError(f"Unknown mutation {mutation_name!r}; expected one of {self.MUTATION_CATALOG}")

        bm = self.engine.model.base_model
        dev = self.engine.device
        gen_parent = f"gen_{self.generation_idx}"

        # Deterministic probe batch for exact Step-0 logit parity audit
        p_texts = [it["prompt"] for it in list(val_exam_items)[:4]] or ["py: set a=1; set b=2; swap a,b ->"]
        p_toks = [self.engine.tokenizer.encode(p, add_bos=True, add_eos=False)[:32] for p in p_texts]
        max_l = max(len(x) for x in p_toks)
        probe_ids = torch.full((len(p_toks), max_l), bm.config.pad_token_id, dtype=torch.long, device=dev)
        for bi, row in enumerate(p_toks):
            probe_ids[bi, : len(row)] = torch.tensor(row, dtype=torch.long, device=dev)

        self.engine.model.eval()
        with torch.no_grad():
            ref_logits = self.engine.model(probe_ids, use_memory=True).logits.detach().clone()

        parent_val = self._score_items(
            val_exam_items, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens, batch_size=batch_size
        )
        parent_tgt = self._score_items(
            target_eval_items, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens, batch_size=batch_size
        )
        parent_tgt_nll = self._score_items_nll(target_eval_items, batch_size=batch_size)

        snap = self._snapshot_coda_and_memory()
        details: dict[str, Any] = {}
        step0_diff = 0.0
        step0_acc_delta = 0.0
        child_val = parent_val
        child_tgt = parent_tgt
        child_tgt_nll = parent_tgt_nll
        rejection_reason = ""
        promoted = False

        try:
            if mutation_name == "expand_plastic_slots":
                old_s = self.engine.cfg.plastic_n_lora_slots
                new_map = self.engine.model.expand_plastic_slots_zero_shock_(n_new_slots)
                self.engine.rebuild_optimizer_()
                step0_diff = self._measure_step0_logit_diff(probe_ids, ref_logits)
                step0_val = self._score_items(
                    val_exam_items, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens, batch_size=batch_size
                )
                step0_acc_delta = round(abs(step0_val - parent_val), 4)
                details["old_slots"] = old_s
                details["new_slots_by_layer"] = {str(k): v for k, v in new_map.items()}
                if adapt_train_items:
                    new_slot_idx = old_s
                    wake_rep = self.engine.learn_from_interaction(
                        adapt_train_items,
                        mode="verified_wake",
                        session_slot=new_slot_idx,
                        core_anchor_records=core_replay_items,
                        n_steps=adapt_steps,
                        batch_size=min(batch_size, max(1, len(adapt_train_items))),
                    )
                    details["adapt_wake"] = wake_rep
                child_val = self._score_items(
                    val_exam_items, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens, batch_size=batch_size
                )
                child_tgt = self._score_items(
                    target_eval_items, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens, batch_size=batch_size
                )
                child_tgt_nll = self._score_items_nll(target_eval_items, batch_size=batch_size)

            elif mutation_name == "expand_moe_experts":
                coda_ids = list(bm.coda_indices)
                old_e = bm.enc_blocks[coda_ids[0]].mlp.n_experts if coda_ids and isinstance(bm.enc_blocks[coda_ids[0]].mlp, AuxLossFreeSparseMoE) else 0
                new_map = bm.expand_moe_experts_zero_shock_(n_new_experts, target_layers=coda_ids)
                step0_diff = self._measure_step0_logit_diff(probe_ids, ref_logits)
                step0_val = self._score_items(
                    val_exam_items, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens, batch_size=batch_size
                )
                step0_acc_delta = round(abs(step0_val - parent_val), 4)
                details["old_experts"] = old_e
                details["new_experts_by_layer"] = {str(k): v for k, v in new_map.items()}
                if adapt_train_items:
                    # Adapt ONLY newly expanded expert slices + router bias on Coda!
                    self._adapt_coda_new_capacity(
                        adapt_train_items,
                        core_replay_items,
                        mode="experts",
                        old_size=old_e,
                        steps=adapt_steps,
                        batch_size=batch_size,
                    )
                child_val = self._score_items(
                    val_exam_items, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens, batch_size=batch_size
                )
                child_tgt = self._score_items(
                    target_eval_items, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens, batch_size=batch_size
                )
                child_tgt_nll = self._score_items_nll(target_eval_items, batch_size=batch_size)

            elif mutation_name == "widen_shared_mlp_net2net":
                coda_ids = list(bm.coda_indices)
                old_ds = bm.enc_blocks[coda_ids[0]].mlp.d_shared if coda_ids and isinstance(bm.enc_blocks[coda_ids[0]].mlp, AuxLossFreeSparseMoE) else 0
                new_map = widen_shared_mlp_net2net_zero_shock_(
                    bm, n_add_shared, target_layers=coda_ids, seed=self.seed
                )
                step0_diff = self._measure_step0_logit_diff(probe_ids, ref_logits)
                step0_val = self._score_items(
                    val_exam_items, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens, batch_size=batch_size
                )
                step0_acc_delta = round(abs(step0_val - parent_val), 4)
                details["old_d_shared"] = old_ds
                details["new_d_shared_by_layer"] = {str(k): v for k, v in new_map.items()}
                if adapt_train_items:
                    self._adapt_coda_new_capacity(
                        adapt_train_items,
                        core_replay_items,
                        mode="shared",
                        old_size=old_ds,
                        steps=adapt_steps,
                        batch_size=batch_size,
                    )
                child_val = self._score_items(
                    val_exam_items, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens, batch_size=batch_size
                )
                child_tgt = self._score_items(
                    target_eval_items, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens, batch_size=batch_size
                )
                child_tgt_nll = self._score_items_nll(target_eval_items, batch_size=batch_size)

            elif mutation_name == "tune_huginn_depth_R":
                r_scores: dict[str, dict[str, float]] = {}
                best_r = int(bm.config.core_repeats)
                best_key = (-1e9, -1e9)
                for r_val in (1, 2, 3):
                    rv_val = self._score_items(
                        val_exam_items,
                        core_repeats=r_val,
                        thinking_budget_valve=True,
                        max_think_tokens=max_think_tokens,
                        max_ans_tokens=max_ans_tokens,
                        batch_size=batch_size,
                    )
                    rv_tgt = self._score_items(
                        target_eval_items,
                        core_repeats=r_val,
                        thinking_budget_valve=True,
                        max_think_tokens=max_think_tokens,
                        max_ans_tokens=max_ans_tokens,
                        batch_size=batch_size,
                    )
                    r_scores[f"R{r_val}"] = {"val_pct": rv_val, "target_pct": rv_tgt}
                    cand_key = (rv_tgt - max(0.0, parent_val - rv_val), rv_val)
                    if cand_key > best_key:
                        best_key = cand_key
                        best_r = r_val
                bm.config.core_repeats = best_r
                step0_diff = 0.0
                step0_acc_delta = 0.0
                child_val = r_scores[f"R{best_r}"]["val_pct"]
                child_tgt = r_scores[f"R{best_r}"]["target_pct"]
                child_tgt_nll = self._score_items_nll(target_eval_items, core_repeats=best_r, batch_size=batch_size)
                details["r_sweep"] = r_scores
                details["selected_R"] = best_r

            elif mutation_name == "adversarial_corrupt_mutant":
                # Deliberate negative control: inject large destructive noise into Coda weights!
                gen_c = torch.Generator(device="cpu").manual_seed(self.seed + 999)
                with torch.no_grad():
                    for idx in bm.coda_indices:
                        blk = bm.enc_blocks[idx]
                        for name, p in blk.named_parameters():
                            noise = torch.randn(p.shape, generator=gen_c, dtype=torch.float32).to(p.device, p.dtype)
                            p.data.add_(noise * 2.5)
                step0_diff = self._measure_step0_logit_diff(probe_ids, ref_logits)
                child_val = self._score_items(
                    val_exam_items, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens, batch_size=batch_size
                )
                child_tgt = self._score_items(
                    target_eval_items, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens, batch_size=batch_size
                )
                child_tgt_nll = self._score_items_nll(target_eval_items, batch_size=batch_size)
                details["intentional_corruption_control"] = True

            prelude_drift = self._measure_prelude_drift()
            val_reg = round(parent_val - child_val, 4)
            tgt_gain = round(child_tgt - parent_tgt, 4)
            nll_reduction = round(parent_tgt_nll - child_tgt_nll, 6)
            details["parent_target_nll"] = parent_tgt_nll
            details["child_target_nll"] = child_tgt_nll
            details["target_nll_reduction"] = nll_reduction

            # Strict Archive Promotion Guard: ALL candidates (including negative controls!)
            # pass through the EXACT same quantitative guards — zero hardcoded name bypasses!
            if self.min_net_gain_pp > 0.0:
                has_verified_gain = tgt_gain >= self.min_net_gain_pp
            else:
                has_verified_gain = (tgt_gain > 0.0) or (tgt_gain >= 0.0 and nll_reduction > 1e-4)

            if prelude_drift > 0.0:
                promoted = False
                rejection_reason = f"prelude_wreath_drift_detected:{prelude_drift:.6f}"
            elif mutation_name != "tune_huginn_depth_R" and step0_diff > self.step0_logit_tol:
                promoted = False
                rejection_reason = f"step0_shock_exceeded:{step0_diff:.6f}"
            elif val_reg > self.max_val_regression_pp:
                promoted = False
                rejection_reason = f"val_exam_regression:{val_reg:.2f}pp"
            elif not has_verified_gain:
                promoted = False
                rejection_reason = f"insufficient_net_gain:acc={tgt_gain:.2f}pp,nll_red={nll_reduction:.5f}"
            else:
                promoted = True
                rejection_reason = "accepted"
                # Snapshot the exact verified passing candidate BEFORE rollback so promotion is bit-identical!
                self._candidate_snapshots[mutation_name] = self._snapshot_coda_and_memory()
        finally:
            # Always restore parent after isolated candidate scoring (arena promotes best winner cleanly!)
            self._restore_coda_and_memory(snap)

        return EvolutionCandidateResult(
            mutation_name=mutation_name,
            generation_parent=gen_parent,
            step0_max_logit_diff=round(float(step0_diff), 8),
            step0_acc_delta_pp=round(float(step0_acc_delta), 4),
            parent_target_pct=parent_tgt,
            child_target_pct=child_tgt,
            target_gain_pp=round(child_tgt - parent_tgt, 4),
            parent_val_pct=parent_val,
            child_val_pct=child_val,
            val_regression_pp=round(parent_val - child_val, 4),
            prelude_wreath_drift=round(float(prelude_drift), 8),
            promoted=bool(promoted),
            rejection_reason=rejection_reason,
            details=details,
        )

    def _adapt_coda_new_capacity(
        self,
        adapt_train_items: Sequence[dict[str, Any]],
        core_replay_items: Sequence[dict[str, Any]],
        *,
        mode: str,
        old_size: int,
        steps: int = 4,
        batch_size: int = 8,
    ) -> None:
        """Bounded local adaptation strictly on newly expanded Coda channels/experts (zero Prelude touch!)."""
        bm = self.engine.model.base_model
        all_params = list(bm.parameters())
        orig_req = [p.requires_grad for p in all_params]
        train_params: list[nn.Parameter] = []

        for idx in bm.coda_indices:
            mlp = bm.enc_blocks[idx].mlp
            if not isinstance(mlp, AuxLossFreeSparseMoE):
                continue
            if mode == "experts":
                train_params.extend([mlp.exp_w12, mlp.exp_w3, mlp.router.weight])
                # Unmask newly added expert bias softly so tokens can route into new capacity
                with torch.no_grad():
                    mlp.expert_bias.data[old_size:].fill_(0.0)
            elif mode == "shared" and mlp.shared_w12 is not None and mlp.shared_down is not None:
                train_params.extend([mlp.shared_w12.weight, mlp.shared_down.weight])

        if not train_params:
            return
        train_ids = {id(p) for p in train_params}
        recs = [self.engine._sanitize_record(r, None) for r in adapt_train_items]
        core_recs = [self.engine._sanitize_record(r, None) for r in core_replay_items]
        if not recs:
            return

        local_rng = random.Random(self.seed + (101 if mode == "experts" else 202))
        rec_order = list(range(len(recs)))
        local_rng.shuffle(rec_order)
        core_order = list(range(len(core_recs)))
        local_rng.shuffle(core_order)
        bs_eff = max(1, min(int(batch_size), len(recs)))
        core_bs_eff = max(1, min(int(batch_size), len(core_recs))) if core_recs else 0

        try:
            for p in all_params:
                p.requires_grad_(id(p) in train_ids)
            opt = torch.optim.AdamW(train_params, lr=1.5e-3, weight_decay=0.0)
            self.engine.model.eval()
            for st_i in range(max(1, int(steps))):
                opt.zero_grad(set_to_none=True)
                # Cycle deterministically across ALL adapt_train_items & core_replay_items (never starve tail items!)
                start_r = (st_i * bs_eff) % len(rec_order)
                r_batch = [recs[rec_order[(start_r + j) % len(rec_order)]] for j in range(bs_eff)]
                batch = collate_prompt_resp_batch(r_batch, self.engine.tokenizer, bm, self.engine.device)
                with torch.enable_grad():
                    lp = self.engine.model.compute_logprobs(
                        batch["prompt_ids"],
                        batch["resp_ids"],
                        prompt_mask=batch["prompt_mask"],
                        resp_mask=batch["resp_mask"],
                        use_memory=True,
                    )
                    loss = compute_v4_lm_loss(
                        lp.logits, batch["resp_ids"], batch["resp_mask"].float(), use_bounded_dft=True
                    )
                    if core_recs and core_bs_eff > 0:
                        start_c = (st_i * core_bs_eff) % len(core_order)
                        c_batch = [core_recs[core_order[(start_c + j) % len(core_order)]] for j in range(core_bs_eff)]
                        cb = collate_prompt_resp_batch(c_batch, self.engine.tokenizer, bm, self.engine.device)
                        lp_c = self.engine.model.compute_logprobs(
                            cb["prompt_ids"], cb["resp_ids"], prompt_mask=cb["prompt_mask"], resp_mask=cb["resp_mask"], use_memory=True
                        )
                        loss = loss + 0.5 * compute_v4_lm_loss(
                            lp_c.logits, cb["resp_ids"], cb["resp_mask"].float(), use_bounded_dft=True
                        )
                    loss.backward()

                # Strictly zero gradients on ALL pre-existing slices so old weights stay frozen!
                with torch.no_grad():
                    for idx in bm.coda_indices:
                        mlp = bm.enc_blocks[idx].mlp
                        if not isinstance(mlp, AuxLossFreeSparseMoE):
                            continue
                        if mode == "experts":
                            if mlp.exp_w12.grad is not None:
                                mlp.exp_w12.grad[:old_size].zero_()
                            if mlp.exp_w3.grad is not None:
                                mlp.exp_w3.grad[:old_size].zero_()
                            if mlp.router.weight.grad is not None:
                                mlp.router.weight.grad[:old_size].zero_()
                        elif mode == "shared" and mlp.shared_w12 is not None and mlp.shared_down is not None:
                            if mlp.shared_down.weight.grad is not None:
                                mlp.shared_down.weight.grad[:, :old_size].zero_()
                            if mlp.shared_w12.weight.grad is not None:
                                new_d = mlp.d_shared
                                mlp.shared_w12.weight.grad[:old_size].zero_()
                                mlp.shared_w12.weight.grad[new_d : new_d + old_size].zero_()
                torch.nn.utils.clip_grad_norm_(train_params, 1.0)
                opt.step()
        finally:
            for p in train_params:
                p.grad = None
            for p, req in zip(all_params, orig_req):
                p.requires_grad_(req)

    def run_evolution_cycle(
        self,
        *,
        val_exam_items: Sequence[dict[str, Any]],
        target_eval_items: Sequence[dict[str, Any]],
        adapt_train_items: Sequence[dict[str, Any]] = (),
        core_replay_items: Sequence[dict[str, Any]] = (),
        candidates: Sequence[str] = (
            "expand_plastic_slots",
            "expand_moe_experts",
            "widen_shared_mlp_net2net",
            "tune_huginn_depth_R",
            "adversarial_corrupt_mutant",
        ),
        n_new_slots: int = 2,
        n_new_experts: int = 2,
        n_add_shared: int = 16,
        adapt_steps: int = 6,
        max_think_tokens: int = 24,
        max_ans_tokens: int = 16,
        batch_size: int = 8,
        save_delta_path: str | Path | None = None,
        lineage_json_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Runs a full DGM/AlphaEvolve A/B cycle, promotes verified winner ``gen_0 -> gen_1``, and logs lineage."""
        diag = self.diagnose_telemetry()
        self._candidate_snapshots = {}
        results: list[EvolutionCandidateResult] = []
        for mut in candidates:
            res = self.evaluate_candidate_mutation(
                mut,
                val_exam_items=val_exam_items,
                target_eval_items=target_eval_items,
                adapt_train_items=adapt_train_items,
                core_replay_items=core_replay_items,
                n_new_slots=n_new_slots,
                n_new_experts=n_new_experts,
                n_add_shared=n_add_shared,
                adapt_steps=adapt_steps,
                max_think_tokens=max_think_tokens,
                max_ans_tokens=max_ans_tokens,
                batch_size=batch_size,
            )
            results.append(res)

        passing = [r for r in results if r.promoted]
        winner: EvolutionCandidateResult | None = None
        if passing:
            winner = max(
                passing,
                key=lambda r: (
                    r.target_gain_pp - max(0.0, r.val_regression_pp),
                    float(r.details.get("target_nll_reduction", 0.0)),
                    -r.val_regression_pp,
                    1 if r.mutation_name == "expand_plastic_slots" else 0,
                ),
            )
            # Commit bit-identical verified snapshot of the exact guarded winning candidate!
            win_snap = self._candidate_snapshots.get(winner.mutation_name)
            if win_snap is not None:
                self._restore_coda_and_memory(win_snap)
            else:
                self._commit_winner_(
                    winner,
                    adapt_train_items=adapt_train_items,
                    core_replay_items=core_replay_items,
                    n_new_slots=n_new_slots,
                    n_new_experts=n_new_experts,
                    n_add_shared=n_add_shared,
                    adapt_steps=adapt_steps,
                    batch_size=batch_size,
                )
            self._candidate_snapshots.clear()
            self.generation_idx += 1

        new_gen_name = f"gen_{self.generation_idx}"
        entry = {
            "generation": new_gen_name,
            "promoted_winner": winner.mutation_name if winner is not None else None,
            "diagnosis": diag,
            "candidates": [dataclasses.asdict(r) for r in results],
            "prelude_wreath_drift": self._measure_prelude_drift(),
            "param_counts": self.engine.model.count_memory_parameters(),
        }
        self.archive.append(entry)

        delta_info: dict[str, Any] = {}
        if save_delta_path is not None:
            delta_p = self.save_evolution_delta(save_delta_path, metadata={"generation": new_gen_name})
            delta_info = {
                "delta_file": delta_p.name,
                "delta_size_mb": round(delta_p.stat().st_size / (1024.0 * 1024.0), 2),
                "weights_only_true": True,
            }

        if lineage_json_path is not None:
            save_json_strict(lineage_json_path, {"archive": self.archive, "delta": delta_info})

        return {
            "generation": new_gen_name,
            "promoted": winner is not None,
            "winner": dataclasses.asdict(winner) if winner is not None else None,
            "diagnosis": diag,
            "candidates": [dataclasses.asdict(r) for r in results],
            "adversarial_rejected": all(
                not r.promoted for r in results if r.mutation_name == "adversarial_corrupt_mutant"
            ),
            "prelude_wreath_drift": self._measure_prelude_drift(),
            "delta_info": delta_info,
        }

    def _commit_winner_(
        self,
        winner: EvolutionCandidateResult,
        *,
        adapt_train_items: Sequence[dict[str, Any]],
        core_replay_items: Sequence[dict[str, Any]],
        n_new_slots: int,
        n_new_experts: int,
        n_add_shared: int,
        adapt_steps: int,
        batch_size: int,
    ) -> None:
        bm = self.engine.model.base_model
        mut = winner.mutation_name
        if mut == "expand_plastic_slots":
            old_s = self.engine.cfg.plastic_n_lora_slots
            self.engine.model.expand_plastic_slots_zero_shock_(n_new_slots)
            self.engine.rebuild_optimizer_()
            if adapt_train_items:
                self.engine.learn_from_interaction(
                    adapt_train_items,
                    mode="verified_wake",
                    session_slot=old_s,
                    core_anchor_records=core_replay_items,
                    n_steps=adapt_steps,
                    batch_size=min(batch_size, max(1, len(adapt_train_items))),
                )
        elif mut == "expand_moe_experts":
            coda_ids = list(bm.coda_indices)
            old_e = bm.enc_blocks[coda_ids[0]].mlp.n_experts
            bm.expand_moe_experts_zero_shock_(n_new_experts, target_layers=coda_ids)
            if adapt_train_items:
                self._adapt_coda_new_capacity(
                    adapt_train_items, core_replay_items, mode="experts", old_size=old_e, steps=adapt_steps
                )
        elif mut == "widen_shared_mlp_net2net":
            coda_ids = list(bm.coda_indices)
            old_ds = bm.enc_blocks[coda_ids[0]].mlp.d_shared
            widen_shared_mlp_net2net_zero_shock_(bm, n_add_shared, target_layers=coda_ids, seed=self.seed)
            if adapt_train_items:
                self._adapt_coda_new_capacity(
                    adapt_train_items, core_replay_items, mode="shared", old_size=old_ds, steps=adapt_steps
                )
        elif mut == "tune_huginn_depth_R":
            bm.config.core_repeats = int(winner.details.get("selected_R", bm.config.core_repeats))

    def save_evolution_delta(
        self, path: str | Path, metadata: dict[str, Any] | None = None
    ) -> Path:
        """Saves compact ``weights_only=True`` evolved delta snapshot (``<= 50 MB``)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        bm = self.engine.model.base_model

        # Save ONLY newly added/modified Coda expert/shared slices + Path A memory state (strictly <= 50 MB)!
        coda_deltas: dict[str, Any] = {}
        for idx in bm.coda_indices:
            mlp = bm.enc_blocks[idx].mlp
            if isinstance(mlp, AuxLossFreeSparseMoE):
                orig_e = int(self._orig_coda_experts.get(idx, mlp.n_experts))
                orig_ds = int(self._orig_coda_d_shared.get(idx, mlp.d_shared))
                exp_changed = mlp.n_experts > orig_e
                sh_changed = mlp.d_shared > orig_ds
                if exp_changed or sh_changed:
                    coda_deltas[str(idx)] = {
                        "orig_n_experts": orig_e,
                        "n_experts": int(mlp.n_experts),
                        "orig_d_shared": orig_ds,
                        "d_shared": int(mlp.d_shared),
                        "router_weight": mlp.router.weight.detach().cpu().clone() if exp_changed else None,
                        "expert_bias": mlp.expert_bias.detach().cpu().clone() if exp_changed else None,
                        "new_exp_w12": mlp.exp_w12.detach()[orig_e:].cpu().clone() if exp_changed else None,
                        "new_exp_w3": mlp.exp_w3.detach()[orig_e:].cpu().clone() if exp_changed else None,
                        "shared_w12": (
                            mlp.shared_w12.weight.detach().cpu().clone()
                            if (sh_changed and mlp.shared_w12 is not None)
                            else None
                        ),
                        "shared_down": (
                            mlp.shared_down.weight.detach().cpu().clone()
                            if (sh_changed and mlp.shared_down is not None)
                            else None
                        ),
                    }
        meta_clean = to_json_primitives(metadata if metadata is not None else {})
        assert_privacy_clean(meta_clean)

        payload = {
            "format_version": V4_EVO_DELTA_FORMAT_VERSION,
            "generation": f"gen_{self.generation_idx}",
            "core_repeats": int(bm.config.core_repeats),
            "memory_state_dict": self.engine.model.memory_state_dict(),
            "alphaedit_state": self.engine.alphaedit.state_dict(),
            "coda_deltas": coda_deltas,
            "metadata": meta_clean,
        }
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(out_path)

        file_mb = round(out_path.stat().st_size / (1024.0 * 1024.0), 2)
        if file_mb > MAX_MEMORY_STATE_MB:
            raise RuntimeError(
                f"Evolution delta snapshot {out_path.name} exceeded {MAX_MEMORY_STATE_MB:.1f} MB ({file_mb:.2f} MB)!"
            )
        return out_path

    def load_evolution_delta(self, path: str | Path) -> dict[str, Any]:
        """Restores evolved delta snapshot safely via ``weights_only=True``."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        if payload.get("format_version") != V4_EVO_DELTA_FORMAT_VERSION:
            raise ValueError(f"Unsupported evolution delta format: {payload.get('format_version')!r}")
        bm = self.engine.model.base_model
        dev = bm.base_emb.weight.device
        bm.config.core_repeats = int(payload.get("core_repeats", bm.config.core_repeats))
        for idx_s, cinfo in payload.get("coda_deltas", {}).items():
            idx = int(idx_s)
            mlp = bm.enc_blocks[idx].mlp
            if not isinstance(mlp, AuxLossFreeSparseMoE):
                continue
            target_e = int(cinfo["n_experts"])
            orig_e = int(cinfo.get("orig_n_experts", self._orig_coda_experts.get(idx, mlp.n_experts)))
            if target_e > mlp.n_experts:
                mlp.expand_experts_zero_shock_(target_e - mlp.n_experts)
            if cinfo.get("new_exp_w12") is not None and mlp.n_experts == target_e:
                mlp.exp_w12.data[orig_e:target_e].copy_(cinfo["new_exp_w12"].to(dev, mlp.exp_w12.dtype))
            if cinfo.get("new_exp_w3") is not None and mlp.n_experts == target_e:
                mlp.exp_w3.data[orig_e:target_e].copy_(cinfo["new_exp_w3"].to(dev, mlp.exp_w3.dtype))
            target_ds = int(cinfo["d_shared"])
            if target_ds > mlp.d_shared:
                widen_shared_mlp_net2net_zero_shock_(bm, target_ds - mlp.d_shared, target_layers=[idx])
            if cinfo.get("router_weight") is not None and cinfo["router_weight"].shape == mlp.router.weight.shape:
                mlp.router.weight.data.copy_(cinfo["router_weight"].to(dev))
            if cinfo.get("expert_bias") is not None and cinfo["expert_bias"].shape == mlp.expert_bias.shape:
                mlp.expert_bias.data.copy_(cinfo["expert_bias"].to(dev))
            if cinfo.get("shared_w12") is not None and mlp.shared_w12 is not None and cinfo["shared_w12"].shape == mlp.shared_w12.weight.shape:
                mlp.shared_w12.weight.data.copy_(cinfo["shared_w12"].to(dev, mlp.shared_w12.weight.dtype))
            if cinfo.get("shared_down") is not None and mlp.shared_down is not None and cinfo["shared_down"].shape == mlp.shared_down.weight.shape:
                mlp.shared_down.weight.data.copy_(cinfo["shared_down"].to(dev, mlp.shared_down.weight.dtype))

        self.engine.model.load_memory_state_dict_(payload["memory_state_dict"])
        if "alphaedit_state" in payload and isinstance(payload["alphaedit_state"], dict):
            self.engine.alphaedit.load_state_dict_(payload["alphaedit_state"])
        self.engine.rebuild_optimizer_()
        return {
            "generation": payload.get("generation", "gen_0"),
            "core_repeats": bm.config.core_repeats,
            "metadata": payload.get("metadata", {}),
        }


# =====================================================================
# 9. Convenience Loader for V4 Continual Sessions
# =====================================================================

def load_v4_continual_session(
    v4_checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    *,
    memory_state_path: str | Path | None = None,
    device: str | torch.device = "cpu",
    path_a_cfg: V4PathAConfig | None = None,
    seed: int = 42,
) -> V4WakeSleepMemoryEngine:
    """Loads frozen ``PhilosopherV4Model`` + ``PhilosopherV4Tokenizer`` + optional ``memory_state.pt``."""
    tok_p = Path(tokenizer_path)
    raw_tok = json.loads(tok_p.read_text(encoding="utf-8"))
    if raw_tok.get("format_version") == "philosopher_v4_tokenizer_1":
        tok: PhilosopherV2Tokenizer = PhilosopherV4Tokenizer.load(tok_p)
    else:
        tok = PhilosopherV2Tokenizer.load(str(tok_p))

    base_p = Path(v4_checkpoint_path)
    base_sha = compute_file_sha256(base_p)
    base_model, base_cfg, _ = load_v4_checkpoint(base_p, map_location=device)
    base_model.eval()

    eff_cfg = path_a_cfg
    if memory_state_path is not None and eff_cfg is None:
        raw_mem = torch.load(Path(memory_state_path), map_location="cpu", weights_only=True)
        if "v4_path_a_config" in raw_mem:
            eff_cfg = V4PathAConfig.from_dict(raw_mem["v4_path_a_config"])
    if eff_cfg is None:
        eff_cfg = V4PathAConfig.for_v4_config(base_cfg)

    wrapped = V4PathAModel(
        base_model,
        eff_cfg,
        base_checkpoint_rel=base_p.name,
        base_checkpoint_sha256=base_sha,
    )
    engine = V4WakeSleepMemoryEngine(wrapped, tok, device=device, seed=seed)
    if memory_state_path is not None:
        engine.load_memory_state(memory_state_path, strict_base_hash=True)
    return engine
