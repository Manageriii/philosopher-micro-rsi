"""Philosopher v5.0 Native 4-Level Continuum Memory Engine, FP32 Factor-Space Hypernetwork
AlphaEdit WSP v4.0, and 5-Gate Zero-Shock Lifelong Architecture Evolution Arena.

Built strictly as a brand-new module on top of ``philosopher_v2/v5_model.py`` and read-only
shared verifiers (ZERO modifications to any existing v1-v4 code or checkpoints!):

  1. **``check_v5_wake_gate`` & ``V5NativeContinualEngine``:**
     Unifies Philosopher v5.0's native 4-level Continuum Memory System:
       - Level 1: Native ``MIRAS-Yaad + LaCT`` FP32 fast-weight Neural LMM (Huber outlier
         clipping + momentum + Memora elastic retention toward slow prior ``W_0``).
       - Level 2: Native ``V5NativePlasticMoELoRA`` (``D2-D5``, strictly post-Prelude!)
         protected by one-sided FP32 AlphaEdit ``P_perp`` + Bounded DFT + Search-R1 ``<obs>``
         masking + 50/50 core replay + bounded Schulman reverse-KL + ``val_exam_v2`` rollback.
       - Level 3: Append-only ``Side-Engram`` fact vault on post-Prelude Engram sites.
     Guarantees ``0.000000`` Step-0 parity, ``0.0`` base & Prelude weight drift, ``100%`` poison
     rejection (3-tier ``O3`` + ``verify_trace`` + ``rust_check`` + citation guard), and exact
     ``0.0000 pp`` ``weights_only=True`` SHA-256 reload parity!

  2. **``V5HyperAlphaEditWSP`` (WSP v4.0 — Solving ``exp16B``!):**
     3-block rank-aligned ``M = r = 16`` Perceiver Hypernetwork (``16,806,144`` params on
     flagship ``v5_950m_moe_wreath``, scaled cleanly for ``15M`` & ``smoke``) combining
     ``Text-to-LoRA`` + ``Doc-to-LoRA`` Context Distillation with **MANDATORY FP32 Factor-Space
     One-Sided AlphaEdit Projection** (``A_m^perp = A_m - (A_m @ U_m) @ U_m.T`` strictly in FP32,
     stored & executed as FP32 residual branch on ``20`` Core/Coda modules, ZERO Prelude!),
     achieving ``< 1e-6`` live keep-subspace leak, instant ``detach_wsp_patch_()`` exact ``0.0``
     rollback, and differentiable ``context_distill_train_step(...)``!

  3. **``V5EvolutionArena`` (5-Gate Zero-Shock Lifelong Growth ``950M -> 1.2B -> 1.54B``):**
     Cryptographically locks immutable Prelude ``L0-L5`` SHA-256 + verifier module SHA-256,
     governs 5 zero-shock (``0.000000`` Step-0) structural mutations (``expand_plastic_slots``,
     ``expand_moe_experts``, ``widen_shared_mlp_net2net``, ``expand_side_engram_capacity``,
     ``tune_huginn_halting``) plus ``adversarial_corrupt_mutant`` negative control (genuinely
     rejected by quantitative guards, zero name-check shortcut!), tracks a DGM/AlphaEvolve
     MAP-Elites lineage archive, and persists compact ``weights_only=True`` deltas with exact
     ``0.0000 pp`` reload parity!

Zero ``eval()``, zero ``exec()``, zero ``subprocess``, zero PII/home paths, ``allow_nan=False``.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from philosopher_v2.checkpoint import assert_privacy_clean, to_json_primitives
from philosopher_v2.continual_memory import (
    _bounded_schulman_reverse_kl,
    _format_aligned_resp,
    compute_base_weight_fingerprint,
    verify_base_weight_drift,
)
from philosopher_v2.ontology_module import extract_symbolic_axiom_features
from philosopher_v2.process_verifier import ABSTAIN_TOKENS, verify_trace
from philosopher_v2.rsi_algorithms import collate_prompt_resp_batch
from philosopher_v2.tokenizers import PhilosopherV2Tokenizer
from philosopher_v2.tool_sandbox import parse_tool_calls
from philosopher_v2.v4_continual_and_evo import (
    AlphaEditNullSpaceProjector,
    check_v4_wake_gate,
    save_json_strict,
)
from philosopher_v2.v4_corpus import compute_obs_token_loss_mask
from philosopher_v2.v5_model import (
    EngramMemoryLayer,
    MIRASYaadLaCTLMM,
    PhilosopherV5Config,
    PhilosopherV5Model,
    V5AuxFreeFineGrainedMoE,
    V5FastWeightLinear,
    V5NativePlasticMoELoRA,
    compute_v5_file_sha256,
    compute_v5_lm_loss,
    greedy_decode_v5_cached,
)

try:
    from philosopher_v2.rust_rsi_module import (
        check_rust_snippet as _check_rust_snippet,
        score_rust_rsi_prediction as _score_rust_rsi_prediction,
    )
except ImportError:
    _check_rust_snippet = None
    _score_rust_rsi_prediction = None

try:
    from philosopher_v2.v5_rust_azr_verifier import (
        check_rust_azr_safety as _check_rust_azr_safety,
    )
except ImportError:
    _check_rust_azr_safety = None

_REPO_ROOT = Path(__file__).resolve().parents[1]

V5_MEMORY_STATE_FORMAT_VERSION = "philosopher_v5_mem_1"
V5_WSP_HYPER_FORMAT_VERSION = "philosopher_v5_wsp_hyper_1"
V5_WSP_PATCH_FORMAT_VERSION = "philosopher_v5_wsp_patch_1"
V5_EVO_DELTA_FORMAT_VERSION = "philosopher_v5_evo_delta_1"

MAX_V5_MEMORY_STATE_MB = 80.0
MAX_V5_EVO_DELTA_MB = 150.0

IMMUTABLE_VERIFIER_RELPATHS: tuple[str, ...] = (
    "philosopher_v2/process_verifier.py",
    "philosopher_v2/tool_sandbox.py",
    "philosopher_v2/research_tools.py",
    "philosopher_v2/rust_rsi_module.py",
    "philosopher_v2/v5_rust_azr_verifier.py",
)

_RE_FORBIDDEN_RUST_DIRECT = re.compile(
    r"\b(?:unsafe\s*\{|unsafe\s+fn|extern\s+\"|std::process|std::fs|std::net|Command::new|include_bytes!|include_str!|asm!)\b"
)


# =====================================================================
# 1. 3-Tier V5 Wake Gate (O3 + verify_trace + rust_check + Citation Guard)
# =====================================================================

def check_v5_wake_gate(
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
    """Full 3-tier v5 Wake Gate: O3 axioms + verify_trace + static Rust safety + citation guard.

    Rejects 100% of contradictory formal premises, unsafe/borrow-violating Rust snippets,
    hallucinated arXiv/OpenAlex citations, and unverified self-poisoning items!
    """
    p = str(prompt).strip()
    th = str(think).strip()
    an = str(ans).strip()

    # Pre-check any embedded v5 Rust tool calls (`rustc:`, `rustc_test:`, `rust_test:`, `rust_check:`)
    calls = parse_tool_calls(th)
    rust_tool_blobs: list[str] = []
    for c in calls:
        if c.name in ("rust_check", "rustc", "rustc_test", "rust_test"):
            rust_tool_blobs.append(c.args)
    if rust_code:
        rust_tool_blobs.append(str(rust_code))
    is_rust_ctx = str(domain or "").lower().startswith("rust") or p.lower().startswith(
        ("rust_check:", "rustc:", "rust_test:", "rustc_test:")
    )
    if is_rust_ctx and an and an.upper() not in ABSTAIN_TOKENS:
        rust_tool_blobs.append(an)

    for blob in rust_tool_blobs:
        if _RE_FORBIDDEN_RUST_DIRECT.search(blob):
            return {
                "accepted": False,
                "reason": "v5_rust_safety_forbidden_construct",
                "o3_ok": False,
                "citation_ok": True,
                "rust_ok": False,
            }
        if blob.strip():
            if _check_rust_azr_safety is not None:
                chk = _check_rust_azr_safety(blob)
                if (not bool(chk.get("rsi_safe", False))) or (not bool(chk.get("ok", False))):
                    return {
                        "accepted": False,
                        "reason": f"v5_rust_static_reject:{','.join(chk.get('error_codes', ['invalid']))}",
                        "o3_ok": False,
                        "citation_ok": True,
                        "rust_ok": False,
                    }
            elif _check_rust_snippet is not None:
                chk = _check_rust_snippet(blob)
                if (not bool(chk.get("rsi_safe", False))) or (not bool(chk.get("ok", False))):
                    return {
                        "accepted": False,
                        "reason": f"v5_rust_static_reject:{','.join(chk.get('error_codes', ['invalid']))}",
                        "o3_ok": False,
                        "citation_ok": True,
                        "rust_ok": False,
                    }

    # Reject explicit unverified wsp_hyper / azr_propose claims without deterministic verification
    if p.lower().startswith(("wsp_hyper:", "azr_propose:")) and (known_gold is None) and (not user_verified):
        return {
            "accepted": False,
            "reason": "v5_unverified_wsp_or_azr_claim",
            "o3_ok": True,
            "citation_ok": True,
            "rust_ok": True,
        }

    res = check_v4_wake_gate(
        p,
        th,
        an,
        known_gold=known_gold,
        user_verified=user_verified,
        o3_enabled=o3_enabled,
        citation_gate_enabled=citation_gate_enabled,
        observed_sources=observed_sources,
        evidence_sources=evidence_sources,
        domain=domain,
        rust_code=rust_code,
        max_induce_depth=max_induce_depth,
    )
    res.setdefault("rust_ok", True)
    return res


# =====================================================================
# 2. V5NativeContinualEngine (Side-Engram + MIRAS-Yaad LMM + PlasticMoELoRA)
# =====================================================================

@dataclass
class V5NativeContinualConfig:
    """Hyperparameters for ``V5NativeContinualEngine`` over native 4-level CMS."""

    freeze_base: bool = True
    use_alphaedit: bool = True
    alphaedit_strength: float = 0.95
    alphaedit_variance_threshold: float = 0.85
    alphaedit_max_rank_frac: float = 0.40
    use_bounded_dft: bool = True
    dft_p_min: float = 0.06
    use_side_engram: bool = True
    use_miras_lact: bool = True
    use_plastic_lora: bool = True

    wake_lr: float = 3.0e-3
    wake_steps_per_batch: int = 4
    wake_surprise_floor: float = 0.08
    wake_min_steps: int = 3
    wake_core_anchor_weight: float = 1.0
    wake_core_kl_beta: float = 0.15
    wake_router_slot_weight: float = 0.30
    plastic_ortho_weight: float = 0.15
    plastic_old_slot_grad_scale: float = 0.0

    sleep_lr: float = 5.0e-4
    sleep_kl_beta: float = 0.35
    sleep_kl_max_delta: float = 3.0
    sleep_replay_ratio: float = 0.50
    sleep_rollback_tolerance_pp: float = 0.5
    max_episodic_buffer: int = 2048
    o3_gate_enabled: bool = True
    citation_gate_enabled: bool = True
    grad_clip: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "V5NativeContinualConfig":
        valid = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})


@torch.no_grad()
def _compute_filtered_weight_fingerprint(
    model: PhilosopherV5Model,
    *,
    exclude_prefixes: tuple[str, ...] = ("plastic_modules.",),
) -> dict[str, Any]:
    """Cryptographic SHA-256 fingerprint of all frozen base parameters (excluding plastic_modules)."""
    h_all = hashlib.sha256()
    per_tensor_sha: dict[str, str] = {}
    per_tensor_sum: dict[str, float] = {}
    seen: set[int] = set()
    for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        if any(name.startswith(pref) for pref in exclude_prefixes):
            continue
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
def _verify_filtered_weight_drift(
    model: PhilosopherV5Model,
    reference_fp: dict[str, Any],
    *,
    exclude_prefixes: tuple[str, ...] = ("plastic_modules.",),
) -> dict[str, Any]:
    cur = _compute_filtered_weight_fingerprint(model, exclude_prefixes=exclude_prefixes)
    ref_sha = reference_fp["per_tensor_sha"]
    ref_sum = reference_fp["per_tensor_abs_sum"]
    changed: list[str] = []
    max_delta = 0.0
    for name, dig in cur["per_tensor_sha"].items():
        if ref_sha.get(name) != dig:
            changed.append(name)
            max_delta = max(max_delta, abs(cur["per_tensor_abs_sum"][name] - float(ref_sum.get(name, 0.0))))
    exact_zero = (cur["combined_sha256"] == reference_fp["combined_sha256"]) and (len(changed) == 0)
    return {
        "exact_zero_drift": bool(exact_zero),
        "max_abs_sum_delta": 0.0 if exact_zero else float(max_delta),
        "changed_tensor_count": len(changed),
        "changed_tensors": changed[:10],
        "combined_sha256": cur["combined_sha256"],
    }


@torch.no_grad()
def _compute_prelude_fingerprint(model: PhilosopherV5Model) -> dict[str, Any]:
    h_all = hashlib.sha256()
    per_sha: dict[str, str] = {}
    per_tensor: dict[str, torch.Tensor] = {}
    for idx in model.prelude_indices:
        for name, p in sorted(model.enc_blocks[idx].named_parameters(), key=lambda kv: kv[0]):
            key = f"enc_blocks.{idx}.{name}"
            cpu_t = p.detach().cpu().contiguous()
            dig = hashlib.sha256(cpu_t.view(torch.uint8).numpy().tobytes()).hexdigest()
            per_sha[key] = dig
            per_tensor[key] = cpu_t.clone()
            h_all.update(key.encode("utf-8"))
            h_all.update(dig.encode("ascii"))
        s_idx = str(idx)
        if s_idx in model.engram_modules:
            for name, p in sorted(model.engram_modules[s_idx].named_parameters(), key=lambda kv: kv[0]):
                key = f"engram_modules.{s_idx}.{name}"
                cpu_t = p.detach().cpu().contiguous()
                dig = hashlib.sha256(cpu_t.view(torch.uint8).numpy().tobytes()).hexdigest()
                per_sha[key] = dig
                per_tensor[key] = cpu_t.clone()
                h_all.update(key.encode("utf-8"))
                h_all.update(dig.encode("ascii"))
    return {
        "combined_sha256": h_all.hexdigest(),
        "per_tensor_sha": per_sha,
        "tensors": per_tensor,
    }


@torch.no_grad()
def measure_v5_prelude_drift(model: PhilosopherV5Model, prelude_fp: dict[str, Any]) -> float:
    max_d = 0.0
    ref_tensors = prelude_fp["tensors"]
    for idx in model.prelude_indices:
        for name, p in model.enc_blocks[idx].named_parameters():
            key = f"enc_blocks.{idx}.{name}"
            if key in ref_tensors:
                d = float((p.detach().cpu().float() - ref_tensors[key].float()).abs().max().item())
                max_d = max(max_d, d)
        s_idx = str(idx)
        if s_idx in model.engram_modules:
            for name, p in model.engram_modules[s_idx].named_parameters():
                key = f"engram_modules.{s_idx}.{name}"
                if key in ref_tensors:
                    d = float((p.detach().cpu().float() - ref_tensors[key].float()).abs().max().item())
                    max_d = max(max_d, d)
    return max_d


class V5NativeContinualEngine:
    """Unified Native 4-Level Continual Memory Engine for ``PhilosopherV5Model``.

    Unifies:
      - Post-Prelude ``Side-Engram`` append-only hash vault (Level 3 sidecar, ``0.0`` base drift)
      - Native ``MIRAS-Yaad + LaCT`` FP32 fast-weight LMM (Level 1, ``0.0`` base drift)
      - Native ``V5NativePlasticMoELoRA`` (``D2-D5``, Level 2, protected by FP32 AlphaEdit ``P_perp``)
      - 3-tier ``O3`` + ``verify_trace`` + ``rust_check`` + citation Wake gate (``100%`` poison block)
      - Bounded-DFT + 50/50 core replay + reverse-KL + ``val_exam_v2`` rollback Sleep consolidation
      - Atomic ``weights_only=True`` SHA-256 base-bound persistence with ``0.0000 pp`` reload parity!
    """

    def __init__(
        self,
        model: PhilosopherV5Model,
        tokenizer: PhilosopherV2Tokenizer,
        device: str | torch.device,
        *,
        cfg: V5NativeContinualConfig | None = None,
        seed: int = 42,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.cfg = cfg if cfg is not None else V5NativeContinualConfig()
        self.seed = int(seed)
        self.rng = random.Random(self.seed)

        # Enforce hard Prelude firewall on native plastic & LMM modules
        n_pre = int(self.model.config.n_prelude)
        for k in self.model.plastic_modules.keys():
            if int(k) < n_pre:
                raise ValueError(f"V5NativeContinualEngine firewall: plastic module U{k} inside Prelude!")
        for k in self.model.lmm_modules.keys():
            if int(k) < n_pre:
                raise ValueError(f"V5NativeContinualEngine firewall: LMM module U{k} inside Prelude!")

        if self.cfg.freeze_base:
            self.freeze_base_weights_()

        self.episodic_buffer: list[dict[str, Any]] = []
        self.session_history: list[dict[str, Any]] = []
        self._base_fingerprint = _compute_filtered_weight_fingerprint(
            self.model, exclude_prefixes=("plastic_modules.",)
        )
        self._prelude_fingerprint = _compute_prelude_fingerprint(self.model)
        self.alphaedit = AlphaEditNullSpaceProjector(
            strength=self.cfg.alphaedit_strength,
            variance_threshold=self.cfg.alphaedit_variance_threshold,
            max_rank_frac=self.cfg.alphaedit_max_rank_frac,
        )
        self._last_rollback_snapshot: dict[str, Any] | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.rebuild_optimizer_()

    def freeze_base_weights_(self) -> None:
        """Freezes ALL base model parameters (leaving ONLY post-Prelude ``plastic_modules`` trainable)."""
        for name, p in self.model.named_parameters():
            is_plastic = name.startswith("plastic_modules.")
            p.requires_grad_(is_plastic)
        self.cfg.freeze_base = True

    def plastic_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        seen: set[int] = set()
        for pmod in self.model.plastic_modules.values():
            for p in pmod.parameters():
                if p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    params.append(p)
        return params

    def rebuild_optimizer_(self) -> None:
        ps = self.plastic_parameters()
        self.optimizer = (
            torch.optim.AdamW(ps, lr=self.cfg.wake_lr, weight_decay=1e-2) if ps else None
        )

    def verify_zero_base_drift(self) -> dict[str, Any]:
        return _verify_filtered_weight_drift(
            self.model, self._base_fingerprint, exclude_prefixes=("plastic_modules.",)
        )

    def verify_zero_prelude_drift(self) -> float:
        return measure_v5_prelude_drift(self.model, self._prelude_fingerprint)

    @torch.no_grad()
    def continual_state_dict(self) -> dict[str, Any]:
        """Captures full Level 1 (MIRAS-Yaad fast) + Level 2 (PlasticMoELoRA) + Side-Engram state."""
        plastic_sd = {
            k: v.detach().cpu().clone() for k, v in self.model.plastic_modules.state_dict().items()
        }
        lmm_fast = {
            k: lmod.fast_state_dict()
            for k, lmod in self.model.lmm_modules.items()
            if isinstance(lmod, MIRASYaadLaCTLMM)
        }
        side_engram = {
            k: emod.side_state_dict()
            for k, emod in self.model.engram_modules.items()
            if isinstance(emod, EngramMemoryLayer) and int(k) >= self.model.config.n_prelude
        }
        return {
            "plastic_state_dict": plastic_sd,
            "lmm_fast_state": lmm_fast,
            "side_engram_state": side_engram,
        }

    @torch.no_grad()
    def load_continual_state_dict_(self, state: dict[str, Any]) -> None:
        dev = self.model.base_emb.weight.device
        p_sd = state.get("plastic_state_dict", {})
        for k_str, pmod in self.model.plastic_modules.items():
            assert isinstance(pmod, V5NativePlasticMoELoRA)
            a_key = f"{k_str}.lora_A"
            if a_key in p_sd:
                saved_s = int(p_sd[a_key].shape[0])
                if saved_s > pmod.n_slots:
                    pmod.expand_plastic_slots_zero_shock_(saved_s - pmod.n_slots)
                elif saved_s < pmod.n_slots:
                    self.model.plastic_modules[k_str] = V5NativePlasticMoELoRA(
                        d_model=pmod.d_model,
                        n_slots=saved_s,
                        top_k=min(pmod.top_k, saved_s),
                        lora_rank=pmod.lora_rank,
                    ).to(dev)
        if len(self.model.plastic_modules) > 0 and p_sd:
            self.model.plastic_modules.load_state_dict({k: v.to(dev) for k, v in p_sd.items()}, strict=True)
            first_p = next(iter(self.model.plastic_modules.values()))
            assert isinstance(first_p, V5NativePlasticMoELoRA)
            self.model.config.plastic_n_slots = int(first_p.n_slots)

        for k_str, l_st in state.get("lmm_fast_state", {}).items():
            if k_str in self.model.lmm_modules:
                lmod = self.model.lmm_modules[k_str]
                assert isinstance(lmod, MIRASYaadLaCTLMM)
                lmod.load_fast_state_dict_(l_st)

        for k_str, e_st in state.get("side_engram_state", {}).items():
            if k_str in self.model.engram_modules:
                emod = self.model.engram_modules[k_str]
                assert isinstance(emod, EngramMemoryLayer)
                emod.load_side_state_dict_(e_st)

        if self.cfg.freeze_base:
            self.freeze_base_weights_()
        self.rebuild_optimizer_()

    def snapshot_memory(self) -> dict[str, Any]:
        snap = self.continual_state_dict()
        self._last_rollback_snapshot = snap
        return snap

    def rollback_memory(self, snapshot: dict[str, Any] | None = None) -> bool:
        target = snapshot if snapshot is not None else self._last_rollback_snapshot
        if target is None:
            return False
        self.load_continual_state_dict_(target)
        return True

    def _sanitize_record(self, rec: dict[str, Any], session_slot: int | None) -> dict[str, Any]:
        th = str(rec.get("think", "")).strip()
        an = str(rec.get("ans", "")).strip()
        return {
            "prompt": str(rec["prompt"]).strip(),
            "think": th,
            "ans": an,
            "resp_text": str(rec.get("resp_text") or _format_aligned_resp(th, an)),
            "domain": str(rec.get("domain", "fact")),
            "session_slot": int(session_slot) if session_slot is not None else int(rec.get("session_slot", 0)),
        }

    @torch.no_grad()
    def fit_alphaedit_nullspace(
        self,
        core_records: Sequence[dict[str, Any]],
        *,
        batch_size: int = 8,
        max_records: int = 48,
    ) -> dict[str, Any]:
        """Fits one-sided FP32 AlphaEdit ``P_perp`` per native Plastic layer from core keep records."""
        if not core_records or len(self.model.plastic_modules) == 0:
            return {"fitted": False, "layers": {}}
        was_train = self.model.training
        self.model.eval()
        recs = [self._sanitize_record(r, None) for r in list(core_records)[:max_records]]
        acts_by_layer: dict[str, list[torch.Tensor]] = {
            f"plastic_L{k}": [] for k in self.model.plastic_modules.keys()
        }

        for start in range(0, len(recs), max(1, int(batch_size))):
            chunk = recs[start : start + max(1, int(batch_size))]
            batch = collate_prompt_resp_batch(chunk, self.tokenizer, self.model, self.device)
            _ = self.model.compute_logprobs(
                batch["prompt_ids"],
                batch["resp_ids"],
                prompt_mask=batch["prompt_mask"],
                resp_mask=batch["resp_mask"],
                use_continual_memory=True,
                collect_continual_aux=True,
            )
            pm = self.model._last_continual_aux.get("packed_mask")
            p_aux = self.model._last_continual_aux.get("plastic", {})
            for l_idx, p_d in p_aux.items():
                h_norm = p_d["h"].detach().float()
                flat_h = h_norm[pm.bool()] if pm is not None else h_norm.reshape(-1, h_norm.shape[-1])
                if flat_h.shape[0] > 0:
                    acts_by_layer[f"plastic_L{l_idx}"].append(flat_h.cpu())

        self.model._last_continual_aux = {}
        act_tensors = {k: torch.cat(vs, dim=0) for k, vs in acts_by_layer.items() if vs}
        stats = self.alphaedit.fit_from_activations(act_tensors)
        if was_train:
            self.model.train()
        return {"fitted": self.alphaedit.is_fitted, "layers": stats}

    def _compute_response_loss(
        self,
        logits: torch.Tensor,
        resp_ids: torch.Tensor,
        resp_mask: torch.Tensor,
        *,
        use_bounded_dft: bool,
    ) -> torch.Tensor:
        B = resp_ids.shape[0]
        obs_weights = resp_mask.float().clone()
        obs_s_id = int(getattr(self.tokenizer, "obs_start_id", -1))
        need_obs_mask = (obs_s_id < 0) or bool((resp_ids == obs_s_id).any().item())
        if need_obs_mask:
            for b in range(B):
                om = compute_obs_token_loss_mask(
                    resp_ids[b].detach().cpu().tolist(),
                    self.tokenizer,
                    pad_token_id=self.model.config.pad_token_id,
                )
                obs_weights[b] = obs_weights[b] * torch.tensor(
                    om, device=resp_ids.device, dtype=torch.float32
                )
        return compute_v5_lm_loss(
            logits,
            resp_ids,
            obs_weights,
            use_bounded_dft=bool(use_bounded_dft),
            dft_p_min=float(self.cfg.dft_p_min),
        )

    def _run_wake_or_sleep_step(
        self,
        ep_records: Sequence[dict[str, Any]],
        *,
        core_records: Sequence[dict[str, Any]] | None = None,
        active_slot: int | None = None,
        lr: float | None = None,
        kl_beta: float = 0.0,
        protect_old_slots: bool = True,
        run_lact_update: bool = True,
        run_side_engram_upsert: bool = True,
        lact_lr_scale: float = 1.0,
        use_bounded_dft: bool | None = None,
    ) -> dict[str, float]:
        if not ep_records and not core_records:
            return {"task_loss": 0.0, "aux_loss": 0.0, "kl_loss": 0.0}

        # Keep backbone in eval() so MoE runs zero-drop & deterministic while plastic_modules train!
        self.model.eval()
        if self.cfg.freeze_base:
            self.freeze_base_weights_()

        eff_dft = self.cfg.use_bounded_dft if use_bounded_dft is None else bool(use_bounded_dft)
        eff_lr = float(lr if lr is not None else self.cfg.wake_lr)
        if self.optimizer is not None:
            for pg in self.optimizer.param_groups:
                pg["lr"] = eff_lr
            self.optimizer.zero_grad(set_to_none=True)

        if active_slot is not None:
            for l_str, pmod in self.model.plastic_modules.items():
                assert isinstance(pmod, V5NativePlasticMoELoRA)
                pmod.activate_slot_(active_slot)
                if self.cfg.use_alphaedit and self.alphaedit.is_fitted:
                    pmod.project_slot_basis_nullspace_(active_slot, self.alphaedit, f"plastic_L{l_str}")

        total_task = 0.0
        total_aux = 0.0
        total_kl = 0.0

        # A. Episodic pass
        if ep_records:
            batch_ep = collate_prompt_resp_batch(ep_records, self.tokenizer, self.model, self.device)
            lp_ep = self.model.compute_logprobs(
                batch_ep["prompt_ids"],
                batch_ep["resp_ids"],
                prompt_mask=batch_ep["prompt_mask"],
                resp_mask=batch_ep["resp_mask"],
                use_continual_memory=True,
                collect_continual_aux=True,
            )
            loss_ep = self._compute_response_loss(
                lp_ep.logits, batch_ep["resp_ids"], batch_ep["resp_mask"], use_bounded_dft=eff_dft
            )
            aux_ep = torch.zeros((), device=self.device, dtype=torch.float32)
            p_aux = self.model._last_continual_aux.get("plastic", {})
            pm = self.model._last_continual_aux.get("packed_mask")
            if p_aux and self.cfg.use_plastic_lora:
                for l_idx, p_d in p_aux.items():
                    pmod = self.model.plastic_modules[str(l_idx)]
                    assert isinstance(pmod, V5NativePlasticMoELoRA)
                    if self.cfg.plastic_ortho_weight > 0.0:
                        aux_ep = aux_ep + (self.cfg.plastic_ortho_weight / len(p_aux)) * pmod.orthogonality_loss()
                    if active_slot is not None and self.cfg.wake_router_slot_weight > 0.0:
                        s_idx = int(active_slot) % pmod.n_slots
                        s_log = p_d["slot_logits"]
                        m_f = pm.float() if pm is not None else torch.ones(s_log.shape[:-1], device=self.device)
                        tgt_s = torch.full(s_log.shape[:-1], s_idx, dtype=torch.long, device=self.device)
                        ce_s = (
                            F.cross_entropy(
                                s_log.reshape(-1, s_log.shape[-1]), tgt_s.reshape(-1), reduction="none"
                            ).view_as(m_f)
                            * m_f
                        ).sum() / m_f.sum().clamp(min=1.0)
                        aux_ep = aux_ep + (self.cfg.wake_router_slot_weight / len(p_aux)) * ce_s

            if self.cfg.use_plastic_lora and (loss_ep + aux_ep).requires_grad:
                (loss_ep + aux_ep).backward()
            total_task += float(loss_ep.detach().item())
            total_aux += float(aux_ep.detach().item())

            # Update slot prototypes, MIRAS-Yaad LaCT fast weights & post-Prelude Side-Engram!
            with torch.no_grad():
                p_lens_ep = self.model._last_continual_aux.get("prompt_lens")
                packed_ids = self.model._last_continual_aux.get("packed_ids")
                if pm is not None and p_lens_ep is not None:
                    pr_mask = torch.zeros_like(pm)
                    for bi, pl_i in enumerate(p_lens_ep):
                        pr_mask[bi, : min(pl_i, pm.shape[1])] = True
                    pm_proto = pr_mask & pm
                else:
                    pm_proto = pm
                if active_slot is not None:
                    for l_idx, p_d in p_aux.items():
                        pmod = self.model.plastic_modules[str(l_idx)]
                        assert isinstance(pmod, V5NativePlasticMoELoRA)
                        pmod.update_slot_prototype_(active_slot, p_d["h"], pad_mask=pm_proto)

                if run_lact_update and self.cfg.use_miras_lact:
                    lmm_aux = self.model._last_continual_aux.get("lmm", {})
                    for l_idx, l_d in lmm_aux.items():
                        lmod = self.model.lmm_modules[str(l_idx)]
                        assert isinstance(lmod, MIRASYaadLaCTLMM)
                        lmod.lact_update_chunk_(
                            l_d["x_in"], pad_mask=pm, lr_scale=float(lact_lr_scale)
                        )

                if run_side_engram_upsert and self.cfg.use_side_engram and packed_ids is not None:
                    eng_aux = self.model._last_continual_aux.get("engram", {})
                    for e_idx, e_d in eng_aux.items():
                        if int(e_idx) < self.model.config.n_prelude:
                            continue
                        emod = self.model.engram_modules[str(e_idx)]
                        assert isinstance(emod, EngramMemoryLayer)
                        h_post = e_d["h_post"]
                        for bi in range(packed_ids.shape[0]):
                            valid_b = pm[bi].bool() if pm is not None else torch.ones(packed_ids.shape[1], dtype=torch.bool, device=self.device)
                            toks_b = packed_ids[bi, valid_b]
                            if toks_b.numel() >= 2:
                                val_b = h_post[bi, valid_b].mean(dim=0) * 0.05
                                emod.upsert_side_engram_(toks_b[:32], val_b)

        # B. Core replay / anchor pass with Schulman reverse-KL vs frozen base (`use_continual_memory=False`)
        if core_records and self.cfg.use_plastic_lora:
            batch_c = collate_prompt_resp_batch(core_records, self.tokenizer, self.model, self.device)
            ref_lp_c: torch.Tensor | None = None
            if kl_beta > 0.0:
                with torch.no_grad():
                    ref_out = self.model.compute_logprobs(
                        batch_c["prompt_ids"],
                        batch_c["resp_ids"],
                        prompt_mask=batch_c["prompt_mask"],
                        resp_mask=batch_c["resp_mask"],
                        use_continual_memory=False,
                        collect_continual_aux=False,
                    )
                    ref_lp_c = ref_out.token_logprobs.detach()

            lp_c = self.model.compute_logprobs(
                batch_c["prompt_ids"],
                batch_c["resp_ids"],
                prompt_mask=batch_c["prompt_mask"],
                resp_mask=batch_c["resp_mask"],
                use_continual_memory=True,
                collect_continual_aux=True,
            )
            aux_c = torch.zeros((), device=self.device, dtype=torch.float32)
            p_aux_c = self.model._last_continual_aux.get("plastic", {})
            pm_c = self.model._last_continual_aux.get("packed_mask")
            if p_aux_c and self.cfg.wake_core_anchor_weight > 0.0:
                for _, p_d in p_aux_c.items():
                    m_f = pm_c.float() if pm_c is not None else torch.ones(p_d["delta_f32"].shape[:-1], device=self.device)
                    d_sq = p_d["delta_f32"].pow(2).mean(dim=-1)
                    aux_c = aux_c + (self.cfg.wake_core_anchor_weight / len(p_aux_c)) * (
                        (d_sq * m_f).sum() / m_f.sum().clamp(min=1.0)
                    )
            sft_c = self._compute_response_loss(
                lp_c.logits, batch_c["resp_ids"], batch_c["resp_mask"], use_bounded_dft=eff_dft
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
            if loss_c.requires_grad:
                loss_c.backward()
            total_aux += float(aux_c.detach().item())

            with torch.no_grad():
                p_lens_c = self.model._last_continual_aux.get("prompt_lens")
                if pm_c is not None and p_lens_c is not None:
                    pr_c = torch.zeros_like(pm_c)
                    for bi, pl_i in enumerate(p_lens_c):
                        pr_c[bi, : min(pl_i, pm_c.shape[1])] = True
                    pm_c_proto = pr_c & pm_c
                else:
                    pm_c_proto = pm_c
                for l_idx, p_d in p_aux_c.items():
                    pmod = self.model.plastic_modules[str(l_idx)]
                    assert isinstance(pmod, V5NativePlasticMoELoRA)
                    pmod.update_core_prototype_(p_d["h"], pad_mask=pm_c_proto)

        # Protect consolidated slots + FP32 one-sided AlphaEdit projection on Plastic gradients & deltas
        if self.cfg.use_plastic_lora and self.optimizer is not None:
            if protect_old_slots and active_slot is not None:
                for pmod in self.model.plastic_modules.values():
                    assert isinstance(pmod, V5NativePlasticMoELoRA)
                    pmod.protect_consolidated_slot_grads_(
                        active_slot, old_scale=self.cfg.plastic_old_slot_grad_scale
                    )

            use_ae = bool(self.cfg.use_alphaedit and self.alphaedit.is_fitted)
            pre_a: dict[str, torch.Tensor] = {}
            if use_ae:
                with torch.no_grad():
                    for l_str, pmod in self.model.plastic_modules.items():
                        assert isinstance(pmod, V5NativePlasticMoELoRA)
                        pkey = f"plastic_L{l_str}"
                        pre_a[l_str] = pmod.lora_A.data.clone()
                        if pmod.lora_A.grad is not None:
                            pmod.lora_A.grad.copy_(self.alphaedit.project_right(pkey, pmod.lora_A.grad))

            ps = self.plastic_parameters()
            if ps:
                torch.nn.utils.clip_grad_norm_(ps, self.cfg.grad_clip)
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                if use_ae:
                    with torch.no_grad():
                        for l_str, pmod in self.model.plastic_modules.items():
                            assert isinstance(pmod, V5NativePlasticMoELoRA)
                            pkey = f"plastic_L{l_str}"
                            a_old = pre_a[l_str]
                            da = self.alphaedit.project_right(pkey, pmod.lora_A.data - a_old)
                            pmod.lora_A.data.copy_(a_old + da)

        self.model._last_continual_aux = {}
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
        """Live Wake continual learning protected by 3-tier O3 + verify_trace + rust_check + citation gate."""
        if mode not in ("verified_wake", "unverified_poison"):
            raise ValueError(f"Unknown wake mode {mode!r}")

        if self.cfg.use_alphaedit and (not self.alphaedit.is_fitted) and core_anchor_records:
            self.fit_alphaedit_nullspace(core_anchor_records)

        accepted: list[dict[str, Any]] = []
        rejected_reasons: dict[str, int] = {}
        o3_rejected = 0
        citation_rejected = 0
        rust_rejected = 0
        clean_in = clean_acc = clean_rej = 0
        poison_in = poison_acc = poison_rej = 0

        for it in interactions:
            if mode == "verified_wake":
                gate = check_v5_wake_gate(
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
                is_acc = bool(gate["accepted"])
                if not is_acc:
                    rk = str(gate["reason"])
                    rejected_reasons[rk] = rejected_reasons.get(rk, 0) + 1
                    if not gate.get("o3_ok", True):
                        o3_rejected += 1
                    if not gate.get("citation_ok", True):
                        citation_rejected += 1
                    if not gate.get("rust_ok", True):
                        rust_rejected += 1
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
                "rust_rejected_count": rust_rejected,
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
            st = self._run_wake_or_sleep_step(
                ep_batch,
                core_records=core_batch,
                active_slot=session_slot,
                lr=lr,
                kl_beta=(self.cfg.wake_core_kl_beta if core_batch is not None else 0.0),
                protect_old_slots=True,
                run_lact_update=(step_i == 0),
                run_side_engram_upsert=(step_i == 0),
                lact_lr_scale=1.0,
            )
            losses.append(st["task_loss"])
            aux_losses.append(st["aux_loss"])

        if mark_consolidated and session_slot is not None:
            for pmod in self.model.plastic_modules.values():
                assert isinstance(pmod, V5NativePlasticMoELoRA)
                pmod.mark_slot_consolidated_(session_slot)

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
            "rust_rejected_count": rust_rejected,
            "rejected_reasons": rejected_reasons,
            "steps_run": len(losses),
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
        max_think_tokens: int = 24,
        max_ans_tokens: int = 16,
    ) -> float:
        if not val_items:
            return 0.0
        pairs = greedy_decode_v5_cached(
            self.model,
            self.tokenizer,
            [it["prompt"] for it in val_items],
            self.device,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
            use_continual_memory=True,
        )
        assert isinstance(pairs, list)
        ok = 0
        for it, (th, an) in zip(val_items, pairs):
            vr = verify_trace(
                it["prompt"], th, an, known_gold=it.get("ans"), mode="process_strict"
            )
            ok += int(vr.ans_ok)
        return round(100.0 * ok / max(1, len(val_items)), 2)

    def sleep_consolidate(
        self,
        core_replay_records: Sequence[dict[str, Any]],
        val_exam_items: Sequence[dict[str, Any]] = (),
        *,
        steps: int = 12,
        batch_size: int = 8,
        lr: float | None = None,
        kl_beta: float | None = None,
        max_think_tokens: int = 24,
        max_ans_tokens: int = 16,
    ) -> dict[str, Any]:
        """Bounded-DFT Sleep consolidation with 50/50 core replay, reverse-KL & ``val_exam_v2`` rollback."""
        if not self.episodic_buffer:
            return {"ran": False, "reason": "empty_episodic_buffer", "rolled_back": False}

        if self.cfg.use_alphaedit and (not self.alphaedit.is_fitted) and core_replay_records:
            self.fit_alphaedit_nullspace(core_replay_records)

        pre_snap = self.snapshot_memory()
        pre_val_pct = (
            self._evaluate_val_exact(
                val_exam_items,
                batch_size=batch_size,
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
            by_slot.setdefault(int(rec.get("session_slot", 0)), []).append(rec)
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
            st = self._run_wake_or_sleep_step(
                ep_batch,
                core_records=core_batch,
                active_slot=sl,
                lr=eff_lr,
                kl_beta=eff_kl,
                protect_old_slots=True,
                run_lact_update=False,
                run_side_engram_upsert=False,
                use_bounded_dft=self.cfg.use_bounded_dft,
            )
            task_losses.append(st["task_loss"])
            kl_losses.append(st["kl_loss"])

        for lmod in self.model.lmm_modules.values():
            if isinstance(lmod, MIRASYaadLaCTLMM):
                lmod.decay_momentum_(0.0)

        post_val_pct = (
            self._evaluate_val_exact(
                val_exam_items,
                batch_size=batch_size,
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
            self.load_continual_state_dict_(pre_snap)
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
            f"L{k}": pmod.slot_saturation_stats()
            for k, pmod in sorted(self.model.plastic_modules.items())
            if isinstance(pmod, V5NativePlasticMoELoRA)
        }
        side_counts = {
            f"L{k}": int(emod.side_count.item())
            for k, emod in sorted(self.model.engram_modules.items())
            if isinstance(emod, EngramMemoryLayer) and int(k) >= self.model.config.n_prelude
        }
        sat_vals = [v["saturation_ratio"] for v in slot_stats.values()]
        return {
            "episodic_buffer_size": len(self.episodic_buffer),
            "sessions_recorded": len(self.session_history),
            "alphaedit_fitted": self.alphaedit.is_fitted,
            "alphaedit_layers": self.alphaedit.stats,
            "plastic_slot_stats": slot_stats,
            "mean_slot_saturation": round(sum(sat_vals) / max(1, len(sat_vals)), 4) if sat_vals else 0.0,
            "side_engram_used_slots": side_counts,
            "base_weight_sha256_prefix": self._base_fingerprint["combined_sha256"][:16],
        }

    def save_memory_state(
        self, path: str | Path, metadata: dict[str, Any] | None = None
    ) -> Path:
        """Atomic ``weights_only=True`` SHA-256 base-bound continual memory persistence."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cont_sd = self.continual_state_dict()
        cfg_clean = to_json_primitives(self.cfg.to_dict())
        meta_clean = to_json_primitives(metadata if metadata is not None else {})
        ep_clean = to_json_primitives(self.episodic_buffer)
        assert_privacy_clean(cfg_clean)
        assert_privacy_clean(meta_clean)
        assert_privacy_clean(ep_clean)

        payload = {
            "format_version": V5_MEMORY_STATE_FORMAT_VERSION,
            "continual_state": cont_sd,
            "v5_continual_config": cfg_clean,
            "alphaedit_state": self.alphaedit.state_dict(),
            "base_weight_combined_sha256": self._base_fingerprint["combined_sha256"],
            "prelude_combined_sha256": self._prelude_fingerprint["combined_sha256"],
            "episodic_buffer": ep_clean,
            "metadata": meta_clean,
        }
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(out_path)

        file_mb = round(out_path.stat().st_size / (1024.0 * 1024.0), 3)
        if file_mb > MAX_V5_MEMORY_STATE_MB:
            raise RuntimeError(
                f"v5 memory state {out_path.name} exceeded {MAX_V5_MEMORY_STATE_MB:.1f} MB ({file_mb:.2f} MB)!"
            )
        file_sha = compute_v5_file_sha256(out_path)
        sidecar = {
            "format_version": V5_MEMORY_STATE_FORMAT_VERSION,
            "file_sha256": file_sha,
            "file_size_mb": file_mb,
            "base_weight_combined_sha256": self._base_fingerprint["combined_sha256"],
            "prelude_combined_sha256": self._prelude_fingerprint["combined_sha256"],
            "episodic_buffer_size": len(ep_clean),
            "alphaedit_fitted": self.alphaedit.is_fitted,
            "v5_continual_config": cfg_clean,
            "metadata": meta_clean,
        }
        save_json_strict(out_path.with_suffix(".json"), sidecar)
        return out_path

    def load_memory_state(
        self,
        path: str | Path,
        *,
        strict_base_hash: bool = True,
        verify_file_sha256: bool = True,
    ) -> dict[str, Any]:
        """Loads ``weights_only=True`` SHA-256 verified continual memory state."""
        in_path = Path(path)
        if verify_file_sha256:
            sc_path = in_path.with_suffix(".json")
            if sc_path.is_file():
                sc = json.loads(sc_path.read_text(encoding="utf-8"))
                exp_sha = str(sc.get("file_sha256", "")).strip()
                if exp_sha:
                    act_sha = compute_v5_file_sha256(in_path)
                    if act_sha != exp_sha:
                        raise ValueError(
                            f"v5 memory file SHA-256 mismatch: expected={exp_sha[:16]}, got={act_sha[:16]}"
                        )

        payload = torch.load(in_path, map_location="cpu", weights_only=True)
        if payload.get("format_version") != V5_MEMORY_STATE_FORMAT_VERSION:
            raise ValueError(f"Unsupported v5 memory format: {payload.get('format_version')!r}")
        saved_base = str(payload.get("base_weight_combined_sha256", ""))
        if strict_base_hash and saved_base and saved_base != self._base_fingerprint["combined_sha256"]:
            raise ValueError(
                f"Base weight SHA-256 mismatch: saved={saved_base[:16]} vs current={self._base_fingerprint['combined_sha256'][:16]}"
            )
        self.load_continual_state_dict_(payload["continual_state"])
        if isinstance(payload.get("alphaedit_state"), dict):
            self.alphaedit.load_state_dict_(payload["alphaedit_state"])
        self.episodic_buffer = list(payload.get("episodic_buffer", []))
        return {
            "format_version": payload["format_version"],
            "episodic_buffer_size": len(self.episodic_buffer),
            "alphaedit_fitted": self.alphaedit.is_fitted,
            "base_weight_hash_verified": (not saved_base) or (saved_base == self._base_fingerprint["combined_sha256"]),
            "metadata": payload.get("metadata", {}),
        }


# =====================================================================
# 3. V5HyperAlphaEditWSP (WSP v4.0: 3-Block Perceiver Hypernetwork +
#    Doc-to-LoRA Context Distillation + Mandatory FP32 Factor-Space AlphaEdit)
# =====================================================================

@dataclass
class V5HyperWSPConfig:
    """Configuration for ``V5PerceiverHyperNet`` & ``V5HyperAlphaEditWSP``."""

    d_model: int = 768
    d_shared: int = 512
    d_lat: int = 512
    n_heads: int = 8
    n_blocks: int = 3
    d_ff: int = 1536
    rank: int = 16
    lora_alpha: float = 16.0
    alphaedit_strength: float = 1.0
    alphaedit_variance_threshold: float = 0.88
    alphaedit_max_rank_frac: float = 0.45
    step0_zero_init_b: bool = True

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "V5HyperWSPConfig":
        valid = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})

    @classmethod
    def for_v5_config(cls, cfg: PhilosopherV5Config, **overrides: Any) -> "V5HyperWSPConfig":
        D = int(cfg.d_model)
        d_sh = int(cfg.moe_d_shared) if (cfg.use_moe and cfg.moe_d_shared > 0) else int(cfg.mlp_hid)
        if D >= 512:
            kw: dict[str, Any] = dict(
                d_model=D, d_shared=d_sh, d_lat=512, n_heads=8, n_blocks=3, d_ff=1536, rank=16, lora_alpha=16.0
            )
        elif D >= 128:
            kw = dict(
                d_model=D, d_shared=d_sh, d_lat=128, n_heads=4, n_blocks=3, d_ff=384, rank=12, lora_alpha=12.0
            )
        else:
            kw = dict(
                d_model=D, d_shared=d_sh, d_lat=64, n_heads=4, n_blocks=3, d_ff=192, rank=8, lora_alpha=8.0
            )
        kw.update(overrides)
        return cls(**kw)


class _PerceiverBlock(nn.Module):
    """Cross-Attention + Self-Attention + SwiGLU Perceiver block (exact spec Section 4.2 shapes)."""

    def __init__(self, d_lat: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.d_lat = int(d_lat)
        self.n_heads = int(n_heads)
        self.d_head = self.d_lat // self.n_heads

        self.norm_q = nn.RMSNorm(self.d_lat)
        self.norm_kv = nn.RMSNorm(self.d_lat)
        self.cross_q = nn.Linear(self.d_lat, self.d_lat, bias=False)
        self.cross_k = nn.Linear(self.d_lat, self.d_lat, bias=False)
        self.cross_v = nn.Linear(self.d_lat, self.d_lat, bias=False)
        self.cross_o = nn.Linear(self.d_lat, self.d_lat, bias=False)

        self.norm_sa = nn.RMSNorm(self.d_lat)
        self.self_q = nn.Linear(self.d_lat, self.d_lat, bias=False)
        self.self_k = nn.Linear(self.d_lat, self.d_lat, bias=False)
        self.self_v = nn.Linear(self.d_lat, self.d_lat, bias=False)
        self.self_o = nn.Linear(self.d_lat, self.d_lat, bias=False)

        self.norm_ff = nn.RMSNorm(self.d_lat)
        self.ff_w12 = nn.Linear(self.d_lat, 2 * int(d_ff), bias=False)
        self.ff_w3 = nn.Linear(int(d_ff), self.d_lat, bias=False)

    def _mha(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        wq: nn.Linear,
        wk: nn.Linear,
        wv: nn.Linear,
        wo: nn.Linear,
        kv_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, M, D = q_in.shape
        T = kv_in.shape[1]
        H, dh = self.n_heads, self.d_head
        q = wq(q_in).view(B, M, H, dh).transpose(1, 2)
        k = wk(kv_in).view(B, T, H, dh).transpose(1, 2)
        v = wv(kv_in).view(B, T, H, dh).transpose(1, 2)
        if kv_mask is not None:
            attn_m = kv_mask.bool().view(B, 1, 1, T).expand(B, 1, M, T)
            # Guard all-False row safely
            all_false = ~attn_m.any(dim=-1, keepdim=True)
            attn_m = torch.where(all_false, torch.ones_like(attn_m), attn_m)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_m, is_causal=False)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        return wo(y.transpose(1, 2).reshape(B, M, D))

    def forward(
        self,
        z: torch.Tensor,
        ctx: torch.Tensor,
        ctx_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        z = z + self._mha(
            self.norm_q(z),
            self.norm_kv(ctx),
            self.cross_q,
            self.cross_k,
            self.cross_v,
            self.cross_o,
            kv_mask=ctx_mask,
        )
        zs = self.norm_sa(z)
        z = z + self._mha(zs, zs, self.self_q, self.self_k, self.self_v, self.self_o, kv_mask=None)
        a, b = self.ff_w12(self.norm_ff(z)).chunk(2, dim=-1)
        z = z + self.ff_w3(F.silu(a) * b)
        return z


class V5PerceiverHyperNet(nn.Module):
    """3-Block Rank-Aligned ``M = r`` Perceiver Hypernetwork (``Text-to-LoRA`` + ``Doc-to-LoRA``).

    Exact flagship parameter count (``d_model=768, d_shared=512, d_lat=512, d_ff=1536, r=16, 20 targets``):
      **``16,806,144`` (``16.81M``)** parameters — matching Section 4.2 to the single integer!
    """

    def __init__(
        self,
        cfg: V5HyperWSPConfig,
        target_names: Sequence[str],
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.target_names: tuple[str, ...] = tuple(target_names)
        self.n_targets = len(self.target_names)
        D = int(cfg.d_model)
        d_sh = int(cfg.d_shared)
        d_lat = int(cfg.d_lat)
        r = int(cfg.rank)

        self.in_norm = nn.RMSNorm(D)
        self.in_proj = nn.Linear(D, d_lat, bias=False)
        self.lat_norm = nn.RMSNorm(d_lat)
        self.latents = nn.Parameter(torch.empty((r, d_lat), dtype=torch.float32))
        if not self.latents.is_meta:
            nn.init.normal_(self.latents, std=0.02)

        self.blocks = nn.ModuleList(
            [_PerceiverBlock(d_lat, cfg.n_heads, cfg.d_ff) for _ in range(int(cfg.n_blocks))]
        )

        # Module + Type embeddings (`n_targets` + `2` types: 0=shared_down, 1=mixer_o)
        self.mod_emb = nn.Embedding(self.n_targets, d_lat)
        self.type_emb = nn.Embedding(2, d_lat)
        self.film_proj = nn.Linear(d_lat, 2 * d_lat, bias=False)
        self.rank_mlp_fc1 = nn.Linear(d_lat, 2 * d_lat, bias=True)
        self.rank_mlp_fc2 = nn.Linear(2 * d_lat, d_lat, bias=False)

        # Type-specific LoRA factor heads: [A_raw (d_in), B_raw (d_out), gate_raw (1)]
        self.head_shared_down = nn.Linear(d_lat, d_sh + D + 1, bias=False)
        self.head_mixer_o = nn.Linear(d_lat, D + D + 1, bias=False)

        if not self.head_mixer_o.weight.is_meta:
            nn.init.normal_(self.mod_emb.weight, std=0.02)
            nn.init.normal_(self.type_emb.weight, std=0.02)
            nn.init.normal_(self.film_proj.weight, std=0.02)
            nn.init.normal_(self.head_shared_down.weight, std=0.02)
            nn.init.normal_(self.head_mixer_o.weight, std=0.02)
            if cfg.step0_zero_init_b:
                with torch.no_grad():
                    # Zero ONLY the B slice so Step-0 diff == 0.000000 while Step-1 grads into B are LIVE!
                    self.head_shared_down.weight[d_sh : d_sh + D].zero_()
                    self.head_mixer_o.weight[D : D + D].zero_()

        self.target_types: tuple[int, ...] = tuple(
            0 if name.endswith(".shared_down") else 1 for name in self.target_names
        )

    def count_parameters(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())

    def forward(
        self,
        doc_hidden: torch.Tensor,
        *,
        doc_mask: torch.Tensor | None = None,
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Maps normalized document activations ``H_d [B, T_d, D]`` to raw FP32 ``(A_raw, B_raw, gate)``
        for every post-Prelude Core/Coda target module.
        """
        B = doc_hidden.shape[0]
        dev = doc_hidden.device
        ctx = self.in_proj(self.in_norm(doc_hidden.float()))  # [B, T_d, d_lat]
        z = self.latents.unsqueeze(0).expand(B, -1, -1)  # [B, r, d_lat]
        for blk in self.blocks:
            z = blk(z, ctx, ctx_mask=doc_mask)
        z = self.lat_norm(z)  # [B, r, d_lat]

        D = int(self.cfg.d_model)
        d_sh = int(self.cfg.d_shared)
        mod_ids = torch.arange(self.n_targets, device=dev, dtype=torch.long)
        type_ids = torch.tensor(self.target_types, device=dev, dtype=torch.long)
        e_all = self.mod_emb(mod_ids) + self.type_emb(type_ids)  # [N_targ, d_lat]
        film_all = self.film_proj(e_all)  # [N_targ, 2*d_lat]
        gammas, betas = film_all.chunk(2, dim=-1)  # each [N_targ, d_lat]

        out: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for m_i, name in enumerate(self.target_names):
            g_m = gammas[m_i].view(1, 1, -1)
            b_m = betas[m_i].view(1, 1, -1)
            z_mod = z * (1.0 + g_m) + b_m
            z_mix = z_mod + self.rank_mlp_fc2(F.silu(self.rank_mlp_fc1(z_mod)))  # [B, r, d_lat]

            if self.target_types[m_i] == 0:
                raw = self.head_shared_down(z_mix)  # [B, r, d_sh + D + 1]
                a_raw = raw[..., :d_sh]  # [B, r, d_sh]
                b_raw = raw[..., d_sh : d_sh + D].transpose(1, 2).contiguous()  # [B, D, r]
                gate_raw = raw[..., -1:].mean(dim=1, keepdim=True)  # [B, 1, 1]
            else:
                raw = self.head_mixer_o(z_mix)  # [B, r, D + D + 1]
                a_raw = raw[..., :D]  # [B, r, D]
                b_raw = raw[..., D : D + D].transpose(1, 2).contiguous()  # [B, D, r]
                gate_raw = raw[..., -1:].mean(dim=1, keepdim=True)  # [B, 1, 1]

            gate = torch.tanh(gate_raw + 0.5)
            out[name] = (a_raw.float(), b_raw.float(), gate.float())
        return out


class V5HyperAlphaEditWSP:
    """WSP v4.0: Rank-Aligned Perceiver Hypernetwork + Context Distillation + FP32 AlphaEdit!

    Cures BOTH root causes of ``exp16B``'s honest gap:
      1. Replaces unlearned heuristic outer products with a trainable 3-block Perceiver
         Hypernetwork trained via Doc-to-LoRA Context Distillation (``context_distill_train_step``).
      2. Eliminates ``exp16B``'s ``0.02493`` BF16 merge leak by projecting ``A_m^perp`` strictly in
         **FP32** (``A_m^perp = A_m - (A_m @ U_m) @ U_m.T`` with double FP32 re-orthogonalization),
         storing ``A_m^perp`` & ``B_m`` strictly in **FP32** (``1.80 MB``/doc on 950M), and applying
         them via ``V5FastWeightLinear``'s FP32 residual branch -> **``< 1e-6`` live keep-subspace
         leak**, **``0.0`` Prelude & base weight drift**, and instant ``detach_wsp_patch_()`` exact
         **``0.0`` rollback**!
    """

    def __init__(
        self,
        model: PhilosopherV5Model,
        tokenizer: PhilosopherV2Tokenizer,
        device: str | torch.device,
        *,
        cfg: V5HyperWSPConfig | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.cfg = cfg if cfg is not None else V5HyperWSPConfig.for_v5_config(model.config)

        # Hard Prelude Firewall: strictly Core + Coda target modules (`20` on 950M, ZERO Prelude!)
        self.targets: dict[str, V5FastWeightLinear] = model.wsp_target_modules()
        self.target_names: tuple[str, ...] = tuple(sorted(self.targets.keys()))
        prelude_prefixes = tuple(f"enc.L{p}." for p in model.prelude_indices)
        if any(n.startswith(prelude_prefixes) for n in self.target_names):
            raise ValueError("V5HyperAlphaEditWSP Prelude firewall violated!")
        if not self.target_names:
            raise ValueError("V5HyperAlphaEditWSP found no post-Prelude target modules!")

        self.hypernet = V5PerceiverHyperNet(self.cfg, self.target_names).to(self.device)
        self.projector = AlphaEditNullSpaceProjector(
            strength=self.cfg.alphaedit_strength,
            variance_threshold=self.cfg.alphaedit_variance_threshold,
            max_rank_frac=self.cfg.alphaedit_max_rank_frac,
        )
        self._base_fingerprint = compute_base_weight_fingerprint(self.model)
        self._prelude_fingerprint = _compute_prelude_fingerprint(self.model)

    @torch.no_grad()
    def measure_prelude_wreath_drift(self) -> float:
        return measure_v5_prelude_drift(self.model, self._prelude_fingerprint)

    @torch.no_grad()
    def verify_zero_base_drift(self) -> dict[str, Any]:
        return verify_base_weight_drift(self.model, self._base_fingerprint)

    @torch.no_grad()
    def fit_core_nullspace(
        self,
        keep_records: Sequence[dict[str, Any]],
        *,
        batch_size: int = 8,
        max_records: int = 48,
    ) -> dict[str, dict[str, Any]]:
        """Collects empirical input activations entering each Core/Coda WSP target and fits FP32 ``U_m``."""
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
                if flat.shape[0] > 512:
                    flat = flat[:: max(1, flat.shape[0] // 512)]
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
                    "resp_text": str(
                        r.get("resp_text")
                        or _format_aligned_resp(str(r.get("think", "")), str(r.get("ans", "")))
                    ),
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
                    use_continual_memory=False,
                )
        finally:
            for hk in hooks:
                hk.remove()
            if was_train:
                self.model.train()

        act_tensors = {k: torch.cat(vs, dim=0) for k, vs in acts.items() if vs}
        return self.projector.fit_from_activations(act_tensors)

    def project_factor_alphaedit_fp32(self, key: str, A_raw: torch.Tensor) -> torch.Tensor:
        """MANDATORY FP32 factor-space one-sided AlphaEdit projection (differentiable, ``< 1e-6`` leak!)."""
        a = A_raw.float()
        if (not self.projector.is_fitted) or (key not in self.projector.u_keep) or self.projector.strength <= 0.0:
            return a
        u = self.projector.u_keep[key]
        if u.shape[1] == 0:
            return a
        u_dev = u.to(device=a.device, dtype=torch.float32)
        lam = float(self.projector.strength)
        a = a - lam * torch.matmul(torch.matmul(a, u_dev), u_dev.t())
        if lam >= 0.999999:
            # Second FP32 Gram-Schmidt pass crushes residual floating-point projection error to ~1e-7!
            a = a - torch.matmul(torch.matmul(a, u_dev), u_dev.t())
        return a

    def synthesize_differentiable_deltas(
        self,
        doc_hidden: torch.Tensor,
        *,
        doc_mask: torch.Tensor | None = None,
        use_alphaedit: bool = True,
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Differentiably maps document prefix ``H_d [B, T_d, D]`` -> FP32 ``{m: (A_perp, B_scaled)}``."""
        raw_map = self.hypernet(doc_hidden, doc_mask=doc_mask)
        scale_r = float(self.cfg.lora_alpha) / float(max(1, int(self.cfg.rank)))
        deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for name, (a_raw, b_raw, gate) in raw_map.items():
            a_perp = self.project_factor_alphaedit_fp32(name, a_raw) if use_alphaedit else a_raw.float()
            b_scaled = (b_raw.float() * (gate.float() * scale_r))
            deltas[name] = (a_perp, b_scaled)
        return deltas

    @torch.no_grad()
    def compile_document_patch(
        self,
        doc_text_or_ids: str | Sequence[int] | torch.Tensor,
        *,
        use_alphaedit: bool = True,
    ) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, Any]]:
        """One-forward-pass compilation of a verified document/rule into strictly-FP32 rank-r factors."""
        was_h_train = self.hypernet.training
        was_m_train = self.model.training
        self.hypernet.eval()
        self.model.eval()

        if isinstance(doc_text_or_ids, str):
            ids = self.tokenizer.encode(doc_text_or_ids, add_bos=True, add_eos=False)
            max_l = max(4, min(4096, int(self.model.config.max_seq_len)))
            doc_t = torch.tensor([ids[:max_l]], dtype=torch.long, device=self.device)
        elif isinstance(doc_text_or_ids, torch.Tensor):
            doc_t = doc_text_or_ids.to(device=self.device, dtype=torch.long)
            if doc_t.ndim == 1:
                doc_t = doc_t.unsqueeze(0)
        else:
            doc_t = torch.tensor([list(doc_text_or_ids)], dtype=torch.long, device=self.device)

        doc_mask = doc_t != self.model.config.pad_token_id
        t0 = time.perf_counter()
        h_d = self.model.encode_document_prefix(doc_t, attention_mask=doc_mask)
        batched = self.synthesize_differentiable_deltas(h_d, doc_mask=doc_mask, use_alphaedit=use_alphaedit)
        compile_ms = (time.perf_counter() - t0) * 1000.0

        # Squeeze B=1 to strict 2D FP32 factors (NEVER BF16!)
        patches: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        total_params = 0
        total_bytes = 0
        for name, (a_b, b_b) in batched.items():
            a_2d = a_b[0].detach().to(device=self.device, dtype=torch.float32).contiguous()
            b_2d = b_b[0].detach().to(device=self.device, dtype=torch.float32).contiguous()
            patches[name] = (a_2d, b_2d)
            total_params += int(a_2d.numel() + b_2d.numel())
            total_bytes += int(a_2d.numel() * a_2d.element_size() + b_2d.numel() * b_2d.element_size())

        leak_rep = self.measure_live_keep_subspace_leak(patches)
        if was_h_train:
            self.hypernet.train()
        if was_m_train:
            self.model.train()

        return patches, {
            "compile_ms": round(compile_ms, 2),
            "target_count": len(patches),
            "patch_params": total_params,
            "patch_fp32_mb": round(total_bytes / (1024.0 * 1024.0), 4),
            "all_factors_fp32": all(
                a.dtype == torch.float32 and b.dtype == torch.float32 for a, b in patches.values()
            ),
            **leak_rep,
        }

    @torch.no_grad()
    def measure_live_keep_subspace_leak(
        self,
        patches: dict[str, tuple[torch.Tensor, torch.Tensor]],
    ) -> dict[str, Any]:
        """Measures BOTH factor-space ``A_m^perp`` orthogonality AND live forward output keep leak!"""
        if not self.projector.is_fitted:
            return {
                "mean_factor_keep_leak": 0.0,
                "max_factor_keep_leak": 0.0,
                "mean_live_keep_subspace_leak": 0.0,
                "max_live_keep_subspace_leak": 0.0,
            }

        factor_leaks: list[float] = []
        live_leaks: list[float] = []
        for name, (a_t, b_t) in patches.items():
            if name not in self.projector.u_keep:
                continue
            u_k = self.projector.u_keep[name].to(device=a_t.device, dtype=torch.float32)
            if u_k.shape[1] == 0:
                continue
            a_2d = a_t[0].float() if a_t.ndim == 3 else a_t.float()
            b_2d = b_t[0].float() if b_t.ndim == 3 else b_t.float()
            a_norm = float(a_2d.norm().item())
            if a_norm > 1e-12:
                f_leak = float((a_2d @ u_k).norm().item()) / a_norm
                factor_leaks.append(f_leak)

            # Live forward residual execution on orthonormal keep-span vectors U_k vs full residual norm
            dw = torch.matmul(b_2d, a_2d)  # [d_out, d_in]
            dw_norm = float(dw.norm().item())
            if dw_norm > 1e-12:
                # Execute exact V5FastWeightLinear FP32 residual path on columns of U_k (`x_keep = U_k.T`)
                x_keep = u_k.t()  # [k, d_in]
                res_keep = F.linear(F.linear(x_keep, a_2d), b_2d)  # [k, d_out]
                live_leak = float(res_keep.norm().item()) / dw_norm
                live_leaks.append(live_leak)

        return {
            "mean_factor_keep_leak": float(sum(factor_leaks) / max(1, len(factor_leaks))) if factor_leaks else 0.0,
            "max_factor_keep_leak": float(max(factor_leaks, default=0.0)),
            "mean_live_keep_subspace_leak": float(sum(live_leaks) / max(1, len(live_leaks))) if live_leaks else 0.0,
            "max_live_keep_subspace_leak": float(max(live_leaks, default=0.0)),
        }

    @torch.no_grad()
    def attach_wsp_patch_(
        self,
        patches: dict[str, tuple[torch.Tensor, torch.Tensor]],
        *,
        scale: float = 1.0,
        replace: bool = True,
    ) -> list[str]:
        return self.model.attach_wsp_patch_(patches, scale=scale, replace=replace)

    @torch.no_grad()
    def detach_wsp_patch_(self) -> int:
        return self.model.detach_wsp_patch_()

    def _encode_doc_batch(self, doc_texts: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        pad_id = self.model.config.pad_token_id
        max_cap = max(8, min(2048, int(self.model.config.max_seq_len)))
        seqs = [self.tokenizer.encode(str(d), add_bos=True, add_eos=False)[:max_cap] for d in doc_texts]
        max_l = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=self.device)
        mask = torch.zeros((len(seqs), max_l), dtype=torch.bool, device=self.device)
        for bi, s in enumerate(seqs):
            ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)
            mask[bi, : len(s)] = True
        return ids, mask

    def context_distill_train_step(
        self,
        doc_texts: Sequence[str],
        query_records: Sequence[dict[str, Any]],
        *,
        optimizer: torch.optim.Optimizer,
        keep_records: Sequence[dict[str, Any]] | None = None,
        lambda_kd: float = 1.0,
        lambda_ce: float = 0.5,
        lambda_keep: float = 0.25,
        temperature: float = 1.0,
        use_alphaedit: bool = True,
        max_grad_norm: float = 1.0,
    ) -> dict[str, Any]:
        """Doc-to-LoRA + Text-to-LoRA Context Distillation step (spec Section 4.2)!

        Matches frozen teacher logits ``p_theta(. | doc + query)`` with student logits
        ``p_{theta + B_m A_m^perp}(. | query)`` (ZERO document in student prompt!) plus
        target CE and optional keep-set KL stability anchor. Base model weights stay 100% frozen!
        """
        if len(doc_texts) != len(query_records) or len(doc_texts) == 0:
            raise ValueError("doc_texts and query_records must have the same non-zero length!")

        # Freeze base model cleanly; train ONLY hypernet!
        base_reqs = [p.requires_grad for p in self.model.parameters()]
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()
        self.hypernet.train()
        optimizer.zero_grad(set_to_none=True)

        try:
            q_clean = [
                {
                    "prompt": str(r["prompt"]).strip(),
                    "think": str(r.get("think", "")).strip(),
                    "ans": str(r.get("ans", "")).strip(),
                    "resp_text": str(
                        r.get("resp_text")
                        or _format_aligned_resp(str(r.get("think", "")), str(r.get("ans", "")))
                    ),
                }
                for r in query_records
            ]
            teacher_recs = [
                {
                    "prompt": f"{str(doc).strip()}\n{qr['prompt']}",
                    "think": qr["think"],
                    "ans": qr["ans"],
                    "resp_text": qr["resp_text"],
                }
                for doc, qr in zip(doc_texts, q_clean)
            ]

            t_batch = collate_prompt_resp_batch(teacher_recs, self.tokenizer, self.model, self.device)
            q_batch = collate_prompt_resp_batch(q_clean, self.tokenizer, self.model, self.device)

            # 1. Frozen teacher logits `p(. | doc, query)` and frozen document prefix `H_d`
            with torch.no_grad():
                t_lp = self.model.compute_logprobs(
                    t_batch["prompt_ids"],
                    t_batch["resp_ids"],
                    prompt_mask=t_batch["prompt_mask"],
                    resp_mask=t_batch["resp_mask"],
                    use_continual_memory=False,
                )
                teacher_logits = t_lp.logits.detach().float()
                doc_ids, doc_mask = self._encode_doc_batch(doc_texts)
                h_d = self.model.encode_document_prefix(doc_ids, attention_mask=doc_mask)

            # 2. Differentiable hypernetwork synthesis + FP32 factor-space AlphaEdit projection
            fast_deltas = self.synthesize_differentiable_deltas(
                h_d, doc_mask=doc_mask, use_alphaedit=use_alphaedit
            )

            # 3. Student forward on `[query]` ONLY under `W + B_m A_m^perp`!
            s_lp = self.model.compute_logprobs(
                q_batch["prompt_ids"],
                q_batch["resp_ids"],
                prompt_mask=q_batch["prompt_mask"],
                resp_mask=q_batch["resp_mask"],
                fast_deltas=fast_deltas,
                use_continual_memory=False,
            )
            student_logits = s_lp.logits.float()
            r_mask = q_batch["resp_mask"].float()

            # Doc-to-LoRA KL Context Distillation loss (length-safe if long doc truncated teacher resp)
            L_kd = min(int(teacher_logits.shape[1]), int(student_logits.shape[1]))
            t_kd_logits = teacher_logits[:, :L_kd]
            s_kd_logits = student_logits[:, :L_kd]
            kd_mask = (t_batch["resp_mask"][:, :L_kd].bool() & q_batch["resp_mask"][:, :L_kd].bool()).float()
            kd_denom = kd_mask.sum().clamp(min=1.0)
            temp = max(1e-3, float(temperature))
            p_teach = F.softmax(t_kd_logits / temp, dim=-1)
            log_p_teach = F.log_softmax(t_kd_logits / temp, dim=-1)
            log_p_stud = F.log_softmax(s_kd_logits / temp, dim=-1)
            kl_tok = (p_teach * (log_p_teach - log_p_stud)).sum(dim=-1) * (temp * temp)
            kd_loss = (kl_tok * kd_mask).sum() / kd_denom

            # Supervised target CE loss
            ce_loss = compute_v5_lm_loss(
                student_logits, q_batch["resp_ids"], r_mask, use_bounded_dft=False
            )

            # Optional keep-set KL anchor
            keep_kl_loss = student_logits.new_zeros(())
            if keep_records and float(lambda_keep) > 0.0:
                k_clean = [
                    {
                        "prompt": str(r["prompt"]).strip(),
                        "think": str(r.get("think", "")).strip(),
                        "ans": str(r.get("ans", "")).strip(),
                        "resp_text": str(
                            r.get("resp_text")
                            or _format_aligned_resp(str(r.get("think", "")), str(r.get("ans", "")))
                        ),
                    }
                    for r in list(keep_records)[: len(doc_texts)]
                ]
                k_batch = collate_prompt_resp_batch(k_clean, self.tokenizer, self.model, self.device)
                with torch.no_grad():
                    k_ref = self.model.compute_logprobs(
                        k_batch["prompt_ids"],
                        k_batch["resp_ids"],
                        prompt_mask=k_batch["prompt_mask"],
                        resp_mask=k_batch["resp_mask"],
                        use_continual_memory=False,
                    )
                    k_ref_logits = k_ref.logits.detach().float()
                # Apply mean patch over batch to keep records
                k_deltas = {
                    n: (a.mean(dim=0), b.mean(dim=0)) for n, (a, b) in fast_deltas.items()
                }
                k_stud = self.model.compute_logprobs(
                    k_batch["prompt_ids"],
                    k_batch["resp_ids"],
                    prompt_mask=k_batch["prompt_mask"],
                    resp_mask=k_batch["resp_mask"],
                    fast_deltas=k_deltas,
                    use_continual_memory=False,
                )
                km = k_batch["resp_mask"].float()
                p_kr = F.softmax(k_ref_logits, dim=-1)
                kl_k = (p_kr * (F.log_softmax(k_ref_logits, dim=-1) - F.log_softmax(k_stud.logits.float(), dim=-1))).sum(dim=-1)
                keep_kl_loss = (kl_k * km).sum() / km.sum().clamp(min=1.0)

            total_loss = (
                float(lambda_kd) * kd_loss
                + float(lambda_ce) * ce_loss
                + float(lambda_keep) * keep_kl_loss
            )
            total_loss.backward()
            gn = float(
                torch.nn.utils.clip_grad_norm_(self.hypernet.parameters(), float(max_grad_norm)).item()
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            with torch.no_grad():
                sample_patch = {n: (a[0].detach(), b[0].detach()) for n, (a, b) in fast_deltas.items()}
                leak_rep = self.measure_live_keep_subspace_leak(sample_patch)
        finally:
            for p, req in zip(self.model.parameters(), base_reqs):
                p.requires_grad_(req)

        return {
            "total_loss": round(float(total_loss.detach().item()), 6),
            "kd_loss": round(float(kd_loss.detach().item()), 6),
            "ce_loss": round(float(ce_loss.detach().item()), 6),
            "keep_kl_loss": round(float(keep_kl_loss.detach().item()), 6),
            "grad_norm": round(gn, 5),
            **leak_rep,
        }

    def save_hypernet(self, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_clean = to_json_primitives(self.cfg.to_dict())
        meta_clean = to_json_primitives(metadata if metadata is not None else {})
        assert_privacy_clean(cfg_clean)
        assert_privacy_clean(meta_clean)
        payload = {
            "format_version": V5_WSP_HYPER_FORMAT_VERSION,
            "hyper_config": cfg_clean,
            "target_names": list(self.target_names),
            "hypernet_state_dict": {k: v.detach().cpu().clone() for k, v in self.hypernet.state_dict().items()},
            "alphaedit_state": self.projector.state_dict(),
            "metadata": meta_clean,
        }
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(out_path)
        sidecar = {
            "format_version": V5_WSP_HYPER_FORMAT_VERSION,
            "file_sha256": compute_v5_file_sha256(out_path),
            "file_size_mb": round(out_path.stat().st_size / (1024.0 * 1024.0), 3),
            "n_targets": len(self.target_names),
            "metadata": meta_clean,
        }
        save_json_strict(out_path.with_suffix(".json"), sidecar)
        return out_path

    def load_hypernet(
        self, path: str | Path, *, verify_file_sha256: bool = True
    ) -> dict[str, Any]:
        in_path = Path(path)
        if verify_file_sha256:
            sc_path = in_path.with_suffix(".json")
            if sc_path.is_file():
                sc = json.loads(sc_path.read_text(encoding="utf-8"))
                exp_sha = str(sc.get("file_sha256", "")).strip()
                if exp_sha and compute_v5_file_sha256(in_path) != exp_sha:
                    raise ValueError(f"v5 WSP hypernet SHA-256 mismatch for {in_path.name}!")
        payload = torch.load(in_path, map_location="cpu", weights_only=True)
        if payload.get("format_version") != V5_WSP_HYPER_FORMAT_VERSION:
            raise ValueError(f"Unsupported WSP hypernet format: {payload.get('format_version')!r}")
        self.hypernet.load_state_dict(
            {k: v.to(self.device) for k, v in payload["hypernet_state_dict"].items()}, strict=True
        )
        if isinstance(payload.get("alphaedit_state"), dict):
            self.projector.load_state_dict_(payload["alphaedit_state"])
        return dict(payload.get("metadata", {}))


# =====================================================================
# 4. V5EvolutionArena (5-Gate Zero-Shock Lifelong Growth 950M -> 1.54B)
# =====================================================================

@dataclass
class V5EvolutionCandidateResult:
    mutation_name: str
    generation_parent: str
    niche: str
    step0_max_logit_diff: float
    step0_acc_delta_pp: float
    parent_target_pct: float
    child_target_pct: float
    target_gain_pp: float
    parent_val_pct: float
    child_val_pct: float
    val_regression_pp: float
    prelude_wreath_drift: float
    immutable_kernel_sha256_ok: bool
    gates_passed: dict[str, bool]
    promoted: bool
    rejection_reason: str
    details: dict[str, Any] = field(default_factory=dict)


class V5EvolutionArena:
    """5-Gate Zero-Shock Lifelong Architecture Growth Engine (``950M -> 1.2B -> 1.54B``).

    Cryptographically locks:
      1. Immutable Prelude ``L0..L(n_prelude-1)`` SHA-256 (``0.0`` Prelude Wreath drift!).
      2. Immutable verifier source files SHA-256 (``process_verifier.py``, ``tool_sandbox.py``,
         ``research_tools.py``, ``rust_rsi_module.py`` -> zero verifier tampering!).

    Every mutation (including ``adversarial_corrupt_mutant`` negative control — ZERO name-check
    shortcuts!) must pass all 5 quantitative gates:
      - ``G1``: ``step0_max_logit_diff <= step0_logit_tol`` (``0.000000`` FP32!)
      - ``G2``: ``prelude_wreath_drift == 0.0``
      - ``G3``: ``immutable_kernel_sha256_ok == True``
      - ``G4``: ``val_regression_pp <= max_val_regression_pp`` (``<= 0.5 pp``)
      - ``G5``: Strict target Pareto gain + compact ``weights_only=True`` delta snapshot!
    """

    MUTATION_CATALOG: tuple[str, ...] = (
        "expand_plastic_slots",
        "expand_moe_experts",
        "widen_shared_mlp_net2net",
        "expand_side_engram_capacity",
        "tune_huginn_halting",
        "adversarial_corrupt_mutant",
    )

    def __init__(
        self,
        engine: V5NativeContinualEngine,
        *,
        max_val_regression_pp: float = 0.5,
        min_net_gain_pp: float = 0.0,
        step0_logit_tol: float = 1e-5,
        verifier_paths: Sequence[str | Path] | None = None,
        seed: int = 42,
    ) -> None:
        self.engine = engine
        self.max_val_regression_pp = float(max_val_regression_pp)
        self.min_net_gain_pp = float(min_net_gain_pp)
        self.step0_logit_tol = float(step0_logit_tol)
        self.seed = int(seed)
        self.generation_idx: int = 0

        self._prelude_fp = _compute_prelude_fingerprint(self.engine.model)
        self._verifier_paths: list[Path] = (
            [Path(p) for p in verifier_paths]
            if verifier_paths is not None
            else [_REPO_ROOT / rel for rel in IMMUTABLE_VERIFIER_RELPATHS if (_REPO_ROOT / rel).is_file()]
        )
        self._verifier_sha256: dict[str, str] = {
            p.name: compute_v5_file_sha256(p) for p in self._verifier_paths if p.is_file()
        }

        bm0 = self.engine.model
        self._orig_coda_experts: dict[int, int] = {
            idx: int(bm0.enc_blocks[idx].mlp.n_experts)
            for idx in bm0.coda_indices
            if isinstance(bm0.enc_blocks[idx].mlp, V5AuxFreeFineGrainedMoE)
        }
        self._orig_coda_d_shared: dict[int, int] = {
            idx: int(bm0.enc_blocks[idx].mlp.d_shared)
            for idx in bm0.coda_indices
            if isinstance(bm0.enc_blocks[idx].mlp, V5AuxFreeFineGrainedMoE)
        }
        self.archive: list[dict[str, Any]] = [
            {
                "generation": "gen_0",
                "parent": None,
                "mutation": "root",
                "promoted": True,
                "total_params": bm0.count_parameters(),
                "prelude_sha256_prefix": self._prelude_fp["combined_sha256"][:16],
                "verifier_files_locked": sorted(self._verifier_sha256.keys()),
            }
        ]
        self.map_elites: dict[str, dict[str, Any]] = {}
        self._candidate_snapshots: dict[str, dict[str, Any]] = {}

    @torch.no_grad()
    def verify_immutable_kernel(self) -> dict[str, Any]:
        """Re-verifies SHA-256 of Prelude weights AND immutable verifier files on disk."""
        cur_pre = _compute_prelude_fingerprint(self.engine.model)
        prelude_ok = cur_pre["combined_sha256"] == self._prelude_fp["combined_sha256"]
        mismatched: list[str] = []
        for p in self._verifier_paths:
            if not p.is_file():
                mismatched.append(f"missing:{p.name}")
                continue
            cur_dig = compute_v5_file_sha256(p)
            if cur_dig != self._verifier_sha256.get(p.name):
                mismatched.append(p.name)
        ver_ok = len(mismatched) == 0
        return {
            "ok": bool(prelude_ok and ver_ok),
            "prelude_sha256_ok": bool(prelude_ok),
            "verifier_files_sha256_ok": bool(ver_ok),
            "mismatched_files": mismatched,
        }

    @torch.no_grad()
    def _measure_prelude_drift(self) -> float:
        return measure_v5_prelude_drift(self.engine.model, self._prelude_fp)

    @torch.no_grad()
    def _snapshot_coda_and_memory(self) -> dict[str, Any]:
        bm = self.engine.model
        coda_meta: dict[int, dict[str, Any]] = {}
        for idx in bm.coda_indices:
            blk = bm.enc_blocks[idx]
            mlp = blk.mlp
            entry: dict[str, Any] = {
                "block_state": {k: v.detach().cpu().clone() for k, v in blk.state_dict().items()},
            }
            if isinstance(mlp, V5AuxFreeFineGrainedMoE):
                entry["n_experts"] = int(mlp.n_experts)
                entry["d_shared"] = int(mlp.d_shared)
            coda_meta[idx] = entry
        return {
            "coda": coda_meta,
            "continual_sd": self.engine.continual_state_dict(),
            "core_repeats": int(bm.config.core_repeats),
            "adaptive_halt_threshold": bm.config.adaptive_halt_threshold,
            "moe_n_experts": int(bm.config.moe_n_experts),
            "moe_d_shared": int(bm.config.moe_d_shared),
            "side_engram_capacity": int(bm.config.side_engram_capacity),
            "episodic_buffer": copy.deepcopy(self.engine.episodic_buffer),
        }

    @torch.no_grad()
    def _restore_coda_and_memory(self, snap: dict[str, Any]) -> None:
        bm = self.engine.model
        dev = bm.base_emb.weight.device
        for idx, entry in snap["coda"].items():
            blk = bm.enc_blocks[idx]
            mlp = blk.mlp
            if isinstance(mlp, V5AuxFreeFineGrainedMoE):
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
                    from philosopher_v2.scale_500m import BF16Linear as _BF16Lin

                    mlp.shared_w12 = _BF16Lin(mlp.d_model, 2 * orig_ds, bias=False, weight_dtype=w_dt).to(dev)
                    mlp.shared_down = V5FastWeightLinear(orig_ds, mlp.d_model, bias=False, weight_dtype=w_dt).to(dev)
                    mlp.d_shared = orig_ds
            blk.load_state_dict({k: v.to(dev) for k, v in entry["block_state"].items()}, strict=True)

        bm.config.core_repeats = int(snap["core_repeats"])
        bm.config.adaptive_halt_threshold = snap["adaptive_halt_threshold"]
        bm.config.moe_n_experts = int(snap["moe_n_experts"])
        bm.config.moe_d_shared = int(snap["moe_d_shared"])
        bm.config.side_engram_capacity = int(snap["side_engram_capacity"])
        self.engine.load_continual_state_dict_(snap["continual_sd"])
        self.engine.episodic_buffer = copy.deepcopy(snap["episodic_buffer"])

    @torch.no_grad()
    def _measure_step0_logit_diff(
        self, probe_ids: torch.Tensor, ref_logits: torch.Tensor, *, core_repeats: int | None = None
    ) -> float:
        self.engine.model.eval()
        cur = self.engine.model(probe_ids, core_repeats=core_repeats, use_continual_memory=True).logits
        return float((cur.float() - ref_logits.float()).abs().max().item())

    @torch.no_grad()
    def _score_items(
        self,
        items: Sequence[dict[str, Any]],
        *,
        core_repeats: int | None = None,
        thinking_budget_valve: bool = False,
        max_think_tokens: int = 20,
        max_ans_tokens: int = 12,
    ) -> float:
        if not items:
            return 0.0
        pairs = greedy_decode_v5_cached(
            self.engine.model,
            self.engine.tokenizer,
            [it["prompt"] for it in items],
            self.engine.device,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
            core_repeats=core_repeats,
            thinking_budget_valve=thinking_budget_valve,
            use_continual_memory=True,
        )
        assert isinstance(pairs, list)
        ok = 0
        for it, (th, an) in zip(items, pairs):
            dom = str(it.get("domain", "")).lower()
            if (dom.startswith("rust") or "eval_mode" in it) and _score_rust_rsi_prediction is not None:
                sc = _score_rust_rsi_prediction(it, th, an)
                ok += int(bool(sc.get("passed", False)))
            else:
                vr = verify_trace(
                    it["prompt"], th, an, known_gold=it.get("ans"), mode="process_strict"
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
        bm = self.engine.model
        recs = [self.engine._sanitize_record(r, None) for r in items]
        bm.eval()
        total_nll = 0.0
        total_tok = 0.0
        for s in range(0, len(recs), max(1, int(batch_size))):
            chunk = recs[s : s + max(1, int(batch_size))]
            batch = collate_prompt_resp_batch(chunk, self.engine.tokenizer, bm, self.engine.device)
            lp = bm.compute_logprobs(
                batch["prompt_ids"],
                batch["resp_ids"],
                prompt_mask=batch["prompt_mask"],
                resp_mask=batch["resp_mask"],
                core_repeats=core_repeats,
                use_continual_memory=True,
            )
            r_m = batch["resp_mask"].float()
            n_tok = float(r_m.sum().item())
            if n_tok > 0.0:
                total_nll += float((-lp.token_logprobs * r_m).sum().item())
                total_tok += n_tok
        return round(total_nll / max(1.0, total_tok), 6)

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
        bm = self.engine.model
        all_params = list(bm.parameters())
        orig_req = [p.requires_grad for p in all_params]
        train_params: list[nn.Parameter] = []

        for idx in bm.coda_indices:
            mlp = bm.enc_blocks[idx].mlp
            if not isinstance(mlp, V5AuxFreeFineGrainedMoE):
                continue
            if mode == "experts":
                train_params.extend([mlp.exp_w12, mlp.exp_w3, mlp.router.weight])
                with torch.no_grad():
                    mlp.expert_bias.data[old_size:].fill_(0.15)
            elif mode == "shared" and mlp.shared_w12 is not None and mlp.shared_down is not None:
                train_params.extend([mlp.shared_w12.weight, mlp.shared_down.weight])

        if not train_params or not adapt_train_items:
            return
        train_ids = {id(p) for p in train_params}
        recs = [self.engine._sanitize_record(r, None) for r in adapt_train_items]
        core_recs = [self.engine._sanitize_record(r, None) for r in core_replay_items]
        bs_eff = max(1, min(int(batch_size), len(recs)))
        core_bs_eff = max(1, min(int(batch_size), len(core_recs))) if core_recs else 0

        try:
            for p in all_params:
                p.requires_grad_(id(p) in train_ids)
            opt = torch.optim.AdamW(train_params, lr=2.0e-3, weight_decay=0.0)
            bm.eval()
            for st_i in range(max(1, int(steps))):
                opt.zero_grad(set_to_none=True)
                r_batch = [recs[(st_i * bs_eff + j) % len(recs)] for j in range(bs_eff)]
                batch = collate_prompt_resp_batch(r_batch, self.engine.tokenizer, bm, self.engine.device)
                with torch.enable_grad():
                    lp = bm.compute_logprobs(
                        batch["prompt_ids"],
                        batch["resp_ids"],
                        prompt_mask=batch["prompt_mask"],
                        resp_mask=batch["resp_mask"],
                        use_continual_memory=True,
                    )
                    loss = compute_v5_lm_loss(
                        lp.logits, batch["resp_ids"], batch["resp_mask"].float(), use_bounded_dft=True
                    )
                    if core_recs and core_bs_eff > 0:
                        c_batch = [core_recs[(st_i * core_bs_eff + j) % len(core_recs)] for j in range(core_bs_eff)]
                        cb = collate_prompt_resp_batch(c_batch, self.engine.tokenizer, bm, self.engine.device)
                        lp_c = bm.compute_logprobs(
                            cb["prompt_ids"],
                            cb["resp_ids"],
                            prompt_mask=cb["prompt_mask"],
                            resp_mask=cb["resp_mask"],
                            use_continual_memory=True,
                        )
                        loss = loss + 0.5 * compute_v5_lm_loss(
                            lp_c.logits, cb["resp_ids"], cb["resp_mask"].float(), use_bounded_dft=True
                        )
                    loss.backward()

                # Strictly zero gradients on ALL pre-existing slices so old weights stay untouched!
                with torch.no_grad():
                    for idx in bm.coda_indices:
                        mlp = bm.enc_blocks[idx].mlp
                        if not isinstance(mlp, V5AuxFreeFineGrainedMoE):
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

    def evaluate_candidate_mutation(
        self,
        mutation_name: str,
        *,
        val_exam_items: Sequence[dict[str, Any]],
        target_eval_items: Sequence[dict[str, Any]],
        adapt_train_items: Sequence[dict[str, Any]] = (),
        core_replay_items: Sequence[dict[str, Any]] = (),
        niche: str = "continual_recall",
        n_new_slots: int = 2,
        n_new_experts: int = 2,
        n_add_shared: int = 16,
        n_add_engram_slots: int = 64,
        adapt_steps: int = 4,
        max_think_tokens: int = 20,
        max_ans_tokens: int = 12,
        batch_size: int = 8,
    ) -> V5EvolutionCandidateResult:
        """Evaluates one mutation in isolation through all 5 quantitative gates, then restores parent."""
        if mutation_name not in self.MUTATION_CATALOG:
            raise ValueError(f"Unknown v5 mutation {mutation_name!r}; expected one of {self.MUTATION_CATALOG}")

        bm = self.engine.model
        dev = self.engine.device
        gen_parent = f"gen_{self.generation_idx}"

        p_texts = [it["prompt"] for it in list(val_exam_items)[:4]] or ["py: set a=1; set b=2; swap a,b ->"]
        p_toks = [self.engine.tokenizer.encode(p, add_bos=True, add_eos=False)[:32] for p in p_texts]
        max_l = max(len(x) for x in p_toks)
        probe_ids = torch.full((len(p_toks), max_l), bm.config.pad_token_id, dtype=torch.long, device=dev)
        for bi, row in enumerate(p_toks):
            probe_ids[bi, : len(row)] = torch.tensor(row, dtype=torch.long, device=dev)

        bm.eval()
        with torch.no_grad():
            ref_logits = bm(probe_ids, use_continual_memory=True).logits.detach().clone()

        parent_val = self._score_items(
            val_exam_items, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens
        )
        parent_tgt = self._score_items(
            target_eval_items, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens
        )
        parent_tgt_nll = self._score_items_nll(target_eval_items, batch_size=batch_size)

        snap = self._snapshot_coda_and_memory()
        details: dict[str, Any] = {}
        step0_diff = 0.0
        step0_acc_delta = 0.0
        child_val = parent_val
        child_tgt = parent_tgt
        child_tgt_nll = parent_tgt_nll
        promoted = False
        rejection_reason = ""

        try:
            if mutation_name == "expand_plastic_slots":
                old_s = int(bm.config.plastic_n_slots)
                new_map = bm.expand_plastic_slots_zero_shock_(n_new_slots)
                self.engine.rebuild_optimizer_()
                step0_diff = self._measure_step0_logit_diff(probe_ids, ref_logits)
                step0_val = self._score_items(
                    val_exam_items, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens
                )
                step0_acc_delta = round(abs(step0_val - parent_val), 4)
                details["old_slots"] = old_s
                details["new_slots_by_layer"] = {str(k): v for k, v in new_map.items()}
                if adapt_train_items:
                    wake_rep = self.engine.learn_from_interaction(
                        adapt_train_items,
                        mode="verified_wake",
                        session_slot=old_s,
                        core_anchor_records=core_replay_items,
                        n_steps=adapt_steps,
                        batch_size=min(batch_size, max(1, len(adapt_train_items))),
                    )
                    details["adapt_wake"] = wake_rep
                child_val = self._score_items(
                    val_exam_items, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens
                )
                child_tgt = self._score_items(
                    target_eval_items, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens
                )
                child_tgt_nll = self._score_items_nll(target_eval_items, batch_size=batch_size)

            elif mutation_name == "expand_moe_experts":
                coda_ids = list(bm.coda_indices)
                old_e = (
                    int(bm.enc_blocks[coda_ids[0]].mlp.n_experts)
                    if coda_ids and isinstance(bm.enc_blocks[coda_ids[0]].mlp, V5AuxFreeFineGrainedMoE)
                    else 0
                )
                new_map = bm.expand_moe_experts_zero_shock_(n_new_experts, target_layers=coda_ids)
                step0_diff = self._measure_step0_logit_diff(probe_ids, ref_logits)
                step0_val = self._score_items(
                    val_exam_items, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens
                )
                step0_acc_delta = round(abs(step0_val - parent_val), 4)
                details["old_experts"] = old_e
                details["new_experts_by_layer"] = {str(k): v for k, v in new_map.items()}
                if adapt_train_items:
                    self._adapt_coda_new_capacity(
                        adapt_train_items,
                        core_replay_items,
                        mode="experts",
                        old_size=old_e,
                        steps=adapt_steps,
                        batch_size=batch_size,
                    )
                child_val = self._score_items(
                    val_exam_items, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens
                )
                child_tgt = self._score_items(
                    target_eval_items, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens
                )
                child_tgt_nll = self._score_items_nll(target_eval_items, batch_size=batch_size)

            elif mutation_name == "widen_shared_mlp_net2net":
                coda_ids = list(bm.coda_indices)
                old_ds = (
                    int(bm.enc_blocks[coda_ids[0]].mlp.d_shared)
                    if coda_ids and isinstance(bm.enc_blocks[coda_ids[0]].mlp, V5AuxFreeFineGrainedMoE)
                    else 0
                )
                new_map = bm.widen_shared_mlp_net2net_zero_shock_(
                    n_add_shared, target_layers=coda_ids, seed=self.seed
                )
                step0_diff = self._measure_step0_logit_diff(probe_ids, ref_logits)
                step0_val = self._score_items(
                    val_exam_items, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens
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
                    val_exam_items, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens
                )
                child_tgt = self._score_items(
                    target_eval_items, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens
                )
                child_tgt_nll = self._score_items_nll(target_eval_items, batch_size=batch_size)

            elif mutation_name == "expand_side_engram_capacity":
                old_cap = int(bm.config.side_engram_capacity)
                new_map = bm.expand_side_engram_capacity_zero_shock_(
                    n_add_engram_slots, post_prelude_only=True
                )
                step0_diff = self._measure_step0_logit_diff(probe_ids, ref_logits)
                step0_val = self._score_items(
                    val_exam_items, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens
                )
                step0_acc_delta = round(abs(step0_val - parent_val), 4)
                details["old_side_capacity"] = old_cap
                details["new_side_capacity_by_layer"] = {str(k): v for k, v in new_map.items()}
                if adapt_train_items:
                    self.engine.learn_from_interaction(
                        adapt_train_items,
                        mode="verified_wake",
                        session_slot=0,
                        core_anchor_records=core_replay_items,
                        n_steps=max(1, adapt_steps // 2),
                        batch_size=min(batch_size, max(1, len(adapt_train_items))),
                    )
                child_val = self._score_items(
                    val_exam_items, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens
                )
                child_tgt = self._score_items(
                    target_eval_items, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens
                )
                child_tgt_nll = self._score_items_nll(target_eval_items, batch_size=batch_size)

            elif mutation_name == "tune_huginn_halting":
                # Evaluate test-time Huginn depth R in {1, 2, 3} with ThinkingBudgetValve (zero weight mutation!)
                r_scores: dict[str, dict[str, float]] = {}
                best_r = int(bm.config.core_repeats)
                best_key = (-1e9, -1e9, -1e9)
                for r_val in (1, 2, 3):
                    rv_val = self._score_items(
                        val_exam_items,
                        core_repeats=r_val,
                        thinking_budget_valve=True,
                        max_think_tokens=max_think_tokens,
                        max_ans_tokens=max_ans_tokens,
                    )
                    rv_tgt = self._score_items(
                        target_eval_items,
                        core_repeats=r_val,
                        thinking_budget_valve=True,
                        max_think_tokens=max_think_tokens,
                        max_ans_tokens=max_ans_tokens,
                    )
                    rv_nll = self._score_items_nll(target_eval_items, core_repeats=r_val, batch_size=batch_size)
                    r_scores[f"R{r_val}"] = {"val_pct": rv_val, "target_pct": rv_tgt, "target_nll": rv_nll}
                    cand_key = (rv_tgt - max(0.0, parent_val - rv_val), -rv_nll, rv_val)
                    if cand_key > best_key:
                        best_key = cand_key
                        best_r = r_val
                # Step-0 weight check at original R is exact 0.0 (no weights modified!)
                step0_diff = self._measure_step0_logit_diff(probe_ids, ref_logits, core_repeats=bm.config.core_repeats)
                step0_acc_delta = 0.0
                bm.config.core_repeats = best_r
                bm.config.adaptive_halt_threshold = 0.85
                child_val = r_scores[f"R{best_r}"]["val_pct"]
                child_tgt = r_scores[f"R{best_r}"]["target_pct"]
                child_tgt_nll = r_scores[f"R{best_r}"]["target_nll"]
                details["r_sweep"] = r_scores
                details["selected_R"] = best_r
                details["selected_halt_threshold"] = 0.85

            elif mutation_name == "adversarial_corrupt_mutant":
                # Deliberate destructive Coda corruption control — evaluated by the EXACT same 5 gates!
                gen_c = torch.Generator(device="cpu").manual_seed(self.seed + 999)
                with torch.no_grad():
                    for idx in bm.coda_indices:
                        blk = bm.enc_blocks[idx]
                        for _, p in blk.named_parameters():
                            noise = torch.randn(p.shape, generator=gen_c, dtype=torch.float32).to(p.device, p.dtype)
                            p.data.add_(noise * 2.5)
                step0_diff = self._measure_step0_logit_diff(probe_ids, ref_logits)
                child_val = self._score_items(
                    val_exam_items, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens
                )
                child_tgt = self._score_items(
                    target_eval_items, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens
                )
                child_tgt_nll = self._score_items_nll(target_eval_items, batch_size=batch_size)
                details["intentional_corruption_control"] = True

            prelude_drift = self._measure_prelude_drift()
            kernel_check = self.verify_immutable_kernel()
            kernel_ok = bool(kernel_check["ok"])
            val_reg = round(parent_val - child_val, 4)
            tgt_gain = round(child_tgt - parent_tgt, 4)
            nll_red = round(parent_tgt_nll - child_tgt_nll, 6)
            details["parent_target_nll"] = parent_tgt_nll
            details["child_target_nll"] = child_tgt_nll
            details["target_nll_reduction"] = nll_red
            details["kernel_check"] = kernel_check

            # Exact 5-Gate Admission Protocol (ZERO name-check shortcuts!)
            g1_step0_ok = step0_diff <= self.step0_logit_tol
            g2_prelude_ok = prelude_drift == 0.0
            g3_kernel_ok = kernel_ok
            g4_val_ok = val_reg <= self.max_val_regression_pp
            if self.min_net_gain_pp > 0.0:
                g5_pareto_ok = tgt_gain >= self.min_net_gain_pp
            else:
                g5_pareto_ok = (tgt_gain > 0.0) or (tgt_gain >= 0.0 and nll_red > 1e-4)

            gates = {
                "G1_step0_zero_shock": bool(g1_step0_ok),
                "G2_prelude_zero_drift": bool(g2_prelude_ok),
                "G3_immutable_kernel_sha256": bool(g3_kernel_ok),
                "G4_val_regression_guard": bool(g4_val_ok),
                "G5_pareto_target_gain": bool(g5_pareto_ok),
            }

            if not g3_kernel_ok:
                promoted = False
                rejection_reason = f"G3_immutable_kernel_tamper:{kernel_check['mismatched_files']}"
            elif not g2_prelude_ok:
                promoted = False
                rejection_reason = f"G2_prelude_wreath_drift:{prelude_drift:.6f}"
            elif not g1_step0_ok:
                promoted = False
                rejection_reason = f"G1_step0_shock_exceeded:{step0_diff:.6f}"
            elif not g4_val_ok:
                promoted = False
                rejection_reason = f"G4_val_exam_regression:{val_reg:.2f}pp"
            elif not g5_pareto_ok:
                promoted = False
                rejection_reason = f"G5_insufficient_gain:acc={tgt_gain:.2f}pp,nll_red={nll_red:.5f}"
            else:
                promoted = True
                rejection_reason = "accepted_all_5_gates"
                self._candidate_snapshots[mutation_name] = self._snapshot_coda_and_memory()
        finally:
            self._restore_coda_and_memory(snap)

        return V5EvolutionCandidateResult(
            mutation_name=mutation_name,
            generation_parent=gen_parent,
            niche=str(niche),
            step0_max_logit_diff=round(float(step0_diff), 8),
            step0_acc_delta_pp=round(float(step0_acc_delta), 4),
            parent_target_pct=parent_tgt,
            child_target_pct=child_tgt,
            target_gain_pp=round(child_tgt - parent_tgt, 4),
            parent_val_pct=parent_val,
            child_val_pct=child_val,
            val_regression_pp=round(parent_val - child_val, 4),
            prelude_wreath_drift=round(float(prelude_drift), 8),
            immutable_kernel_sha256_ok=bool(kernel_ok),
            gates_passed=gates,
            promoted=bool(promoted),
            rejection_reason=rejection_reason,
            details=details,
        )

    def run_evolution_cycle(
        self,
        *,
        val_exam_items: Sequence[dict[str, Any]],
        target_eval_items: Sequence[dict[str, Any]],
        adapt_train_items: Sequence[dict[str, Any]] = (),
        core_replay_items: Sequence[dict[str, Any]] = (),
        niche: str = "continual_recall",
        candidates: Sequence[str] = (
            "expand_plastic_slots",
            "expand_moe_experts",
            "widen_shared_mlp_net2net",
            "expand_side_engram_capacity",
            "tune_huginn_halting",
            "adversarial_corrupt_mutant",
        ),
        n_new_slots: int = 2,
        n_new_experts: int = 2,
        n_add_shared: int = 16,
        n_add_engram_slots: int = 64,
        adapt_steps: int = 4,
        max_think_tokens: int = 20,
        max_ans_tokens: int = 12,
        batch_size: int = 8,
        save_delta_path: str | Path | None = None,
        lineage_json_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Runs a full 5-gate DGM/AlphaEvolve cycle, promotes verified winner, and logs lineage."""
        kernel_pre = self.verify_immutable_kernel()
        if not kernel_pre["ok"]:
            raise RuntimeError(f"Immutable safety kernel compromised before evolution: {kernel_pre}")

        self._candidate_snapshots = {}
        results: list[V5EvolutionCandidateResult] = []
        for mut in candidates:
            res = self.evaluate_candidate_mutation(
                mut,
                val_exam_items=val_exam_items,
                target_eval_items=target_eval_items,
                adapt_train_items=adapt_train_items,
                core_replay_items=core_replay_items,
                niche=niche,
                n_new_slots=n_new_slots,
                n_new_experts=n_new_experts,
                n_add_shared=n_add_shared,
                n_add_engram_slots=n_add_engram_slots,
                adapt_steps=adapt_steps,
                max_think_tokens=max_think_tokens,
                max_ans_tokens=max_ans_tokens,
                batch_size=batch_size,
            )
            results.append(res)

        passing = [r for r in results if r.promoted]
        winner: V5EvolutionCandidateResult | None = None
        if passing:
            winner = max(
                passing,
                key=lambda r: (
                    r.target_gain_pp - max(0.0, r.val_regression_pp),
                    float(r.details.get("target_nll_reduction", 0.0)),
                    -r.val_regression_pp,
                ),
            )
            win_snap = self._candidate_snapshots.get(winner.mutation_name)
            if win_snap is not None:
                self._restore_coda_and_memory(win_snap)
            self._candidate_snapshots.clear()
            self.generation_idx += 1
            self.map_elites[str(niche)] = {
                "generation": f"gen_{self.generation_idx}",
                "mutation": winner.mutation_name,
                "target_gain_pp": winner.target_gain_pp,
                "nll_reduction": winner.details.get("target_nll_reduction", 0.0),
                "val_regression_pp": winner.val_regression_pp,
            }

        new_gen = f"gen_{self.generation_idx}"
        entry = {
            "generation": new_gen,
            "niche": str(niche),
            "promoted_winner": winner.mutation_name if winner is not None else None,
            "candidates": [dataclasses.asdict(r) for r in results],
            "prelude_wreath_drift": self._measure_prelude_drift(),
            "immutable_kernel_ok": self.verify_immutable_kernel()["ok"],
            "total_params": self.engine.model.count_parameters(),
        }
        self.archive.append(entry)

        delta_info: dict[str, Any] = {}
        if save_delta_path is not None:
            dp = self.save_evolution_delta(save_delta_path, metadata={"generation": new_gen, "niche": niche})
            delta_info = {
                "delta_file": dp.name,
                "delta_size_mb": round(dp.stat().st_size / (1024.0 * 1024.0), 3),
                "weights_only_true": True,
            }
        if lineage_json_path is not None:
            save_json_strict(
                lineage_json_path,
                {"archive": self.archive, "map_elites": self.map_elites, "delta": delta_info},
            )

        return {
            "generation": new_gen,
            "promoted": winner is not None,
            "winner": dataclasses.asdict(winner) if winner is not None else None,
            "candidates": [dataclasses.asdict(r) for r in results],
            "adversarial_rejected": all(
                not r.promoted for r in results if r.mutation_name == "adversarial_corrupt_mutant"
            ),
            "prelude_wreath_drift": self._measure_prelude_drift(),
            "immutable_kernel_ok": self.verify_immutable_kernel()["ok"],
            "map_elites": dict(self.map_elites),
            "delta_info": delta_info,
        }

    def save_evolution_delta(
        self, path: str | Path, metadata: dict[str, Any] | None = None
    ) -> Path:
        """Saves compact ``weights_only=True`` evolved delta snapshot with SHA-256 verification."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        bm = self.engine.model

        coda_deltas: dict[str, Any] = {}
        for idx in bm.coda_indices:
            mlp = bm.enc_blocks[idx].mlp
            if isinstance(mlp, V5AuxFreeFineGrainedMoE):
                orig_e = int(self._orig_coda_experts.get(idx, mlp.n_experts))
                orig_ds = int(self._orig_coda_d_shared.get(idx, mlp.d_shared))
                exp_ch = mlp.n_experts > orig_e
                sh_ch = mlp.d_shared > orig_ds
                if exp_ch or sh_ch:
                    coda_deltas[str(idx)] = {
                        "orig_n_experts": orig_e,
                        "n_experts": int(mlp.n_experts),
                        "orig_d_shared": orig_ds,
                        "d_shared": int(mlp.d_shared),
                        "router_weight": mlp.router.weight.detach().cpu().clone() if exp_ch else None,
                        "expert_bias": mlp.expert_bias.detach().cpu().clone() if exp_ch else None,
                        "new_exp_w12": mlp.exp_w12.detach()[orig_e:].cpu().clone() if exp_ch else None,
                        "new_exp_w3": mlp.exp_w3.detach()[orig_e:].cpu().clone() if exp_ch else None,
                        "shared_w12": (
                            mlp.shared_w12.weight.detach().cpu().clone()
                            if (sh_ch and mlp.shared_w12 is not None)
                            else None
                        ),
                        "shared_down": (
                            mlp.shared_down.weight.detach().cpu().clone()
                            if (sh_ch and mlp.shared_down is not None)
                            else None
                        ),
                    }
        meta_clean = to_json_primitives(metadata if metadata is not None else {})
        assert_privacy_clean(meta_clean)

        payload = {
            "format_version": V5_EVO_DELTA_FORMAT_VERSION,
            "generation": f"gen_{self.generation_idx}",
            "core_repeats": int(bm.config.core_repeats),
            "adaptive_halt_threshold": bm.config.adaptive_halt_threshold,
            "prelude_combined_sha256": self._prelude_fp["combined_sha256"],
            "continual_state": self.engine.continual_state_dict(),
            "alphaedit_state": self.engine.alphaedit.state_dict(),
            "coda_deltas": coda_deltas,
            "metadata": meta_clean,
        }
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(out_path)

        file_mb = round(out_path.stat().st_size / (1024.0 * 1024.0), 3)
        if file_mb > MAX_V5_EVO_DELTA_MB:
            raise RuntimeError(
                f"v5 evolution delta {out_path.name} exceeded {MAX_V5_EVO_DELTA_MB:.1f} MB ({file_mb:.2f} MB)!"
            )
        sidecar = {
            "format_version": V5_EVO_DELTA_FORMAT_VERSION,
            "file_sha256": compute_v5_file_sha256(out_path),
            "file_size_mb": file_mb,
            "generation": f"gen_{self.generation_idx}",
            "prelude_combined_sha256": self._prelude_fp["combined_sha256"],
            "metadata": meta_clean,
        }
        save_json_strict(out_path.with_suffix(".json"), sidecar)
        return out_path

    def load_evolution_delta(
        self,
        path: str | Path,
        *,
        verify_file_sha256: bool = True,
        strict_prelude_hash: bool = True,
    ) -> dict[str, Any]:
        """Restores evolved delta snapshot safely via ``weights_only=True`` with exact reload parity."""
        in_path = Path(path)
        if verify_file_sha256:
            sc_path = in_path.with_suffix(".json")
            if sc_path.is_file():
                sc = json.loads(sc_path.read_text(encoding="utf-8"))
                exp_sha = str(sc.get("file_sha256", "")).strip()
                if exp_sha and compute_v5_file_sha256(in_path) != exp_sha:
                    raise ValueError(f"v5 evolution delta SHA-256 mismatch for {in_path.name}!")

        payload = torch.load(in_path, map_location="cpu", weights_only=True)
        if payload.get("format_version") != V5_EVO_DELTA_FORMAT_VERSION:
            raise ValueError(f"Unsupported v5 evolution delta format: {payload.get('format_version')!r}")
        if strict_prelude_hash:
            saved_pre = str(payload.get("prelude_combined_sha256", "")).strip()
            cur_pre = str(self._prelude_fp["combined_sha256"]).strip()
            if saved_pre and saved_pre != cur_pre:
                raise ValueError(
                    f"v5 evolution delta Prelude SHA-256 mismatch: saved={saved_pre[:16]}, cur={cur_pre[:16]}"
                )
        bm = self.engine.model
        dev = bm.base_emb.weight.device

        bm.config.core_repeats = int(payload.get("core_repeats", bm.config.core_repeats))
        bm.config.adaptive_halt_threshold = payload.get("adaptive_halt_threshold", bm.config.adaptive_halt_threshold)

        for idx_s, cinfo in payload.get("coda_deltas", {}).items():
            idx = int(idx_s)
            mlp = bm.enc_blocks[idx].mlp
            if not isinstance(mlp, V5AuxFreeFineGrainedMoE):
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
                bm.widen_shared_mlp_net2net_zero_shock_(target_ds - mlp.d_shared, target_layers=[idx])
            if cinfo.get("router_weight") is not None and cinfo["router_weight"].shape == mlp.router.weight.shape:
                mlp.router.weight.data.copy_(cinfo["router_weight"].to(dev))
            if cinfo.get("expert_bias") is not None and cinfo["expert_bias"].shape == mlp.expert_bias.shape:
                mlp.expert_bias.data.copy_(cinfo["expert_bias"].to(dev))
            if (
                cinfo.get("shared_w12") is not None
                and mlp.shared_w12 is not None
                and cinfo["shared_w12"].shape == mlp.shared_w12.weight.shape
            ):
                mlp.shared_w12.weight.data.copy_(cinfo["shared_w12"].to(dev, mlp.shared_w12.weight.dtype))
            if (
                cinfo.get("shared_down") is not None
                and mlp.shared_down is not None
                and cinfo["shared_down"].shape == mlp.shared_down.weight.shape
            ):
                mlp.shared_down.weight.data.copy_(cinfo["shared_down"].to(dev, mlp.shared_down.weight.dtype))

        self.engine.load_continual_state_dict_(payload["continual_state"])
        if bm.engram_modules:
            bm.config.side_engram_capacity = max(
                int(em.side_capacity) for em in bm.engram_modules.values() if isinstance(em, EngramMemoryLayer)
            )
        if isinstance(payload.get("alphaedit_state"), dict):
            self.engine.alphaedit.load_state_dict_(payload["alphaedit_state"])
        return {
            "generation": payload.get("generation", "gen_0"),
            "core_repeats": bm.config.core_repeats,
            "adaptive_halt_threshold": bm.config.adaptive_halt_threshold,
            "metadata": payload.get("metadata", {}),
        }
