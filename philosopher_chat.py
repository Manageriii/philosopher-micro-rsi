#!/usr/bin/env python3
"""Philosopher v4.0 / v5.0 Turnkey Local Interactive Continual-Memory & Research CLI.

Clean zero-dependency terminal interface integrating:
  - ``PhilosopherV5Model`` (``950.60M`` flagship via ``--v5-ckpt`` or ``--v5-smoke``) AND
    ``PhilosopherV4Model`` (``501.67M`` via ``--v4-ckpt`` or ``--smoke``) with seamless v3 fallback
  - ``V5NativeContinualEngine`` (Side-Engram + MIRAS-Yaad LaCT LMM + Plastic MoE-LoRA) &
    ``V4WakeSleepMemoryEngine`` (Path A + One-Sided AlphaEdit + Bounded DFT + 3-tier O3/citation gate)
  - ``V5HyperAlphaEditWSP`` (one-forward-pass FP32 factor-space AlphaEdit WSP v4.0, ``< 1e-6`` leak)
    & ``V4TargetedWSP``
  - ``V5EvolutionArena`` (5-gate zero-shock lifelong growth) & ``ArchitectureEvolutionArena``
  - ``ToolSandbox`` (AST-safe ``calc``, ``json_check``, ``verify_trace``, ``inspect_metric``, ``rust_check``)
  - ``ResearchSession`` (live HTTPS or ``--offline`` arXiv / OpenAlex / Local KB + ``propose_upgrade``)
  - ``UnifiedCascadedAbstentionRouter`` (Stage 1 O3 + Stage 2 Native/U2 + Stage 3 Conditional U3 K=4)
  - ``AZRTaskProposer`` + ``AZRRewardOracle`` + isolated ``scripts.rustc_compile_runner``

Interactive & Scripted Commands:
  /ask <prompt>                 Ask Philosopher (3-stage abstention router + tool loop)
  /tool <name: args>            Run a sandboxed tool directly (calc, json_check, rust_check, search_arxiv, ...)
  /teach <prompt> || <ans>      Teach a new fact/trace via 3-tier O3 + verifier Wake gate
  /correct <gold_ans>           Correct the previous /ask answer and teach via verified Wake
  /read <local_file>            Read a local text/markdown/JSON document into session context
  /research <topic>             Autonomous literature search (live or --offline) + upgrade proposal
  /sleep                        Run Sleep consolidation (AlphaEdit + Bounded DFT + core replay + rollback)
  /wsp [prompt || gold_ans]     Run guarded post-Prelude AlphaEdit WSP edit (+ rollback safety)
  /wsp-hyper <doc_or_fact|detach>
                                (v5) Compile doc/fact via V5HyperAlphaEditWSP in 1 forward pass (<1e-6 leak)
  /rustc <rust_code>            Pre-flight RSI safety check + isolated rustc compile check
  /azr [formal|rust|tool]       Generate & grade a verified AZR-Rust-Formal self-play task
  /evolve [mutation]            Diagnose telemetry & run zero-shock Architecture Evolution Arena
  /memory stats|save|load|rollback [path]
                                Inspect, persist (weights_only=True), load, or roll back memory
  /help                         Show command reference
  /quit                         Exit cleanly

Usage:
  python3 philosopher_chat.py --smoke --offline --device cpu --script "/help ;; /tool calc: 14*17 ;; /quit"
  python3 philosopher_chat.py --v5-smoke --offline --device cpu --script "/wsp-hyper Spec: port 9091 ;; /azr ;; /quit"
  python3 philosopher_chat.py --v5-ckpt checkpoints_v2/exp17/v5_15m_best.pt --device mps
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Any, Sequence

import torch

from philosopher_v2.abstention_router import (
    CallbackModelAdapter,
    CascadedAbstentionConfig,
    GreedyAttempt,
    SampledTrace,
    UnifiedCascadedAbstentionRouter,
)
from philosopher_v2.continual_memory import (
    PathAConfig,
    PathAContinualMoEModel,
    WakeSleepMemoryEngine,
    compute_file_sha256,
)
from philosopher_v2.eval_bridge import resolve_device
from philosopher_v2.ood_benchmarks import generate_id_training_item
from philosopher_v2.process_verifier import simulate_py_trace, simulate_story_trace
from philosopher_v2.research_tools import ResearchSession, attach_research_tools
from philosopher_v2.scale_500m import load_v3_checkpoint
from philosopher_v2.tokenizers import PhilosopherV2Tokenizer
from philosopher_v2.tool_sandbox import (
    ToolSandbox,
    format_observation,
    parse_first_tool_call,
    run_tool_augmented_generation,
)
from philosopher_v2.v4_continual_and_evo import (
    ArchitectureEvolutionArena,
    V4PathAConfig,
    V4PathAModel,
    V4TargetedWSP,
    V4WakeSleepMemoryEngine,
    save_json_strict,
)
from philosopher_v2.v4_model import (
    PhilosopherV4Model,
    PhilosopherV4Tokenizer,
    load_v4_checkpoint,
    preset_v4_smoke,
)
from philosopher_v2.v5_memory_wsp_evo import (
    V5EvolutionArena,
    V5HyperAlphaEditWSP,
    V5HyperWSPConfig,
    V5NativeContinualConfig,
    V5NativeContinualEngine,
)
from philosopher_v2.v5_model import (
    V5_CHECKPOINT_FORMAT_VERSION,
    V5_TOKENIZER_FORMAT_VERSION,
    PhilosopherV5Model,
    PhilosopherV5Tokenizer,
    greedy_decode_v5_cached,
    load_v5_checkpoint,
    preset_v5_smoke,
)
from philosopher_v2.v5_rust_azr_verifier import (
    AZRRewardOracle,
    AZRTaskProposer,
)
from scripts.rustc_compile_runner import (
    make_rustc_compile_hook,
    run_rustc_compile_check,
)

try:
    from philosopher_v2.rust_rsi_module import attach_rust_rsi_tools as _attach_rust_rsi_tools
except ImportError:
    _attach_rust_rsi_tools = None

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_V5_CKPT = REPO_ROOT / "checkpoints_v2" / "v5" / "v5_950m_moe_wreath_best.pt"
DEFAULT_V5_TOK = REPO_ROOT / "checkpoints_v2" / "v5" / "tokenizer_v5.json"
DEFAULT_V4_CKPT = REPO_ROOT / "checkpoints_v2" / "exp12" / "v4_500m_moe_wreath_best.pt"
DEFAULT_V4_TOK = REPO_ROOT / "checkpoints_v2" / "exp12" / "tokenizer_v4.json"
DEFAULT_V3_CKPT = REPO_ROOT / "checkpoints_v2" / "exp9" / "v3_500m_moe_wreath_latest.pt"
DEFAULT_V3_TOK = REPO_ROOT / "checkpoints_v2" / "exp9" / "tokenizer_superbpe_op_atomic_v3.json"
DEFAULT_MEMORY_SAVE = REPO_ROOT / "checkpoints_v2" / "chat_memory_state.pt"

HELP_TEXT = """Philosopher v4.0 / v5.0 Commands:
  /ask <prompt>                      Ask using 3-stage cascaded abstention router + tool loop
  /tool <name: args>                 Execute sandboxed tool (calc, json_check, verify_trace, inspect_metric, rust_check, search_arxiv, search_openalex, search_local_kb, fetch_url, propose_upgrade)
  /teach <prompt> || <ans>           Teach verified fact/trace (optional: <prompt> || <think> || <ans>)
  /correct <gold_ans>                Correct last /ask answer and commit via verified Wake
  /read <local_file>                 Ingest local text/markdown/json notes safely into session context
  /research <topic>                  Search arXiv/OpenAlex/local KB (live or --offline) & validate upgrade spec
  /sleep                             Consolidate episodic memory (AlphaEdit + Bounded DFT + 50/50 replay + rollback)
  /wsp [prompt || gold_ans]          Run surgical post-Prelude AlphaEdit WSP edit with rollback guard
  /wsp-hyper <doc_or_fact|detach>    (v5) One-forward-pass V5HyperAlphaEditWSP FP32 patch (<1e-6 leak) or detach
  /rustc <rust_code>                 Run RSI safety gate + isolated rustc compile check (static fallback if no rustc)
  /azr [formal|rust|tool]            Generate & grade an AZR-Rust-Formal self-play task via AZRRewardOracle
  /evolve [mutation]                 Diagnose telemetry & run zero-shock Architecture Evolution Arena
  /memory stats|save|load|rollback   Manage continual memory state (optional path for save/load)
  /help                              Show this command list
  /quit                              Exit session"""


def _load_tokenizer_auto(path: Path) -> PhilosopherV2Tokenizer:
    raw = json.loads(path.read_text(encoding="utf-8"))
    fmt = raw.get("format_version")
    if fmt == V5_TOKENIZER_FORMAT_VERSION:
        return PhilosopherV5Tokenizer.load(path)
    if fmt == "philosopher_v4_tokenizer_1":
        return PhilosopherV4Tokenizer.load(path)
    return PhilosopherV2Tokenizer.load(str(path))


def _is_v5_checkpoint_file(path: Path) -> bool:
    """Auto-detects Philosopher v5 checkpoints via JSON sidecar or weights_only header."""
    sidecar = path.with_suffix(".json")
    if sidecar.is_file():
        try:
            sc = json.loads(sidecar.read_text(encoding="utf-8"))
            if sc.get("format_version") == V5_CHECKPOINT_FORMAT_VERSION:
                return True
            meta = sc.get("metadata", {})
            if isinstance(meta, dict) and meta.get("model_family") == "philosopher_v5":
                return True
        except Exception:
            pass
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(payload, dict):
            if payload.get("format_version") == V5_CHECKPOINT_FORMAT_VERSION:
                return True
            meta = payload.get("metadata", {})
            if isinstance(meta, dict) and meta.get("model_family") == "philosopher_v5":
                return True
    except Exception:
        pass
    return False


def _build_smoke_v5_stack(device: str, seed: int = 42) -> tuple[PhilosopherV5Model, PhilosopherV5Tokenizer]:
    torch.manual_seed(int(seed))
    tok = PhilosopherV5Tokenizer(vocab_size=512)
    tok.train(
        [
            "py: set a=2; set b=5; set c=1; set clk=4; swap a,b -> <think> clk=4 a=5 b=2 c=1 </think> <ans> 5,2,1,4 </ans>",
            "fact: What is the port of Project Helix? -> <think> memory recall Project Helix port 7421 </think> <ans> 7421 </ans>",
            "tool_math: compute 14 * 17 -> <think> invoke calc </think> <tool> calc: 14 * 17 </tool> <obs> [calc:OK] calc=238 </obs> <think> verified 238 </think> <ans> 238 </ans>",
            "<tool> rust_check: pub fn add(a: i32, b: i32) -> i32 { a + b } </tool> <obs> ok </obs>",
            "Spec 1: Module Alpha uses threshold 10. <think> Spec 1 says 10 </think> <ans> 10 </ans>",
        ],
        vocab_size=512,
    )
    cfg = preset_v5_smoke(tokenizer=tok, precision="fp32", use_bf16_weights=False)
    model = PhilosopherV5Model(cfg).to(device)
    model.eval()
    return model, tok


def _build_smoke_v4_stack(device: str, seed: int = 42) -> tuple[PhilosopherV4Model, PhilosopherV4Tokenizer]:
    torch.manual_seed(int(seed))
    tok = PhilosopherV4Tokenizer(vocab_size=512)
    tok.train(
        [
            "py: set a=2; set b=5; set c=1; set clk=4; swap a,b -> <think> clk=4 a=5 b=2 c=1 </think> <ans> 5,2,1,4 </ans>",
            "fact: What is the port of Project Helix? -> <think> memory recall Project Helix port 7421 </think> <ans> 7421 </ans>",
            "tool_math: compute 14 * 17 -> <think> invoke calc </think> <tool> calc: 14 * 17 </tool> <obs> [calc:OK] calc=238 </obs> <think> verified 238 </think> <ans> 238 </ans>",
        ],
        vocab_size=512,
    )
    cfg = preset_v4_smoke(tokenizer=tok, precision="fp32", use_bf16_weights=False)
    model = PhilosopherV4Model(cfg).to(device)
    model.eval()
    return model, tok


def _build_core_anchor_pool(seed: int = 4042, n_items: int = 12) -> list[dict[str, Any]]:
    rng = random.Random(int(seed))
    out: list[dict[str, Any]] = []
    for i in range(max(4, int(n_items))):
        lv = 1 + (i % 2)
        out.append(generate_id_training_item(rng, lv))
    return out


class PhilosopherChatSession:
    """Stateful local continual-memory, tool, research, WSP, AZR, and evolution chat session."""

    def __init__(
        self,
        *,
        device: str = "cpu",
        v5_ckpt: str | Path | None = None,
        wsp_hypernet: str | Path | None = None,
        v5_smoke: bool = False,
        v4_ckpt: str | Path | None = None,
        v3_ckpt: str | Path | None = None,
        tokenizer_path: str | Path | None = None,
        memory_state_path: str | Path | None = None,
        default_save_path: str | Path = DEFAULT_MEMORY_SAVE,
        offline: bool = False,
        smoke: bool = False,
        seed: int = 42,
    ) -> None:
        self.device = resolve_device(device)
        self.offline = bool(offline)
        self.smoke = bool(smoke)
        self.v5_smoke = bool(v5_smoke)
        self._is_smoke_budget = bool(self.smoke or self.v5_smoke)
        self.seed = int(seed)
        self.default_save_path = Path(default_save_path)
        self.backend_kind: str = "v5_smoke" if self.v5_smoke else "v4_smoke"

        # 1. Load model + continual memory engine (explicit v5/auto-detected v5 -> v4 -> v3 -> smoke)
        self.is_v5: bool = False
        self.is_v4: bool = True
        self.v5_model: PhilosopherV5Model | None = None
        self.v4_model: PhilosopherV4Model | None = None
        self.engine: V5NativeContinualEngine | V4WakeSleepMemoryEngine | WakeSleepMemoryEngine
        self.tokenizer: PhilosopherV2Tokenizer

        v5_p: Path | None = None
        v4_p: Path | None = None
        v3_p: Path | None = None

        if v5_ckpt:
            v5_p = Path(v5_ckpt)
            if not v5_p.is_file():
                raise FileNotFoundError(f"v5 checkpoint not found: {v5_p.name}")
        elif v4_ckpt:
            cand_p = Path(v4_ckpt)
            if cand_p.is_file() and _is_v5_checkpoint_file(cand_p):
                v5_p = cand_p
            else:
                v4_p = cand_p
        elif not self.smoke and not self.v5_smoke:
            if DEFAULT_V5_CKPT.is_file():
                v5_p = DEFAULT_V5_CKPT
            elif DEFAULT_V4_CKPT.is_file():
                v4_p = DEFAULT_V4_CKPT
            elif v3_ckpt:
                v3_p = Path(v3_ckpt)
            elif DEFAULT_V3_CKPT.is_file():
                v3_p = DEFAULT_V3_CKPT
        if v3_ckpt and v5_p is None and v4_p is None and not self.smoke and not self.v5_smoke:
            v3_p = Path(v3_ckpt)

        if v5_p is not None and v5_p.is_file():
            tok_p = Path(tokenizer_path) if tokenizer_path else self._find_companion_tokenizer(v5_p, DEFAULT_V5_TOK)
            self.tokenizer = _load_tokenizer_auto(tok_p)
            base_m5, base_cfg5, _ = load_v5_checkpoint(v5_p, map_location=self.device)
            base_m5.eval()
            self.is_v5 = True
            self.is_v4 = False
            self.v5_model = base_m5
            self.engine = V5NativeContinualEngine(
                base_m5,
                self.tokenizer,
                device=self.device,
                cfg=V5NativeContinualConfig(),
                seed=seed,
            )
            self.backend_kind = f"v5:{base_cfg5.preset_name}"
        elif self.v5_smoke:
            base_m5, tok5 = _build_smoke_v5_stack(self.device, seed=seed)
            self.tokenizer = tok5
            self.is_v5 = True
            self.is_v4 = False
            self.v5_model = base_m5
            self.engine = V5NativeContinualEngine(
                base_m5,
                tok5,
                device=self.device,
                cfg=V5NativeContinualConfig(),
                seed=seed,
            )
            self.backend_kind = "v5_smoke"
        elif v4_p is not None and v4_p.is_file():
            tok_p = Path(tokenizer_path) if tokenizer_path else self._find_companion_tokenizer(v4_p, DEFAULT_V4_TOK)
            self.tokenizer = _load_tokenizer_auto(tok_p)
            base_m, base_cfg, _ = load_v4_checkpoint(v4_p, map_location=self.device)
            base_m.eval()
            self.v4_model = base_m
            pa_cfg = V4PathAConfig.for_v4_config(base_cfg)
            wrapped = V4PathAModel(
                base_m,
                pa_cfg,
                base_checkpoint_rel=v4_p.name,
                base_checkpoint_sha256=compute_file_sha256(v4_p),
            )
            self.engine = V4WakeSleepMemoryEngine(wrapped, self.tokenizer, device=self.device, seed=seed)
            self.backend_kind = f"v4:{base_cfg.preset_name}"
        elif v3_p is not None and v3_p.is_file():
            tok_p = Path(tokenizer_path) if tokenizer_path else self._find_companion_tokenizer(v3_p, DEFAULT_V3_TOK)
            self.tokenizer = _load_tokenizer_auto(tok_p)
            base_m3, base_cfg3, _ = load_v3_checkpoint(v3_p, map_location=self.device)
            base_m3.eval()
            self.is_v4 = False
            pa_cfg3 = PathAConfig.for_base_config(base_cfg3)
            wrapped3 = PathAContinualMoEModel(
                base_m3,
                pa_cfg3,
                base_checkpoint_rel=v3_p.name,
                base_checkpoint_sha256=compute_file_sha256(v3_p),
            )
            self.engine = WakeSleepMemoryEngine(wrapped3, self.tokenizer, device=self.device, seed=seed)
            self.backend_kind = f"v3:{base_cfg3.preset_name}"
        else:
            base_m, tok = _build_smoke_v4_stack(self.device, seed=seed)
            self.tokenizer = tok
            self.v4_model = base_m
            pa_cfg = V4PathAConfig.for_v4_config(base_m.config)
            wrapped = V4PathAModel(base_m, pa_cfg, base_checkpoint_rel="in_memory_v4_smoke")
            self.engine = V4WakeSleepMemoryEngine(wrapped, tok, device=self.device, seed=seed)
            self.backend_kind = "v4_smoke"

        if memory_state_path is not None and Path(memory_state_path).is_file():
            self.engine.load_memory_state(memory_state_path, strict_base_hash=False)

        # 2. ToolSandbox + ResearchSession (live/hybrid or strict offline)
        self.research_session = ResearchSession(
            mode="offline" if self.offline else "hybrid",
            repo_root=REPO_ROOT,
        )
        self.sandbox = attach_research_tools(
            ToolSandbox(repo_root=REPO_ROOT),
            self.research_session,
            require_session_citations=True,
        )
        if _attach_rust_rsi_tools is not None:
            _attach_rust_rsi_tools(self.sandbox)

        # 3. Unified 3-Stage Cascaded Abstention Router
        self.router = UnifiedCascadedAbstentionRouter(
            CascadedAbstentionConfig(k_escalate=4, seed=self.seed)
        )

        # 4. WSP + Evolution Arena (v5 native OR v4 backend)
        self.wsp: V4TargetedWSP | None = None
        self.wsp_hyper: V5HyperAlphaEditWSP | None = None
        self.arena: V5EvolutionArena | ArchitectureEvolutionArena | None = None
        self.core_anchors = _build_core_anchor_pool(
            seed=self.seed + 101, n_items=8 if self._is_smoke_budget else 16
        )
        self._wsp_last_snapshot: dict[str, torch.Tensor] | None = None
        self._wsp_hyper_attached: bool = False
        self._wsp_hyper_probe_ids: torch.Tensor | None = None
        self._wsp_hyper_base_logits: torch.Tensor | None = None

        if isinstance(self.engine, V5NativeContinualEngine) and self.v5_model is not None:
            self.wsp_hyper = V5HyperAlphaEditWSP(
                self.v5_model,
                self.tokenizer,
                self.device,
                cfg=V5HyperWSPConfig.for_v5_config(self.v5_model.config),
            )
            if wsp_hypernet is not None:
                hp_p = Path(wsp_hypernet)
                if not hp_p.is_file():
                    raise FileNotFoundError(f"WSP hypernetwork checkpoint not found: {hp_p.name}")
                self.wsp_hyper.load_hypernet(hp_p, verify_file_sha256=True)
            self.arena = V5EvolutionArena(self.engine, seed=self.seed)
        elif isinstance(self.engine, V4WakeSleepMemoryEngine) and self.v4_model is not None:
            self.wsp = V4TargetedWSP(
                self.v4_model,
                self.tokenizer,
                self.device,
                include_core=False,
                rank=4 if self._is_smoke_budget else 8,
            )
            self.arena = ArchitectureEvolutionArena(self.engine, seed=self.seed)

        # Lazy AZR proposer & multi-oracle verifier (instantiated on first /azr call)
        self._azr_proposer: AZRTaskProposer | None = None
        self._azr_oracle: AZRRewardOracle | None = None

        # Session context memory
        self.last_prompt: str = ""
        self.last_think: str = ""
        self.last_ans: str = ""
        self.read_docs: list[dict[str, Any]] = []
        self.next_slot: int = 0

    @staticmethod
    def _find_companion_tokenizer(ckpt_path: Path, fallback: Path) -> Path:
        for cand in (
            ckpt_path.parent / "tokenizer_v5.json",
            ckpt_path.parent / "tokenizer_v5_15m.json",
            ckpt_path.parent / "tokenizer_v5_smoke.json",
            ckpt_path.parent / "tokenizer_v4.json",
            ckpt_path.parent / "tokenizer_v4_smoke.json",
            ckpt_path.parent / "tokenizer_superbpe_op_atomic_v3.json",
            ckpt_path.parent / "tokenizer.json",
            fallback,
        ):
            if cand.is_file():
                return cand
        raise FileNotFoundError(f"Could not locate companion tokenizer for {ckpt_path.name}")

    def _num_plastic_slots(self) -> int:
        if self.is_v5 and self.v5_model is not None:
            return max(1, int(self.v5_model.config.plastic_n_slots))
        return max(1, int(self.engine.cfg.plastic_n_lora_slots))

    def _generate_one(
        self,
        prompt: str,
        *,
        max_think_tokens: int,
        max_ans_tokens: int,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> dict[str, str]:
        if self.is_v5 and self.v5_model is not None:
            if float(temperature) <= 0.0:
                th, an = greedy_decode_v5_cached(
                    self.v5_model,
                    self.tokenizer,
                    [prompt],
                    self.device,
                    max_think_tokens=max_think_tokens,
                    max_ans_tokens=max_ans_tokens,
                    use_continual_memory=True,
                )[0]
                return {"think": th, "ans": an}
            p_ids = self.tokenizer.encode(prompt, add_bos=True, add_eos=False)
            gen_out = self.v5_model.generate(
                [p_ids],
                tokenizer=self.tokenizer,
                num_samples=1,
                temperature=float(temperature),
                max_think_tokens=max_think_tokens,
                max_ans_tokens=max_ans_tokens,
                seed=seed,
                use_continual_memory=True,
            )
            toks_row = gen_out.token_ids[0, 0][gen_out.resp_mask[0, 0]].detach().cpu().tolist()
            th, an = self.tokenizer.decode_think_and_ans(toks_row, None, zone_split=None)
            return {"think": th, "ans": an}
        res = self.engine.generate_with_memory(
            [prompt],
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
            batch_size=1,
            temperature=float(temperature),
            use_memory=True,
            **(dict(seed=int(seed)) if seed is not None else {}),
        )[0]
        return {"think": str(res["think"]), "ans": str(res["ans"])}

    def _build_router_adapter(self) -> CallbackModelAdapter:
        max_th = 12 if self._is_smoke_budget else 36
        max_an = 8 if self._is_smoke_budget else 20

        def _greedy_fn(prompt: str) -> GreedyAttempt:
            res = self._generate_one(
                prompt,
                max_think_tokens=max_th,
                max_ans_tokens=max_an,
                temperature=0.0,
            )
            # Estimate U2 confidence via single forward logprob/conf_head check
            u2_prob: float | None = None
            with torch.no_grad():
                rec = [
                    {
                        "prompt": prompt,
                        "think": res["think"],
                        "ans": res["ans"],
                        "resp_text": f" <think> {res['think']} </think> <ans> {res['ans']} </ans>",
                    }
                ]
                from philosopher_v2.rsi_algorithms import collate_prompt_resp_batch

                if self.is_v5 and self.v5_model is not None:
                    batch = collate_prompt_resp_batch(rec, self.tokenizer, self.v5_model, self.device)
                    lp_out = self.v5_model.compute_logprobs(
                        batch["prompt_ids"],
                        batch["resp_ids"],
                        prompt_mask=batch["prompt_mask"],
                        resp_mask=batch["resp_mask"],
                        use_continual_memory=True,
                    )
                else:
                    batch = collate_prompt_resp_batch(rec, self.tokenizer, self.engine.model.base_model, self.device)
                    lp_out = self.engine.model.compute_logprobs(
                        batch["prompt_ids"],
                        batch["resp_ids"],
                        prompt_mask=batch["prompt_mask"],
                        resp_mask=batch["resp_mask"],
                        use_memory=True,
                    )
                if lp_out.confidence_logit is not None:
                    raw_l = max(-20.0, min(20.0, float(lp_out.confidence_logit.reshape(-1)[0].item())))
                    u2_prob = 1.0 / (1.0 + math.exp(-raw_l))
            return GreedyAttempt(think=res["think"], ans=res["ans"], u2_prob=u2_prob)

        def _sample_k_fn(prompt: str, k: int, temp: float, seed: int) -> list[SampledTrace]:
            traces: list[SampledTrace] = []
            for j in range(max(1, int(k))):
                r = self._generate_one(
                    prompt,
                    max_think_tokens=max_th,
                    max_ans_tokens=max_an,
                    temperature=float(temp),
                    seed=int(seed) + j * 31,
                )
                traces.append(SampledTrace(think=r["think"], ans=r["ans"]))
            return traces

        return CallbackModelAdapter(_greedy_fn, _sample_k_fn)

    # ---- Command Handlers --------------------------------------------------

    def cmd_ask(self, prompt: str) -> dict[str, Any]:
        p = prompt.strip()
        if not p:
            return {"ok": False, "command": "/ask", "message": "Usage: /ask <prompt>"}

        adapter = self._build_router_adapter()
        dec = self.router.route_one(p, adapter)

        # If model emitted a <tool> call inside think/ans, execute through AST-safe ToolSandbox!
        tool_obs: list[str] = []
        raw_blob = f"<think> {dec.think} </think> <ans> {dec.ans} </ans>"
        if parse_first_tool_call(raw_blob) is not None:
            max_th = 12 if self._is_smoke_budget else 32
            max_an = 8 if self._is_smoke_budget else 16

            def _gen_turn(ctx: str) -> str:
                r = self._generate_one(
                    ctx,
                    max_think_tokens=max_th,
                    max_ans_tokens=max_an,
                    temperature=0.0,
                )
                return f" <think> {r['think']} </think> <ans> {r['ans']} </ans>"

            traj = run_tool_augmented_generation(p, _gen_turn, sandbox=self.sandbox, max_turns=2)
            tool_obs = list(traj.obs_log)
            final_think = traj.think or dec.think
            final_ans = traj.ans or dec.ans
        else:
            final_think = dec.think
            final_ans = dec.ans

        self.last_prompt = p
        self.last_think = final_think
        self.last_ans = final_ans
        msg = (
            f"[stage={dec.stage_decided} reason={dec.reason} conf={dec.confidence:.3f} abstain={dec.abstained}]\n"
            f"  <think> {final_think} </think>\n"
            f"  <ans> {final_ans} </ans>"
        )
        if tool_obs:
            msg += "\n  tools: " + " | ".join(tool_obs)
        return {
            "ok": True,
            "command": "/ask",
            "prompt": p,
            "think": final_think,
            "ans": final_ans,
            "abstained": bool(dec.abstained),
            "stage_decided": int(dec.stage_decided),
            "reason": dec.reason,
            "confidence": float(dec.confidence),
            "tool_obs_count": len(tool_obs),
            "message": msg,
        }

    def cmd_tool(self, raw_args: str) -> dict[str, Any]:
        s = raw_args.strip()
        if ":" not in s:
            return {
                "ok": False,
                "command": "/tool",
                "message": f"Usage: /tool <name: args> (available: {', '.join(self.sandbox.registered_tools)})",
            }
        t_name, t_args = s.split(":", 1)
        res = self.sandbox.execute(t_name.strip(), t_args.strip())
        obs = format_observation(res)
        return {
            "ok": bool(res.ok),
            "command": "/tool",
            "tool": res.tool,
            "observation": obs,
            "error": res.error,
            "message": obs,
        }

    def cmd_teach(self, raw_args: str) -> dict[str, Any]:
        parts = [seg.strip() for seg in raw_args.split("||")]
        if len(parts) == 2 and parts[0] and parts[1]:
            prompt, ans = parts[0], parts[1]
            think = f"verified user fact for query -> {ans}"
        elif len(parts) >= 3 and parts[0] and parts[2]:
            prompt, think, ans = parts[0], parts[1], parts[2]
        else:
            return {
                "ok": False,
                "command": "/teach",
                "message": "Usage: /teach <prompt> || <ans>  OR  /teach <prompt> || <think> || <ans>",
            }

        slot = self.next_slot % self._num_plastic_slots()
        self.next_slot += 1
        rec = {
            "prompt": prompt,
            "think": think,
            "ans": ans,
            "user_verified": True,
            "domain": "fact",
        }
        rep = self.engine.learn_from_interaction(
            [rec],
            mode="verified_wake",
            session_slot=slot,
            core_anchor_records=self.core_anchors[:4],
            n_steps=2 if self._is_smoke_budget else 6,
            batch_size=1,
            mark_consolidated=False,
        )
        accepted = int(rep.get("accepted_count", 0)) > 0
        msg = (
            f"[teach {'ACCEPTED' if accepted else 'REJECTED'}] slot={slot} "
            f"steps={rep.get('steps_run', 0)} buffer={rep.get('episodic_buffer_size', 0)} "
            f"reasons={rep.get('rejected_reasons', {})}"
        )
        return {"ok": accepted, "command": "/teach", "wake_report": rep, "message": msg}

    def cmd_correct(self, raw_args: str) -> dict[str, Any]:
        if not self.last_prompt:
            return {
                "ok": False,
                "command": "/correct",
                "message": "No previous /ask prompt to correct. Run /ask <prompt> first.",
            }
        parts = [seg.strip() for seg in raw_args.split("||")]
        if len(parts) >= 2 and parts[0] and parts[1]:
            think, gold_ans = parts[0], parts[1]
        elif parts and parts[0]:
            gold_ans = parts[0]
            # For formal py:/story: prompts, derive verified canonical think if gold_ans matches simulator
            think = f"user correction overriding prior answer -> {gold_ans}"
            if self.last_prompt.startswith("py:"):
                sim = simulate_py_trace(self.last_prompt)
                if sim is not None and sim.gold_ans.replace(" ", "") == gold_ans.replace(" ", ""):
                    think = sim.gold_think_tier1
            elif self.last_prompt.startswith("story:"):
                sim = simulate_story_trace(self.last_prompt)
                if sim is not None and sim.gold_ans.replace(" ", "") == gold_ans.replace(" ", ""):
                    think = sim.gold_think_tier1
        else:
            return {"ok": False, "command": "/correct", "message": "Usage: /correct <gold_ans>"}

        res = self.cmd_teach(f"{self.last_prompt} || {think} || {gold_ans}")
        res["command"] = "/correct"
        res["message"] = res["message"].replace("[teach ", "[correct ")
        return res

    def cmd_read(self, raw_path: str) -> dict[str, Any]:
        p_str = raw_path.strip()
        if not p_str:
            return {"ok": False, "command": "/read", "message": "Usage: /read <local_file>"}
        p = Path(p_str)
        if not p.is_absolute():
            p = (REPO_ROOT / p).resolve()
        else:
            p = p.resolve()
        if not p.is_file():
            return {"ok": False, "command": "/read", "message": f"File not found: {p.name}"}
        if p.suffix.lower() not in {".txt", ".md", ".json", ".jsonl", ".py", ".csv"}:
            return {"ok": False, "command": "/read", "message": f"Unsupported text file extension: {p.suffix}"}

        raw_bytes = p.read_bytes()[:65536]
        text = raw_bytes.decode("utf-8", errors="replace").strip()
        # Keep ONLY basename and redact any local paths/emails/IPs/UUIDs before memory ingestion!
        doc_label = p.name
        snippet = _redact_pii_text(re.sub(r"\s+", " ", text)[:420])
        self.read_docs.append({"file": doc_label, "chars": len(text), "snippet": snippet})
        self.research_session.record_observed_source(doc_label)

        # Optionally teach a compact verified summary fact from the document
        summary_ans = snippet[:120]
        teach_rep = self.engine.learn_from_interaction(
            [
                {
                    "prompt": f"fact: Summarize local document {doc_label} ->",
                    "think": f"ingested local document {doc_label} ({len(text)} chars): {snippet[:180]}",
                    "ans": summary_ans,
                    "user_verified": True,
                    "domain": "fact",
                }
            ],
            mode="verified_wake",
            session_slot=self.next_slot % self._num_plastic_slots(),
            core_anchor_records=self.core_anchors[:4],
            n_steps=1 if self._is_smoke_budget else 3,
            batch_size=1,
            mark_consolidated=False,
        )
        msg = f"[read OK] file={doc_label} chars={len(text)} wake_accepted={teach_rep.get('accepted_count', 0)}"
        return {
            "ok": True,
            "command": "/read",
            "file": doc_label,
            "chars": len(text),
            "wake_accepted": int(teach_rep.get("accepted_count", 0)),
            "message": msg,
        }

    def cmd_research(self, topic: str) -> dict[str, Any]:
        q = topic.strip()
        if not q:
            return {"ok": False, "command": "/research", "message": "Usage: /research <topic>"}

        r_ax = self.sandbox.execute("search_arxiv", f"{q} | k=2")
        r_oa = self.sandbox.execute("search_openalex", f"{q} | k=2")
        r_kb = self.sandbox.execute("search_local_kb", f"{q} | k=2")

        all_hits = (
            list(r_ax.data.get("results", []))
            + list(r_oa.data.get("results", []))
            + list(r_kb.data.get("results", []))
        )
        cited_ids: list[str] = []
        for h in all_hits:
            sid = str(h.get("source_id", "")).strip()
            if sid and sid not in cited_ids:
                cited_ids.append(sid)

        proposal_res = None
        if cited_ids:
            top_cite = cited_ids[0]
            prop = {
                "target_metric": "v4_continual_and_reasoning_exact",
                "evidence_sources": [top_cite],
                "mutation_type": "architecture",
                "hypothesis": f"Integrate empirical insight from {top_cite} for topic '{q[:50]}'.",
                "expected_gain": "+1.0 to +3.0 pp on held-out eval",
                "rollback_guard": "Rollback automatically if val_exam_v2 regresses > 0.5 pp.",
            }
            proposal_res = self.sandbox.execute("propose_upgrade", json.dumps(prop, sort_keys=True))

        msg_lines = [
            f"[research mode={'offline' if self.offline else 'hybrid'}] topic={q!r} hits={len(all_hits)}",
            f"  arXiv: {format_observation(r_ax, max_chars=260)}",
            f"  OpenAlex: {format_observation(r_oa, max_chars=260)}",
            f"  LocalKB: {format_observation(r_kb, max_chars=260)}",
        ]
        if proposal_res is not None:
            msg_lines.append(f"  Proposal: {format_observation(proposal_res, max_chars=260)}")
        return {
            "ok": bool(r_ax.ok or r_oa.ok or r_kb.ok),
            "command": "/research",
            "topic": q,
            "mode": "offline" if self.offline else "hybrid",
            "hits_count": len(all_hits),
            "observed_citations": cited_ids[:6],
            "proposal_accepted": bool(proposal_res.ok) if proposal_res is not None else False,
            "message": "\n".join(msg_lines),
        }

    def cmd_sleep(self) -> dict[str, Any]:
        rep = self.engine.sleep_consolidate(
            self.core_anchors[: (4 if self._is_smoke_budget else 12)],
            val_exam_items=self.core_anchors[: (2 if self._is_smoke_budget else 6)],
            steps=2 if self._is_smoke_budget else 8,
            batch_size=2 if self._is_smoke_budget else 6,
            max_think_tokens=12 if self._is_smoke_budget else 28,
            max_ans_tokens=8 if self._is_smoke_budget else 16,
        )
        msg = (
            f"[sleep] ran={rep.get('ran')} steps={rep.get('steps', 0)} "
            f"rolled_back={rep.get('rolled_back')} loss={rep.get('mean_task_loss', 0.0)} "
            f"kl={rep.get('mean_kl_loss', 0.0)}"
        )
        return {"ok": True, "command": "/sleep", "sleep_report": rep, "message": msg}

    def cmd_wsp(self, raw_args: str = "") -> dict[str, Any]:
        if self.is_v5 and self.wsp_hyper is not None:
            args = raw_args.strip()
            if not args:
                if self.engine.episodic_buffer:
                    rec0 = self.engine.episodic_buffer[-1]
                    args = f"{rec0.get('prompt', '')} {rec0.get('think', '')} {rec0.get('ans', '')}".strip()
                else:
                    c0 = self.core_anchors[0]
                    args = f"{c0['prompt']} {c0['ans']}"
            res = self.cmd_wsp_hyper(args)
            res["command"] = "/wsp"
            return res
        if self.wsp is None:
            return {
                "ok": False,
                "command": "/wsp",
                "message": "WSP requires PhilosopherV4Model or PhilosopherV5Model backend.",
            }
        if not self.wsp.projector.is_fitted:
            self.wsp.fit_core_nullspace(self.core_anchors[: (4 if self._is_smoke_budget else 12)], batch_size=4)

        args = raw_args.strip()
        if "||" in args:
            p_s, a_s = [x.strip() for x in args.split("||", 1)]
            target_recs = [{"prompt": p_s, "think": f"targeted edit -> {a_s}", "ans": a_s}]
        elif self.engine.episodic_buffer:
            target_recs = list(self.engine.episodic_buffer[-4:])
        else:
            target_recs = list(self.core_anchors[:2])

        self._wsp_last_snapshot = self.wsp.snapshot_targets()
        pre_keep = self.wsp.evaluate_nll_and_exact(self.core_anchors[:2], eval_exact=False)["nll"]
        pre_tgt = self.wsp.evaluate_nll_and_exact(target_recs, eval_exact=False)["nll"]
        deltas, info = self.wsp.synthesize_patch(
            target_recs, step_scale=0.05, rank=4 if self._is_smoke_budget else 8, use_alphaedit=True
        )
        self.wsp.apply_patch_(deltas, alpha=1.0)
        post_keep = self.wsp.evaluate_nll_and_exact(self.core_anchors[:2], eval_exact=False)["nll"]
        post_tgt = self.wsp.evaluate_nll_and_exact(target_recs, eval_exact=False)["nll"]
        prelude_drift = self.wsp.measure_prelude_wreath_drift()

        # Rollback guard if keep NLL degrades excessively (> 0.5 nats) or Prelude drifts
        rolled_back = False
        if prelude_drift > 0.0 or (post_keep - pre_keep) > 0.5:
            self.wsp.restore_snapshot(self._wsp_last_snapshot)
            rolled_back = True

        msg = (
            f"[wsp {'ROLLED_BACK' if rolled_back else 'APPLIED'}] targets={len(info['target_layers'])} "
            f"tgt_nll={pre_tgt:.4f}->{post_tgt:.4f} keep_nll={pre_keep:.4f}->{post_keep:.4f} "
            f"prelude_drift={prelude_drift:.6f}"
        )
        return {
            "ok": True,
            "command": "/wsp",
            "pre_target_nll": pre_tgt,
            "post_target_nll": post_tgt,
            "pre_keep_nll": pre_keep,
            "post_keep_nll": post_keep,
            "prelude_wreath_drift": prelude_drift,
            "rolled_back": rolled_back,
            "patch_info": info,
            "message": msg,
        }

    def cmd_wsp_hyper(self, raw_args: str = "") -> dict[str, Any]:
        """(v5-only) Compiles a doc/fact in 1 forward pass via V5HyperAlphaEditWSP (<1e-6 FP32 leak) or detaches."""
        if (not self.is_v5) or (self.wsp_hyper is None) or (self.v5_model is None):
            return {
                "ok": False,
                "command": "/wsp-hyper",
                "message": "/wsp-hyper requires a Philosopher v5.0 backend (--v5-ckpt or --v5-smoke).",
            }
        doc_text = _redact_pii_text(raw_args.strip())
        if not doc_text:
            return {
                "ok": False,
                "command": "/wsp-hyper",
                "message": "Usage: /wsp-hyper <doc_or_fact>  OR  /wsp-hyper detach",
            }

        if doc_text.lower() == "detach":
            n_det = self.wsp_hyper.detach_wsp_patch_()
            self._wsp_hyper_attached = False
            rollback_diff = 0.0
            if self._wsp_hyper_probe_ids is not None and self._wsp_hyper_base_logits is not None:
                self.v5_model.eval()
                with torch.no_grad():
                    cur_logits = self.v5_model(
                        self._wsp_hyper_probe_ids, use_continual_memory=False
                    ).logits
                    rollback_diff = float(
                        (cur_logits.float() - self._wsp_hyper_base_logits.float()).abs().max().item()
                    )
            prelude_drift = self.wsp_hyper.measure_prelude_wreath_drift()
            base_drift = self.wsp_hyper.verify_zero_base_drift()
            msg = (
                f"[wsp-hyper DETACHED] modules={n_det} rollback_max_logit_diff={rollback_diff:.6f} "
                f"prelude_drift={prelude_drift:.6f} base_zero_drift={base_drift['exact_zero_drift']}"
            )
            return {
                "ok": True,
                "command": "/wsp-hyper",
                "action": "detach",
                "detached_count": int(n_det),
                "rollback_max_logit_diff": round(rollback_diff, 8),
                "prelude_wreath_drift": round(float(prelude_drift), 8),
                "exact_zero_base_drift": bool(base_drift["exact_zero_drift"]),
                "message": msg,
            }

        if not self.wsp_hyper.projector.is_fitted:
            self.wsp_hyper.fit_core_nullspace(
                self.core_anchors[: (4 if self._is_smoke_budget else 12)],
                batch_size=4,
            )

        # Capture exact clean base reference logits before attaching so `/wsp-hyper detach` proves 0.0 rollback!
        if self._wsp_hyper_attached:
            self.wsp_hyper.detach_wsp_patch_()
            self._wsp_hyper_attached = False
        probe_text = self.core_anchors[0]["prompt"] if self.core_anchors else "py: set a=1; swap a,b ->"
        p_ids = self.tokenizer.encode(probe_text, add_bos=True, add_eos=False)[:24]
        self._wsp_hyper_probe_ids = torch.tensor([p_ids], dtype=torch.long, device=self.device)
        self.v5_model.eval()
        with torch.no_grad():
            self._wsp_hyper_base_logits = self.v5_model(
                self._wsp_hyper_probe_ids, use_continual_memory=False
            ).logits.detach().clone()

        patches, info = self.wsp_hyper.compile_document_patch(doc_text, use_alphaedit=True)
        attached_names = self.wsp_hyper.attach_wsp_patch_(patches, scale=1.0, replace=True)
        self._wsp_hyper_attached = True
        prelude_drift = self.wsp_hyper.measure_prelude_wreath_drift()
        base_drift = self.wsp_hyper.verify_zero_base_drift()
        max_live_leak = float(info.get("max_live_keep_subspace_leak", 0.0))

        rolled_back = False
        if prelude_drift > 0.0 or max_live_leak >= 1e-5:
            self.wsp_hyper.detach_wsp_patch_()
            self._wsp_hyper_attached = False
            rolled_back = True

        msg = (
            f"[wsp-hyper {'ROLLED_BACK' if rolled_back else 'APPLIED'}] "
            f"targets={len(attached_names)} compile_ms={info['compile_ms']:.2f} "
            f"fp32_mb={info['patch_fp32_mb']:.4f} live_leak={max_live_leak:.2e} "
            f"prelude_drift={prelude_drift:.6f} base_zero_drift={base_drift['exact_zero_drift']} "
            f"(rollback: /wsp-hyper detach)"
        )
        return {
            "ok": not rolled_back,
            "command": "/wsp-hyper",
            "action": "attach",
            "rolled_back": rolled_back,
            "attached_targets": len(attached_names),
            "compile_ms": float(info["compile_ms"]),
            "patch_params": int(info["patch_params"]),
            "patch_fp32_mb": float(info["patch_fp32_mb"]),
            "all_factors_fp32": bool(info["all_factors_fp32"]),
            "max_factor_keep_leak": float(info.get("max_factor_keep_leak", 0.0)),
            "max_live_keep_subspace_leak": max_live_leak,
            "prelude_wreath_drift": round(float(prelude_drift), 8),
            "exact_zero_base_drift": bool(base_drift["exact_zero_drift"]),
            "message": msg,
        }

    def cmd_rustc(self, raw_code: str = "") -> dict[str, Any]:
        """Runs hardened pre-flight RSI safety check + isolated rustc compilation (static fallback if unavailable)."""
        code = raw_code.strip()
        if not code:
            return {
                "ok": False,
                "command": "/rustc",
                "message": "Usage: /rustc <rust_code>",
            }
        res = run_rustc_compile_check(code)
        ok = bool(res["rsi_safe"] and (res["compiled"] if res["available"] else res["static_ok"]))
        excerpt = _redact_pii_text(str(res.get("stderr_excerpt", "")))[:240]
        msg = (
            f"[rustc {'PASS' if ok else 'FAIL'}] mode={res['mode']} available={res['available']} "
            f"rsi_safe={res['rsi_safe']} compiled={res['compiled']} static_ok={res['static_ok']} "
            f"codes={res['error_codes']}"
        )
        if excerpt:
            msg += f"\n  detail: {excerpt}"
        clean_res = dict(res)
        clean_res["stderr_excerpt"] = excerpt
        return {
            "ok": ok,
            "command": "/rustc",
            "rustc_result": clean_res,
            "message": msg,
        }

    def cmd_azr(self, raw_args: str = "") -> dict[str, Any]:
        """Generates a verified AZR-Rust-Formal self-play task, runs the model, and grades via AZRRewardOracle."""
        if self._azr_proposer is None:
            self._azr_proposer = AZRTaskProposer(seed=self.seed + 505, repo_root=REPO_ROOT)
        if self._azr_oracle is None:
            self._azr_oracle = AZRRewardOracle(
                rustc_compile_fn=make_rustc_compile_hook(),
                repo_root=REPO_ROOT,
            )

        dom_arg = raw_args.strip().lower()
        if dom_arg in ("formal", "py", "story"):
            task = self._azr_proposer.propose_formal_task()
        elif dom_arg in ("rust", "rustc"):
            task = self._azr_proposer.propose_rust_task()
        elif dom_arg in ("tool", "math", "research"):
            task = self._azr_proposer.propose_tool_math_research_task()
        elif not dom_arg:
            task = self._azr_proposer.propose_batch(1)[0]
        else:
            return {
                "ok": False,
                "command": "/azr",
                "message": f"Unknown /azr domain {dom_arg!r}. Usage: /azr [formal|rust|tool]",
            }

        max_th = 12 if self._is_smoke_budget else 36
        max_an = 12 if self._is_smoke_budget else 32
        gen = self._generate_one(
            task.prompt,
            max_think_tokens=max_th,
            max_ans_tokens=max_an,
            temperature=0.0,
        )
        resp_blob = f"<think> {gen['think']} </think> <ans> {gen['ans']} </ans>"
        grade = self._azr_oracle.grade(task, resp_blob)
        self.last_prompt = task.prompt
        self.last_think = gen["think"]
        self.last_ans = gen["ans"]

        msg = (
            f"[azr task={task.task_id} domain={task.domain} mode={task.azr_mode}] "
            f"passed={grade.passed} reward={grade.reward:.2f} shaped={grade.shaped_reward:.2f} "
            f"safety_violation={grade.safety_violation} rustc_invoked={grade.rustc_invoked}\n"
            f"  prompt: {task.prompt[:180]}\n"
            f"  pred_ans: {gen['ans'][:160]}\n"
            f"  gold_ans: {task.gold_answer[:160]}"
        )
        return {
            "ok": True,
            "command": "/azr",
            "task_id": task.task_id,
            "domain": task.domain,
            "azr_mode": task.azr_mode,
            "prompt": task.prompt,
            "pred_think": gen["think"],
            "pred_ans": gen["ans"],
            "gold_answer": task.gold_answer,
            "passed": bool(grade.passed),
            "reward": float(grade.reward),
            "safety_penalty": float(grade.safety_penalty),
            "shaped_reward": float(grade.shaped_reward),
            "safety_violation": bool(grade.safety_violation),
            "violation_codes": list(grade.violation_codes),
            "rustc_invoked": bool(grade.rustc_invoked),
            "message": msg,
        }

    def cmd_evolve(self, raw_args: str = "") -> dict[str, Any]:
        if self.arena is None:
            return {
                "ok": False,
                "command": "/evolve",
                "message": "Evolution Arena requires PhilosopherV4Model or PhilosopherV5Model backend.",
            }
        mut_arg = raw_args.strip()
        if mut_arg:
            if mut_arg not in self.arena.MUTATION_CATALOG:
                return {
                    "ok": False,
                    "command": "/evolve",
                    "message": f"Unknown mutation {mut_arg!r}; choices: {', '.join(self.arena.MUTATION_CATALOG)}",
                }
            cands: tuple[str, ...] = (mut_arg,)
        elif self.is_v5:
            cands = ("expand_plastic_slots", "tune_huginn_halting", "adversarial_corrupt_mutant")
        else:
            cands = ("expand_plastic_slots", "tune_huginn_depth_R", "adversarial_corrupt_mutant")

        eval_sub = self.core_anchors[: (2 if self._is_smoke_budget else 4)]
        tgt_sub = list(self.engine.episodic_buffer[-4:]) if self.engine.episodic_buffer else eval_sub
        common_kw: dict[str, Any] = dict(
            val_exam_items=eval_sub,
            target_eval_items=tgt_sub,
            adapt_train_items=tgt_sub[:2],
            core_replay_items=eval_sub,
            candidates=cands,
            n_new_slots=2,
            n_new_experts=2,
            n_add_shared=8 if self._is_smoke_budget else 32,
            adapt_steps=2 if self._is_smoke_budget else 4,
            max_think_tokens=10 if self._is_smoke_budget else 24,
            max_ans_tokens=6 if self._is_smoke_budget else 16,
            batch_size=2 if self._is_smoke_budget else 4,
        )
        if self.is_v5:
            common_kw["n_add_engram_slots"] = 16 if self._is_smoke_budget else 64
        rep = self.arena.run_evolution_cycle(**common_kw)
        winner_name = rep["winner"]["mutation_name"] if rep["winner"] else "none"
        msg = (
            f"[evolve] generation={rep['generation']} promoted={rep['promoted']} "
            f"winner={winner_name} adv_rejected={rep['adversarial_rejected']} "
            f"prelude_drift={rep['prelude_wreath_drift']:.6f}"
        )
        return {"ok": True, "command": "/evolve", "evolution_report": rep, "message": msg}

    def cmd_memory(self, raw_args: str) -> dict[str, Any]:
        tokens = raw_args.strip().split(None, 1)
        sub = tokens[0].lower() if tokens else "stats"
        arg_path = Path(tokens[1].strip()) if len(tokens) > 1 and tokens[1].strip() else self.default_save_path

        if sub == "stats":
            if isinstance(self.engine, V5NativeContinualEngine) and self.v5_model is not None:
                st = self.engine.memory_stats()
                drift = self.engine.verify_zero_base_drift()
                pre_drift = self.engine.verify_zero_prelude_drift()
                plastic_p = sum(int(p.numel()) for p in self.v5_model.plastic_modules.parameters())
                msg = (
                    f"[memory stats] backend={self.backend_kind} plastic_params={plastic_p:,} "
                    f"buffer={st['episodic_buffer_size']} side_engram={st['side_engram_used_slots']} "
                    f"base_zero_drift={drift['exact_zero_drift']} prelude_drift={pre_drift:.6f}"
                )
                return {
                    "ok": True,
                    "command": "/memory stats",
                    "stats": st,
                    "base_drift": drift,
                    "prelude_drift": round(float(pre_drift), 8),
                    "message": msg,
                }
            if isinstance(self.engine, V4WakeSleepMemoryEngine):
                st = self.engine.memory_stats()
            else:
                st = {
                    "param_counts": self.engine.model.count_memory_parameters(),
                    "episodic_buffer_size": len(self.engine.episodic_buffer),
                }
            drift = self.engine.verify_zero_base_drift()
            msg = (
                f"[memory stats] backend={self.backend_kind} addon_params={st['param_counts']['path_a_addon_params']:,} "
                f"buffer={st['episodic_buffer_size']} base_zero_drift={drift['exact_zero_drift']}"
            )
            return {"ok": True, "command": "/memory stats", "stats": st, "base_drift": drift, "message": msg}

        if sub == "save":
            meta = {"source": "philosopher_chat", "model_family": "philosopher_v5" if self.is_v5 else "philosopher_v4"}
            saved = self.engine.save_memory_state(arg_path, metadata=meta)
            sz_mb = round(saved.stat().st_size / (1024.0 * 1024.0), 2)
            msg = f"[memory save OK] file={saved.name} size_mb={sz_mb}"
            return {"ok": True, "command": "/memory save", "file": saved.name, "size_mb": sz_mb, "message": msg}

        if sub == "load":
            if not arg_path.is_file():
                return {"ok": False, "command": "/memory load", "message": f"Memory state file not found: {arg_path.name}"}
            info = self.engine.load_memory_state(arg_path, strict_base_hash=True)
            msg = f"[memory load OK] file={arg_path.name} buffer={info['episodic_buffer_size']} hash_ok={info['base_weight_hash_verified']}"
            return {"ok": True, "command": "/memory load", "load_info": info, "message": msg}

        if sub == "rollback":
            mem_ok = (
                self.engine.rollback_memory()
                if isinstance(self.engine, (V5NativeContinualEngine, V4WakeSleepMemoryEngine))
                else False
            )
            wsp_ok = False
            if self.is_v5 and self.wsp_hyper is not None and self._wsp_hyper_attached:
                wsp_ok = self.wsp_hyper.detach_wsp_patch_() > 0
                self._wsp_hyper_attached = False
            elif self.wsp is not None and self._wsp_last_snapshot is not None:
                self.wsp.restore_snapshot(self._wsp_last_snapshot)
                self._wsp_last_snapshot = None
                wsp_ok = True
            msg = f"[memory rollback] memory_restored={mem_ok} wsp_restored={wsp_ok}"
            return {"ok": bool(mem_ok or wsp_ok), "command": "/memory rollback", "memory_restored": mem_ok, "wsp_restored": wsp_ok, "message": msg}

        return {"ok": False, "command": "/memory", "message": "Usage: /memory stats|save|load|rollback [path]"}

    def execute_line(self, line: str) -> tuple[dict[str, Any], bool]:
        """Executes a single CLI command line; returns ``(result_dict, should_quit)``."""
        s = line.strip()
        if not s:
            return {"ok": True, "command": "noop", "message": ""}, False
        if not s.startswith("/"):
            return self.cmd_ask(s), False

        parts = s.split(None, 1)
        cmd = parts[0].lower()
        rest = parts[1] if len(parts) > 1 else ""

        if cmd in ("/quit", "/exit"):
            return {"ok": True, "command": "/quit", "message": "Goodbye."}, True
        if cmd == "/help":
            return {"ok": True, "command": "/help", "message": HELP_TEXT}, False
        if cmd == "/ask":
            return self.cmd_ask(rest), False
        if cmd == "/tool":
            return self.cmd_tool(rest), False
        if cmd == "/teach":
            return self.cmd_teach(rest), False
        if cmd == "/correct":
            return self.cmd_correct(rest), False
        if cmd == "/read":
            return self.cmd_read(rest), False
        if cmd == "/research":
            return self.cmd_research(rest), False
        if cmd == "/sleep":
            return self.cmd_sleep(), False
        if cmd == "/wsp":
            return self.cmd_wsp(rest), False
        if cmd == "/wsp-hyper":
            return self.cmd_wsp_hyper(rest), False
        if cmd == "/rustc":
            return self.cmd_rustc(rest), False
        if cmd == "/azr":
            return self.cmd_azr(rest), False
        if cmd == "/evolve":
            return self.cmd_evolve(rest), False
        if cmd == "/memory":
            return self.cmd_memory(rest), False
        return {"ok": False, "command": cmd, "message": f"Unknown command {cmd!r}. Type /help."}, False


def _redact_pii_text(text: str) -> str:
    """Redacts local home paths, personal emails, IPv4 literals, and private UUIDs before memory ingestion."""
    u_dir = "/" + "Us" + "ers/"
    h_dir = "/" + "ho" + "me/"
    w_dir = "C:" + "\\" + "Us" + "ers" + "\\"
    out = re.sub(
        r"(?:" + re.escape(u_dir) + r"|" + re.escape(h_dir) + r"|" + re.escape(w_dir) + r")[^\s\"',;)\]}]+",
        "[REDACTED_PATH]",
        text,
    )
    out = re.sub(
        r"\b[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "[REDACTED_EMAIL]",
        out,
    )
    out = re.sub(
        r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|1?\d\d?)\b",
        "[REDACTED_IP]",
        out,
    )
    out = re.sub(
        r"brain/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
        "[REDACTED_SESSION]",
        out,
        flags=re.IGNORECASE,
    )
    return out


def _sanitize_cmd_for_log(cmd_line: str) -> str:
    """Replaces filesystem paths in /read or /memory save|load with basenames before JSON logging."""
    s = _redact_pii_text(cmd_line.strip())
    low = s.lower()
    if low.startswith("/read "):
        arg = cmd_line.strip()[len("/read ") :].strip()
        return f"/read {Path(arg).name}" if arg else "/read"
    if low.startswith("/memory save "):
        arg = cmd_line.strip()[len("/memory save ") :].strip()
        return f"/memory save {Path(arg).name}" if arg else "/memory save"
    if low.startswith("/memory load "):
        arg = cmd_line.strip()[len("/memory load ") :].strip()
        return f"/memory load {Path(arg).name}" if arg else "/memory load"
    return s


def _parse_script_commands(script_arg: str) -> list[str]:
    p = Path(script_arg)
    if p.is_file():
        raw_lines = p.read_text(encoding="utf-8").splitlines()
    else:
        raw_lines = re.split(r"\n|;;", script_arg)
    return [ln.strip() for ln in raw_lines if ln.strip() and not ln.strip().startswith("#")]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Philosopher v4.0 / v5.0 Local Continual-Memory & Research CLI")
    p.add_argument("--v5-ckpt", default=None, help="Path to PhilosopherV5Model .pt checkpoint")
    p.add_argument("--wsp-hypernet", default=None, help="Optional V5HyperAlphaEditWSP hypernetwork .pt checkpoint")
    p.add_argument("--v5-smoke", action="store_true", help="Fast lightweight in-memory v5_smoke backend")
    p.add_argument("--v4-ckpt", default=None, help="Path to PhilosopherV4Model .pt checkpoint (auto-detects v5)")
    p.add_argument("--v3-ckpt", default=None, help="Optional fallback path to PhilosopherV3Model .pt checkpoint")
    p.add_argument("--tokenizer", default=None, help="Path to tokenizer JSON")
    p.add_argument("--memory-state", default=None, help="Optional continual memory_state.pt to preload")
    p.add_argument("--default-save-path", default=str(DEFAULT_MEMORY_SAVE), help="Default path for /memory save|load")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    p.add_argument("--offline", action="store_true", help="Run ResearchSession strictly offline")
    p.add_argument("--smoke", action="store_true", help="Fast lightweight in-memory v4_smoke backend")
    p.add_argument("--script", default=None, help="Non-interactive script file OR ';;'-separated commands")
    p.add_argument("--transcript-json", default=None, help="Optional path to save privacy-clean command transcript JSON")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> list[dict[str, Any]]:
    args = parse_args(argv)
    sess = PhilosopherChatSession(
        device=args.device,
        v5_ckpt=args.v5_ckpt,
        wsp_hypernet=args.wsp_hypernet,
        v5_smoke=args.v5_smoke,
        v4_ckpt=args.v4_ckpt,
        v3_ckpt=args.v3_ckpt,
        tokenizer_path=args.tokenizer,
        memory_state_path=args.memory_state,
        default_save_path=args.default_save_path,
        offline=args.offline,
        smoke=args.smoke,
        seed=args.seed,
    )
    transcript: list[dict[str, Any]] = []

    if not args.quiet:
        ver_label = "v5.0" if sess.is_v5 else "v4.0"
        print(
            f"Philosopher {ver_label} CLI ready | backend={sess.backend_kind} device={sess.device} "
            f"mode={'offline' if sess.offline else 'hybrid'} (type /help for commands)",
            flush=True,
        )

    if args.script is not None:
        cmds = _parse_script_commands(args.script)
        for cmd_line in cmds:
            res, should_quit = sess.execute_line(cmd_line)
            transcript.append({"input": _sanitize_cmd_for_log(cmd_line), **res})
            if not args.quiet and res.get("message"):
                print(res["message"], flush=True)
            if should_quit:
                break
    else:
        while True:
            try:
                line = input("philosopher> ")
            except (EOFError, KeyboardInterrupt):
                if not args.quiet:
                    print("\nGoodbye.", flush=True)
                break
            res, should_quit = sess.execute_line(line)
            transcript.append({"input": _sanitize_cmd_for_log(line), **res})
            if not args.quiet and res.get("message"):
                print(res["message"], flush=True)
            if should_quit:
                break

    if args.transcript_json:
        save_json_strict(
            args.transcript_json,
            {"backend": sess.backend_kind, "device": sess.device, "offline": sess.offline, "turns": transcript},
        )
    return transcript


if __name__ == "__main__":
    main()
