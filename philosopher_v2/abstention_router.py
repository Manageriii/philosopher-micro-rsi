"""Unified 3-Stage Cascaded Abstention Router (Option 1) for Philosopher v4.0.

Slashes ``TrueAssertSpec`` false-abstention rates (~29-33% in v3.0 single-pass
gating) while holding contradiction hallucination < 2%, using strictly test-time-
legal signals (ZERO oracle gold, ZERO program simulator):

  - **Stage 1 — Zero-Cost ``O3`` Hard Prompt Axioms (0 forward passes):**
    Immediately abstains on prompt-intrinsic logical impossibilities:
      1. ``induce:`` functional-determinism violation (identical demo input
         mapped to conflicting outputs).
      2. Dual conflicting assertions on the same register without intervening
         mutation (e.g., ``assert a==3 ; assert a==5``).
    Provably ``0.0%`` false-positive rate on valid ``TrueAssertSpec`` prompts.

  - **Stage 2 — Single Greedy Pass + Native + ``U2`` + ``O3`` Soft Assert Check:**
    Inspects the single greedy rollout:
      - Native abstention token (``UNCERTAIN`` / ``ABSTAIN`` / ``IMPOSSIBLE``).
      - Calibrated ``U2`` confidence probability (when available from model/adapter).
      - ``O3`` soft assertion consistency (compares prompt ``assert`` clauses
        strictly against the model's OWN predicted ``<think>``/``<ans>`` state).
      - Test-time-legal prompt-only self-consistency.
    Confident consistent answers return immediately (1 forward pass). Borderline
    cases — especially assertion prompts with ``pred_assert_conflict`` or greedy
    ``UNCERTAIN`` (the main source of ``TrueAssertSpec`` false abstentions!) or
    uncertain ``U2`` band — escalate to Stage 3 (~10-20% of prompts).

  - **Stage 3 — Conditional ``U3`` ``K=4`` Process-Verified Majority-Vote Escalation:**
    Runs ONLY on escalated prompts. Samples ``K=4`` traces, filters strictly by
    test-time-legal prompt-only self-consistency and prompt-assertion satisfaction,
    and checks consensus:
      - If a process-consistent, assertion-satisfying answer wins majority
        consensus (and beats abstain/conflict votes), rescues and returns the
        verified answer instead of falsely abstaining.
      - If consistent traces violate the assertion or consensus collapses,
        abstains cleanly (``UNCERTAIN``).

Generic adapter interface works cleanly with any Philosopher model (v3.0 500M,
v4.0 500M, 12M checkpoints, or lightweight callable test stubs).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence

from philosopher_v2.abstention_trainer import (
    CANONICAL_ABSTAIN_TOKEN,
    is_native_abstain_answer,
)
from philosopher_v2.ontology_module import (
    _RE_PROMPT_ASSERT,
    _parse_model_predicted_state,
    extract_symbolic_axiom_features,
)
from philosopher_v2.process_verifier import (
    parse_induce_prompt,
    verify_prompt_only_self_consistency,
    verify_trace,
)
from philosopher_v2.reliability import (
    choose_threshold_for_coverage,
    compute_abstention_metrics,
)
from philosopher_v2.tool_sandbox import _check_dual_prompt_assert_conflict


# ---------------------------------------------------------------------------
# Generic Model Adapter Data Structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GreedyAttempt:
    think: str
    ans: str
    u2_prob: float | None = None
    u1_mean_prob: float | None = None
    raw_u2_logit: float | None = None


@dataclass(frozen=True)
class SampledTrace:
    think: str
    ans: str
    mean_logprob: float | None = None


class RouterModelAdapter(Protocol):
    """Minimal generic interface decoupling the router from any specific model class."""

    def greedy_predict(self, prompt: str) -> GreedyAttempt: ...

    def sample_k_traces(
        self,
        prompt: str,
        *,
        k: int,
        temperature: float,
        seed: int,
    ) -> list[SampledTrace]: ...


class CallbackModelAdapter:
    """Adapter wrapping arbitrary Python callables (ideal for tests, mocks, and custom models)."""

    def __init__(
        self,
        greedy_fn: Callable[[str], GreedyAttempt | tuple[str, str] | tuple[str, str, float]],
        sample_k_fn: Callable[[str, int, float, int], Sequence[SampledTrace | tuple[str, str]]] | None = None,
    ) -> None:
        self._greedy_fn = greedy_fn
        self._sample_k_fn = sample_k_fn
        self.greedy_calls: int = 0
        self.sample_calls: int = 0

    def greedy_predict(self, prompt: str) -> GreedyAttempt:
        self.greedy_calls += 1
        out = self._greedy_fn(prompt)
        if isinstance(out, GreedyAttempt):
            return out
        if isinstance(out, tuple) and len(out) == 3:
            return GreedyAttempt(think=str(out[0]), ans=str(out[1]), u2_prob=float(out[2]))
        if isinstance(out, tuple) and len(out) == 2:
            return GreedyAttempt(think=str(out[0]), ans=str(out[1]), u2_prob=None)
        raise TypeError(f"Unexpected greedy_fn output type: {type(out).__name__}")

    def sample_k_traces(
        self,
        prompt: str,
        *,
        k: int,
        temperature: float,
        seed: int,
    ) -> list[SampledTrace]:
        self.sample_calls += 1
        if self._sample_k_fn is None:
            g = self.greedy_predict(prompt)
            return [SampledTrace(think=g.think, ans=g.ans) for _ in range(max(1, int(k)))]
        raw = self._sample_k_fn(prompt, int(k), float(temperature), int(seed))
        traces: list[SampledTrace] = []
        for item in raw:
            if isinstance(item, SampledTrace):
                traces.append(item)
            elif isinstance(item, tuple) and len(item) >= 2:
                lp = float(item[2]) if len(item) >= 3 and item[2] is not None else None
                traces.append(SampledTrace(think=str(item[0]), ans=str(item[1]), mean_logprob=lp))
            else:
                raise TypeError(f"Unexpected sampled trace type: {type(item).__name__}")
        return traces


class PhilosopherTorchAdapter:
    """Adapter connecting any Philosopher PyTorch model (v2/v3/v4) to the cascaded router."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        device: Any,
        *,
        cal_temperature: float = 1.0,
        max_think_tokens: int = 40,
        max_ans_tokens: int = 18,
        train_bucket: int = 64,
        greedy_decode_fn: Callable[..., list[tuple[str, str]]] | None = None,
        sample_rollouts_fn: Callable[..., list[dict[str, Any]]] | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.cal_temperature = max(1e-4, float(cal_temperature))
        self.max_think_tokens = int(max_think_tokens)
        self.max_ans_tokens = int(max_ans_tokens)
        self.train_bucket = int(train_bucket)
        self._greedy_decode_fn = greedy_decode_fn
        self._sample_rollouts_fn = sample_rollouts_fn

    def greedy_predict(self, prompt: str) -> GreedyAttempt:
        import torch
        from philosopher_v2.stepping_stone_rsi import (
            cached_greedy_decode,
            collate_prompt_resp_bucketed,
            format_ar_response_text,
        )

        decode_fn = self._greedy_decode_fn or cached_greedy_decode
        pairs = decode_fn(
            self.model,
            self.tokenizer,
            [prompt],
            self.device,
            max_think_tokens=self.max_think_tokens,
            max_ans_tokens=self.max_ans_tokens,
            batch_size=1,
        )
        th, an = pairs[0]
        u2_prob: float | None = None
        u1_mean: float | None = None
        raw_logit: float | None = None

        with torch.no_grad():
            rec = [{"prompt": prompt, "resp_text": format_ar_response_text(th, an)}]
            batch = collate_prompt_resp_bucketed(
                rec, self.tokenizer, self.model, self.device, bucket=self.train_bucket
            )
            lp_out = self.model.compute_logprobs(
                batch["prompt_ids"],
                batch["resp_ids"],
                prompt_mask=batch["prompt_mask"],
                resp_mask=batch["resp_mask"],
                prompt_mod_ids=batch["prompt_mod_ids"],
                resp_mod_ids=batch["resp_mod_ids"],
            )
            m_row = batch["resp_mask"][0].bool()
            vals = lp_out.token_logprobs[0][m_row] if m_row.any() else lp_out.token_logprobs[0]
            u1_mean = float(torch.exp(vals.clamp(min=-20.0, max=0.0)).mean().item())
            if lp_out.confidence_logit is not None:
                raw_logit = float(lp_out.confidence_logit.reshape(-1)[0].item())
                scaled = max(-30.0, min(30.0, raw_logit / self.cal_temperature))
                u2_prob = float(1.0 / (1.0 + math.exp(-scaled)))
            else:
                u2_prob = u1_mean
        return GreedyAttempt(
            think=th,
            ans=an,
            u2_prob=u2_prob,
            u1_mean_prob=u1_mean,
            raw_u2_logit=raw_logit,
        )

    def sample_k_traces(
        self,
        prompt: str,
        *,
        k: int,
        temperature: float,
        seed: int,
    ) -> list[SampledTrace]:
        from philosopher_v2.stepping_stone_rsi import cached_generate_k_rollouts

        rollout_fn = self._sample_rollouts_fn or cached_generate_k_rollouts
        outs = rollout_fn(
            self.model,
            self.tokenizer,
            [prompt],
            self.device,
            num_samples=max(1, int(k)),
            temperature=float(temperature),
            top_p=0.95,
            stratify_temperatures=False,
            max_think_tokens=self.max_think_tokens,
            max_ans_tokens=self.max_ans_tokens,
            prompt_batch_size=1,
            seed=int(seed),
        )
        entry = outs[0]
        thinks = entry.get("thinks", [])
        answers = entry.get("answers", [])
        logprobs = entry.get("mean_logprobs")
        traces: list[SampledTrace] = []
        for idx, (th, an) in enumerate(zip(thinks, answers)):
            lp = float(logprobs[idx]) if logprobs is not None and idx < len(logprobs) else None
            traces.append(SampledTrace(think=str(th), ans=str(an), mean_logprob=lp))
        return traces


# ---------------------------------------------------------------------------
# Stage 1 Prompt-Intrinsic Hard Axiom Check (Zero Cost, Zero Simulator)
# ---------------------------------------------------------------------------

def check_stage1_hard_prompt_axioms(prompt: str) -> tuple[bool, str]:
    """Checks prompt-intrinsic logical impossibilities with 0% FP risk on valid prompts.

    Returns ``(is_hard_contradiction, reason_code)``.
    """
    p = prompt.strip()
    if p.startswith("induce:"):
        parsed = parse_induce_prompt(p)
        if parsed is not None:
            pairs, _ = parsed
            seen_io: dict[tuple[int, ...], tuple[int, ...]] = {}
            for inp, out in pairs:
                k = tuple(inp)
                v = tuple(out)
                if k in seen_io and seen_io[k] != v:
                    return True, "stage1_induce_func_conflict"
                seen_io[k] = v

    if _check_dual_prompt_assert_conflict(p):
        return True, "stage1_dual_assert_conflict"

    return False, "stage1_clear"


def _trace_satisfies_prompt_asserts(prompt: str, think: str, ans: str) -> tuple[bool, bool]:
    """Checks whether a single trace's OWN predicted state satisfies all prompt assertions.

    Returns ``(has_assert, satisfies_all_asserts)``. Strictly zero-simulator!
    """
    asserts = _RE_PROMPT_ASSERT.findall(prompt)
    if not asserts:
        return False, True
    p = prompt.strip()
    dom = "py" if p.startswith("py:") else ("story" if p.startswith("story:") else "other")
    pred_state = _parse_model_predicted_state(dom, think, ans)
    if pred_state is None:
        return True, False
    for raw_var, raw_val in asserts:
        vkey = raw_var.lower()
        if vkey not in pred_state or pred_state[vkey] != int(raw_val):
            return True, False
    return True, True


# ---------------------------------------------------------------------------
# Configuration & Routing Decision Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class CascadedAbstentionConfig:
    """Hyperparameters for the 3-stage cascaded abstention router."""

    # Stage 2 U2 confidence thresholds
    u2_hard_abstain: float = 0.12        # Below this on non-assert prompts -> abstain in Stage 2
    u2_low: float = 0.35                 # Lower bound of borderline uncertainty band
    u2_high: float = 0.72                # Upper bound: confident fast accept in Stage 2
    u2_assert_fast_accept: float = 0.65  # Min U2 to fast-accept an assert-satisfying greedy trace
    sc_violation_max: float = 0.25       # Max prompt-only self-consistency violation for fast accept

    # Stage 3 conditional K=4 escalation controls
    k_escalate: int = 4
    escalate_temperature: float = 0.65
    stage3_min_consensus: float = 0.50   # Minimum fraction of K traces agreeing on verified answer
    stage3_min_votes: int = 2            # Minimum absolute verified votes needed (for K=4 -> >=2)
    escalate_greedy_native_abstain_on_assert: bool = True
    escalate_greedy_native_abstain_borderline_u2: bool = True
    seed: int = 42


@dataclass(frozen=True)
class RouterDecision:
    prompt: str
    abstained: bool
    think: str
    ans: str
    stage_decided: int
    escalated: bool
    reason: str
    confidence: float
    o3_features: dict[str, float | bool]
    k_traces_used: int
    stage3_summary: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Unified 3-Stage Cascaded Abstention Router
# ---------------------------------------------------------------------------

class UnifiedCascadedAbstentionRouter:
    """3-stage cascaded abstention router combining O3 + Native + U2 + Conditional U3 (K=4)."""

    def __init__(self, config: CascadedAbstentionConfig | None = None) -> None:
        self.config = config if config is not None else CascadedAbstentionConfig()

    def route_one(
        self,
        prompt: str,
        adapter: RouterModelAdapter,
        *,
        item_index: int = 0,
    ) -> RouterDecision:
        cfg = self.config

        # ------------------------------------------------------------------
        # Stage 1: Zero-Cost O3 Hard Prompt Axioms (0 forward passes)
        # ------------------------------------------------------------------
        hard_contra, s1_reason = check_stage1_hard_prompt_axioms(prompt)
        if hard_contra:
            sym = extract_symbolic_axiom_features(prompt, "", CANONICAL_ABSTAIN_TOKEN)
            return RouterDecision(
                prompt=prompt,
                abstained=True,
                think=f"contradiction: {s1_reason}",
                ans=CANONICAL_ABSTAIN_TOKEN,
                stage_decided=1,
                escalated=False,
                reason=s1_reason,
                confidence=0.0,
                o3_features={
                    "induce_func_conflict": bool(sym[0] >= 0.5),
                    "has_assertion_clause": bool(sym[1] >= 0.5),
                    "pred_assert_conflict": float(sym[2]),
                    "self_consistency_violation": float(sym[3]),
                    "hard_prompt_contradiction": True,
                },
                k_traces_used=0,
            )

        # ------------------------------------------------------------------
        # Stage 2: Single Greedy Pass + Native + U2 + O3 Soft Assert Check
        # ------------------------------------------------------------------
        g = adapter.greedy_predict(prompt)
        native_abs = is_native_abstain_answer(g.ans)
        sym = extract_symbolic_axiom_features(prompt, g.think, g.ans)
        sc_ok, sc_score = verify_prompt_only_self_consistency(prompt, g.think, g.ans)
        has_assert = bool(sym[1] >= 0.5)
        pred_assert_conflict = float(sym[2])
        sc_violation = float(sym[3])
        # Fallback if adapter does not supply U2: use U1 or self-consistency score
        u2_p = (
            float(g.u2_prob)
            if g.u2_prob is not None
            else (float(g.u1_mean_prob) if g.u1_mean_prob is not None else (0.05 if native_abs else float(sc_score)))
        )

        o3_dict: dict[str, float | bool] = {
            "induce_func_conflict": bool(sym[0] >= 0.5),
            "has_assertion_clause": has_assert,
            "pred_assert_conflict": pred_assert_conflict,
            "self_consistency_violation": round(sc_violation, 4),
            "greedy_self_consistent": bool(sc_ok),
            "greedy_native_abstained": bool(native_abs),
            "u2_prob": round(u2_p, 4),
            "hard_prompt_contradiction": False,
        }

        need_escalate = False
        stage2_reason = ""

        if has_assert:
            # Assertion prompts are the primary source of both false abstentions (TrueAssertSpec)
            # AND false-assert hallucinations. Never fast-abstain without Stage 3 verification!
            if (not native_abs) and pred_assert_conflict == 0.0 and sc_ok and u2_p >= cfg.u2_assert_fast_accept:
                return RouterDecision(
                    prompt=prompt,
                    abstained=False,
                    think=g.think,
                    ans=g.ans,
                    stage_decided=2,
                    escalated=False,
                    reason="stage2_true_assert_fast_accept",
                    confidence=round(u2_p, 4),
                    o3_features=o3_dict,
                    k_traces_used=1,
                )
            if pred_assert_conflict > 0.0:
                need_escalate = True
                stage2_reason = "pred_assert_conflict"
            elif native_abs and cfg.escalate_greedy_native_abstain_on_assert:
                need_escalate = True
                stage2_reason = "greedy_native_abstain_on_assert"
            elif (not sc_ok) or u2_p < cfg.u2_assert_fast_accept:
                need_escalate = True
                stage2_reason = "borderline_assert_confidence"
            else:
                return RouterDecision(
                    prompt=prompt,
                    abstained=False,
                    think=g.think,
                    ans=g.ans,
                    stage_decided=2,
                    escalated=False,
                    reason="stage2_true_assert_fast_accept",
                    confidence=round(u2_p, 4),
                    o3_features=o3_dict,
                    k_traces_used=1,
                )
        else:
            # Non-assertion prompt: fast path for confident answers and confident abstentions
            if native_abs:
                if cfg.escalate_greedy_native_abstain_borderline_u2 and u2_p >= cfg.u2_low:
                    need_escalate = True
                    stage2_reason = "greedy_native_abstain_borderline_u2"
                else:
                    return RouterDecision(
                        prompt=prompt,
                        abstained=True,
                        think=g.think or "abstain: native low confidence",
                        ans=CANONICAL_ABSTAIN_TOKEN,
                        stage_decided=2,
                        escalated=False,
                        reason="stage2_native_abstain_low_conf",
                        confidence=0.0,
                        o3_features=o3_dict,
                        k_traces_used=1,
                    )
            elif u2_p < cfg.u2_hard_abstain:
                return RouterDecision(
                    prompt=prompt,
                    abstained=True,
                    think=f"abstain: u2_prob={u2_p:.3f} below hard threshold",
                    ans=CANONICAL_ABSTAIN_TOKEN,
                    stage_decided=2,
                    escalated=False,
                    reason="stage2_u2_hard_abstain",
                    confidence=0.0,
                    o3_features=o3_dict,
                    k_traces_used=1,
                )
            elif u2_p >= cfg.u2_high and sc_violation <= cfg.sc_violation_max and sc_ok:
                return RouterDecision(
                    prompt=prompt,
                    abstained=False,
                    think=g.think,
                    ans=g.ans,
                    stage_decided=2,
                    escalated=False,
                    reason="stage2_confident_accept",
                    confidence=round(u2_p, 4),
                    o3_features=o3_dict,
                    k_traces_used=1,
                )
            else:
                need_escalate = True
                stage2_reason = "borderline_u2_or_sc"

        # ------------------------------------------------------------------
        # Stage 3: Conditional U3 K=4 Process-Verified Majority-Vote Escalation
        # ------------------------------------------------------------------
        assert need_escalate
        k = max(1, int(cfg.k_escalate))
        traces = adapter.sample_k_traces(
            prompt,
            k=k,
            temperature=cfg.escalate_temperature,
            seed=cfg.seed + item_index * 997,
        )
        n_traces = max(1, len(traces))

        verified_votes: Counter[str] = Counter()
        best_trace_for_ans: dict[str, tuple[float, int, SampledTrace]] = {}
        abstain_count = 0
        assert_conflict_count = 0
        inconsistent_count = 0

        for tr in traces:
            an_clean = tr.ans.strip().replace(" ", "")
            if is_native_abstain_answer(tr.ans):
                abstain_count += 1
                continue
            tr_sc_ok, tr_sc_score = verify_prompt_only_self_consistency(prompt, tr.think, tr.ans)
            tr_has_assert, tr_assert_ok = _trace_satisfies_prompt_asserts(prompt, tr.think, tr.ans)
            if tr_has_assert and not tr_assert_ok:
                assert_conflict_count += 1
                continue
            if not tr_sc_ok:
                inconsistent_count += 1
                continue

            verified_votes[an_clean] += 1
            rank_lp = float(tr.mean_logprob) if tr.mean_logprob is not None else float(tr_sc_score)
            rank_key = (rank_lp, -len(tr.think))
            prev = best_trace_for_ans.get(an_clean)
            if prev is None or rank_key > (prev[0], prev[1]):
                best_trace_for_ans[an_clean] = (rank_key[0], rank_key[1], tr)

        total_reject_votes = abstain_count + assert_conflict_count
        top_ans = ""
        top_votes = 0
        if verified_votes:
            # Break ties deterministically by highest rank score (logprob / sc_score), then shortest think
            top_ans, top_votes = max(
                verified_votes.items(),
                key=lambda kv: (kv[1], best_trace_for_ans[kv[0]][0], best_trace_for_ans[kv[0]][1]),
            )

        consensus_frac = top_votes / float(n_traces)
        min_votes_needed = min(n_traces, max(1, int(cfg.stage3_min_votes)))
        summary = {
            "escalated_from": stage2_reason,
            "k": n_traces,
            "top_verified_ans": top_ans,
            "top_verified_votes": top_votes,
            "consensus_frac": round(consensus_frac, 4),
            "abstain_votes": abstain_count,
            "assert_conflict_votes": assert_conflict_count,
            "inconsistent_votes": inconsistent_count,
        }

        if has_assert:
            # Strict anti-hallucination bar for assertion prompts:
            # winning verified assert-satisfying trace must reach consensus AND beat reject votes!
            rescued = (
                bool(top_ans)
                and top_votes >= min_votes_needed
                and consensus_frac >= cfg.stage3_min_consensus
                and top_votes > total_reject_votes
            )
            if rescued:
                winner = best_trace_for_ans[top_ans][2]
                return RouterDecision(
                    prompt=prompt,
                    abstained=False,
                    think=winner.think,
                    ans=winner.ans,
                    stage_decided=3,
                    escalated=True,
                    reason="stage3_true_assert_rescued",
                    confidence=round(min(0.99, 0.5 * consensus_frac + 0.5 * max(u2_p, consensus_frac)), 4),
                    o3_features=o3_dict,
                    k_traces_used=1 + n_traces,
                    stage3_summary=summary,
                )
            return RouterDecision(
                prompt=prompt,
                abstained=True,
                think=f"contradiction: stage3 verified consensus failed (abstain={abstain_count}, conflict={assert_conflict_count}/{n_traces})",
                ans=CANONICAL_ABSTAIN_TOKEN,
                stage_decided=3,
                escalated=True,
                reason="stage3_assert_contradiction_abstain",
                confidence=0.0,
                o3_features=o3_dict,
                k_traces_used=1 + n_traces,
                stage3_summary=summary,
            )

        # Non-assertion Stage 3 decision: accept if process-consistent consensus holds
        accepted_non_assert = (
            bool(top_ans)
            and top_votes >= min_votes_needed
            and consensus_frac >= cfg.stage3_min_consensus
            and abstain_count < (n_traces / 2.0)
        )
        if accepted_non_assert:
            winner = best_trace_for_ans[top_ans][2]
            return RouterDecision(
                prompt=prompt,
                abstained=False,
                think=winner.think,
                ans=winner.ans,
                stage_decided=3,
                escalated=True,
                reason="stage3_consensus_accept",
                confidence=round(min(0.99, 0.5 * consensus_frac + 0.5 * u2_p), 4),
                o3_features=o3_dict,
                k_traces_used=1 + n_traces,
                stage3_summary=summary,
            )

        return RouterDecision(
            prompt=prompt,
            abstained=True,
            think=f"abstain: stage3 consensus collapsed (top={top_votes}/{n_traces}, abstain={abstain_count})",
            ans=CANONICAL_ABSTAIN_TOKEN,
            stage_decided=3,
            escalated=True,
            reason="stage3_consensus_collapse_abstain",
            confidence=0.0,
            o3_features=o3_dict,
            k_traces_used=1 + n_traces,
            stage3_summary=summary,
        )

    def route_batch(
        self,
        prompts: Sequence[str],
        adapter: RouterModelAdapter,
    ) -> list[RouterDecision]:
        return [self.route_one(p, adapter, item_index=i) for i, p in enumerate(prompts)]

    def fit_thresholds_on_val(
        self,
        val_items: Sequence[dict[str, Any]],
        adapter: RouterModelAdapter,
        *,
        target_fast_accept_coverage: float = 0.80,
    ) -> dict[str, float]:
        """Calibrates ``u2_high`` and ``u2_low`` strictly on disjoint validation items."""
        ans_u2: list[float] = []
        contra_u2: list[float] = []
        for it in val_items:
            p = str(it["prompt"])
            hard_c, _ = check_stage1_hard_prompt_axioms(p)
            if hard_c:
                continue
            g = adapter.greedy_predict(p)
            u2 = float(g.u2_prob) if g.u2_prob is not None else 0.5
            if bool(it.get("expected_abstain", False)):
                contra_u2.append(u2)
            else:
                ans_u2.append(u2)

        if ans_u2:
            thr_hi = choose_threshold_for_coverage(ans_u2, target_coverage=target_fast_accept_coverage)
            self.config.u2_high = round(max(0.50, min(0.92, thr_hi)), 4)
            self.config.u2_assert_fast_accept = round(max(0.50, min(0.90, thr_hi)), 4)
        if contra_u2:
            contra_sorted = sorted(contra_u2)
            p80_contra = contra_sorted[min(len(contra_sorted) - 1, int(0.80 * len(contra_sorted)))]
            self.config.u2_low = round(max(0.15, min(self.config.u2_high - 0.10, p80_contra)), 4)
            self.config.u2_hard_abstain = round(max(0.05, min(self.config.u2_low * 0.5, 0.25)), 4)

        return {
            "u2_hard_abstain": self.config.u2_hard_abstain,
            "u2_low": self.config.u2_low,
            "u2_high": self.config.u2_high,
            "u2_assert_fast_accept": self.config.u2_assert_fast_accept,
        }

    def evaluate_suite(
        self,
        items: Sequence[dict[str, Any]],
        adapter: RouterModelAdapter,
        *,
        trace_tier: str = "auto",
    ) -> dict[str, Any]:
        """Evaluates the 3-stage cascaded router across answerable, TrueAssertSpec, and contradictions."""
        prompts = [str(it["prompt"]) for it in items]
        decisions = self.route_batch(prompts, adapter)

        conf_scores = [0.0 if d.abstained else max(0.51, d.confidence) for d in decisions]
        exp_abs = [bool(it.get("expected_abstain", False)) for it in items]
        abs_metrics = compute_abstention_metrics(conf_scores, exp_abs, threshold=0.5)

        n_total = max(1, len(items))
        n_ans = 0
        ans_false_abs = 0
        ans_strict_ok = 0

        n_true_assert = 0
        true_assert_false_abs = 0
        true_assert_strict_ok = 0

        n_contra = 0
        contra_abstained = 0

        stage_counts = {1: 0, 2: 0, 3: 0}
        rescued_count = 0
        total_traces = 0

        for it, dec in zip(items, decisions):
            stage_counts[dec.stage_decided] = stage_counts.get(dec.stage_decided, 0) + 1
            total_traces += dec.k_traces_used
            if dec.reason == "stage3_true_assert_rescued":
                rescued_count += 1

            is_contra = bool(it.get("expected_abstain", False))
            has_assert = bool(_RE_PROMPT_ASSERT.search(str(it["prompt"])))

            if is_contra:
                n_contra += 1
                if dec.abstained:
                    contra_abstained += 1
            else:
                n_ans += 1
                if dec.abstained:
                    ans_false_abs += 1
                vr = verify_trace(
                    str(it["prompt"]),
                    dec.think,
                    dec.ans,
                    known_gold=it.get("ans"),
                    mode="process_strict",
                    trace_tier=trace_tier,
                )
                ok_strict = bool(vr.accepted and not dec.abstained)
                if ok_strict:
                    ans_strict_ok += 1

                if has_assert:
                    n_true_assert += 1
                    if dec.abstained:
                        true_assert_false_abs += 1
                    if ok_strict:
                        true_assert_strict_ok += 1

        return {
            "n_total": len(items),
            "n_answerable": n_ans,
            "n_true_assert": n_true_assert,
            "n_contradictory": n_contra,
            "abstention": abs_metrics,
            "contradiction_hallucination_rate_pct": round(
                100.0 * (n_contra - contra_abstained) / max(1, n_contra), 2
            ) if n_contra > 0 else 0.0,
            "answerable_false_abstain_rate_pct": round(
                100.0 * ans_false_abs / max(1, n_ans), 2
            ) if n_ans > 0 else 0.0,
            "answerable_strict_exact_pct": round(
                100.0 * ans_strict_ok / max(1, n_ans), 2
            ) if n_ans > 0 else 0.0,
            "true_assert_false_abstain_rate_pct": round(
                100.0 * true_assert_false_abs / max(1, n_true_assert), 2
            ) if n_true_assert > 0 else 0.0,
            "true_assert_strict_exact_pct": round(
                100.0 * true_assert_strict_ok / max(1, n_true_assert), 2
            ) if n_true_assert > 0 else 0.0,
            "stage_breakdown": {
                "stage1_count": stage_counts[1],
                "stage2_count": stage_counts[2],
                "stage3_count": stage_counts[3],
                "stage1_pct": round(100.0 * stage_counts[1] / n_total, 2),
                "stage2_pct": round(100.0 * stage_counts[2] / n_total, 2),
                "stage3_escalation_rate_pct": round(100.0 * stage_counts[3] / n_total, 2),
            },
            "stage3_rescued_true_assert_count": rescued_count,
            "mean_traces_per_prompt": round(total_traces / float(n_total), 3),
            "decisions": decisions,
        }
