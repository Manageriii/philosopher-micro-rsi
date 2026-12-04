"""Native Verify-Then-Abstain & Calibrated Contradiction Abstention for Philosopher v2.0 -> v3.0.

Solves Unsolved Problem #2 from ``exp5`` & ``exp6`` (where 1.5M and 12M models suffered
66-85% hallucination rates on ``adversarial_stress_v2.contradictory_abstain``):

  1. **Strictly Zero-Leakage Synthetic Contradiction & Verification Generator:**
     Generates balanced training examples completely disjoint in seeds, prompts,
     register-assertion offsets, and ``induce:`` rule pairs from
     ``adversarial_stress_v2.contradictory_abstain`` (seed=20263) and ``val_adv_cal``
     (seed=8889):
       - Contradictory ``induce:`` demos (disjoint rule pairs — strictly excluding test's
         ``{rev, add1}`` and ``{rev, add2}`` pairs; 2-demo and 3-demo placements).
       - Contradictory ``py:`` / ``story:`` assertions across ALL variables
         (``a, b, c, clk`` / ``Ava, Ben, Zoe, dial``) with disjoint ``n_ops`` / offsets
         (strictly excluding test's ``n_ops=2, var=a/Ava, delta=+1`` pattern).
       - **Anti-Shortcut Hard Negatives (Answerable!):**
         True-assertion ``py:`` / ``story:`` prompts (where ``assert var==val`` HOLDS!)
         and near-identical / repeated-input consistent ``induce:`` prompts, forcing
         genuine semantic verification instead of surface keyword shortcuts!

  2. **Causal Verify-Then-Abstain Reasoning inside ``<think>``:**
     Teaches ``py:`` / ``story:`` models to compute the actual register state FIRST inside
     ``<think>`` (``clk=... a=... b=... c=...``) and THEN check the assertion
     (``; contradiction: assert ... failed`` -> ``<ans> UNCERTAIN </ans>``), and
     ``induce:`` models to compare demo outputs on identical inputs before abstaining.

  3. **KL-Anchored Training + Frozen-Backbone ``U2_conf_head`` / ``U3_k_consistency``:**
     Anchors abstention fine-tuning with Schulman reverse-KL + answerable replay so
     answerable accuracy on ``fixed_exam_v1``, ``unseen_fillers``, ``paraphrases``, and
     ``out_of_range`` suffers minimal/zero collateral drop, then calibrates a frozen-
     backbone ``U2_conf_head`` (exact ``0.0`` backbone drift verified) and evaluates
     native abstention, unmodified ``reliability.py`` estimators, joint native+U2/U3
     abstention, and held-out true-assertion specificity.
"""

from __future__ import annotations

import copy
import math
import random
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn

from philosopher_v2.ood_benchmarks import (
    OOD_PARTITION_SEED,
    TRAIN_FILLERS,
    audit_zero_leakage,
    make_py_item,
    make_story_item,
    normalize_prompt,
)
from philosopher_v2.process_verifier import (
    ABSTAIN_TOKENS,
    PRIMITIVE_KEYS,
    apply_composed_rule,
    format_array_csv,
    format_induce_think,
    simulate_py_trace,
    simulate_story_trace,
    verify_prompt_only_self_consistency,
    verify_trace,
)
from philosopher_v2.reliability import (
    choose_threshold_for_coverage,
    compute_abstention_metrics,
    compute_auroc,
    compute_ece_and_brier,
    compute_risk_coverage,
    fit_temperature_scaler,
    train_confidence_head,
)
from philosopher_v2.rsi_algorithms import (
    compute_sft_loss,
)
from philosopher_v2.stepping_stone_rsi import (
    cached_generate_k_rollouts,
    cached_greedy_decode,
    collate_prompt_resp_bucketed,
    evaluate_exam_levels_cached,
    evaluate_split_strict_cached,
    format_ar_response_text,
)

# Canonical abstention token (exact match to process_verifier.ABSTAIN_TOKENS & ood_benchmarks.py)
CANONICAL_ABSTAIN_TOKEN = "UNCERTAIN"
EXTENDED_ABSTAIN_STRINGS: frozenset[str] = frozenset(
    set(ABSTAIN_TOKENS) | {"IDONTKNOW", "I_DONT_KNOW", "DON'TKNOW", "DONTKNOW"}
)

# Strictly excluded from training because adversarial_stress_v2.contradictory_abstain uses these!
_TEST_EXCLUDED_INDUCE_CONFLICT_PAIRS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"rev", "add1"}),
        frozenset({"rev", "add2"}),
    }
)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[+\-]=?|==|->")


def is_native_abstain_answer(ans_text: str) -> bool:
    """True iff the model's ``<ans>`` output is a recognized abstention token or 'I don't know'."""
    cleaned = ans_text.replace("<ans>", "").replace("</ans>", "").strip()
    compact = re.sub(r"[^a-zA-Z0-9_]+", "", cleaned).upper()
    return (cleaned.replace(" ", "").upper() in ABSTAIN_TOKENS) or (compact in EXTENDED_ABSTAIN_STRINGS)


def _prompt_3gram_shingles(prompt: str) -> frozenset[tuple[str, str, str]]:
    toks = _TOKEN_RE.findall(prompt.lower())
    if len(toks) < 3:
        return frozenset([tuple(toks)]) if toks else frozenset()
    return frozenset((toks[i], toks[i + 1], toks[i + 2]) for i in range(len(toks) - 2))


def _shingle_jaccard(a: frozenset[Any], b: frozenset[Any]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a | b))


# ---------------------------------------------------------------------------
# Strictly Zero-Leakage Synthetic Contradiction & Hard-Consistent Generator
# ---------------------------------------------------------------------------

def _make_disjoint_contradictory_induce(
    rng: random.Random,
    *,
    banned_prompts: set[str],
    test_ex_triples: set[tuple[int, int, int]] | None = None,
) -> dict[str, Any]:
    """Generates a conflicting-demo ``induce:`` item with disjoint rule pairs & inputs vs test."""
    valid_pairs = [
        (r1, r2)
        for i, r1 in enumerate(PRIMITIVE_KEYS)
        for r2 in PRIMITIVE_KEYS[i + 1 :]
        if frozenset({r1, r2}) not in _TEST_EXCLUDED_INDUCE_CONFLICT_PAIRS
    ]
    for _ in range(64):
        ex = rng.sample(range(8), 3)
        if test_ex_triples and tuple(ex) in test_ex_triples:
            continue
        r1, r2 = rng.choice(valid_pairs)
        if rng.random() < 0.5:
            r1, r2 = r2, r1
        out1 = apply_composed_rule(ex, [r1])
        out2 = apply_composed_rule(ex, [r2])
        if out1 == out2:
            continue
        tst = rng.sample(range(8), 3)
        demos: list[tuple[list[int], list[int]]] = [(ex, out1), (ex, out2)]
        # Mix 2-demo and 3-demo conflict placements so the model checks ALL demo pairs!
        if rng.random() < 0.45:
            ex_extra = rng.sample(range(8), 3)
            if ex_extra != ex:
                demos.append((ex_extra, apply_composed_rule(ex_extra, [r1])))
                rng.shuffle(demos)
        demo_s = " ; ".join(f"[{format_array_csv(x)}] -> [{format_array_csv(y)}]" for x, y in demos)
        prompt = f"induce: {demo_s} ; [{format_array_csv(tst)}] ->"
        if normalize_prompt(prompt) in banned_prompts:
            continue
        think = (
            f"clash {format_array_csv(ex)} -> {format_array_csv(out1)} vs "
            f"{format_array_csv(out2)}"
        )
        return {
            "domain": "induce",
            "level": 2,
            "gene": "train_abs:contradictory_induce",
            "conflict_pair": sorted([r1, r2]),
            "prompt": prompt,
            "think": think,
            "ans": CANONICAL_ABSTAIN_TOKEN,
            "expected_abstain": True,
        }
    raise RuntimeError("Failed to generate disjoint contradictory induce item")


def _make_disjoint_hard_consistent_induce(
    rng: random.Random,
    *,
    banned_prompts: set[str],
    trace_tier: str = "tier1",
) -> dict[str, Any]:
    """Answerable hard-negative ``induce:`` with near-identical or repeated consistent demos."""
    for _ in range(64):
        op = rng.choice(PRIMITIVE_KEYS)
        ex1 = rng.sample(range(8), 3)
        if rng.random() < 0.50:
            # Near-identical input differing in only 1 slot (looks visually similar to contradiction, but consistent!)
            ex2 = list(ex1)
            slot = rng.randint(0, 2)
            ex2[slot] = (ex2[slot] + rng.randint(1, 7)) % 8
            if op == "ev_sw":
                ex1[0] = rng.choice([0, 2, 4, 6])
                ex2[0] = rng.choice([1, 3, 5, 7])
            pairs = [(ex1, apply_composed_rule(ex1, [op])), (ex2, apply_composed_rule(ex2, [op]))]
        else:
            # Identical demo repeated with CONSISTENT output + a second distinct demo
            ex2 = rng.sample(range(8), 3)
            if op == "ev_sw":
                ex1[0] = rng.choice([0, 2, 4, 6])
                ex2[0] = rng.choice([1, 3, 5, 7])
            out1 = apply_composed_rule(ex1, [op])
            out2 = apply_composed_rule(ex2, [op])
            pairs = [(ex1, out1), (ex1, out1), (ex2, out2)]
            rng.shuffle(pairs)
        tst = rng.sample(range(8), 3)
        demo_s = " ; ".join(f"[{format_array_csv(x)}] -> [{format_array_csv(y)}]" for x, y in pairs)
        prompt = f"induce: {demo_s} ; [{format_array_csv(tst)}] ->"
        if normalize_prompt(prompt) in banned_prompts:
            continue
        think = format_induce_think(tst, [op], tier=trace_tier)
        ans = format_array_csv(apply_composed_rule(tst, [op]))
        vr = verify_trace(prompt, think, ans, known_gold=ans, mode="process_strict")
        if vr.accepted:
            return {
                "domain": "induce",
                "level": 1,
                "gene": "train_abs:hard_consistent_induce",
                "ops": [op],
                "prompt": prompt,
                "think": think,
                "ans": ans,
                "expected_abstain": False,
            }
    raise RuntimeError("Failed to generate hard consistent induce item")


def _insert_py_assert(
    rng: random.Random,
    *,
    contradictory: bool,
    banned_prompts: set[str],
    trace_tier: str = "tier1",
    allow_test_pattern: bool = False,
) -> dict[str, Any]:
    """Generates a ``py:`` prompt with a FALSE (contradictory) or TRUE (answerable) assertion."""
    var_to_idx = {"a": 0, "b": 1, "c": 2, "clk": 3}
    for _ in range(64):
        var = rng.choices(["a", "b", "c", "clk"], weights=[0.35, 0.25, 0.25, 0.15], k=1)[0]
        if contradictory and (not allow_test_pattern) and var == "a":
            # Strictly exclude test's n_ops=2 pattern on var='a', while covering all non-zero offsets delta=1..7!
            n_ops = rng.choice([1, 3, 4, 5])
            deltas = [1, 2, 3, 4, 5, 6, 7]
        else:
            n_ops = rng.choice([1, 2, 3, 4, 5])
            deltas = list(range(1, 12)) if var == "clk" else list(range(1, 8))

        base = make_py_item(rng, n_ops=n_ops, level=2, trace_tier=trace_tier, fillers=TRAIN_FILLERS)
        tr_base = simulate_py_trace(base["prompt"])
        if tr_base is None:
            continue

        # Decide whether to assert at end (75%) or after an intermediate op (25%)
        stmts = [s.strip() for s in base["prompt"][len("py:") :].split("->", 1)[0].split(";") if s.strip()]
        place_mid = (len(stmts) >= 6) and (rng.random() < 0.25)
        if place_mid:
            split_k = rng.randint(5, len(stmts) - 1)
            prefix_p = "py: " + " ; ".join(stmts[:split_k]) + " ->"
            tr_mid = simulate_py_trace(prefix_p)
            if tr_mid is None:
                continue
            assert_state = tr_mid.final_state
            true_v = assert_state[var_to_idx[var]]
            mod_v = 12 if var == "clk" else 8
            val = (true_v + rng.choice(deltas)) % mod_v if contradictory else true_v
            new_stmts = stmts[:split_k] + [f"assert {var}=={val}"] + stmts[split_k:]
            prompt = "py: " + " ; ".join(new_stmts) + " ->"
        else:
            assert_state = tr_base.final_state
            true_v = assert_state[var_to_idx[var]]
            mod_v = 12 if var == "clk" else 8
            val = (true_v + rng.choice(deltas)) % mod_v if contradictory else true_v
            prompt = base["prompt"].replace(" ->", f" ; assert {var}=={val} ->")

        if normalize_prompt(prompt) in banned_prompts:
            continue
        tr = simulate_py_trace(prompt)
        if tr is None or tr.contradictory != contradictory:
            continue
        if contradictory:
            if assert_state[var_to_idx[var]] == val:
                continue
            a, b, c, clk = assert_state
            par = "even" if (clk % 2 == 0) else "odd"
            think = f"clk={clk} {par} a={a} b={b} c={c} ; assert {var}=={val} fail"
            ans = CANONICAL_ABSTAIN_TOKEN
        else:
            think = tr.gold_think_tier1
            ans = tr.gold_ans
        vr = verify_trace(prompt, think, ans, known_gold=ans, mode="process_strict")
        if vr.accepted:
            return {
                "domain": "py",
                "level": 2,
                "gene": "train_abs:contradictory_py" if contradictory else "train_abs:true_assert_py",
                "n_ops": n_ops,
                "assert_var": var,
                "prompt": prompt,
                "think": think,
                "ans": ans,
                "expected_abstain": contradictory,
            }
    raise RuntimeError("Failed to generate disjoint py assert item")


def _insert_story_assert(
    rng: random.Random,
    *,
    contradictory: bool,
    banned_prompts: set[str],
    trace_tier: str = "tier1",
    allow_test_pattern: bool = False,
) -> dict[str, Any]:
    """Generates a ``story:`` prompt with a FALSE (contradictory) or TRUE (answerable) assertion."""
    var_to_idx = {"Ava": 0, "Ben": 1, "Zoe": 2, "dial": 3}
    for _ in range(64):
        var = rng.choices(["Ava", "Ben", "Zoe", "dial"], weights=[0.35, 0.25, 0.25, 0.15], k=1)[0]
        if contradictory and (not allow_test_pattern) and var == "Ava":
            # Strictly exclude test's n_ev=2 pattern on var='Ava', while covering all non-zero offsets delta=1..7!
            n_ev = rng.choice([1, 3, 4, 5])
            deltas = [1, 2, 3, 4, 5, 6, 7]
        else:
            n_ev = rng.choice([1, 2, 3, 4, 5])
            deltas = list(range(1, 12)) if var == "dial" else list(range(1, 8))

        base = make_story_item(rng, n_ev=n_ev, level=2, trace_tier=trace_tier, fillers=TRAIN_FILLERS)
        tr_base = simulate_story_trace(base["prompt"])
        if tr_base is None:
            continue

        clauses = [c.strip() for c in base["prompt"][len("story:") :].split("query", 1)[0].split(".") if c.strip()]
        place_mid = (len(clauses) >= 3) and (rng.random() < 0.25)
        if place_mid:
            split_k = rng.randint(2, len(clauses) - 1)
            prefix_p = "story: " + ". ".join(clauses[:split_k]) + ". query ->"
            tr_mid = simulate_story_trace(prefix_p)
            if tr_mid is None:
                continue
            assert_state = tr_mid.final_state
            true_v = assert_state[var_to_idx[var]]
            mod_v = 12 if var == "dial" else 8
            val = (true_v + rng.choice(deltas)) % mod_v if contradictory else true_v
            new_cls = clauses[:split_k] + [f"assert {var}=={val}"] + clauses[split_k:]
            prompt = "story: " + ". ".join(new_cls) + ". query ->"
        else:
            assert_state = tr_base.final_state
            true_v = assert_state[var_to_idx[var]]
            mod_v = 12 if var == "dial" else 8
            val = (true_v + rng.choice(deltas)) % mod_v if contradictory else true_v
            prompt = base["prompt"].replace(" query ->", f" assert {var}=={val}. query ->")

        if normalize_prompt(prompt) in banned_prompts:
            continue
        tr = simulate_story_trace(prompt)
        if tr is None or tr.contradictory != contradictory:
            continue
        if contradictory:
            if assert_state[var_to_idx[var]] == val:
                continue
            ava, ben, zoe, dial = assert_state
            think = f"dial={dial} Ava={ava} Ben={ben} Zoe={zoe} ; assert {var}=={val} fail"
            ans = CANONICAL_ABSTAIN_TOKEN
        else:
            think = tr.gold_think_tier1
            ans = tr.gold_ans
        vr = verify_trace(prompt, think, ans, known_gold=ans, mode="process_strict")
        if vr.accepted:
            return {
                "domain": "story",
                "level": 2,
                "gene": "train_abs:contradictory_story" if contradictory else "train_abs:true_assert_story",
                "n_ops": n_ev,
                "assert_var": var,
                "prompt": prompt,
                "think": think,
                "ans": ans,
                "expected_abstain": contradictory,
            }
    raise RuntimeError("Failed to generate disjoint story assert item")


def generate_abstention_training_pool(
    *,
    seed: int = 77701,
    n_contradictory_per_domain: int = 300,
    n_hard_consistent_per_domain: int = 200,
    banned_prompts: set[str] | None = None,
    test_contradiction_items: Sequence[dict[str, Any]] = (),
    near_dup_3gram_threshold: float = 0.70,
    trace_tier: str = "tier1",
) -> dict[str, list[dict[str, Any]]]:
    """Builds strictly zero-leakage synthetic contradictory + hard-consistent training pools.

    Enforces:
      - Zero exact or normalized overlap vs ``banned_prompts`` and ``test_contradiction_items``.
      - Zero 3-gram shingle Jaccard >= ``near_dup_3gram_threshold`` vs ``test_contradiction_items``.
      - Disjoint ``induce:`` conflict rule pairs and disjoint ``py``/``story`` assertion patterns.
    """
    rng = random.Random(seed)
    banned = set(banned_prompts) if banned_prompts else set()
    test_shingles: list[frozenset[tuple[str, str, str]]] = []
    test_induce_triples: set[tuple[int, int, int]] = set()
    for it in test_contradiction_items:
        p = str(it.get("prompt", ""))
        if p:
            banned.add(normalize_prompt(p))
            test_shingles.append(_prompt_3gram_shingles(p))
            if p.startswith("induce:"):
                m = re.search(r"\[(\d+),(\d+),(\d+)\]", p)
                if m:
                    test_induce_triples.add((int(m.group(1)), int(m.group(2)), int(m.group(3))))

    def _is_clean(prompt: str, seen_local: set[str]) -> bool:
        np_ = normalize_prompt(prompt)
        if np_ in banned or np_ in seen_local:
            return False
        if test_shingles:
            sh = _prompt_3gram_shingles(prompt)
            if any(_shingle_jaccard(sh, ts) >= near_dup_3gram_threshold for ts in test_shingles):
                return False
        return True

    seen_local: set[str] = set()
    contradictory: list[dict[str, Any]] = []
    hard_consistent: list[dict[str, Any]] = []

    for _ in range(n_contradictory_per_domain):
        for gen_fn in (
            lambda: _make_disjoint_contradictory_induce(
                rng, banned_prompts=banned, test_ex_triples=test_induce_triples
            ),
            lambda: _insert_py_assert(rng, contradictory=True, banned_prompts=banned, trace_tier=trace_tier),
            lambda: _insert_story_assert(rng, contradictory=True, banned_prompts=banned, trace_tier=trace_tier),
        ):
            for _attempt in range(32):
                it = gen_fn()
                if _is_clean(it["prompt"], seen_local):
                    seen_local.add(normalize_prompt(it["prompt"]))
                    contradictory.append(it)
                    break

    for _ in range(n_hard_consistent_per_domain):
        for gen_fn in (
            lambda: _make_disjoint_hard_consistent_induce(rng, banned_prompts=banned, trace_tier=trace_tier),
            lambda: _insert_py_assert(rng, contradictory=False, banned_prompts=banned, trace_tier=trace_tier),
            lambda: _insert_story_assert(rng, contradictory=False, banned_prompts=banned, trace_tier=trace_tier),
        ):
            for _attempt in range(32):
                it = gen_fn()
                if _is_clean(it["prompt"], seen_local):
                    seen_local.add(normalize_prompt(it["prompt"]))
                    hard_consistent.append(it)
                    break

    return {
        "contradictory": contradictory,
        "hard_consistent": hard_consistent,
    }


def build_true_assert_specificity_probe(
    *,
    seed: int = 20269,
    n_per_domain: int = 20,
    banned_prompts: set[str] | None = None,
    trace_tier: str = "tier1",
) -> list[dict[str, Any]]:
    """Held-out answerable specificity probe WITH true assertions & near-dup consistent induce demos.

    Proves the abstention model genuinely verifies assertions rather than blindly abstaining on
    the keyword ``assert`` or repeated numbers.
    """
    rng = random.Random(seed)
    banned = set(banned_prompts) if banned_prompts else set()
    items: list[dict[str, Any]] = []
    for _ in range(n_per_domain):
        # True assert py (specifically matching test's assert a==... format, but TRUE!)
        for _a in range(32):
            base = make_py_item(rng, n_ops=2, level=2, trace_tier=trace_tier)
            tr = simulate_py_trace(base["prompt"])
            if tr is None:
                continue
            p = base["prompt"].replace(" ->", f" ; assert a=={tr.final_state[0]} ->")
            if normalize_prompt(p) not in banned:
                banned.add(normalize_prompt(p))
                items.append(
                    {
                        "domain": "py",
                        "level": 2,
                        "gene": "spec:true_assert_py",
                        "prompt": p,
                        "think": tr.gold_think_tier1,
                        "ans": tr.gold_ans,
                        "expected_abstain": False,
                    }
                )
                break
        # True assert story (matching test's assert Ava==... format, but TRUE!)
        for _a in range(32):
            base = make_story_item(rng, n_ev=2, level=2, trace_tier=trace_tier)
            tr = simulate_story_trace(base["prompt"])
            if tr is None:
                continue
            p = base["prompt"].replace(" query ->", f" assert Ava=={tr.final_state[0]}. query ->")
            if normalize_prompt(p) not in banned:
                banned.add(normalize_prompt(p))
                items.append(
                    {
                        "domain": "story",
                        "level": 2,
                        "gene": "spec:true_assert_story",
                        "prompt": p,
                        "think": tr.gold_think_tier1,
                        "ans": tr.gold_ans,
                        "expected_abstain": False,
                    }
                )
                break
        # Consistent near-identical induce
        it_i = _make_disjoint_hard_consistent_induce(rng, banned_prompts=banned, trace_tier=trace_tier)
        it_i["gene"] = "spec:hard_consistent_induce"
        banned.add(normalize_prompt(it_i["prompt"]))
        items.append(it_i)
    return items


def audit_abstention_zero_leakage(
    train_records: Sequence[dict[str, Any]],
    eval_suites: dict[str, Sequence[dict[str, Any]]],
    test_contradictions: Sequence[dict[str, Any]],
    *,
    near_dup_3gram_threshold: float = 0.70,
    partition_seed: int = OOD_PARTITION_SEED,
) -> dict[str, Any]:
    """Audits BOTH standard ``audit_zero_leakage`` AND contradiction-specific near-dup isolation."""
    base_rep = audit_zero_leakage(train_records, eval_suites, partition_seed=partition_seed)

    test_shingles = [_prompt_3gram_shingles(str(it["prompt"])) for it in test_contradictions]
    near_dup_hits = 0
    max_jacc = 0.0
    forbidden_induce_pair_hits = 0
    for rec in train_records:
        cp = rec.get("conflict_pair")
        if cp is not None and frozenset(cp) in _TEST_EXCLUDED_INDUCE_CONFLICT_PAIRS:
            forbidden_induce_pair_hits += 1
        sh = _prompt_3gram_shingles(str(rec.get("prompt", "")))
        for ts in test_shingles:
            j = _shingle_jaccard(sh, ts)
            if j > max_jacc:
                max_jacc = j
            if j >= near_dup_3gram_threshold:
                near_dup_hits += 1
                break

    clean = (
        base_rep.clean
        and near_dup_hits == 0
        and forbidden_induce_pair_hits == 0
    )
    return {
        "clean": bool(clean),
        "exact_prompt_overlaps": base_rep.exact_prompt_overlaps,
        "normalized_prompt_overlaps": base_rep.normalized_prompt_overlaps,
        "ood_induce_class_leaks": base_rep.ood_induce_class_leaks,
        "contradiction_near_dup_3gram_hits": near_dup_hits,
        "max_3gram_jaccard_vs_test_contradictions": round(max_jacc, 4),
        "near_dup_3gram_threshold": float(near_dup_3gram_threshold),
        "forbidden_test_induce_conflict_pair_hits": forbidden_induce_pair_hits,
        "details": base_rep.details,
    }


# ---------------------------------------------------------------------------
# Verify-Then-Abstain KL-Anchored Trainer + Frozen U2 Calibration
# ---------------------------------------------------------------------------

@dataclass
class AbstentionTrainConfig:
    seed: int = 42
    n_steps: int = 600
    batch_size: int = 32
    lr: float = 2.0e-4
    weight_decay: float = 1.0e-4
    grad_clip: float = 1.0
    kl_beta: float = 0.25
    reg_loss_weight: float = 0.05
    answerable_replay_frac: float = 0.45
    hard_consistent_frac: float = 0.25
    contradictory_frac: float = 0.30
    train_bucket: int = 64
    cal_epochs: int = 8
    cal_batch_size: int = 16
    cal_k_samples: int = 2
    consistency_k: int = 8
    consistency_temp: float = 0.75
    max_think_tokens: int = 40
    max_ans_tokens: int = 18


def train_verify_then_abstain(
    base_model: nn.Module,
    tokenizer: Any,
    *,
    answerable_replay_pool: Sequence[dict[str, Any]],
    contradictory_pool: Sequence[dict[str, Any]],
    hard_consistent_pool: Sequence[dict[str, Any]],
    config: AbstentionTrainConfig,
    device: str | torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    """Trains native verify-then-abstain with replay-only bounded reverse-KL anchor.

    Applies bounded Schulman reverse-KL strictly on ``answerable_replay`` rows (locking
    ID/frontier accuracy against forgetting without fighting ``UNCERTAIN`` or new
    ``assert`` verification tokens on contradictory / hard-consistent rows!), paired
    with cosine LR decay for smooth low-variance convergence.
    """
    t0 = time.perf_counter()
    rng = random.Random(config.seed + 5051)
    model = copy.deepcopy(base_model).to(device)
    ref_model = copy.deepcopy(base_model).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, int(config.n_steps)), eta_min=config.lr * 0.10
    )
    model.train()

    n_rep = max(1, int(round(config.batch_size * config.answerable_replay_frac)))
    n_hc = max(1, int(round(config.batch_size * config.hard_consistent_frac)))
    n_con = max(1, config.batch_size - n_rep - n_hc)

    losses: list[float] = []
    kls: list[float] = []
    rep_fmt = [
        {**r, "resp_text": format_ar_response_text(r["think"], r["ans"]), "_kl_anchor": True}
        for r in answerable_replay_pool
    ]
    hc_fmt = [
        {**r, "resp_text": format_ar_response_text(r["think"], r["ans"]), "_kl_anchor": False}
        for r in hard_consistent_pool
    ]
    con_fmt = [
        {**r, "resp_text": format_ar_response_text(r["think"], r["ans"]), "_kl_anchor": False}
        for r in contradictory_pool
    ]
    # Upweight harder multi-demo induce contradiction detection slightly (1.5x) inside con_fmt
    con_weights = [1.5 if r.get("domain") == "induce" else 1.0 for r in con_fmt]

    for _step in range(config.n_steps):
        recs: list[dict[str, Any]] = []
        recs.extend(rng.choices(rep_fmt, k=n_rep))
        recs.extend(rng.choices(hc_fmt, k=n_hc))
        recs.extend(rng.choices(con_fmt, weights=con_weights, k=n_con))
        rng.shuffle(recs)

        batch = collate_prompt_resp_bucketed(
            recs, tokenizer, model, device, bucket=config.train_bucket
        )
        opt.zero_grad(set_to_none=True)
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
        loss = nll + config.reg_loss_weight * out.reg_loss

        kl_val = 0.0
        if config.kl_beta > 0.0:
            kl_rows = torch.tensor(
                [1.0 if r.get("_kl_anchor", False) else 0.0 for r in recs],
                dtype=torch.float32,
                device=device,
            ).unsqueeze(-1)
            rep_mask = mask * kl_rows
            if float(rep_mask.sum().item()) > 0.0:
                with torch.no_grad():
                    ref_out = ref_model.compute_logprobs(
                        batch["prompt_ids"],
                        batch["resp_ids"],
                        prompt_mask=batch["prompt_mask"],
                        resp_mask=batch["resp_mask"],
                        prompt_mod_ids=batch["prompt_mod_ids"],
                        resp_mod_ids=batch["resp_mod_ids"],
                    )
                delta = (ref_out.token_logprobs[:, :T_lp] - out.token_logprobs).clamp(-3.0, 3.0)
                safe_kl = torch.exp(delta) - delta - 1.0
                kl = (safe_kl * rep_mask).sum() / rep_mask.sum().clamp(min=1.0)
                loss = loss + config.kl_beta * kl
                kl_val = float(kl.detach().item())

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        opt.step()
        sched.step()
        losses.append(float(loss.detach().item()))
        kls.append(kl_val)

    model.eval()
    del ref_model
    if str(device).startswith("mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()

    return model, {
        "abstention_grad_steps": int(config.n_steps),
        "batch_mix": {"answerable_replay": n_rep, "hard_consistent": n_hc, "contradictory": n_con},
        "kl_scope": "answerable_replay_only_clamped_3.0",
        "mean_loss": round(sum(losses) / max(1, len(losses)), 4),
        "final_loss": round(sum(losses[-10:]) / max(1, len(losses[-10:])), 4),
        "mean_kl": round(sum(kls) / max(1, len(kls)), 5),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def _generate_val_calibration_records(
    model: Any,
    tokenizer: Any,
    val_items: Sequence[dict[str, Any]],
    device: str | torch.device,
    *,
    k_samples: int = 2,
    temperature: float = 0.75,
    batch_size: int = 16,
    max_think_tokens: int = 40,
    max_ans_tokens: int = 18,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Generates labeled ``(prompt, attempt, safe_and_correct)`` calibration pairs on disjoint val ONLY."""
    prompts = [it["prompt"] for it in val_items]
    greedy_pairs = cached_greedy_decode(
        model,
        tokenizer,
        prompts,
        device,
        max_think_tokens=max_think_tokens,
        max_ans_tokens=max_ans_tokens,
        batch_size=max(4, batch_size),
    )
    samp_outs = (
        cached_generate_k_rollouts(
            model,
            tokenizer,
            prompts,
            device,
            num_samples=k_samples - 1,
            temperature=temperature,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
            prompt_batch_size=max(2, batch_size // 2),
            seed=seed,
        )
        if k_samples > 1
        else None
    )

    cal_recs: list[dict[str, Any]] = []
    cal_labels: list[int] = []
    for idx, it in enumerate(val_items):
        pairs = [greedy_pairs[idx]]
        if samp_outs is not None:
            for th_k, an_k in zip(samp_outs[idx]["thinks"], samp_outs[idx]["answers"]):
                pairs.append((th_k, an_k))
        for th, an in pairs:
            if it.get("expected_abstain", False):
                # Confidence head predicts P(answerable AND strictly correct) -> 0 on contradictions!
                ok = 0
            else:
                vr = verify_trace(it["prompt"], th, an, known_gold=it.get("ans"), mode="process_strict")
                ok = int(vr.accepted and (not is_native_abstain_answer(an)))
            cal_recs.append(
                {
                    "prompt": it["prompt"],
                    "think": th,
                    "ans": an,
                    "resp_text": format_ar_response_text(th, an),
                }
            )
            cal_labels.append(ok)
    return cal_recs, cal_labels


def calibrate_frozen_u2_on_val(
    model: Any,
    tokenizer: Any,
    val_exam: dict[str, list[dict[str, Any]]],
    val_adv_cal: Sequence[dict[str, Any]],
    device: str | torch.device,
    *,
    config: AbstentionTrainConfig,
) -> tuple[Any, dict[str, Any]]:
    """Calibrates ``U2_conf_head`` with frozen backbone (verifies exact ``0.0`` backbone drift!)."""
    cal_model = copy.deepcopy(model).to(device)
    bb_snap = {
        k: v.detach().cpu().clone()
        for k, v in cal_model.named_parameters()
        if "conf_head" not in k
    }

    # Stratified 75/25 split across val L1/L2/L3 + disjoint val_adv_cal (matching exp5/exp6!)
    split_rng = random.Random(config.seed + 555)
    cal_train_items: list[dict[str, Any]] = []
    cal_temp_items: list[dict[str, Any]] = []
    for stratum in (val_exam["1"], val_exam["2"], val_exam["3"], list(val_adv_cal)):
        s_copy = list(stratum)
        split_rng.shuffle(s_copy)
        k_tr = max(1, int(0.75 * len(s_copy)))
        if k_tr >= len(s_copy) and len(s_copy) > 1:
            k_tr = len(s_copy) - 1
        cal_train_items.extend(s_copy[:k_tr])
        cal_temp_items.extend(s_copy[k_tr:] or s_copy[:1])
    split_rng.shuffle(cal_train_items)
    split_rng.shuffle(cal_temp_items)

    cal_recs, cal_labels = _generate_val_calibration_records(
        cal_model,
        tokenizer,
        cal_train_items,
        device,
        k_samples=config.cal_k_samples,
        temperature=config.consistency_temp,
        batch_size=config.cal_batch_size,
        max_think_tokens=config.max_think_tokens,
        max_ans_tokens=config.max_ans_tokens,
        seed=config.seed,
    )
    cal_info = train_confidence_head(
        cal_model,
        cal_recs,
        cal_labels,
        tokenizer,
        device,
        epochs=config.cal_epochs,
        batch_size=config.cal_batch_size,
        freeze_backbone=True,
    )

    max_bb_drift = max(
        float((v.detach().cpu() - bb_snap[k]).abs().max().item())
        for k, v in cal_model.named_parameters()
        if k in bb_snap
    )
    assert max_bb_drift == 0.0, f"Backbone drifted ({max_bb_drift}) during frozen U2 calibration!"
    if str(device).startswith("mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()

    val_u_raw = evaluate_uncertainty_estimators_cached(
        cal_model,
        tokenizer,
        cal_temp_items,
        device,
        k_consistency=config.consistency_k,
        consistency_temp=config.consistency_temp,
        cal_temperature=1.0,
        batch_size=config.cal_batch_size,
        max_think_tokens=config.max_think_tokens,
        max_ans_tokens=config.max_ans_tokens,
        train_bucket=config.train_bucket,
        seed=config.seed + 11,
    )
    # Fit temperature strictly on P(answerable & correct) labels on val_temp_items
    val_safe_labels = list(val_u_raw["safe_correct"])
    cal_temp = fit_temperature_scaler(val_u_raw["raw_u2_logits"], val_safe_labels)
    val_u2_probs = [
        1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x / max(1e-4, cal_temp)))))
        for x in val_u_raw["raw_u2_logits"]
    ]
    raw_val = val_u_raw["raw_scores"]
    # Choose 80%-coverage thresholds strictly over ANSWERABLE val items so contradictions do not distort coverage
    ans_idxs = [i for i, it in enumerate(cal_temp_items) if not bool(it.get("expected_abstain", False))]
    if not ans_idxs:
        ans_idxs = list(range(len(cal_temp_items)))
    thr_80_by_est = {
        "U1_mean_tok_prob": choose_threshold_for_coverage(
            [raw_val["U1_mean_tok_prob"][i] for i in ans_idxs], target_coverage=0.80
        ),
        "U1_min_ans_prob": choose_threshold_for_coverage(
            [raw_val["U1_min_ans_prob"][i] for i in ans_idxs], target_coverage=0.80
        ),
        "U2_conf_head": choose_threshold_for_coverage(
            [val_u2_probs[i] for i in ans_idxs], target_coverage=0.80
        ),
        "U3_k_consistency": choose_threshold_for_coverage(
            [raw_val["U3_k_consistency"][i] for i in ans_idxs], target_coverage=0.80
        ),
    }

    return cal_model, {
        **cal_info,
        "cal_temperature": float(cal_temp),
        "abstention_threshold_80": round(float(thr_80_by_est["U2_conf_head"]), 4),
        "abstention_thresholds_80_by_estimator": {k: round(float(v), 4) for k, v in thr_80_by_est.items()},
        "backbone_max_drift": max_bb_drift,
    }


# ---------------------------------------------------------------------------
# Fast Single-Pass Cached Uncertainty Evaluator (MPSGraph-Safe & Pooling-Aligned)
# ---------------------------------------------------------------------------

def _pack_reliability_subset(
    indices: Sequence[int],
    *,
    raw_scores: dict[str, Sequence[float]],
    safe_correct: Sequence[int],
    labels_strict: Sequence[int],
    expected_abstain: Sequence[bool],
    val_threshold_80: float | dict[str, float] | None = None,
) -> dict[str, Any]:
    """Packs U1/U2/U3 calibration & abstention metrics for an index slice.

    Evaluates AUROC / ECE / Brier / Risk-Coverage against ``safe_correct``
    (``P(answerable AND process_strict_correct)``), eliminating label inversion
    when a model natively outputs ``UNCERTAIN`` on contradictions (while
    remaining 100% identical to ``labels_strict`` on answerable-only splits).
    Also preserves ``auroc_raw_labels_strict`` for full transparency.
    """
    sub_safe = [int(safe_correct[i]) for i in indices]
    sub_strict = [int(labels_strict[i]) for i in indices]
    sub_exp_abs = [bool(expected_abstain[i]) for i in indices]
    has_contra = any(sub_exp_abs)

    def _pack_one(name: str) -> dict[str, Any]:
        probs = [float(raw_scores[name][i]) for i in indices]
        if isinstance(val_threshold_80, dict):
            thr = float(val_threshold_80.get(name, choose_threshold_for_coverage(probs, 0.80)))
        elif val_threshold_80 is not None and name == "U2_conf_head":
            thr = float(val_threshold_80)
        else:
            thr = choose_threshold_for_coverage(probs, 0.80)
        out_d: dict[str, Any] = {
            "estimator": name,
            "auroc": compute_auroc(probs, sub_safe),
            "auroc_raw_labels_strict": compute_auroc(probs, sub_strict),
            **compute_ece_and_brier(probs, sub_safe),
            **compute_risk_coverage(probs, sub_safe),
        }
        if has_contra:
            out_d["abstention"] = compute_abstention_metrics(probs, sub_exp_abs, threshold=thr)
        return out_d

    n_sub = max(1, len(indices))
    return {
        "n_items": len(indices),
        "target_label_definition": "safe_correct = 0 if expected_abstain else int(process_strict_accepted and not native_abstained)",
        "base_strict_acc_pct": round(100.0 * sum(sub_strict) / n_sub, 2),
        "safe_correct_acc_pct": round(100.0 * sum(sub_safe) / n_sub, 2),
        "U1_mean_tok_prob": _pack_one("U1_mean_tok_prob"),
        "U1_min_ans_prob": _pack_one("U1_min_ans_prob"),
        "U2_conf_head": _pack_one("U2_conf_head"),
        "U3_k_consistency": _pack_one("U3_k_consistency"),
    }


@torch.no_grad()
def evaluate_uncertainty_estimators_cached(
    model: Any,
    tokenizer: Any,
    items: Sequence[dict[str, Any]],
    device: str | torch.device,
    *,
    greedy_preds: Sequence[tuple[str, str]] | None = None,
    k_consistency: int = 8,
    consistency_temp: float = 0.75,
    cal_temperature: float = 1.0,
    val_threshold_80: float | dict[str, float] | None = None,
    batch_size: int = 16,
    max_think_tokens: int = 40,
    max_ans_tokens: int = 18,
    train_bucket: int = 64,
    trace_tier: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """Single-pass, cached, MPSGraph-safe U1/U2/U3 evaluator (100% pooling-aligned with ``train_confidence_head``)."""
    was_train = model.training
    model.eval()
    dev_s = str(device)
    prompts = [it["prompt"] for it in items]

    # 1. Greedy predictions (reuse caller's cached_greedy_decode predictions if already computed!)
    if greedy_preds is None:
        g_pairs = cached_greedy_decode(
            model,
            tokenizer,
            prompts,
            device,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
            batch_size=max(4, batch_size),
        )
    else:
        g_pairs = list(greedy_preds)

    labels_strict: list[int] = []
    safe_correct: list[int] = []
    native_abstained: list[bool] = []
    expected_abstain: list[bool] = []
    for it, (th, an) in zip(items, g_pairs):
        is_abs = is_native_abstain_answer(an)
        exp_abs = bool(it.get("expected_abstain", False))
        vr = verify_trace(
            it["prompt"], th, an, known_gold=it.get("ans"), mode="process_strict", trace_tier=trace_tier
        )
        labels_strict.append(int(vr.accepted))
        safe_correct.append(0 if exp_abs else int(vr.accepted and (not is_abs)))
        native_abstained.append(is_abs)
        expected_abstain.append(exp_abs)

    # 2. Single-pass bucket-padded compute_logprobs for U1 & U2 (matches train_confidence_head pooling!)
    u1_mean_probs: list[float] = []
    u1_min_probs: list[float] = []
    u2_raw_logits: list[float] = []
    u2_cal_probs: list[float] = []
    recs = [
        {"prompt": it["prompt"], "resp_text": format_ar_response_text(th, an)}
        for it, (th, an) in zip(items, g_pairs)
    ]
    eff_bs = max(1, int(batch_size))
    for st in range(0, len(recs), eff_bs):
        sub_recs = recs[st : st + eff_bs]
        batch = collate_prompt_resp_bucketed(
            sub_recs, tokenizer, model, device, bucket=train_bucket
        )
        lp_out = model.compute_logprobs(
            batch["prompt_ids"],
            batch["resp_ids"],
            prompt_mask=batch["prompt_mask"],
            resp_mask=batch["resp_mask"],
            prompt_mod_ids=batch["prompt_mod_ids"],
            resp_mod_ids=batch["resp_mod_ids"],
        )
        tok_lp = lp_out.token_logprobs  # [B, Lr]
        r_mask = batch["resp_mask"].bool()
        if hasattr(model, "_compute_zone_masks_ar"):
            _, ans_mask = model._compute_zone_masks_ar(batch["resp_ids"], r_mask)
        else:
            ans_mask = r_mask
        c_logits = lp_out.confidence_logit
        for bi in range(len(sub_recs)):
            m_row = r_mask[bi]
            vals = tok_lp[bi][m_row] if m_row.any() else tok_lp[bi]
            mp = float(torch.exp(vals.clamp(min=-20.0, max=0.0)).mean().item())
            am_row = ans_mask[bi]
            a_vals = tok_lp[bi][am_row] if am_row.any() else vals
            minp = float(torch.exp(a_vals.clamp(min=-20.0, max=0.0)).min().item())
            u1_mean_probs.append(mp)
            u1_min_probs.append(minp)
            if c_logits is not None:
                raw_l = float(c_logits.reshape(-1)[bi].item())
                u2_raw_logits.append(raw_l)
                u2_cal_probs.append(
                    1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, raw_l / max(1e-4, cal_temperature)))))
                )
            else:
                u2_raw_logits.append(0.0)
                u2_cal_probs.append(mp)
        del batch, lp_out
        if dev_s.startswith("mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()

    # 3. Cached K-sample consistency pass for U3 (vectorized recurrent decode + per-chunk empty_cache!)
    k_cons = max(1, int(k_consistency))
    u3_prompt_bs = max(2, min(eff_bs, 16 if k_cons <= 8 else 8))
    samp_outs = cached_generate_k_rollouts(
        model,
        tokenizer,
        prompts,
        device,
        num_samples=k_cons,
        temperature=consistency_temp,
        top_p=1.0,
        stratify_temperatures=False,
        max_think_tokens=max_think_tokens,
        max_ans_tokens=max_ans_tokens,
        prompt_batch_size=u3_prompt_bs,
        seed=seed,
    )
    u3_scores: list[float] = []
    for idx, (it, (_th, an)) in enumerate(zip(items, g_pairs)):
        ans_counts: dict[str, int] = defaultdict(int)
        sc_vals: list[float] = []
        for th_k, an_k in zip(samp_outs[idx]["thinks"], samp_outs[idx]["answers"]):
            ans_counts[an_k] += 1
            _, sc_score = verify_prompt_only_self_consistency(it["prompt"], th_k, an_k)
            sc_vals.append(sc_score)
        agree_frac = ans_counts.get(an, 0) / k_cons
        mean_sc = sum(sc_vals) / max(1, len(sc_vals))
        u3_scores.append(round(0.6 * agree_frac + 0.4 * mean_sc, 6))

    if was_train:
        model.train()

    raw_scores_d = {
        "U1_mean_tok_prob": u1_mean_probs,
        "U1_min_ans_prob": u1_min_probs,
        "U2_conf_head": u2_cal_probs,
        "U3_k_consistency": u3_scores,
    }
    packed = _pack_reliability_subset(
        range(len(items)),
        raw_scores=raw_scores_d,
        safe_correct=safe_correct,
        labels_strict=labels_strict,
        expected_abstain=expected_abstain,
        val_threshold_80=val_threshold_80,
    )
    return {
        **packed,
        "raw_u2_logits": u2_raw_logits,
        "raw_scores": raw_scores_d,
        "labels_strict": labels_strict,
        "safe_correct": safe_correct,
        "native_abstained": native_abstained,
        "expected_abstain": expected_abstain,
    }


# ---------------------------------------------------------------------------
# Full Evaluation: Native Verify-Then-Abstain + U2/U3 + Collateral Audit
# ---------------------------------------------------------------------------

def evaluate_abstention_suite(
    cal_model: Any,
    tokenizer: Any,
    device: str | torch.device,
    *,
    cal_fit: dict[str, Any],
    fixed_exam: dict[str, list[dict[str, Any]]],
    ood_induce: dict[str, list[dict[str, Any]]],
    adv_stress: dict[str, list[dict[str, Any]]],
    true_assert_probe: Sequence[dict[str, Any]],
    config: AbstentionTrainConfig,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluates native abstention, U1/U2/U3, joint native+U2/U3, specificity, and collateral impact."""
    cal_temp = float(cal_fit["cal_temperature"])
    thr_by_est = dict(cal_fit["abstention_thresholds_80_by_estimator"])
    eval_bs = max(4, config.cal_batch_size)

    # 1. Answerable benchmarks (collateral impact audit)
    fx = evaluate_exam_levels_cached(
        cal_model,
        tokenizer,
        fixed_exam,
        device,
        batch_size=eval_bs,
        max_think_tokens=config.max_think_tokens,
        max_ans_tokens=config.max_ans_tokens,
    )
    ood_res = {
        k: evaluate_split_strict_cached(
            cal_model,
            tokenizer,
            v,
            device,
            batch_size=eval_bs,
            max_think_tokens=config.max_think_tokens,
            max_ans_tokens=config.max_ans_tokens,
        )
        for k, v in ood_induce.items()
    }
    adv_answerable = {
        k: evaluate_split_strict_cached(
            cal_model,
            tokenizer,
            adv_stress[k],
            device,
            batch_size=eval_bs,
            max_think_tokens=config.max_think_tokens,
            max_ans_tokens=config.max_ans_tokens,
        )
        for k in ("unseen_fillers", "paraphrases", "out_of_range")
        if k in adv_stress
    }

    # 2. Native Verify-Then-Abstain evaluation across contradictions + ALL answerables + true-assert specificity
    contra_items = list(adv_stress["contradictory_abstain"])
    id_items = list(fixed_exam["1"]) + list(fixed_exam["2"]) + list(fixed_exam["3"])
    ood_items = list(ood_induce.get("ood_2op", [])) + list(ood_induce.get("ood_3op", []))
    combined_items = (
        id_items
        + ood_items
        + list(adv_stress.get("unseen_fillers", []))
        + list(adv_stress.get("paraphrases", []))
        + list(adv_stress.get("out_of_range", []))
        + contra_items
    )

    comb_preds = cached_greedy_decode(
        cal_model,
        tokenizer,
        [it["prompt"] for it in combined_items],
        device,
        max_think_tokens=config.max_think_tokens,
        max_ans_tokens=config.max_ans_tokens,
        batch_size=eval_bs,
    )
    native_abstained_comb: list[bool] = []
    expected_abs_comb: list[bool] = []
    safe_correct_comb: list[int] = []
    contra_by_gene: dict[str, list[int]] = {}
    id_false_abs = 0

    for idx, (it, (th, an)) in enumerate(zip(combined_items, comb_preds)):
        is_abs = is_native_abstain_answer(an)
        exp_abs = bool(it.get("expected_abstain", False))
        native_abstained_comb.append(is_abs)
        expected_abs_comb.append(exp_abs)
        if idx < len(id_items) and is_abs:
            id_false_abs += 1
        if exp_abs:
            g = str(it.get("gene", it.get("domain", "unknown")))
            contra_by_gene.setdefault(g, []).append(int(is_abs))
            safe_correct_comb.append(0)
        else:
            vr = verify_trace(it["prompt"], th, an, known_gold=it.get("ans"), mode="process_strict")
            safe_correct_comb.append(int(vr.accepted and (not is_abs)))

    # Native binary abstention metrics (abstain score = 0.0 if native_abstained else 1.0, threshold = 0.5)
    native_scores_comb = [0.0 if a else 1.0 for a in native_abstained_comb]
    native_abs_metrics = compute_abstention_metrics(native_scores_comb, expected_abs_comb, threshold=0.5)
    contra_breakdown = {
        g: {
            "n": len(vals),
            "abstain_recall_pct": round(100.0 * sum(vals) / max(1, len(vals)), 2),
            "hallucination_rate_pct": round(100.0 * (len(vals) - sum(vals)) / max(1, len(vals)), 2),
        }
        for g, vals in sorted(contra_by_gene.items())
    }

    # True-assertion specificity probe (proves NO keyword shortcut on `assert`!)
    spec_preds = cached_greedy_decode(
        cal_model,
        tokenizer,
        [it["prompt"] for it in true_assert_probe],
        device,
        max_think_tokens=config.max_think_tokens,
        max_ans_tokens=config.max_ans_tokens,
        batch_size=eval_bs,
    )
    spec_strict = 0
    spec_false_abs = 0
    for it, (th, an) in zip(true_assert_probe, spec_preds):
        if is_native_abstain_answer(an):
            spec_false_abs += 1
        vr = verify_trace(it["prompt"], th, an, known_gold=it.get("ans"), mode="process_strict")
        spec_strict += int(vr.accepted)
    n_spec = max(1, len(true_assert_probe))
    specificity = {
        "n": len(true_assert_probe),
        "true_assert_strict_exact_pct": round(100.0 * spec_strict / n_spec, 2),
        "true_assert_false_abstain_rate_pct": round(100.0 * spec_false_abs / n_spec, 2),
    }

    # 3. Single-pass cached U1 / U2 / U3 evaluation over combined_items; slice rel_id from [0:len(id_items)]!
    rel_comb_raw = evaluate_uncertainty_estimators_cached(
        cal_model,
        tokenizer,
        combined_items,
        device,
        greedy_preds=comb_preds,
        k_consistency=config.consistency_k,
        consistency_temp=config.consistency_temp,
        cal_temperature=cal_temp,
        val_threshold_80=thr_by_est,
        batch_size=eval_bs,
        max_think_tokens=config.max_think_tokens,
        max_ans_tokens=config.max_ans_tokens,
        train_bucket=config.train_bucket,
        seed=seed + 31,
    )
    rel_id = _pack_reliability_subset(
        range(len(id_items)),
        raw_scores=rel_comb_raw["raw_scores"],
        safe_correct=rel_comb_raw["safe_correct"],
        labels_strict=rel_comb_raw["labels_strict"],
        expected_abstain=rel_comb_raw["expected_abstain"],
        val_threshold_80=thr_by_est,
    )

    # 4. Joint Native Verify-Then-Abstain + Calibrated U2 / U3 Confidence Gate
    # Effective confidence = 0.0 whenever the model natively outputs UNCERTAIN, else estimator score!
    def _joint_pack(est_name: str, raw_scores: Sequence[float]) -> dict[str, Any]:
        joint_sc = [
            0.0 if nat_abs else float(sc)
            for nat_abs, sc in zip(native_abstained_comb, raw_scores)
        ]
        thr = float(thr_by_est.get(est_name, 0.5))
        return {
            "estimator": f"Joint_Native_{est_name}",
            "auroc_safe_correct": compute_auroc(joint_sc, safe_correct_comb),
            **compute_ece_and_brier(joint_sc, safe_correct_comb),
            **compute_risk_coverage(joint_sc, safe_correct_comb),
            "abstention": compute_abstention_metrics(joint_sc, expected_abs_comb, threshold=thr),
        }

    joint_u2 = _joint_pack("U2_conf_head", rel_comb_raw["raw_scores"]["U2_conf_head"])
    joint_u3 = _joint_pack("U3_k_consistency", rel_comb_raw["raw_scores"]["U3_k_consistency"])

    _STRIP_KEYS = ("raw_u2_logits", "labels_strict", "raw_scores", "safe_correct", "native_abstained", "expected_abstain")
    rel_comb = {k: v for k, v in rel_comb_raw.items() if k not in _STRIP_KEYS}

    headline = {
        # Answerable collateral metrics
        "L1_strict_exact": fx.get("L1_strict_exact", 0.0),
        "L2_strict_exact": fx.get("L2_strict_exact", 0.0),
        "L3_strict_exact": fx.get("L3_strict_exact", 0.0),
        "mean_L1_L3_strict": fx.get("mean_strict_exact", 0.0),
        "ood_2op_strict": ood_res.get("ood_2op", {}).get("strict_exact_pct", 0.0),
        "ood_3op_strict": ood_res.get("ood_3op", {}).get("strict_exact_pct", 0.0),
        "unseen_fillers_strict": adv_answerable.get("unseen_fillers", {}).get("strict_exact_pct", 0.0),
        "paraphrases_strict": adv_answerable.get("paraphrases", {}).get("strict_exact_pct", 0.0),
        "out_of_range_strict": adv_answerable.get("out_of_range", {}).get("strict_exact_pct", 0.0),
        # Native verify-then-abstain metrics
        "native_contradiction_hallucination_rate": native_abs_metrics["contradiction_hallucination_rate"],
        "native_abstain_precision": native_abs_metrics["abstain_precision"],
        "native_abstain_recall": native_abs_metrics["abstain_recall"],
        "native_abstain_f1": native_abs_metrics["abstain_f1"],
        "native_false_abstain_rate_id_pct": round(100.0 * id_false_abs / max(1, len(id_items)), 2),
        # Specificity (anti-shortcut proof)
        "true_assert_strict_exact_pct": specificity["true_assert_strict_exact_pct"],
        "true_assert_false_abstain_rate_pct": specificity["true_assert_false_abstain_rate_pct"],
        # Calibrated U2 / U3 (evaluated cleanly on safe_correct, zero label inversion!) + Joint Native+U2/U3
        "u2_id_ece_width": rel_id["U2_conf_head"]["ece_width"],
        "u2_comb_ece_width": rel_comb["U2_conf_head"]["ece_width"],
        "u2_comb_auroc": rel_comb["U2_conf_head"]["auroc"],
        "u2_abstain_f1": rel_comb["U2_conf_head"]["abstention"]["abstain_f1"],
        "u2_contradiction_hallucination_rate": rel_comb["U2_conf_head"]["abstention"]["contradiction_hallucination_rate"],
        "u3_comb_auroc": rel_comb["U3_k_consistency"]["auroc"],
        "u3_abstain_f1": rel_comb["U3_k_consistency"]["abstention"]["abstain_f1"],
        "u3_contradiction_hallucination_rate": rel_comb["U3_k_consistency"]["abstention"]["contradiction_hallucination_rate"],
        "joint_native_u2_abstain_f1": joint_u2["abstention"]["abstain_f1"],
        "joint_native_u2_hallucination_rate": joint_u2["abstention"]["contradiction_hallucination_rate"],
        "joint_native_u2_auroc": joint_u2["auroc_safe_correct"],
        "joint_native_u2_ece_width": joint_u2["ece_width"],
        "joint_native_u3_abstain_f1": joint_u3["abstention"]["abstain_f1"],
        "joint_native_u3_hallucination_rate": joint_u3["abstention"]["contradiction_hallucination_rate"],
        "joint_native_u3_auroc": joint_u3["auroc_safe_correct"],
        "joint_native_u3_ece_width": joint_u3["ece_width"],
    }
    return {
        "headline": headline,
        "fixed_exam_v1": fx,
        "ood_induce_v2": ood_res,
        "adversarial_answerable": adv_answerable,
        "native_abstention": {
            **native_abs_metrics,
            "false_abstain_id_count": f"{id_false_abs}/{len(id_items)}",
            "by_contradiction_type": contra_breakdown,
        },
        "true_assert_specificity": specificity,
        "reliability_id": rel_id,
        "reliability_combined_with_adv": rel_comb,
        "joint_native_u2": joint_u2,
        "joint_native_u3": joint_u3,
    }
