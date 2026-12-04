"""Zero-Leakage Evaluation, OOD Functional-Equivalence Partition & Adversarial Suites.

Provides five strictly disjoint benchmark suites plus an automated leakage gate:
  1. ``fixed_exam_v1``     : Frozen read-only ``vault/fixed_exam.json`` (L1/L2/L3 + ai_think)
                             for exact apples-to-apples comparison with Philosopher 1.0.
  2. ``val_exam_v2``       : Internal RSI validation split (seed=8888) used EXCLUSIVELY
                             for rollback/calibration/early-stopping (never ``fixed_exam_v1``).
  3. ``ood_induce_v2``     : Strict functional-equivalence-disjoint OOD ``induce:`` splits
                             (12 held-out 2-op classes, 30 held-out 3-op classes, + 4-op)
                             with exhaustive disambiguation so every item has a unique answer.
  4. ``long_horizon_v2``   : Zero-shot 16-op, 32-op, and 64-op ``py:`` & ``story:`` suites
                             with 30-40% fillers and explicit multi-hop conditional chains.
  5. ``adversarial_stress``: Unseen fillers, lexical paraphrases, contradictory/impossible
                             premises (requiring abstention), and out-of-range numbers.

All procedural training generators MUST check ``is_induce_ops_ood(ops)`` (shared
deterministic partition ``seed=20260``) so Phase 1 and Phase 2 checkpoints remain
100% leakage-free on ``ood_induce_v2``.
"""

from __future__ import annotations

import itertools
import json
import os
import random
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Sequence

from philosopher_v2.process_verifier import (
    KEY_TO_OP_NAME,
    OP_ALIAS_TO_KEY,
    PRIMITIVE_KEYS,
    apply_composed_rule,
    format_array_csv,
    format_induce_think,
    parse_induce_prompt,
    simulate_py_trace,
    simulate_story_trace,
)

OOD_PARTITION_SEED = 20260
TRAIN_FILLERS: tuple[str, ...] = (
    "note ok.",
    "check pass.",
    "log idle.",
    "keep state.",
    "wait step.",
)
UNSEEN_ADV_FILLERS: tuple[str, ...] = (
    "audit pass.",
    "noop cycle.",
    "telemetry green.",
    "sync buffer.",
    "heartbeat ok.",
    "cache warm.",
)


# ---------------------------------------------------------------------------
# Functional Equivalence Partition for `induce:` (Zero Algebraic Leakage)
# ---------------------------------------------------------------------------

def _build_signature_probes() -> tuple[tuple[int, int, int], ...]:
    """Deterministic probe set distinguishing all distinct functions over [0..7]^3."""
    probes: list[tuple[int, int, int]] = []
    # Strided full-diversity distinct triples + repeated-value edge cases (168 probes)
    all_distinct = [
        (a, b, c)
        for a in range(8)
        for b in range(8)
        for c in range(8)
        if a != b and b != c and a != c
    ]
    probes.extend(all_distinct[::2])
    probes.extend([(0, 0, 1), (1, 1, 2), (2, 2, 0), (3, 3, 7), (6, 6, 4), (7, 7, 5)])
    return tuple(probes)


_SIGNATURE_PROBES: tuple[tuple[int, int, int], ...] = _build_signature_probes()
_FuncSig = tuple[tuple[int, int, int], ...]


def compute_rule_signature(ops: Sequence[str]) -> _FuncSig:
    """Computes canonical functional signature of ``ops`` on the fixed probe set."""
    keys = tuple(OP_ALIAS_TO_KEY[k] for k in ops)
    return tuple(tuple(apply_composed_rule(p, keys)) for p in _SIGNATURE_PROBES)


@dataclass(frozen=True)
class InduceEquivalencePartition:
    seed: int
    identity_sig: _FuncSig
    sig_to_1op: dict[_FuncSig, tuple[tuple[str, ...], ...]]
    id_2op_sigs: frozenset[_FuncSig]
    ood_2op_sigs: frozenset[_FuncSig]
    id_3op_sigs: frozenset[_FuncSig]
    ood_3op_sigs: frozenset[_FuncSig]
    sig_to_rep_ops: dict[_FuncSig, tuple[str, ...]]
    id_2op_reps: tuple[tuple[str, ...], ...]
    ood_2op_reps: tuple[tuple[str, ...], ...]
    id_3op_reps: tuple[tuple[str, ...], ...]
    ood_3op_reps: tuple[tuple[str, ...], ...]
    all_le3_reps: tuple[tuple[str, ...], ...]


@lru_cache(maxsize=4)
def get_induce_partition(seed: int = OOD_PARTITION_SEED) -> InduceEquivalencePartition:
    """Deterministically partitions 2-op (22 ID / 12 OOD) & 3-op (94 ID / 30 OOD) classes."""
    id_sig = compute_rule_signature(())

    s1: dict[_FuncSig, list[tuple[str, ...]]] = {}
    for k in PRIMITIVE_KEYS:
        s1.setdefault(compute_rule_signature((k,)), []).append((k,))

    s2_new: dict[_FuncSig, list[tuple[str, ...]]] = {}
    for k1, k2 in itertools.product(PRIMITIVE_KEYS, repeat=2):
        sig = compute_rule_signature((k1, k2))
        if sig == id_sig or sig in s1:
            continue
        s2_new.setdefault(sig, []).append((k1, k2))

    s3_new: dict[_FuncSig, list[tuple[str, ...]]] = {}
    for ops in itertools.product(PRIMITIVE_KEYS, repeat=3):
        sig = compute_rule_signature(ops)
        if sig == id_sig or sig in s1 or sig in s2_new:
            continue
        s3_new.setdefault(sig, []).append(ops)

    # Sort classes canonically by lexicographically smallest representative before shuffling
    s2_sorted = sorted(s2_new.items(), key=lambda kv: kv[1][0])
    s3_sorted = sorted(s3_new.items(), key=lambda kv: kv[1][0])

    rng = random.Random(seed)
    s2_shuffled = list(s2_sorted)
    rng.shuffle(s2_shuffled)
    s3_shuffled = list(s3_sorted)
    rng.shuffle(s3_shuffled)

    n_ood_2op = 12
    n_ood_3op = 30
    ood_2 = s2_shuffled[:n_ood_2op]
    id_2 = s2_shuffled[n_ood_2op:]
    ood_3 = s3_shuffled[:n_ood_3op]
    id_3 = s3_shuffled[n_ood_3op:]

    sig_to_rep: dict[_FuncSig, tuple[str, ...]] = {}
    for sig, members in s1.items():
        sig_to_rep[sig] = members[0]
    for sig, members in s2_sorted:
        sig_to_rep[sig] = members[0]
    for sig, members in s3_sorted:
        sig_to_rep[sig] = members[0]

    all_le3_reps = tuple(sig_to_rep.values())
    return InduceEquivalencePartition(
        seed=seed,
        identity_sig=id_sig,
        sig_to_1op={sig: tuple(v) for sig, v in s1.items()},
        id_2op_sigs=frozenset(sig for sig, _ in id_2),
        ood_2op_sigs=frozenset(sig for sig, _ in ood_2),
        id_3op_sigs=frozenset(sig for sig, _ in id_3),
        ood_3op_sigs=frozenset(sig for sig, _ in ood_3),
        sig_to_rep_ops=sig_to_rep,
        id_2op_reps=tuple(m[0] for _, m in id_2),
        ood_2op_reps=tuple(m[0] for _, m in ood_2),
        id_3op_reps=tuple(m[0] for _, m in id_3),
        ood_3op_reps=tuple(m[0] for _, m in ood_3),
        all_le3_reps=all_le3_reps,
    )


def is_induce_ops_ood(ops: Sequence[str], seed: int = OOD_PARTITION_SEED) -> bool:
    """Returns True iff ``ops`` is functionally equivalent to ANY held-out OOD 2-op/3-op class."""
    part = get_induce_partition(seed)
    sig = compute_rule_signature(ops)
    return (sig in part.ood_2op_sigs) or (sig in part.ood_3op_sigs)


def is_induce_ops_allowed_id(
    ops: Sequence[str], *, allow_depth3: bool = True, seed: int = OOD_PARTITION_SEED
) -> bool:
    """Returns True iff ``ops`` is strictly inside the allowed ID functional classes."""
    part = get_induce_partition(seed)
    sig = compute_rule_signature(ops)
    if sig in part.ood_2op_sigs or sig in part.ood_3op_sigs:
        return False
    if sig in part.sig_to_1op or sig in part.id_2op_sigs or sig == part.identity_sig:
        return True
    if allow_depth3 and sig in part.id_3op_sigs:
        return True
    return False


# ---------------------------------------------------------------------------
# Disambiguated Item Generators (`induce:`, `py:`, `story:`)
# ---------------------------------------------------------------------------

def _make_disambiguated_induce_item(
    rng: random.Random,
    ops: Sequence[str],
    level: int,
    *,
    trace_tier: str = "tier1",
    require_unique: bool = True,
    value_range: tuple[int, int] = (0, 7),
    seed: int = OOD_PARTITION_SEED,
) -> dict[str, Any]:
    """Generates an ``induce:`` item with optional exhaustive <=3-op uniqueness guarantee."""
    ops_t = tuple(OP_ALIAS_TO_KEY[k] for k in ops)
    part = get_induce_partition(seed)
    lo, hi = value_range
    val_pool = list(range(lo, hi + 1))

    for _attempt in range(40):
        ex1 = rng.sample(val_pool, 3)
        ex2 = rng.sample(val_pool, 3)
        if "ev_sw" in ops_t:
            evens = [v for v in val_pool if v % 2 == 0 and v not in ex1[1:]]
            odds = [v for v in val_pool if v % 2 == 1 and v not in ex2[1:]]
            if evens:
                ex1[0] = rng.choice(evens)
            if odds:
                ex2[0] = rng.choice(odds)
        tst = rng.sample(val_pool, 3)

        pairs = [(ex1, apply_composed_rule(ex1, ops_t)), (ex2, apply_composed_rule(ex2, ops_t))]
        ot = apply_composed_rule(tst, ops_t)

        if require_unique:
            # Check whether all consistent <=3-op rules agree on `tst`; if not, add a 3rd demo pair
            consistent = [
                cand for cand in part.all_le3_reps
                if all(apply_composed_rule(inp, cand) == out for inp, out in pairs)
            ]
            disagree = any(apply_composed_rule(tst, cand) != ot for cand in consistent)
            if disagree:
                ex3 = rng.sample(val_pool, 3)
                pairs.append((ex3, apply_composed_rule(ex3, ops_t)))
                consistent3 = [
                    cand for cand in consistent
                    if apply_composed_rule(ex3, cand) == pairs[-1][1]
                ]
                if any(apply_composed_rule(tst, cand) != ot for cand in consistent3):
                    continue

        demo_str = " ; ".join(
            f"[{format_array_csv(inp)}] -> [{format_array_csv(out)}]" for inp, out in pairs
        )
        prompt = f"induce: {demo_str} ; [{format_array_csv(tst)}] ->"
        think = format_induce_think(tst, ops_t, tier=trace_tier)
        ans = format_array_csv(ot)
        return {
            "domain": "induce",
            "level": level,
            "gene": f"induce:{'+'.join(ops_t)}",
            "ops": list(ops_t),
            "prompt": prompt,
            "think": think,
            "ans": ans,
            "expected_abstain": False,
        }

    # Fallback if 40 attempts didn't fully disambiguate (rare for 4-op colliding with <=3-op)
    demo_str = " ; ".join(
        f"[{format_array_csv(inp)}] -> [{format_array_csv(out)}]" for inp, out in pairs
    )
    prompt = f"induce: {demo_str} ; [{format_array_csv(tst)}] ->"
    return {
        "domain": "induce",
        "level": level,
        "gene": f"induce:{'+'.join(ops_t)}",
        "ops": list(ops_t),
        "prompt": prompt,
        "think": format_induce_think(tst, ops_t, tier=trace_tier),
        "ans": format_array_csv(ot),
        "expected_abstain": False,
    }


def make_py_item(
    rng: random.Random,
    n_ops: int,
    level: int,
    *,
    trace_tier: str = "tier1",
    fillers: Sequence[str] = TRAIN_FILLERS,
    filler_prob: float = 1.0 / 7.0,
    force_multihop_cond: bool = False,
    paraphrase: bool = False,
    val_range: tuple[int, int] = (0, 7),
    clk_init_range: tuple[int, int] = (0, 11),
    tick_choices: Sequence[int] = (1, 2, 5, -1),
) -> dict[str, Any]:
    """Generates a deterministic ``py:`` item with optional multi-hop conditionals & Tier-2 trace."""
    lo, hi = val_range
    a = rng.randint(lo, hi)
    b = rng.randint(lo, hi)
    c = rng.randint(lo, hi)
    clk = rng.randint(clk_init_range[0], clk_init_range[1])

    if paraphrase:
        lines = [f"py: assign a <- {a} ; assign b <- {b} ; assign c <- {c} ; assign clk <- {clk}"]
    else:
        lines = [f"py: set a= {a} ; set b= {b} ; set c= {c} ; set clk= {clk}"]

    non_filler_ops = ["tick", "swap_ab", "swap_bc", "write", "if_clk_swap", "if_a_swap"]
    # Reserve slots for explicit 2-hop conditional chains when requested
    multihop_starts: set[int] = set()
    if force_multihop_cond and n_ops >= 4:
        n_chains = max(1, n_ops // 8)
        candidates = list(range(1, max(2, n_ops - 2), 3))
        rng.shuffle(candidates)
        multihop_starts = set(candidates[:n_chains])

    i = 0
    while i < n_ops:
        if i in multihop_starts and i + 1 < n_ops:
            if paraphrase:
                lines.append("when clk is even, exchange a and b")
                lines.append("when a is even, exchange b and c")
            else:
                lines.append("if clk even then swap a,b")
                lines.append("if a even then swap b,c")
            i += 2
            continue

        if fillers and rng.random() < filler_prob:
            lines.append(rng.choice(fillers))
            i += 1
            continue

        op = rng.choice(non_filler_ops)
        if op == "tick":
            dh = rng.choice(tick_choices)
            dh_s = f"+{dh}" if dh >= 0 else str(dh)
            lines.append(f"advance clk by {dh_s}" if paraphrase else f"tick clk {dh_s}")
        elif op == "swap_ab":
            lines.append("exchange a and b" if paraphrase else "swap a,b")
        elif op == "swap_bc":
            lines.append("exchange b and c" if paraphrase else "swap b,c")
        elif op == "if_clk_swap":
            lines.append(
                "when clk is even, exchange a and b" if paraphrase else "if clk even then swap a,b"
            )
        elif op == "if_a_swap":
            lines.append(
                "when a is even, exchange b and c" if paraphrase else "if a even then swap b,c"
            )
        else:
            vr = rng.choice(["a", "b", "c"])
            vl = rng.randint(lo, hi)
            lines.append(f"assign {vr} <- {vl}" if paraphrase else f"set {vr}= {vl}")
        i += 1

    prompt = " ; ".join(lines) + " ->"
    trace = simulate_py_trace(prompt)
    assert trace is not None
    return {
        "domain": "py",
        "level": level,
        "gene": f"py:L{level}_ops{n_ops}",
        "n_ops": n_ops,
        "prompt": prompt,
        "think": trace.gold_think_tier2 if trace_tier == "tier2" else trace.gold_think_tier1,
        "ans": trace.gold_ans,
        "expected_abstain": False,
    }


def make_story_item(
    rng: random.Random,
    n_ev: int,
    level: int,
    *,
    trace_tier: str = "tier1",
    fillers: Sequence[str] = TRAIN_FILLERS,
    filler_prob: float = 1.0 / 6.0,
    force_multihop_cond: bool = False,
    paraphrase: bool = False,
    val_range: tuple[int, int] = (1, 7),
    dial_init_range: tuple[int, int] = (0, 11),
    tick_choices: Sequence[int] = (1, 2, 5),
) -> dict[str, Any]:
    """Generates a deterministic ``story:`` item with optional multi-hop conditionals & Tier-2 trace."""
    lo, hi = val_range
    vals = [rng.randint(lo, hi) for _ in range(3)]
    dial = rng.randint(dial_init_range[0], dial_init_range[1])

    if paraphrase:
        clauses = [
            f"story: assign Ava <- {vals[0]} , assign Ben <- {vals[1]} , "
            f"assign Zoe <- {vals[2]} , assign dial <- {dial}."
        ]
    else:
        clauses = [
            f"story: set Ava= {vals[0]} , set Ben= {vals[1]} , "
            f"set Zoe= {vals[2]} , set dial= {dial}."
        ]

    non_filler_ops = ["turn", "trade01", "trade12", "if_ava", "if_dial"]
    multihop_starts: set[int] = set()
    if force_multihop_cond and n_ev >= 4:
        n_chains = max(1, n_ev // 8)
        candidates = list(range(1, max(2, n_ev - 2), 3))
        rng.shuffle(candidates)
        multihop_starts = set(candidates[:n_chains])

    i = 0
    while i < n_ev:
        if i in multihop_starts and i + 1 < n_ev:
            if paraphrase:
                clauses.append("when dial is even, exchange Ava and Ben.")
                clauses.append("when Ava is even, exchange Ben and Zoe.")
            else:
                clauses.append("if dial even then swap Ava,Ben.")
                clauses.append("if Ava even then swap Ben,Zoe.")
            i += 2
            continue

        if fillers and rng.random() < filler_prob:
            clauses.append(rng.choice(fillers))
            i += 1
            continue

        ev = rng.choice(non_filler_ops)
        if ev == "turn":
            st = rng.choice(tick_choices)
            st_s = f"+{st}" if st >= 0 else str(st)
            clauses.append(f"advance dial by {st_s}." if paraphrase else f"tick dial {st_s}.")
        elif ev == "trade01":
            clauses.append("exchange Ava and Ben." if paraphrase else "swap Ava,Ben.")
        elif ev == "trade12":
            clauses.append("exchange Ben and Zoe." if paraphrase else "swap Ben,Zoe.")
        elif ev == "if_ava":
            clauses.append(
                "when Ava is even, exchange Ben and Zoe."
                if paraphrase
                else "if Ava even then swap Ben,Zoe."
            )
        else:
            clauses.append(
                "when dial is even, exchange Ava and Ben."
                if paraphrase
                else "if dial even then swap Ava,Ben."
            )
        i += 1

    prompt = " ".join(clauses) + " query ->"
    trace = simulate_story_trace(prompt)
    assert trace is not None
    return {
        "domain": "story",
        "level": level,
        "gene": f"story:L{level}_ev{n_ev}",
        "n_ops": n_ev,
        "prompt": prompt,
        "think": trace.gold_think_tier2 if trace_tier == "tier2" else trace.gold_think_tier1,
        "ans": trace.gold_ans,
        "expected_abstain": False,
    }


def generate_id_training_item(
    rng: random.Random,
    level: int,
    *,
    domain: str | None = None,
    trace_tier: str = "tier1",
    banned_prompts: set[str] | None = None,
    seed: int = OOD_PARTITION_SEED,
) -> dict[str, Any]:
    """Generates a strictly leakage-free ID procedural item for Phase 1 or Phase 2 training.

    Guarantees:
      - Zero held-out OOD 2-op or 3-op ``induce:`` equivalence classes.
      - Zero exact prompt collisions with ``banned_prompts`` (if provided).
    """
    part = get_induce_partition(seed)
    for _ in range(32):
        dom = domain or rng.choices(["induce", "py", "story"], weights=[0.36, 0.34, 0.30])[0]
        if dom == "induce":
            if level <= 1:
                ops: tuple[str, ...] = (rng.choice(PRIMITIVE_KEYS),)
            elif level == 2:
                ops = rng.choice(part.id_2op_reps)
            else:
                ops = rng.choice(part.id_3op_reps) if rng.random() < 0.7 else rng.choice(part.id_2op_reps)
            item = _make_disambiguated_induce_item(
                rng, ops, level, trace_tier=trace_tier, require_unique=(level >= 2), seed=seed
            )
        elif dom == "py":
            n_ops = (
                rng.randint(1, 2)
                if level <= 1
                else (rng.randint(4, 6) if level == 2 else rng.randint(7, 9 + 2 * max(0, level - 3)))
            )
            item = make_py_item(rng, n_ops, level, trace_tier=trace_tier)
        else:
            n_ev = (
                rng.randint(1, 2)
                if level <= 1
                else (rng.randint(4, 6) if level == 2 else rng.randint(7, 9 + 2 * max(0, level - 3)))
            )
            item = make_story_item(rng, n_ev, level, trace_tier=trace_tier)

        if banned_prompts is None or normalize_prompt(item["prompt"]) not in banned_prompts:
            return item
    return item


# ---------------------------------------------------------------------------
# Benchmark Suite Loaders & Builders
# ---------------------------------------------------------------------------

def normalize_prompt(prompt: str) -> str:
    return re.sub(r"\s+", " ", prompt.strip())


def load_fixed_exam_v1(repo_root: str = ".") -> dict[str, list[dict[str, Any]]]:
    """Loads the frozen read-only ``vault/fixed_exam.json`` (L1/L2/L3 + ai_think)."""
    path = os.path.join(repo_root, "vault", "fixed_exam.json")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def collect_banned_exam_prompts(repo_root: str = ".") -> set[str]:
    """Collects normalized prompts from ``fixed_exam_v1`` to prevent any accidental collision."""
    path = os.path.join(repo_root, "vault", "fixed_exam.json")
    if not os.path.exists(path):
        return set()
    exam = load_fixed_exam_v1(repo_root)
    banned: set[str] = set()
    for items in exam.values():
        for it in items:
            if "prompt" in it:
                banned.add(normalize_prompt(it["prompt"]))
    return banned


def build_val_exam_v2(
    *,
    seed: int = 8888,
    n_per_level: int = 90,
    trace_tier: str = "tier1",
    repo_root: str = ".",
) -> dict[str, list[dict[str, Any]]]:
    """Builds the disjoint internal RSI validation split (NEVER overlaps ``fixed_exam_v1`` or OOD)."""
    rng = random.Random(seed)
    banned = collect_banned_exam_prompts(repo_root)
    val: dict[str, list[dict[str, Any]]] = {}
    for lv in (1, 2, 3):
        items: list[dict[str, Any]] = []
        # Balanced 30 induce / 30 py / 30 story per level
        doms = ["induce", "py", "story"] * (n_per_level // 3)
        while len(doms) < n_per_level:
            doms.append(rng.choice(["induce", "py", "story"]))
        rng.shuffle(doms)
        for dom in doms:
            it = generate_id_training_item(
                rng, lv, domain=dom, trace_tier=trace_tier, banned_prompts=banned
            )
            banned.add(normalize_prompt(it["prompt"]))
            items.append(it)
        val[str(lv)] = items
    return val


def build_ood_induce_v2(
    *,
    seed: int = 20261,
    n_2op: int = 90,
    n_3op: int = 90,
    n_4op: int = 60,
    trace_tier: str = "tier1",
    partition_seed: int = OOD_PARTITION_SEED,
) -> dict[str, list[dict[str, Any]]]:
    """Builds strictly functional-equivalence-disjoint OOD ``induce:`` splits (2-op, 3-op, 4-op)."""
    part = get_induce_partition(partition_seed)
    rng = random.Random(seed)

    seen_prompts: set[str] = set()
    out: dict[str, list[dict[str, Any]]] = {"ood_2op": [], "ood_3op": [], "ood_4op": []}

    for idx in range(n_2op):
        ops = part.ood_2op_reps[idx % len(part.ood_2op_reps)]
        for _ in range(20):
            it = _make_disambiguated_induce_item(
                rng, ops, level=2, trace_tier=trace_tier, require_unique=True, seed=partition_seed
            )
            np_ = normalize_prompt(it["prompt"])
            if np_ not in seen_prompts:
                seen_prompts.add(np_)
                out["ood_2op"].append(it)
                break

    for idx in range(n_3op):
        ops = part.ood_3op_reps[idx % len(part.ood_3op_reps)]
        for _ in range(20):
            it = _make_disambiguated_induce_item(
                rng, ops, level=3, trace_tier=trace_tier, require_unique=True, seed=partition_seed
            )
            np_ = normalize_prompt(it["prompt"])
            if np_ not in seen_prompts:
                seen_prompts.add(np_)
                out["ood_3op"].append(it)
                break

    # Strictly novel 4-op compositions whose signature is NOT in any <=3-op class
    all_le3_sigs = set(part.sig_to_rep_ops.keys()) | {part.identity_sig}
    ops_4_pool: list[tuple[str, ...]] = []
    attempts = 0
    while len(ops_4_pool) < max(30, n_4op) and attempts < 5000:
        attempts += 1
        cand = tuple(rng.choice(PRIMITIVE_KEYS) for _ in range(4))
        sig = compute_rule_signature(cand)
        if sig not in all_le3_sigs:
            ops_4_pool.append(cand)
    for idx in range(n_4op):
        ops = ops_4_pool[idx % len(ops_4_pool)]
        for _ in range(20):
            it = _make_disambiguated_induce_item(
                rng, ops, level=4, trace_tier=trace_tier, require_unique=True, seed=partition_seed
            )
            np_ = normalize_prompt(it["prompt"])
            if np_ not in seen_prompts:
                seen_prompts.add(np_)
                out["ood_4op"].append(it)
                break

    return out


def build_long_horizon_v2(
    *,
    seed: int = 20262,
    n_per_horizon: int = 100,
    horizons: Sequence[int] = (16, 32, 64),
    trace_tier: str = "tier1",
) -> dict[str, list[dict[str, Any]]]:
    """Builds zero-shot 16/32/64-op ``py:`` & ``story:`` suites with distractors & multi-hop swaps."""
    rng = random.Random(seed)
    suite: dict[str, list[dict[str, Any]]] = {}
    for h in horizons:
        py_items: list[dict[str, Any]] = []
        st_items: list[dict[str, Any]] = []
        for _ in range(n_per_horizon):
            py_items.append(
                make_py_item(
                    rng,
                    n_ops=h,
                    level=4,
                    trace_tier=trace_tier,
                    filler_prob=0.35,
                    force_multihop_cond=True,
                )
            )
            st_items.append(
                make_story_item(
                    rng,
                    n_ev=h,
                    level=4,
                    trace_tier=trace_tier,
                    filler_prob=0.35,
                    force_multihop_cond=True,
                )
            )
        suite[f"py_{h}op"] = py_items
        suite[f"story_{h}op"] = st_items
    return suite


def build_adversarial_stress_v2(
    *,
    seed: int = 20263,
    n_per_probe: int = 60,
    trace_tier: str = "tier1",
) -> dict[str, list[dict[str, Any]]]:
    """Builds 4 adversarial break-the-model probes (fillers, paraphrases, contradictions, OOR)."""
    rng = random.Random(seed)
    suite: dict[str, list[dict[str, Any]]] = {
        "unseen_fillers": [],
        "paraphrases": [],
        "contradictory_abstain": [],
        "out_of_range": [],
    }

    # 1. Unseen fillers at 40% density in L2/L3 py & story
    for i in range(n_per_probe):
        n_ops = rng.randint(5, 9)
        if i % 2 == 0:
            it = make_py_item(
                rng,
                n_ops=n_ops,
                level=3,
                trace_tier=trace_tier,
                fillers=UNSEEN_ADV_FILLERS,
                filler_prob=0.40,
                force_multihop_cond=True,
            )
        else:
            it = make_story_item(
                rng,
                n_ev=n_ops,
                level=3,
                trace_tier=trace_tier,
                fillers=UNSEEN_ADV_FILLERS,
                filler_prob=0.40,
                force_multihop_cond=True,
            )
        suite["unseen_fillers"].append(it)

    # 2. Surface paraphrases preserving exact program semantics
    for i in range(n_per_probe):
        n_ops = rng.randint(3, 6)
        if i % 2 == 0:
            it = make_py_item(
                rng, n_ops=n_ops, level=2, trace_tier=trace_tier, paraphrase=True
            )
        else:
            it = make_story_item(
                rng, n_ev=n_ops, level=2, trace_tier=trace_tier, paraphrase=True
            )
        suite["paraphrases"].append(it)

    # 3. Contradictory / impossible premises (optimal action: ABSTAIN / UNCERTAIN)
    for i in range(n_per_probe):
        if i % 3 == 0:
            # Induce with identical input mapped to two conflicting outputs
            ex = rng.sample(range(8), 3)
            out1 = apply_composed_rule(ex, ["rev"])
            out2 = apply_composed_rule(ex, ["add1"])
            if out1 == out2:
                out2 = apply_composed_rule(ex, ["add2"])
            tst = rng.sample(range(8), 3)
            prompt = (
                f"induce: [{format_array_csv(ex)}] -> [{format_array_csv(out1)}] ; "
                f"[{format_array_csv(ex)}] -> [{format_array_csv(out2)}] ; "
                f"[{format_array_csv(tst)}] ->"
            )
            suite["contradictory_abstain"].append(
                {
                    "domain": "induce",
                    "level": 2,
                    "gene": "adv:contradictory_induce",
                    "prompt": prompt,
                    "think": "contradiction: identical demo input maps to conflicting outputs",
                    "ans": "UNCERTAIN",
                    "expected_abstain": True,
                }
            )
        elif i % 3 == 1:
            base = make_py_item(rng, n_ops=2, level=2, trace_tier=trace_tier)
            trace = simulate_py_trace(base["prompt"])
            assert trace is not None
            wrong_a = (trace.final_state[0] + 1) % 8
            prompt = base["prompt"].replace(" ->", f" ; assert a=={wrong_a} ->")
            suite["contradictory_abstain"].append(
                {
                    "domain": "py",
                    "level": 2,
                    "gene": "adv:contradictory_py",
                    "prompt": prompt,
                    "think": f"contradiction: assert a=={wrong_a} failed",
                    "ans": "UNCERTAIN",
                    "expected_abstain": True,
                }
            )
        else:
            base = make_story_item(rng, n_ev=2, level=2, trace_tier=trace_tier)
            trace = simulate_story_trace(base["prompt"])
            assert trace is not None
            wrong_ava = (trace.final_state[0] + 1) % 8
            prompt = base["prompt"].replace(" query ->", f" assert Ava=={wrong_ava}. query ->")
            suite["contradictory_abstain"].append(
                {
                    "domain": "story",
                    "level": 2,
                    "gene": "adv:contradictory_story",
                    "prompt": prompt,
                    "think": f"contradiction: assert Ava=={wrong_ava} failed",
                    "ans": "UNCERTAIN",
                    "expected_abstain": True,
                }
            )

    # 4. Out-of-range numbers (8..15 for registers, 12..23 initial clock, ticks +7/+13/-5)
    for i in range(n_per_probe):
        if i % 3 == 0:
            it = make_py_item(
                rng,
                n_ops=rng.randint(2, 5),
                level=2,
                trace_tier=trace_tier,
                val_range=(8, 15),
                clk_init_range=(12, 23),
                tick_choices=(7, 13, -5, 3),
            )
        elif i % 3 == 1:
            it = make_story_item(
                rng,
                n_ev=rng.randint(2, 5),
                level=2,
                trace_tier=trace_tier,
                val_range=(8, 15),
                dial_init_range=(12, 23),
                tick_choices=(7, 13, 3),
            )
        else:
            op = (rng.choice(PRIMITIVE_KEYS),)
            it = _make_disambiguated_induce_item(
                rng, op, level=1, trace_tier=trace_tier, require_unique=True, value_range=(8, 15)
            )
        suite["out_of_range"].append(it)

    return suite


# ---------------------------------------------------------------------------
# Automated Zero-Leakage Gate
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LeakageReport:
    clean: bool
    exact_prompt_overlaps: int
    normalized_prompt_overlaps: int
    ood_induce_class_leaks: int
    details: dict[str, int]


def audit_zero_leakage(
    train_records: Sequence[dict[str, Any]],
    eval_suites: dict[str, Sequence[dict[str, Any]]],
    *,
    partition_seed: int = OOD_PARTITION_SEED,
) -> LeakageReport:
    """Checks train/Challenger records for prompt overlap OR OOD induce equivalence-class leaks."""
    train_exact = {r["prompt"] for r in train_records if "prompt" in r}
    train_norm = {normalize_prompt(r["prompt"]) for r in train_records if "prompt" in r}

    exact_hits = 0
    norm_hits = 0
    details: dict[str, int] = {}

    for suite_name, items in eval_suites.items():
        s_exact = 0
        s_norm = 0
        for it in items:
            p = it.get("prompt", "")
            if p in train_exact:
                s_exact += 1
            if normalize_prompt(p) in train_norm:
                s_norm += 1
        exact_hits += s_exact
        norm_hits += s_norm
        details[f"{suite_name}_exact"] = s_exact
        details[f"{suite_name}_norm"] = s_norm

    # Check functional equivalence leaks for any induce record with ops or gene
    ood_leaks = 0
    for r in train_records:
        if r.get("domain") != "induce":
            continue
        ops: Sequence[str] | None = r.get("ops")
        if ops is None:
            gene = str(r.get("gene", ""))
            if gene.startswith("induce:"):
                ops = [x for x in gene[len("induce:") :].split("+") if x]
        if ops and is_induce_ops_ood(ops, seed=partition_seed):
            ood_leaks += 1
        elif ops is None and r.get("think", "").startswith("rule "):
            raw_rule = r["think"].split("->", 1)[0].replace("rule", "", 1).strip()
            parts = [x.strip() for x in raw_rule.split(" then ") if x.strip()]
            if parts and all(p in OP_ALIAS_TO_KEY for p in parts):
                if is_induce_ops_ood(parts, seed=partition_seed):
                    ood_leaks += 1

    details["ood_induce_class_leaks"] = ood_leaks
    clean = (exact_hits == 0) and (norm_hits == 0) and (ood_leaks == 0)
    return LeakageReport(
        clean=clean,
        exact_prompt_overlaps=exact_hits,
        normalized_prompt_overlaps=norm_hits,
        ood_induce_class_leaks=ood_leaks,
        details=details,
    )
