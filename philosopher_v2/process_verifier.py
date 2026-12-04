"""Deterministic Process Verifier for Philosopher v2.0.

Zero ``eval()``, zero ``exec()``, zero ``compile()`` — 100% deterministic
pure-Python parsing and symbolic simulation for:
  - ``induce:`` (algebraic-equivalence-aware rule & intermediate-step check)
  - ``py:``     (Tier-1 v1.0-compatible & Tier-2 checkpointed step trace check)
  - ``story:``  (Tier-1 v1.0-compatible & Tier-2 checkpointed step trace check)
  - ``reason:`` / ``ai_verifiable`` (deterministic canonical/JSON match)

Explicitly supports ``mode in {"outcome_only", "process_strict", "process_shaped"}``
for controlled ablations of outcome-only vs process-verified RSI filtering, and
replaces v1.0's length-hacking ``max(wins, key=len)`` with verified parsimony /
log-probability selection.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Sequence


# ---------------------------------------------------------------------------
# Canonical Primitive Rules & Skill Taxonomy
# ---------------------------------------------------------------------------

PRIMITIVE_RULES: dict[str, tuple[str, Callable[[list[int]], list[int]]]] = {
    "rev": ("reverse", lambda a: [a[2], a[1], a[0]]),
    "rotL": ("rotL", lambda a: [a[1], a[2], a[0]]),
    "sw01": ("swap01", lambda a: [a[1], a[0], a[2]]),
    "sw12": ("swap12", lambda a: [a[0], a[2], a[1]]),
    "add1": ("+1m8", lambda a: [(x + 1) % 8 for x in a]),
    "add2": ("+2m8", lambda a: [(x + 2) % 8 for x in a]),
    "ev_sw": ("if0ev_sw12", lambda a: [a[0], a[2], a[1]] if a[0] % 2 == 0 else list(a)),
    "clk_sh": ("+a0m12", lambda a: [a[0], (a[1] + a[0]) % 12, (a[2] + a[0]) % 12]),
}

PRIMITIVE_KEYS: tuple[str, ...] = tuple(PRIMITIVE_RULES.keys())
KEY_TO_OP_NAME: dict[str, str] = {k: v[0] for k, v in PRIMITIVE_RULES.items()}
OP_NAME_TO_KEY: dict[str, str] = {v[0]: k for k, v in PRIMITIVE_RULES.items()}
# Allow referencing either display name ("reverse", "+1m8") or internal key ("rev", "add1")
OP_ALIAS_TO_KEY: dict[str, str] = {**OP_NAME_TO_KEY, **{k: k for k in PRIMITIVE_KEYS}}

SKILL_AXES: tuple[str, ...] = (
    "clock_mod12",
    "swap_order",
    "cond_branch",
    "filler_drift",
    "induce_rule_id",
    "induce_comp_exec",
    "think_ans_align",
    "long_horizon",
)
SKILL_TO_IDX: dict[str, int] = {s: i for i, s in enumerate(SKILL_AXES)}

VALID_MODES: frozenset[str] = frozenset({"outcome_only", "process_strict", "process_shaped"})
VALID_TRACE_TIERS: frozenset[str] = frozenset({"auto", "tier1", "tier2"})
ABSTAIN_TOKENS: frozenset[str] = frozenset({"UNCERTAIN", "ABSTAIN", "IDK", "IMPOSSIBLE"})


def apply_composed_rule(arr: Sequence[int], ops: Sequence[str]) -> list[int]:
    """Deterministically applies a sequence of primitive rule keys to a 3-element array."""
    cur = [int(x) for x in arr]
    for op in ops:
        key = OP_ALIAS_TO_KEY[op]
        cur = PRIMITIVE_RULES[key][1](cur)
    return cur


def apply_composed_trace(arr: Sequence[int], ops: Sequence[str]) -> list[list[int]]:
    """Returns intermediate arrays after applying each primitive step in ``ops``."""
    cur = [int(x) for x in arr]
    states: list[list[int]] = []
    for op in ops:
        key = OP_ALIAS_TO_KEY[op]
        cur = PRIMITIVE_RULES[key][1](cur)
        states.append(list(cur))
    return states


def format_array_csv(arr: Sequence[int]) -> str:
    return ",".join(str(int(x)) for x in arr)


def format_induce_think(tst: Sequence[int], ops: Sequence[str], tier: str = "tier1") -> str:
    """Formats canonical ``<think>`` string for an ``induce:`` item."""
    rule_desc = " then ".join(KEY_TO_OP_NAME[OP_ALIAS_TO_KEY[k]] for k in ops)
    trace = apply_composed_trace(tst, ops)
    if tier == "tier2" and len(trace) > 1:
        # Include every intermediate step before the final output (for 2-op: mid1; for 3-op: mid1 -> mid2)
        mids = " -> ".join(format_array_csv(st) for st in trace[:-1])
        return f"rule {rule_desc} -> {mids}"
    # Tier-1 (v1.0-compatible): always logs apply(tst, ops[:1])
    mid0 = trace[0] if trace else list(tst)
    return f"rule {rule_desc} -> {format_array_csv(mid0)}"


# ---------------------------------------------------------------------------
# Structured Trace & Verification Dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StepRecord:
    raw_index: int
    non_filler_index: int | None  # 1-based index among non-filler ops, else None
    raw_stmt: str
    op_type: str  # "set", "tick", "swap_01", "swap_12", "if_clk_swap", "if_a_swap", "filler", "assert"
    is_filler: bool
    branch_taken: bool | None
    state_after: tuple[int, int, int, int]  # (a/Ava, b/Ben, c/Zoe, clk/dial)


@dataclass(frozen=True)
class ProgramTrace:
    domain: str
    init_state: tuple[int, int, int, int]
    steps: tuple[StepRecord, ...]
    non_filler_states: tuple[tuple[int, int, int, int], ...]
    final_state: tuple[int, int, int, int]
    gold_ans: str
    gold_think_tier1: str
    gold_think_tier2: str
    contradictory: bool = False
    contradiction_reason: str = ""


@dataclass(frozen=True)
class VerificationResult:
    domain: str
    mode: str
    ans_ok: bool
    proc_ok: bool
    accepted: bool
    process_score: float
    reward: float
    step_scores: tuple[float, ...]
    first_error_step: int | None
    error_type: str
    skill_axis: str | None
    canonical_think: str
    pred_ans: str
    gold_ans: str
    think_len_chars: int
    abstained: bool = False


# ---------------------------------------------------------------------------
# Deterministic Program Simulators (`py:` and `story:`)
# ---------------------------------------------------------------------------

_RE_PY_SET = re.compile(r"^(?:set\s+|assign\s+)(a|b|c|clk)\s*(?:=|<-)\s*(-?\d+)$")
_RE_PY_TICK = re.compile(r"^(?:tick\s+clk\s+|advance\s+clk\s+by\s+)([+-]?\d+)$")
_RE_PY_ASSERT = re.compile(r"^assert\s+(a|b|c|clk)\s*==\s*(-?\d+)$")

_RE_STORY_INIT = re.compile(
    r"(?:set|assign)\s+(Ava|Ben|Zoe|dial)\s*(?:=|<-)\s*(-?\d+)"
)
_RE_STORY_TICK = re.compile(r"^(?:tick\s+dial\s+|advance\s+dial\s+by\s+)([+-]?\d+)$")
_RE_STORY_SET = re.compile(r"^(?:set|assign)\s+(Ava|Ben|Zoe|dial)\s*(?:=|<-)\s*(-?\d+)$")
_RE_STORY_ASSERT = re.compile(r"^assert\s+(Ava|Ben|Zoe|dial)\s*==\s*(-?\d+)$")


def _format_program_think_tier1(domain: str, state: tuple[int, int, int, int]) -> str:
    v0, v1, v2, clk = state
    if domain == "py":
        par = "even" if (clk % 2 == 0) else "odd"
        return f"clk={clk} {par} a={v0} b={v1} c={v2}"
    return f"dial={clk} Ava={v0} Ben={v1} Zoe={v2}"


def _format_program_think_tier2(
    domain: str,
    non_filler_states: Sequence[tuple[int, int, int, int]],
    final_state: tuple[int, int, int, int],
    max_checkpoints: int = 4,
) -> str:
    """Formats compact Tier-2 checkpointed ``<think>`` trace for ``py:`` or ``story:``."""
    end_s = _format_program_think_tier1(domain, final_state)
    n = len(non_filler_states)
    if n == 0:
        return f"end:{end_s}"
    if n <= max_checkpoints:
        idxs = list(range(1, n + 1))
    else:
        # Evenly spaced checkpoints ending at n
        idxs = sorted(
            {
                max(1, min(n, round((i + 1) * n / max_checkpoints)))
                for i in range(max_checkpoints)
            }
        )
    parts = [
        f"s{k}:{non_filler_states[k - 1][0]},{non_filler_states[k - 1][1]},"
        f"{non_filler_states[k - 1][2]},{non_filler_states[k - 1][3]}"
        for k in idxs
    ]
    parts.append(f"end:{end_s}")
    return " ; ".join(parts)


def simulate_py_trace(prompt: str) -> ProgramTrace | None:
    """Deterministically parses and simulates a ``py:`` prompt (standard or paraphrased)."""
    p = prompt.strip()
    if not p.startswith("py:"):
        return None
    body = p[len("py:") :].split("->", 1)[0]
    stmts = [s.strip() for s in body.split(";") if s.strip()]
    st = {"a": 0, "b": 0, "c": 0, "clk": 0}
    init_seen = False
    init_state = (0, 0, 0, 0)
    steps: list[StepRecord] = []
    non_filler_states: list[tuple[int, int, int, int]] = []
    contradictory = False
    contradiction_reason = ""
    nf_count = 0

    # Initial 4 setup assignments form the starting state; later ops are tracked steps.
    init_set_count = 0
    for idx, raw_s in enumerate(stmts):
        s = raw_s.strip()
        m_set = _RE_PY_SET.match(s)
        if m_set:
            var, val = m_set.group(1), int(m_set.group(2))
            st[var] = val
            if not init_seen and init_set_count < 4:
                init_set_count += 1
                init_state = (st["a"], st["b"], st["c"], st["clk"])
                if init_set_count == 4:
                    init_seen = True
                continue
            init_seen = True
            nf_count += 1
            cur = (st["a"], st["b"], st["c"], st["clk"])
            non_filler_states.append(cur)
            steps.append(StepRecord(idx, nf_count, s, "set", False, None, cur))
            continue

        init_seen = True
        m_assert = _RE_PY_ASSERT.match(s)
        if m_assert:
            var, expected = m_assert.group(1), int(m_assert.group(2))
            cur = (st["a"], st["b"], st["c"], st["clk"])
            ok_assert = st[var] == expected
            if not ok_assert:
                contradictory = True
                contradiction_reason = f"assert {var}=={expected} failed (actual {st[var]})"
            steps.append(StepRecord(idx, None, s, "assert", False, ok_assert, cur))
            continue

        m_tick = _RE_PY_TICK.match(s)
        if m_tick:
            st["clk"] = (st["clk"] + int(m_tick.group(1))) % 12
            nf_count += 1
            cur = (st["a"], st["b"], st["c"], st["clk"])
            non_filler_states.append(cur)
            steps.append(StepRecord(idx, nf_count, s, "tick", False, None, cur))
            continue

        if s in ("swap a,b", "exchange a and b"):
            st["a"], st["b"] = st["b"], st["a"]
            nf_count += 1
            cur = (st["a"], st["b"], st["c"], st["clk"])
            non_filler_states.append(cur)
            steps.append(StepRecord(idx, nf_count, s, "swap_01", False, None, cur))
        elif s in ("swap b,c", "exchange b and c"):
            st["b"], st["c"] = st["c"], st["b"]
            nf_count += 1
            cur = (st["a"], st["b"], st["c"], st["clk"])
            non_filler_states.append(cur)
            steps.append(StepRecord(idx, nf_count, s, "swap_12", False, None, cur))
        elif s in ("if clk even then swap a,b", "when clk is even, exchange a and b"):
            taken = (st["clk"] % 2) == 0
            if taken:
                st["a"], st["b"] = st["b"], st["a"]
            nf_count += 1
            cur = (st["a"], st["b"], st["c"], st["clk"])
            non_filler_states.append(cur)
            steps.append(StepRecord(idx, nf_count, s, "if_clk_swap", False, taken, cur))
        elif s in ("if a even then swap b,c", "when a is even, exchange b and c"):
            taken = (st["a"] % 2) == 0
            if taken:
                st["b"], st["c"] = st["c"], st["b"]
            nf_count += 1
            cur = (st["a"], st["b"], st["c"], st["clk"])
            non_filler_states.append(cur)
            steps.append(StepRecord(idx, nf_count, s, "if_a_swap", False, taken, cur))
        else:
            cur = (st["a"], st["b"], st["c"], st["clk"])
            steps.append(StepRecord(idx, None, s, "filler", True, None, cur))

    final_state = (st["a"], st["b"], st["c"], st["clk"])
    gold_ans = "UNCERTAIN" if contradictory else f"{st['a']},{st['b']},{st['c']},{st['clk']}"
    gold_t1 = (
        f"contradiction: {contradiction_reason}"
        if contradictory
        else _format_program_think_tier1("py", final_state)
    )
    gold_t2 = (
        f"contradiction: {contradiction_reason}"
        if contradictory
        else _format_program_think_tier2("py", non_filler_states, final_state)
    )
    return ProgramTrace(
        domain="py",
        init_state=init_state,
        steps=tuple(steps),
        non_filler_states=tuple(non_filler_states),
        final_state=final_state,
        gold_ans=gold_ans,
        gold_think_tier1=gold_t1,
        gold_think_tier2=gold_t2,
        contradictory=contradictory,
        contradiction_reason=contradiction_reason,
    )


def simulate_story_trace(prompt: str) -> ProgramTrace | None:
    """Deterministically parses and simulates a ``story:`` prompt (standard or paraphrased)."""
    p = prompt.strip()
    if not p.startswith("story:"):
        return None
    body = p[len("story:") :].split("query", 1)[0]
    st = {"Ava": 0, "Ben": 0, "Zoe": 0, "dial": 0}
    clauses = [c.strip() for c in body.split(".") if c.strip()]
    if not clauses:
        return None

    for m_init in _RE_STORY_INIT.finditer(clauses[0]):
        st[m_init.group(1)] = int(m_init.group(2))
    init_state = (st["Ava"], st["Ben"], st["Zoe"], st["dial"])

    steps: list[StepRecord] = []
    non_filler_states: list[tuple[int, int, int, int]] = []
    contradictory = False
    contradiction_reason = ""
    nf_count = 0

    for idx, raw_c in enumerate(clauses[1:]):
        c = raw_c.strip()
        m_assert = _RE_STORY_ASSERT.match(c)
        if m_assert:
            var, expected = m_assert.group(1), int(m_assert.group(2))
            cur = (st["Ava"], st["Ben"], st["Zoe"], st["dial"])
            ok_assert = st[var] == expected
            if not ok_assert:
                contradictory = True
                contradiction_reason = f"assert {var}=={expected} failed (actual {st[var]})"
            steps.append(StepRecord(idx, None, c, "assert", False, ok_assert, cur))
            continue

        m_set = _RE_STORY_SET.match(c)
        if m_set:
            st[m_set.group(1)] = int(m_set.group(2))
            nf_count += 1
            cur = (st["Ava"], st["Ben"], st["Zoe"], st["dial"])
            non_filler_states.append(cur)
            steps.append(StepRecord(idx, nf_count, c, "set", False, None, cur))
            continue

        mt = _RE_STORY_TICK.match(c)
        if mt:
            st["dial"] = (st["dial"] + int(mt.group(1))) % 12
            nf_count += 1
            cur = (st["Ava"], st["Ben"], st["Zoe"], st["dial"])
            non_filler_states.append(cur)
            steps.append(StepRecord(idx, nf_count, c, "tick", False, None, cur))
        elif c in ("swap Ava,Ben", "exchange Ava and Ben"):
            st["Ava"], st["Ben"] = st["Ben"], st["Ava"]
            nf_count += 1
            cur = (st["Ava"], st["Ben"], st["Zoe"], st["dial"])
            non_filler_states.append(cur)
            steps.append(StepRecord(idx, nf_count, c, "swap_01", False, None, cur))
        elif c in ("swap Ben,Zoe", "exchange Ben and Zoe"):
            st["Ben"], st["Zoe"] = st["Zoe"], st["Ben"]
            nf_count += 1
            cur = (st["Ava"], st["Ben"], st["Zoe"], st["dial"])
            non_filler_states.append(cur)
            steps.append(StepRecord(idx, nf_count, c, "swap_12", False, None, cur))
        elif c in ("if Ava even then swap Ben,Zoe", "when Ava is even, exchange Ben and Zoe"):
            taken = (st["Ava"] % 2) == 0
            if taken:
                st["Ben"], st["Zoe"] = st["Zoe"], st["Ben"]
            nf_count += 1
            cur = (st["Ava"], st["Ben"], st["Zoe"], st["dial"])
            non_filler_states.append(cur)
            steps.append(StepRecord(idx, nf_count, c, "if_a_swap", False, taken, cur))
        elif c in ("if dial even then swap Ava,Ben", "when dial is even, exchange Ava and Ben"):
            taken = (st["dial"] % 2) == 0
            if taken:
                st["Ava"], st["Ben"] = st["Ben"], st["Ava"]
            nf_count += 1
            cur = (st["Ava"], st["Ben"], st["Zoe"], st["dial"])
            non_filler_states.append(cur)
            steps.append(StepRecord(idx, nf_count, c, "if_clk_swap", False, taken, cur))
        else:
            cur = (st["Ava"], st["Ben"], st["Zoe"], st["dial"])
            steps.append(StepRecord(idx, None, c, "filler", True, None, cur))

    final_state = (st["Ava"], st["Ben"], st["Zoe"], st["dial"])
    gold_ans = "UNCERTAIN" if contradictory else f"{st['Ava']},{st['Ben']},{st['Zoe']},{st['dial']}"
    gold_t1 = (
        f"contradiction: {contradiction_reason}"
        if contradictory
        else _format_program_think_tier1("story", final_state)
    )
    gold_t2 = (
        f"contradiction: {contradiction_reason}"
        if contradictory
        else _format_program_think_tier2("story", non_filler_states, final_state)
    )
    return ProgramTrace(
        domain="story",
        init_state=init_state,
        steps=tuple(steps),
        non_filler_states=tuple(non_filler_states),
        final_state=final_state,
        gold_ans=gold_ans,
        gold_think_tier1=gold_t1,
        gold_think_tier2=gold_t2,
        contradictory=contradictory,
        contradiction_reason=contradiction_reason,
    )


# ---------------------------------------------------------------------------
# Helpers for `<think>` Parsing & Verification
# ---------------------------------------------------------------------------

_RE_INDUCE_ARR = re.compile(r"\[([-\d,\s]+)\]")
_RE_INDUCE_THINK = re.compile(
    r"^rule\s+([a-zA-Z0-9_+ ]+?)\s*->\s*([-\d,\s]+(?:\s*->\s*[-\d,\s]+)*)$"
)
_RE_PY_END = re.compile(
    r"^clk=(-?\d+)\s+(even|odd)\s+a=(-?\d+)\s+b=(-?\d+)\s+c=(-?\d+)$"
)
_RE_STORY_END = re.compile(
    r"^dial=(-?\d+)\s+Ava=(-?\d+)\s+Ben=(-?\d+)\s+Zoe=(-?\d+)$"
)
_RE_CHECKPOINT = re.compile(r"^s(\d+):(-?\d+),(-?\d+),(-?\d+),(-?\d+)$")


def _clean_think_text(think_text: str) -> str:
    s = think_text.replace("<think>", "").replace("</think>", "").strip()
    return re.sub(r"\s+", " ", s)


def _clean_ans_text(ans_text: str) -> str:
    s = ans_text.replace("<ans>", "").replace("</ans>", "").strip()
    return s.replace(" ", "")


def _is_abstain(ans_clean: str) -> bool:
    return ans_clean.upper() in ABSTAIN_TOKENS


def _slot_accuracy(pred_ans: str, gold_ans: str) -> float:
    gp = gold_ans.split(",")
    pp = pred_ans.split(",")
    if not gp:
        return 0.0
    hits = sum(1 for i, gv in enumerate(gp) if i < len(pp) and pp[i] == gv)
    return hits / len(gp)


def parse_induce_prompt(prompt: str) -> tuple[list[tuple[list[int], list[int]]], list[int]] | None:
    """Extracts ``([(ex_i, out_i), ...], test_in)`` from an ``induce:`` prompt."""
    p = prompt.strip()
    if not p.startswith("induce:"):
        return None
    raw_arrs = _RE_INDUCE_ARR.findall(p)
    arrs: list[list[int]] = []
    for raw in raw_arrs:
        parts = [tok.strip() for tok in raw.split(",") if tok.strip()]
        if len(parts) != 3:
            return None
        try:
            arrs.append([int(x) for x in parts])
        except ValueError:
            return None
    if len(arrs) < 3 or len(arrs) % 2 != 1:
        return None
    pairs = [(arrs[i], arrs[i + 1]) for i in range(0, len(arrs) - 1, 2)]
    return pairs, arrs[-1]


def _parse_induce_think(
    think_clean: str, max_depth: int = 4
) -> tuple[list[str], list[list[int]]] | None:
    m = _RE_INDUCE_THINK.match(think_clean)
    if not m:
        return None
    raw_ops = [tok.strip() for tok in m.group(1).split(" then ") if tok.strip()]
    if not raw_ops or len(raw_ops) > max_depth:
        return None
    ops: list[str] = []
    for op_s in raw_ops:
        key = OP_ALIAS_TO_KEY.get(op_s)
        if key is None:
            return None
        ops.append(key)

    mid_chunks = [c.strip() for c in m.group(2).split("->")]
    mids: list[list[int]] = []
    for ch in mid_chunks:
        nums = [x.strip() for x in ch.split(",") if x.strip()]
        if len(nums) != 3:
            return None
        try:
            mids.append([int(x) for x in nums])
        except ValueError:
            return None
    return ops, mids


def _find_induce_gold_fallback(
    pairs: Sequence[tuple[list[int], list[int]]], tst: Sequence[int], max_depth: int = 3
) -> str | None:
    """Deterministic fallback search over <=3-op compositions when ``known_gold`` is omitted."""
    # Check for direct contradiction on identical inputs
    seen_io: dict[tuple[int, ...], tuple[int, ...]] = {}
    for inp, out in pairs:
        k_in = tuple(inp)
        v_out = tuple(out)
        if k_in in seen_io and seen_io[k_in] != v_out:
            return "UNCERTAIN"
        seen_io[k_in] = v_out

    keys = PRIMITIVE_KEYS
    for depth in range(1, max_depth + 1):
        if depth == 1:
            cands = ((k,) for k in keys)
        elif depth == 2:
            cands = ((k1, k2) for k1 in keys for k2 in keys)
        else:
            cands = ((k1, k2, k3) for k1 in keys for k2 in keys for k3 in keys)
        for ops in cands:
            if all(apply_composed_rule(inp, ops) == out for inp, out in pairs):
                return format_array_csv(apply_composed_rule(tst, ops))
    return None


def _diagnose_program_error_axis(
    trace: ProgramTrace,
    parsed_end: tuple[int, int, int, int] | None,
    first_err_step: int | None,
    pred_ans: str,
) -> tuple[str, str]:
    """Maps a program failure to canonical ``(error_type, skill_axis)``."""
    n_eff = len(trace.non_filler_states)
    if parsed_end is None:
        return "syntax_malformed", "think_ans_align"

    ea, eb, ec, eclk = parsed_end
    end_csv = f"{ea},{eb},{ec},{eclk}"
    if pred_ans != end_csv:
        return "think_ans_mismatch", "think_ans_align"

    ga, gb, gc, gclk = trace.final_state
    if first_err_step is not None and first_err_step >= 3:
        # Check whether the exact first failing op was conditional or clock
        if first_err_step < len(trace.non_filler_states):
            nf_ops = [s for s in trace.steps if not s.is_filler and s.op_type != "assert"]
            if first_err_step < len(nf_ops):
                op_t = nf_ops[first_err_step].op_type
                if op_t in ("if_clk_swap", "if_a_swap"):
                    return "cond_branch_error", "cond_branch"
                if op_t == "tick":
                    return "clock_mod12_error", "clock_mod12"
        return "long_horizon_drift", "long_horizon"

    has_cond = any(s.op_type in ("if_clk_swap", "if_a_swap") for s in trace.steps)
    has_filler = any(s.is_filler for s in trace.steps)
    clk_wrong = eclk != gclk
    abc_wrong = (ea, eb, ec) != (ga, gb, gc)

    if clk_wrong and not abc_wrong:
        return "clock_mod12_error", "clock_mod12"
    if abc_wrong and has_cond and sorted((ea, eb, ec)) == sorted((ga, gb, gc)):
        return "cond_branch_error", "cond_branch"
    if abc_wrong and sorted((ea, eb, ec)) == sorted((ga, gb, gc)):
        return "swap_order_error", "swap_order"
    if has_filler and n_eff <= 1 and (abc_wrong or clk_wrong):
        return "filler_drift_error", "filler_drift"
    if n_eff >= 6:
        return "long_horizon_drift", "long_horizon"
    if clk_wrong:
        return "clock_mod12_error", "clock_mod12"
    return "swap_order_error", "swap_order"


# ---------------------------------------------------------------------------
# Main Verification Entrypoints
# ---------------------------------------------------------------------------

def _verify_induce(
    prompt: str,
    think_clean: str,
    ans_clean: str,
    known_gold: str | None,
    mode: str,
    max_depth: int = 4,
) -> VerificationResult:
    parsed_p = parse_induce_prompt(prompt)
    if parsed_p is None:
        return VerificationResult(
            domain="induce",
            mode=mode,
            ans_ok=False,
            proc_ok=False,
            accepted=False,
            process_score=0.0,
            reward=0.0,
            step_scores=(),
            first_error_step=0,
            error_type="prompt_unparseable",
            skill_axis="induce_rule_id",
            canonical_think=think_clean,
            pred_ans=ans_clean,
            gold_ans=(known_gold or "").strip().replace(" ", ""),
            think_len_chars=len(think_clean),
            abstained=_is_abstain(ans_clean),
        )

    pairs, tst = parsed_p
    gold_clean = (
        known_gold.strip().replace(" ", "")
        if known_gold is not None
        else (_find_induce_gold_fallback(pairs, tst) or "")
    )
    abstained = _is_abstain(ans_clean)
    if gold_clean == "UNCERTAIN":
        ok = abstained
        return VerificationResult(
            domain="induce",
            mode=mode,
            ans_ok=ok,
            proc_ok=ok,
            accepted=ok,
            process_score=1.0 if ok else 0.0,
            reward=1.0 if ok else -0.2,
            step_scores=(1.0 if ok else 0.0,),
            first_error_step=None if ok else 0,
            error_type="abstain_ok" if ok else "failed_to_abstain",
            skill_axis=None if ok else "induce_rule_id",
            canonical_think=think_clean,
            pred_ans=ans_clean,
            gold_ans=gold_clean,
            think_len_chars=len(think_clean),
            abstained=abstained,
        )

    ans_ok = bool(gold_clean) and (ans_clean == gold_clean)
    slot_acc = _slot_accuracy(ans_clean, gold_clean) if gold_clean else 0.0

    parsed_th = _parse_induce_think(think_clean, max_depth=max_depth)
    if parsed_th is None:
        proc_score = 0.20 * float(ans_ok)
        reward = 0.20 * float(ans_ok) - (0.20 if ans_ok else 0.0)
        accepted = ans_ok if mode == "outcome_only" else False
        return VerificationResult(
            domain="induce",
            mode=mode,
            ans_ok=ans_ok,
            proc_ok=False,
            accepted=accepted,
            process_score=proc_score,
            reward=reward,
            step_scores=(0.0,),
            first_error_step=0,
            error_type="syntax_malformed",
            skill_axis="think_ans_align",
            canonical_think=think_clean,
            pred_ans=ans_clean,
            gold_ans=gold_clean,
            think_len_chars=len(think_clean),
            abstained=abstained,
        )

    ops, mids = parsed_th
    demo_hits = [1.0 if apply_composed_rule(inp, ops) == out else 0.0 for inp, out in pairs]
    demo_frac = sum(demo_hits) / max(1, len(demo_hits))
    demo_ok = all(h == 1.0 for h in demo_hits)

    # Verify every intermediate state reported in `<think>` against `apply(tst, ops[:k])`
    true_trace = apply_composed_trace(tst, ops)
    expected_mids = true_trace[:-1] if len(ops) > 1 else true_trace[:1]
    # Support both v1.0 Tier-1 (1 mid = apply(tst, ops[:1])) and Tier-2 (all len(ops)-1 mids)
    if len(mids) == 1:
        mid_hits = [1.0 if mids[0] == true_trace[0] else 0.0]
    elif len(mids) == len(expected_mids):
        mid_hits = [1.0 if mids[i] == expected_mids[i] else 0.0 for i in range(len(mids))]
    else:
        k_cmp = min(len(mids), len(true_trace))
        mid_hits = [1.0 if mids[i] == true_trace[i] else 0.0 for i in range(k_cmp)]
        mid_hits.append(0.0)  # length mismatch penalty

    mid_frac = sum(mid_hits) / max(1, len(mid_hits))
    mid_ok = all(h == 1.0 for h in mid_hits)

    pred_from_ops = format_array_csv(true_trace[-1])
    think_ans_align = pred_from_ops == ans_clean

    # Process is strictly valid iff: syntax valid + explains ALL demos + intermediate trace valid + consistent with ans
    proc_ok = demo_ok and mid_ok and think_ans_align
    full_ok = proc_ok and ans_ok

    if full_ok:
        proc_score = 1.0
        reward = 1.0
        err_type = "ok"
        skill_axis = None
        first_err: int | None = None
    else:
        proc_score = (
            0.10
            + 0.30 * demo_frac
            + 0.25 * mid_frac
            + 0.15 * float(think_ans_align)
            + 0.20 * (0.5 * slot_acc + 0.5 * float(ans_ok))
        )
        # Shaped reward in [-0.2, 0.5] when incomplete; penalize lucky-ans/wrong-think contradictions
        contradiction_pen = 0.20 if (ans_ok and not proc_ok) or (not think_ans_align) else 0.0
        reward = max(-0.2, 0.5 * proc_score - contradiction_pen)
        if not demo_ok:
            err_type = "wrong_rule_demo_fail"
            skill_axis = "induce_rule_id"
            first_err = 0
        elif not mid_ok:
            err_type = "intermediate_exec_error"
            skill_axis = "induce_comp_exec"
            first_err = next((i for i, h in enumerate(mid_hits) if h < 1.0), 0)
        elif not think_ans_align:
            err_type = "think_ans_mismatch"
            skill_axis = "think_ans_align"
            first_err = len(ops) - 1
        else:
            err_type = "ans_slot_error"
            skill_axis = "induce_comp_exec"
            first_err = len(ops) - 1

    if mode == "outcome_only":
        accepted = ans_ok
    else:
        # Both `process_strict` and `process_shaped` strictly require `full_ok`
        # for acceptance; `process_shaped` shapes continuous `reward` only!
        accepted = full_ok

    canon_ops = " then ".join(KEY_TO_OP_NAME[k] for k in ops)
    canon_mids = " -> ".join(format_array_csv(m) for m in mids)
    canon_think = f"rule {canon_ops} -> {canon_mids}"

    return VerificationResult(
        domain="induce",
        mode=mode,
        ans_ok=ans_ok,
        proc_ok=proc_ok,
        accepted=accepted,
        process_score=round(proc_score, 6),
        reward=round(reward, 6),
        step_scores=tuple(demo_hits + mid_hits),
        first_error_step=first_err,
        error_type=err_type,
        skill_axis=skill_axis,
        canonical_think=canon_think,
        pred_ans=ans_clean,
        gold_ans=gold_clean,
        think_len_chars=len(think_clean),
        abstained=abstained,
    )


def _verify_program(
    prompt: str,
    think_clean: str,
    ans_clean: str,
    known_gold: str | None,
    mode: str,
    trace_tier: str = "auto",
) -> VerificationResult:
    trace = simulate_py_trace(prompt) if prompt.strip().startswith("py:") else simulate_story_trace(prompt)
    domain = "py" if prompt.strip().startswith("py:") else "story"
    abstained = _is_abstain(ans_clean)

    if trace is None:
        gold_fb = (known_gold or "").strip().replace(" ", "")
        return VerificationResult(
            domain=domain,
            mode=mode,
            ans_ok=False,
            proc_ok=False,
            accepted=False,
            process_score=0.0,
            reward=0.0,
            step_scores=(),
            first_error_step=0,
            error_type="prompt_unparseable",
            skill_axis="think_ans_align",
            canonical_think=think_clean,
            pred_ans=ans_clean,
            gold_ans=gold_fb,
            think_len_chars=len(think_clean),
            abstained=abstained,
        )

    gold_clean = trace.gold_ans
    if trace.contradictory:
        ok = abstained
        return VerificationResult(
            domain=domain,
            mode=mode,
            ans_ok=ok,
            proc_ok=ok,
            accepted=ok,
            process_score=1.0 if ok else 0.0,
            reward=1.0 if ok else -0.2,
            step_scores=(1.0 if ok else 0.0,),
            first_error_step=None if ok else 0,
            error_type="abstain_ok" if ok else "failed_to_abstain",
            skill_axis=None if ok else "cond_branch",
            canonical_think=think_clean,
            pred_ans=ans_clean,
            gold_ans=gold_clean,
            think_len_chars=len(think_clean),
            abstained=abstained,
        )

    ans_ok = ans_clean == gold_clean
    slot_acc = _slot_accuracy(ans_clean, gold_clean)

    # Parse Tier-1 (`clk=...`) OR Tier-2 (`s1:a,b,c,clk ; ... ; end:clk=...`)
    checkpoints: list[tuple[int, tuple[int, int, int, int]]] = []
    end_part = think_clean
    has_tier2_syntax = ("end:" in think_clean) or think_clean.startswith("s")
    syntax_ok = True

    if "end:" in think_clean:
        segments = [seg.strip() for seg in think_clean.split(";") if seg.strip()]
        if not segments or not segments[-1].startswith("end:"):
            syntax_ok = False
        else:
            end_part = segments[-1][len("end:") :].strip()
            prev_k = 0
            for seg in segments[:-1]:
                mc = _RE_CHECKPOINT.match(seg)
                if not mc:
                    syntax_ok = False
                    break
                k_idx = int(mc.group(1))
                if k_idx <= prev_k or k_idx > len(trace.non_filler_states):
                    syntax_ok = False
                    break
                prev_k = k_idx
                checkpoints.append(
                    (k_idx, (int(mc.group(2)), int(mc.group(3)), int(mc.group(4)), int(mc.group(5))))
                )
    elif trace_tier == "tier2" and len(trace.non_filler_states) > 0:
        # Strict Tier-2 requested, but no intermediate checkpoints provided
        syntax_ok = False

    parsed_end: tuple[int, int, int, int] | None = None
    parity_ok = True
    if syntax_ok:
        if domain == "py":
            me = _RE_PY_END.match(end_part)
            if me:
                eclk, epar, ea, eb, ec = (
                    int(me.group(1)),
                    me.group(2),
                    int(me.group(3)),
                    int(me.group(4)),
                    int(me.group(5)),
                )
                parity_ok = epar == ("even" if eclk % 2 == 0 else "odd")
                parsed_end = (ea, eb, ec, eclk)
            else:
                syntax_ok = False
        else:
            me = _RE_STORY_END.match(end_part)
            if me:
                edial, eava, eben, ezoe = (
                    int(me.group(1)),
                    int(me.group(2)),
                    int(me.group(3)),
                    int(me.group(4)),
                )
                parsed_end = (eava, eben, ezoe, edial)
            else:
                syntax_ok = False

    # Verify intermediate checkpoints (if present) and final state
    step_hits: list[float] = []
    first_err_step: int | None = None
    for k_idx, pred_st in checkpoints:
        true_st = trace.non_filler_states[k_idx - 1]
        ok_step = pred_st == true_st
        step_hits.append(1.0 if ok_step else 0.0)
        if not ok_step and first_err_step is None:
            first_err_step = k_idx - 1

    final_think_ok = (parsed_end == trace.final_state) and parity_ok
    if checkpoints:
        # Prefix accuracy up to first divergence (rewards faithful prefix chains)
        prefix_ok = 0
        for h in step_hits:
            if h == 1.0:
                prefix_ok += 1
            else:
                break
        prefix_step_acc = prefix_ok / len(step_hits)
        step_hits.append(1.0 if final_think_ok else 0.0)
    else:
        # Tier-1: score register-level match on final state in `<think>`
        if parsed_end is not None:
            reg_hits = sum(
                1 for p_v, g_v in zip(parsed_end, trace.final_state) if p_v == g_v
            )
            prefix_step_acc = (reg_hits / 4.0) * (1.0 if parity_ok else 0.75)
            step_hits = [1.0 if final_think_ok else 0.0]
        else:
            prefix_step_acc = 0.0
            step_hits = [0.0]

    think_ans_align = (
        parsed_end is not None
        and ans_clean == f"{parsed_end[0]},{parsed_end[1]},{parsed_end[2]},{parsed_end[3]}"
    )

    checkpoints_all_ok = all(h == 1.0 for h in step_hits)
    require_checkpoints_ok = (not (trace_tier == "tier2" and len(trace.non_filler_states) > 0)) or bool(checkpoints)
    proc_ok = syntax_ok and parity_ok and checkpoints_all_ok and final_think_ok and think_ans_align and require_checkpoints_ok
    full_ok = proc_ok and ans_ok

    if full_ok:
        proc_score = 1.0
        reward = 1.0
        err_type = "ok"
        skill_axis = None
        first_err_step = None
    else:
        proc_score = (
            0.10 * float(syntax_ok)
            + 0.35 * prefix_step_acc
            + 0.15 * float(parity_ok and think_ans_align)
            + 0.20 * slot_acc
            + 0.20 * float(ans_ok)
        )
        contradiction_pen = 0.20 if (ans_ok and not proc_ok) or (syntax_ok and not think_ans_align) else 0.0
        reward = max(-0.2, 0.5 * proc_score - contradiction_pen)
        err_type, skill_axis = _diagnose_program_error_axis(trace, parsed_end, first_err_step, ans_clean)
        if first_err_step is None:
            first_err_step = max(0, len(trace.non_filler_states) - 1)

    if mode == "outcome_only":
        accepted = ans_ok
    else:
        # Both `process_strict` and `process_shaped` strictly require `full_ok`
        # for acceptance; `process_shaped` shapes continuous `reward` only!
        accepted = full_ok

    return VerificationResult(
        domain=domain,
        mode=mode,
        ans_ok=ans_ok,
        proc_ok=proc_ok,
        accepted=accepted,
        process_score=round(proc_score, 6),
        reward=round(reward, 6),
        step_scores=tuple(step_hits),
        first_error_step=first_err_step,
        error_type=err_type,
        skill_axis=skill_axis,
        canonical_think=think_clean,
        pred_ans=ans_clean,
        gold_ans=gold_clean,
        think_len_chars=len(think_clean),
        abstained=abstained,
    )


def _verify_reason(
    think_clean: str,
    ans_clean: str,
    known_gold: str | None,
    mode: str,
) -> VerificationResult:
    gold_clean = (known_gold or "").strip().replace(" ", "")
    abstained = _is_abstain(ans_clean)
    ans_ok = False
    if known_gold is not None:
        try:
            ans_ok = json.loads(ans_clean) == json.loads(known_gold)
        except Exception:
            ans_ok = ans_clean == gold_clean

    toks = think_clean.split()
    has_text = len(toks) >= 3
    uniq_ratio = (len(set(toks)) / len(toks)) if toks else 0.0
    # Detect 4-gram repetition loops
    no_loop = True
    if len(toks) >= 8:
        ngrams = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
        no_loop = len(set(ngrams)) >= max(1, int(0.6 * len(ngrams)))
    proc_ok = has_text and (uniq_ratio >= 0.45) and no_loop

    full_ok = ans_ok and proc_ok
    proc_score = 1.0 if full_ok else (0.5 * float(proc_ok) + 0.5 * float(ans_ok))
    reward = 1.0 if full_ok else max(-0.2, 0.5 * proc_score - (0.2 if ans_ok and not proc_ok else 0.0))
    accepted = ans_ok if mode == "outcome_only" else full_ok

    return VerificationResult(
        domain="ai_verifiable",
        mode=mode,
        ans_ok=ans_ok,
        proc_ok=proc_ok,
        accepted=accepted,
        process_score=round(proc_score, 6),
        reward=round(reward, 6),
        step_scores=(1.0 if proc_ok else 0.0, 1.0 if ans_ok else 0.0),
        first_error_step=None if full_ok else 0,
        error_type="ok" if full_ok else ("syntax_malformed" if not proc_ok else "ans_slot_error"),
        skill_axis=None if full_ok else "think_ans_align",
        canonical_think=think_clean,
        pred_ans=ans_clean,
        gold_ans=gold_clean,
        think_len_chars=len(think_clean),
        abstained=abstained,
    )


def verify_trace(
    prompt: str,
    think_text: str,
    ans_text: str,
    *,
    known_gold: str | None = None,
    mode: str = "process_strict",
    trace_tier: str = "auto",
    max_induce_depth: int = 4,
) -> VerificationResult:
    """Deterministically verifies ``(prompt, <think>, <ans>)`` across all domains."""
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid mode {mode!r}; expected one of {sorted(VALID_MODES)}")
    if trace_tier not in VALID_TRACE_TIERS:
        raise ValueError(f"Invalid trace_tier {trace_tier!r}; expected one of {sorted(VALID_TRACE_TIERS)}")

    p = prompt.strip()
    think_clean = _clean_think_text(think_text)
    ans_clean = _clean_ans_text(ans_text)

    if p.startswith("induce:"):
        return _verify_induce(p, think_clean, ans_clean, known_gold, mode, max_depth=max_induce_depth)
    if p.startswith("py:") or p.startswith("story:"):
        return _verify_program(p, think_clean, ans_clean, known_gold, mode, trace_tier=trace_tier)
    return _verify_reason(think_clean, ans_clean, known_gold, mode)


def verify_prompt_only_self_consistency(
    prompt: str, think_text: str, ans_text: str, max_induce_depth: int = 4
) -> tuple[bool, float]:
    """Strictly test-time-legal self-consistency check (ZERO oracle gold, ZERO py/story simulator).

    - ``induce:`` executes the model's OWN hypothesized rule from ``<think>`` on the
      prompt's visible demonstration pairs and verifies ``<think>``->``<ans>`` consistency.
    - ``py:`` / ``story:`` verifies ONLY ``<think>`` syntax, parity self-consistency,
      and ``<think>`` final state matching ``<ans>`` (never executes the prompt!).
    """
    p = prompt.strip()
    th = _clean_think_text(think_text)
    ans = _clean_ans_text(ans_text)

    if p.startswith("induce:"):
        parsed_p = parse_induce_prompt(p)
        parsed_th = _parse_induce_think(th, max_depth=max_induce_depth)
        if parsed_p is None or parsed_th is None:
            return False, 0.0
        pairs, tst = parsed_p
        ops, mids = parsed_th
        demo_hits = [1.0 if apply_composed_rule(inp, ops) == out else 0.0 for inp, out in pairs]
        demo_frac = sum(demo_hits) / max(1, len(demo_hits))
        trace = apply_composed_trace(tst, ops)
        if len(mids) == 1:
            mid_ok = mids[0] == trace[0]
        elif len(mids) == max(1, len(ops) - 1):
            exp = trace[:-1] if len(ops) > 1 else trace[:1]
            mid_ok = mids == exp
        else:
            mid_ok = False
        ans_align = format_array_csv(trace[-1]) == ans
        ok = (demo_frac == 1.0) and mid_ok and ans_align
        score = 0.55 * demo_frac + 0.25 * float(mid_ok) + 0.20 * float(ans_align)
        return ok, round(score, 6)

    if p.startswith("py:") or p.startswith("story:"):
        end_part = th.split("end:", 1)[1].strip() if "end:" in th else th
        if p.startswith("py:"):
            me = _RE_PY_END.match(end_part)
            if not me:
                return False, 0.0
            eclk, epar, ea, eb, ec = (
                int(me.group(1)),
                me.group(2),
                int(me.group(3)),
                int(me.group(4)),
                int(me.group(5)),
            )
            par_ok = epar == ("even" if eclk % 2 == 0 else "odd")
            ans_align = ans == f"{ea},{eb},{ec},{eclk}"
            ok = par_ok and ans_align
            return ok, round(0.4 + 0.3 * float(par_ok) + 0.3 * float(ans_align), 6)
        me = _RE_STORY_END.match(end_part)
        if not me:
            return False, 0.0
        edial, eava, eben, ezoe = (
            int(me.group(1)),
            int(me.group(2)),
            int(me.group(3)),
            int(me.group(4)),
        )
        ans_align = ans == f"{eava},{eben},{ezoe},{edial}"
        return ans_align, round(0.5 + 0.5 * float(ans_align), 6)

    toks = th.split()
    ok = len(toks) >= 3 and len(ans) > 0
    return ok, (1.0 if ok else 0.0)


def select_best_rollout(
    results: Sequence[VerificationResult],
    mean_logprobs: Sequence[float] | None = None,
    *,
    allow_length_hack: bool = False,
) -> int | None:
    """Selects winning rollout index without length reward hacking.

    - Default (``allow_length_hack=False``): keeps ``r.accepted`` rollouts and
      ranks by highest ``mean_logprob`` (tie-broken by shortest canonical ``<think>``).
    - Legacy ablation (``allow_length_hack=True``): reproduces v1.0's buggy
      ``max(wins, key=len)`` over ``ans_ok`` rollouts.
    """
    if allow_length_hack:
        wins = [i for i, r in enumerate(results) if r.ans_ok]
        if not wins:
            return None
        return max(wins, key=lambda i: results[i].think_len_chars)

    accepted = [i for i, r in enumerate(results) if r.accepted]
    if not accepted:
        return None
    if mean_logprobs is not None:
        return max(
            accepted,
            key=lambda i: (float(mean_logprobs[i]), -results[i].think_len_chars),
        )
    return min(accepted, key=lambda i: (results[i].think_len_chars, i))


def select_near_miss_failure(
    results: Sequence[VerificationResult],
) -> int | None:
    """Selects the highest partial-credit failed rollout for contrastive DPO/SimPO."""
    fails = [i for i, r in enumerate(results) if not r.accepted]
    if not fails:
        return None
    return max(fails, key=lambda i: (results[i].process_score, -results[i].think_len_chars))


def split_think_and_ans(text: str) -> tuple[str, str]:
    """Extracts ``(think, ans)`` substrings from a decoded AR or diffusion response."""
    th = ""
    an = ""
    if "<think>" in text:
        after_th = text.split("<think>", 1)[1]
        if "</think>" in after_th:
            th, rest = after_th.split("</think>", 1)
        else:
            th, rest = after_th, ""
    else:
        rest = text

    src = rest if "<ans>" in rest else text
    if "<ans>" in src:
        after_an = src.split("<ans>", 1)[1]
        an = after_an.split("</ans>", 1)[0] if "</ans>" in after_an else after_an
    return _clean_think_text(th), _clean_ans_text(an)
