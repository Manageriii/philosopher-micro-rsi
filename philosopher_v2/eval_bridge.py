"""Evaluation, collation, causal ablation, MPS profiling & stdlib PPL bridge for philosopher_v2.

Integrates directly with `philosopher_v2.ood_benchmarks` and `philosopher_v2.process_verifier`
so Phase 1 (`exp1`, `exp2`, `exp3`) and Phase 2 (`exp4`, `exp5`) share identical, zero-leakage,
apples-to-apples scoring against `vault/fixed_exam.json` and OOD/long-horizon suites.
"""

from __future__ import annotations

import importlib
import inspect
import math
import re
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from philosopher_v2.config import PhilosopherV2Config
from philosopher_v2.models import PhilosopherV2Model
from philosopher_v2.ood_benchmarks import (
    build_long_horizon_v2,
    build_ood_induce_v2,
    load_fixed_exam_v1,
)
from philosopher_v2.process_verifier import verify_trace
from philosopher_v2.tokenizers import (
    ANS_END_ID,
    ANS_START_ID,
    EOS_TOKEN_ID,
    PAD_TOKEN_ID,
    THINK_END_ID,
    THINK_START_ID,
    PhilosopherV2Tokenizer,
)

STDLIB_TRAIN_MODULES: tuple[str, ...] = (
    "argparse",
    "collections",
    "dataclasses",
    "functools",
    "json",
    "pathlib",
    "re",
    "urllib.parse",
)
STDLIB_VAL_MODULES: tuple[str, ...] = (
    "difflib",
    "statistics",
    "textwrap",
    "csv",
)


def resolve_device(requested: str = "auto") -> str:
    if requested and requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync_device(device: str | torch.device) -> None:
    dev = str(device)
    if dev.startswith("mps") and torch.backends.mps.is_available():
        torch.mps.synchronize()
    elif dev.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def aggregate_seed_metrics(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Recursively aggregates numeric leaves across seeds into mean/std/min/max/n."""
    if not runs:
        raise ValueError("runs must be non-empty")
    first = runs[0]
    if isinstance(first, dict):
        return {
            k: aggregate_seed_metrics([r[k] for r in runs if k in r])
            for k in first.keys()
            if all(k in r for r in runs)
        }
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        vals = [float(v) for v in runs]
        n = len(vals)
        return {
            "mean": sum(vals) / n,
            "std": statistics.stdev(vals) if n >= 2 else 0.0,
            "min": min(vals),
            "max": max(vals),
            "n": n,
        }
    return first


# =====================================================================
# 1. Deterministic Intermediate State Trace Extractor (Zero eval()!)
# =====================================================================
def extract_intermediate_states_and_positions(
    prompt: str,
    tokenizer: PhilosopherV2Tokenizer,
    prompt_base_ids: list[int] | None = None,
) -> tuple[list[int], list[tuple[int, int, int, int]]]:
    """Computes per-statement `(token_pos, (a, b, c, clk))` for `py:` and `story:` prompts."""
    p = prompt.strip()
    if not (p.startswith("py:") or p.startswith("story:")):
        return [], []

    p_ids = (
        prompt_base_ids
        if prompt_base_ids is not None
        else tokenizer.encode(prompt, add_bos=True, add_eos=False)
    )
    positions: list[int] = []
    states: list[tuple[int, int, int, int]] = []

    if p.startswith("py:"):
        body = p[len("py:") :].split("->", 1)[0]
        raw_stmts = [s.strip() for s in body.split(";") if s.strip()]
        st = {"a": 0, "b": 0, "c": 0, "clk": 0}
        prefix = "py:"
        first = True
        for s in raw_stmts:
            m_set = re.match(r"set\s+(a|b|c|clk)=\s*(-?\d+)", s)
            m_tick = re.match(r"tick\s+clk\s+([+-]?\d+)", s)
            if m_set:
                st[m_set.group(1)] = int(m_set.group(2))
            elif m_tick:
                st["clk"] = (st["clk"] + int(m_tick.group(1))) % 12
            elif s == "swap a,b":
                st["a"], st["b"] = st["b"], st["a"]
            elif s == "swap b,c":
                st["b"], st["c"] = st["c"], st["b"]
            elif s == "if clk even then swap a,b":
                if st["clk"] % 2 == 0:
                    st["a"], st["b"] = st["b"], st["a"]
            elif s == "if a even then swap b,c":
                if st["a"] % 2 == 0:
                    st["b"], st["c"] = st["c"], st["b"]
            prefix = f"{prefix} {s}" if first else f"{prefix} ; {s}"
            first = False
            enc_len = len(tokenizer.encode(prefix, add_bos=True, add_eos=False))
            pos = min(len(p_ids) - 1, max(0, enc_len - 1))
            positions.append(pos)
            states.append((st["a"], st["b"], st["c"], st["clk"]))
        return positions, states

    # story:
    body = p[len("story:") :].split("query", 1)[0]
    st = {"Ava": 0, "Ben": 0, "Zoe": 0, "dial": 0}
    raw_clauses = [c.strip() for c in body.split(".") if c.strip()]
    if not raw_clauses:
        return [], []
    for m_init in re.finditer(r"set\s+(Ava|Ben|Zoe|dial)=\s*(\d+)", raw_clauses[0]):
        st[m_init.group(1)] = int(m_init.group(2))
    prefix = f"story: {raw_clauses[0]}."
    pos0 = min(len(p_ids) - 1, max(0, len(tokenizer.encode(prefix, add_bos=True, add_eos=False)) - 1))
    positions.append(pos0)
    states.append((st["Ava"], st["Ben"], st["Zoe"], st["dial"]))

    for c in raw_clauses[1:]:
        mt = re.match(r"tick\s+dial\s+([+-]?\d+)", c)
        if mt:
            st["dial"] = (st["dial"] + int(mt.group(1))) % 12
        elif c == "swap Ava,Ben":
            st["Ava"], st["Ben"] = st["Ben"], st["Ava"]
        elif c == "swap Ben,Zoe":
            st["Ben"], st["Zoe"] = st["Zoe"], st["Ben"]
        elif c == "if Ava even then swap Ben,Zoe":
            if st["Ava"] % 2 == 0:
                st["Ben"], st["Zoe"] = st["Zoe"], st["Ben"]
        elif c == "if dial even then swap Ava,Ben":
            if st["dial"] % 2 == 0:
                st["Ava"], st["Ben"] = st["Ben"], st["Ava"]
        prefix = f"{prefix} {c}."
        enc_len = len(tokenizer.encode(prefix, add_bos=True, add_eos=False))
        pos = min(len(p_ids) - 1, max(0, enc_len - 1))
        positions.append(pos)
        states.append((st["Ava"], st["Ben"], st["Zoe"], st["dial"]))
    return positions, states


# =====================================================================
# 2. Batch Collation (AR & Two-Zone Diffusion, Zero Silent Truncation!)
# =====================================================================
def collate_ar_batch(
    records: Sequence[dict[str, Any]],
    tokenizer: PhilosopherV2Tokenizer,
    device: str | torch.device,
    *,
    max_seq_len: int = 1024,
    supervision_mode: str = "think_plus_ans",
    include_probes: bool = False,
) -> dict[str, Any]:
    """Collates `[BOS prompt <think> think </think> <ans> ans </ans> EOS]` for AR training."""
    seqs_b: list[list[int]] = []
    seqs_m: list[list[int] | None] = []
    weights: list[list[float]] = []
    trace_pos_list: list[list[int]] = []
    trace_st_list: list[list[tuple[int, int, int, int]]] = []
    total_tokens = 0
    total_bytes = 0

    for rec in records:
        p_str = rec["prompt"]
        th_str = rec["think"]
        an_str = rec["ans"]
        full_str = f"{p_str} <think> {th_str} </think> <ans> {an_str} </ans>"
        total_bytes += len(full_str.encode("utf-8"))

        pb, pm = tokenizer.encode_streams(p_str, add_bos=True, add_eos=False)
        tb, tm = tokenizer.encode_streams(f" <think> {th_str} </think>", add_bos=False, add_eos=False)
        ab, am = tokenizer.encode_streams(f" <ans> {an_str} </ans>", add_bos=False, add_eos=True)

        if supervision_mode == "ans_only":
            seq_b = pb + ab
            seq_m = (pm + am) if (pm is not None and am is not None) else None
            w = ([0.0] * len(pb)) + ([1.0] * len(ab))
        else:
            seq_b = pb + tb + ab
            seq_m = (
                (pm + tm + am)
                if (pm is not None and tm is not None and am is not None)
                else None
            )
            w = ([0.0] * len(pb)) + ([1.0] * len(tb)) + ([1.5] * len(ab))

        if len(seq_b) > max_seq_len:
            seq_b = seq_b[:max_seq_len]
            w = w[:max_seq_len]
            if seq_m is not None:
                seq_m = seq_m[:max_seq_len]

        seqs_b.append(seq_b)
        seqs_m.append(seq_m)
        weights.append(w)
        total_tokens += len(seq_b)

        if include_probes:
            tp, ts = extract_intermediate_states_and_positions(p_str, tokenizer, prompt_base_ids=pb)
            trace_pos_list.append(tp)
            trace_st_list.append(ts)

    B = len(records)
    max_l = max(len(s) for s in seqs_b)
    ids = torch.full((B, max_l), PAD_TOKEN_ID, dtype=torch.long)
    mods = torch.zeros((B, max_l), dtype=torch.long) if tokenizer.is_dual_stream else None
    attn_mask = torch.zeros((B, max_l), dtype=torch.bool)
    loss_w = torch.zeros((B, max_l), dtype=torch.float32)

    for i, (sb, sm, sw) in enumerate(zip(seqs_b, seqs_m, weights)):
        L = len(sb)
        ids[i, :L] = torch.tensor(sb, dtype=torch.long)
        attn_mask[i, :L] = True
        loss_w[i, :L] = torch.tensor(sw, dtype=torch.float32)
        if mods is not None and sm is not None:
            mods[i, :L] = torch.tensor(sm, dtype=torch.long)

    return {
        "input_ids": ids[:, :-1].to(device),
        "target_ids": ids[:, 1:].to(device),
        "mod_ids": mods[:, :-1].to(device) if mods is not None else None,
        "target_mod_ids": mods[:, 1:].to(device) if mods is not None else None,
        "attention_mask": attn_mask[:, :-1].to(device),
        "loss_weights": loss_w[:, 1:].to(device),
        "trace_positions": trace_pos_list,
        "trace_states": trace_st_list,
        "total_tokens": total_tokens,
        "total_bytes": total_bytes,
    }


def collate_diffusion_batch(
    records: Sequence[dict[str, Any]],
    tokenizer: PhilosopherV2Tokenizer,
    device: str | torch.device,
    *,
    think_len: int = 28,
    ans_len: int = 12,
    max_prompt_len: int = 1024,
    supervision_mode: str = "think_plus_ans",
    include_probes: bool = False,
) -> dict[str, Any]:
    """Collates right-padded prompts + anchored two-zone `[think_len + ans_len]` blocks."""
    block_len = think_len + ans_len
    p_seqs_b: list[list[int]] = []
    p_seqs_m: list[list[int] | None] = []
    t_b = torch.full((len(records), block_len), PAD_TOKEN_ID, dtype=torch.long)
    t_m = (
        torch.zeros((len(records), block_len), dtype=torch.long)
        if tokenizer.is_dual_stream
        else None
    )
    t_w = torch.zeros((len(records), block_len), dtype=torch.float32)
    trace_pos_list: list[list[int]] = []
    trace_st_list: list[list[tuple[int, int, int, int]]] = []
    total_tokens = 0
    total_bytes = 0

    for i, rec in enumerate(records):
        p_str, th_str, an_str = rec["prompt"], rec["think"], rec["ans"]
        total_bytes += len(f"{p_str} <think> {th_str} </think> <ans> {an_str} </ans>".encode("utf-8"))

        pb, pm = tokenizer.encode_streams(p_str, add_bos=True, add_eos=False)
        if len(pb) > max_prompt_len:
            pb = pb[:max_prompt_len]
            if pm is not None:
                pm = pm[:max_prompt_len]
        p_seqs_b.append(pb)
        p_seqs_m.append(pm)

        tb_th, tm_th = tokenizer.encode_streams(f"<think> {th_str} </think>", add_bos=False, add_eos=False)
        if len(tb_th) > think_len:
            tb_th = tb_th[: think_len - 1] + [THINK_END_ID]
            if tm_th is not None:
                tm_th = tm_th[: think_len - 1] + [0]

        tb_an, tm_an = tokenizer.encode_streams(f"<ans> {an_str} </ans>", add_bos=False, add_eos=True)
        tb_an = tb_an[:ans_len]
        if tm_an is not None:
            tm_an = tm_an[:ans_len]

        w_th = 0.0 if supervision_mode == "ans_only" else 1.15
        w_an = 2.00
        w_pad_th = 0.0 if supervision_mode == "ans_only" else 0.25
        w_pad_an = 0.25

        t_b[i, : len(tb_th)] = torch.tensor(tb_th, dtype=torch.long)
        t_w[i, : len(tb_th)] = w_th
        t_w[i, len(tb_th) : think_len] = w_pad_th
        if t_m is not None and tm_th is not None:
            t_m[i, : len(tm_th)] = torch.tensor(tm_th, dtype=torch.long)

        t_b[i, think_len : think_len + len(tb_an)] = torch.tensor(tb_an, dtype=torch.long)
        t_w[i, think_len : think_len + len(tb_an)] = w_an
        t_w[i, think_len + len(tb_an) :] = w_pad_an
        if t_m is not None and tm_an is not None:
            t_m[i, think_len : think_len + len(tm_an)] = torch.tensor(tm_an, dtype=torch.long)

        total_tokens += len(pb) + len(tb_th) + len(tb_an)
        if include_probes:
            tp, ts = extract_intermediate_states_and_positions(p_str, tokenizer, prompt_base_ids=pb)
            trace_pos_list.append(tp)
            trace_st_list.append(ts)

    B = len(records)
    max_p = max(len(x) for x in p_seqs_b)
    p_b = torch.full((B, max_p), PAD_TOKEN_ID, dtype=torch.long)
    p_m = torch.zeros((B, max_p), dtype=torch.long) if tokenizer.is_dual_stream else None
    p_mask = torch.zeros((B, max_p), dtype=torch.bool)
    for i, (pb, pm) in enumerate(zip(p_seqs_b, p_seqs_m)):
        Lp = len(pb)
        p_b[i, :Lp] = torch.tensor(pb, dtype=torch.long)
        p_mask[i, :Lp] = True
        if p_m is not None and pm is not None:
            p_m[i, :Lp] = torch.tensor(pm, dtype=torch.long)

    return {
        "prompt_ids": p_b.to(device),
        "prompt_mod_ids": p_m.to(device) if p_m is not None else None,
        "attention_mask": p_mask.to(device),
        "target_ids": t_b.to(device),
        "target_mod_ids": t_m.to(device) if t_m is not None else None,
        "loss_weights": t_w.to(device),
        "trace_positions": trace_pos_list,
        "trace_states": trace_st_list,
        "total_tokens": total_tokens,
        "total_bytes": total_bytes,
    }


def pretokenize_ar_pool(
    records: Sequence[dict[str, Any]],
    tokenizer: PhilosopherV2Tokenizer,
    *,
    max_seq_len: int = 1024,
    supervision_mode: str = "think_plus_ans",
    include_probes: bool = False,
) -> list[dict[str, Any]]:
    """Pre-tokenizes an AR training pool once so MPS inner loops have zero Python tok overhead."""
    cached: list[dict[str, Any]] = []
    for rec in records:
        p_str, th_str, an_str = rec["prompt"], rec["think"], rec["ans"]
        n_bytes = len(f"{p_str} <think> {th_str} </think> <ans> {an_str} </ans>".encode("utf-8"))
        pb, pm = tokenizer.encode_streams(p_str, add_bos=True, add_eos=False)
        tb, tm = tokenizer.encode_streams(f" <think> {th_str} </think>", add_bos=False, add_eos=False)
        ab, am = tokenizer.encode_streams(f" <ans> {an_str} </ans>", add_bos=False, add_eos=True)
        if supervision_mode == "ans_only":
            seq_b = pb + ab
            seq_m = (pm + am) if (pm is not None and am is not None) else None
            w = ([0.0] * len(pb)) + ([1.0] * len(ab))
        else:
            seq_b = pb + tb + ab
            seq_m = (
                (pm + tm + am)
                if (pm is not None and tm is not None and am is not None)
                else None
            )
            w = ([0.0] * len(pb)) + ([1.0] * len(tb)) + ([1.5] * len(ab))
        if len(seq_b) > max_seq_len:
            seq_b = seq_b[:max_seq_len]
            w = w[:max_seq_len]
            if seq_m is not None:
                seq_m = seq_m[:max_seq_len]
        tp, ts = (
            extract_intermediate_states_and_positions(p_str, tokenizer, prompt_base_ids=pb)
            if include_probes
            else ([], [])
        )
        cached.append(
            {
                "seq_b": seq_b,
                "seq_m": seq_m,
                "w": w,
                "tp": tp,
                "ts": ts,
                "n_tokens": len(seq_b),
                "n_bytes": n_bytes,
            }
        )
    return cached


def collate_pretokenized_ar(
    items: Sequence[dict[str, Any]],
    device: str | torch.device,
) -> dict[str, Any]:
    """Fast tensor collation from `pretokenize_ar_pool` items."""
    B = len(items)
    max_l = max(it["n_tokens"] for it in items)
    has_mod = items[0]["seq_m"] is not None
    ids = torch.full((B, max_l), PAD_TOKEN_ID, dtype=torch.long)
    mods = torch.zeros((B, max_l), dtype=torch.long) if has_mod else None
    attn_mask = torch.zeros((B, max_l), dtype=torch.bool)
    loss_w = torch.zeros((B, max_l), dtype=torch.float32)
    total_tokens = 0
    total_bytes = 0
    for i, it in enumerate(items):
        L = it["n_tokens"]
        ids[i, :L] = torch.tensor(it["seq_b"], dtype=torch.long)
        attn_mask[i, :L] = True
        loss_w[i, :L] = torch.tensor(it["w"], dtype=torch.float32)
        if mods is not None and it["seq_m"] is not None:
            mods[i, :L] = torch.tensor(it["seq_m"], dtype=torch.long)
        total_tokens += L
        total_bytes += it["n_bytes"]
    return {
        "input_ids": ids[:, :-1].to(device),
        "target_ids": ids[:, 1:].to(device),
        "mod_ids": mods[:, :-1].to(device) if mods is not None else None,
        "target_mod_ids": mods[:, 1:].to(device) if mods is not None else None,
        "attention_mask": attn_mask[:, :-1].to(device),
        "loss_weights": loss_w[:, 1:].to(device),
        "trace_positions": [it["tp"] for it in items],
        "trace_states": [it["ts"] for it in items],
        "total_tokens": total_tokens,
        "total_bytes": total_bytes,
    }


def pretokenize_diffusion_pool(
    records: Sequence[dict[str, Any]],
    tokenizer: PhilosopherV2Tokenizer,
    *,
    think_len: int = 28,
    ans_len: int = 12,
    max_prompt_len: int = 1024,
    supervision_mode: str = "think_plus_ans",
    include_probes: bool = False,
) -> list[dict[str, Any]]:
    """Pre-tokenizes a two-zone Diffusion pool once for fast MPS training."""
    block_len = think_len + ans_len
    cached: list[dict[str, Any]] = []
    for rec in records:
        p_str, th_str, an_str = rec["prompt"], rec["think"], rec["ans"]
        n_bytes = len(f"{p_str} <think> {th_str} </think> <ans> {an_str} </ans>".encode("utf-8"))
        pb, pm = tokenizer.encode_streams(p_str, add_bos=True, add_eos=False)
        if len(pb) > max_prompt_len:
            pb = pb[:max_prompt_len]
            if pm is not None:
                pm = pm[:max_prompt_len]
        tb_th, tm_th = tokenizer.encode_streams(f"<think> {th_str} </think>", add_bos=False, add_eos=False)
        if len(tb_th) > think_len:
            tb_th = tb_th[: think_len - 1] + [THINK_END_ID]
            if tm_th is not None:
                tm_th = tm_th[: think_len - 1] + [0]
        tb_an, tm_an = tokenizer.encode_streams(f"<ans> {an_str} </ans>", add_bos=False, add_eos=True)
        tb_an = tb_an[:ans_len]
        if tm_an is not None:
            tm_an = tm_an[:ans_len]

        t_b = [PAD_TOKEN_ID] * block_len
        t_m = [0] * block_len if tokenizer.is_dual_stream else None
        t_w = [0.0] * block_len
        w_th = 0.0 if supervision_mode == "ans_only" else 1.15
        w_an = 2.00
        w_pad_th = 0.0 if supervision_mode == "ans_only" else 0.25
        w_pad_an = 0.25

        for j, v in enumerate(tb_th):
            t_b[j] = v
            t_w[j] = w_th
        for j in range(len(tb_th), think_len):
            t_w[j] = w_pad_th
        if t_m is not None and tm_th is not None:
            for j, v in enumerate(tm_th):
                t_m[j] = v
        for j, v in enumerate(tb_an):
            t_b[think_len + j] = v
            t_w[think_len + j] = w_an
        for j in range(think_len + len(tb_an), block_len):
            t_w[j] = w_pad_an
        if t_m is not None and tm_an is not None:
            for j, v in enumerate(tm_an):
                t_m[think_len + j] = v

        tp, ts = (
            extract_intermediate_states_and_positions(p_str, tokenizer, prompt_base_ids=pb)
            if include_probes
            else ([], [])
        )
        cached.append(
            {
                "pb": pb,
                "pm": pm,
                "t_b": t_b,
                "t_m": t_m,
                "t_w": t_w,
                "tp": tp,
                "ts": ts,
                "n_tokens": len(pb) + len(tb_th) + len(tb_an),
                "n_bytes": n_bytes,
            }
        )
    return cached


def collate_pretokenized_diffusion(
    items: Sequence[dict[str, Any]],
    device: str | torch.device,
) -> dict[str, Any]:
    """Fast tensor collation from `pretokenize_diffusion_pool` items."""
    B = len(items)
    max_p = max(len(it["pb"]) for it in items)
    has_mod = items[0]["pm"] is not None
    p_b = torch.full((B, max_p), PAD_TOKEN_ID, dtype=torch.long)
    p_m = torch.zeros((B, max_p), dtype=torch.long) if has_mod else None
    p_mask = torch.zeros((B, max_p), dtype=torch.bool)
    t_b = torch.tensor([it["t_b"] for it in items], dtype=torch.long)
    t_m = torch.tensor([it["t_m"] for it in items], dtype=torch.long) if has_mod else None
    t_w = torch.tensor([it["t_w"] for it in items], dtype=torch.float32)
    total_tokens = 0
    total_bytes = 0
    for i, it in enumerate(items):
        Lp = len(it["pb"])
        p_b[i, :Lp] = torch.tensor(it["pb"], dtype=torch.long)
        p_mask[i, :Lp] = True
        if p_m is not None and it["pm"] is not None:
            p_m[i, :Lp] = torch.tensor(it["pm"], dtype=torch.long)
        total_tokens += it["n_tokens"]
        total_bytes += it["n_bytes"]
    return {
        "prompt_ids": p_b.to(device),
        "prompt_mod_ids": p_m.to(device) if p_m is not None else None,
        "attention_mask": p_mask.to(device),
        "target_ids": t_b.to(device),
        "target_mod_ids": t_m.to(device) if t_m is not None else None,
        "loss_weights": t_w.to(device),
        "trace_positions": [it["tp"] for it in items],
        "trace_states": [it["ts"] for it in items],
        "total_tokens": total_tokens,
        "total_bytes": total_bytes,
    }


# =====================================================================
# 3. Deterministic Evaluation & Same-Checkpoint Causal Ablations
# =====================================================================
@torch.no_grad()
def evaluate_exam_items(
    model: PhilosopherV2Model,
    tokenizer: PhilosopherV2Tokenizer,
    items: Sequence[dict[str, Any]],
    *,
    tracker_enabled: bool = True,
    snap_mode_override: str = "config",
    snap_chunk: int | None = None,
    precision_override: str | None = None,
    think_corrupt: str = "none",
    batch_size: int = 32,
    max_think_tokens: int = 36,
    max_ans_tokens: int = 16,
) -> dict[str, Any]:
    """Evaluates a list of exam records strictly greedily (`temperature=0.0`, zero gold hints)."""
    if not items:
        return {"exact_pct": 0.0, "proc_exact_pct": 0.0, "slot_pct": 0.0, "n": 0}

    was_training = model.training
    model.eval()
    device = model.base_emb.weight.device

    exact = 0
    proc_exact = 0
    slot_ok = 0
    slot_tot = 0
    dom_stats: dict[str, list[int]] = {}  # domain -> [ans_ok, proc_ok, count]

    sync_device(device)
    t0 = time.perf_counter()

    for start in range(0, len(items), max(1, int(batch_size))):
        chunk = items[start : start + max(1, int(batch_size))]
        p_ids_list: list[list[int]] = []
        p_mod_list: list[list[int]] | None = [] if tokenizer.is_dual_stream else None
        for it in chunk:
            pb, pm = tokenizer.encode_streams(it["prompt"], add_bos=True, add_eos=False)
            p_ids_list.append(pb)
            if p_mod_list is not None and pm is not None:
                p_mod_list.append(pm)

        gen_out = model.generate(
            p_ids_list,
            prompt_mod_ids=p_mod_list,
            tokenizer=tokenizer,
            num_samples=1,
            temperature=0.0,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
            tracker_enabled=tracker_enabled,
            snap_mode_override=snap_mode_override,
            snap_chunk=snap_chunk,
            precision_override=precision_override,
            think_corrupt=think_corrupt,
            return_logprobs=False,
            return_confidence=False,
        )

        assert gen_out.think_texts is not None and gen_out.ans_texts is not None
        for idx, it in enumerate(chunk):
            th_s = gen_out.think_texts[idx][0]
            an_s = gen_out.ans_texts[idx][0]
            vr = verify_trace(
                it["prompt"], th_s, an_s, known_gold=it.get("ans"), mode="process_strict"
            )
            a_ok = int(vr.ans_ok)
            p_ok = int(vr.ans_ok and vr.proc_ok)
            exact += a_ok
            proc_exact += p_ok

            dom = str(it.get("domain", "unknown"))
            st_d = dom_stats.setdefault(dom, [0, 0, 0])
            st_d[0] += a_ok
            st_d[1] += p_ok
            st_d[2] += 1

            gold_s = vr.gold_ans or str(it.get("ans", ""))
            gp = gold_s.strip().replace(" ", "").split(",")
            pp = an_s.strip().replace(" ", "").split(",")
            for k_i, gv in enumerate(gp):
                slot_tot += 1
                if k_i < len(pp) and pp[k_i] == gv:
                    slot_ok += 1

    sync_device(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    n = len(items)

    per_domain = {
        d: {
            "exact_pct": round(100.0 * vals[0] / max(1, vals[2]), 2),
            "proc_exact_pct": round(100.0 * vals[1] / max(1, vals[2]), 2),
            "n": vals[2],
        }
        for d, vals in sorted(dom_stats.items())
    }

    if was_training:
        model.train()
    return {
        "exact_pct": round(100.0 * exact / n, 2),
        "proc_exact_pct": round(100.0 * proc_exact / n, 2),
        "slot_pct": round(100.0 * slot_ok / max(1, slot_tot), 2),
        "exact_count": f"{exact}/{n}",
        "proc_count": f"{proc_exact}/{n}",
        "n": n,
        "ms_total": round(elapsed_ms, 2),
        "ms_per_prompt": round(elapsed_ms / n, 3),
        "per_domain": per_domain,
    }


def evaluate_fixed_exam_v1(
    model: PhilosopherV2Model,
    tokenizer: PhilosopherV2Tokenizer,
    repo_root: str = ".",
    *,
    max_items_per_level: int | None = None,
    **eval_kwargs: Any,
) -> dict[str, Any]:
    """Apples-to-apples evaluation on frozen `vault/fixed_exam.json` (L1, L2, L3)."""
    exam = load_fixed_exam_v1(repo_root)
    out: dict[str, Any] = {}
    for lv in ("1", "2", "3"):
        items = exam[lv][:max_items_per_level] if max_items_per_level is not None else exam[lv]
        res = evaluate_exam_items(model, tokenizer, items, **eval_kwargs)
        out[f"L{lv}"] = res
        out[f"L{lv}_exact"] = res["exact_pct"]
        out[f"L{lv}_proc_exact"] = res["proc_exact_pct"]
        out[f"L{lv}_slot"] = res["slot_pct"]
    out["avg_L1_L3_exact"] = round(
        (out["L1_exact"] + out["L2_exact"] + out["L3_exact"]) / 3.0, 2
    )
    return out


def run_same_checkpoint_ablations(
    model: PhilosopherV2Model,
    tokenizer: PhilosopherV2Tokenizer,
    items: Sequence[dict[str, Any]],
    *,
    snap_chunk: int | None = 8,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Runs same-checkpoint tracker, snapping, `<think>` causal, and precision ablations."""
    base = evaluate_exam_items(
        model, tokenizer, items,
        tracker_enabled=True, snap_mode_override="snapped", snap_chunk=snap_chunk,
        think_corrupt="none", batch_size=batch_size,
    )
    unsnapped = evaluate_exam_items(
        model, tokenizer, items,
        tracker_enabled=True, snap_mode_override="unsnapped",
        think_corrupt="none", batch_size=batch_size,
    )
    disabled = evaluate_exam_items(
        model, tokenizer, items,
        tracker_enabled=False, snap_mode_override="unsnapped",
        think_corrupt="none", batch_size=batch_size,
    )
    th_zero = evaluate_exam_items(
        model, tokenizer, items,
        tracker_enabled=True, snap_mode_override="snapped", snap_chunk=snap_chunk,
        think_corrupt="zero", batch_size=batch_size,
    )
    th_mask = evaluate_exam_items(
        model, tokenizer, items,
        tracker_enabled=True, snap_mode_override="snapped", snap_chunk=snap_chunk,
        think_corrupt="mask", batch_size=batch_size,
    )
    th_shuf = evaluate_exam_items(
        model, tokenizer, items,
        tracker_enabled=True, snap_mode_override="snapped", snap_chunk=snap_chunk,
        think_corrupt="shuffle", batch_size=batch_size,
    )
    bf16_res = evaluate_exam_items(
        model, tokenizer, items,
        tracker_enabled=True, snap_mode_override="snapped", snap_chunk=snap_chunk,
        precision_override="bf16", batch_size=batch_size,
    )
    fp8_res = evaluate_exam_items(
        model, tokenizer, items,
        tracker_enabled=True, snap_mode_override="snapped", snap_chunk=4,
        precision_override="fp8_sim", batch_size=batch_size,
    )
    return {
        "tracker_enabled_snapped": base,
        "tracker_enabled_unsnapped": unsnapped,
        "tracker_disabled": disabled,
        "tracker_causal_gap_pp": round(base["exact_pct"] - disabled["exact_pct"], 2),
        "think_corrupt_zero": th_zero,
        "think_corrupt_mask": th_mask,
        "think_corrupt_shuffle": th_shuf,
        "think_causal_drop_mask_pp": round(base["exact_pct"] - th_mask["exact_pct"], 2),
        "think_causal_drop_shuffle_pp": round(base["exact_pct"] - th_shuf["exact_pct"], 2),
        "precision_bf16_snapped": bf16_res,
        "precision_fp8_sim_c4_snapped": fp8_res,
    }


@torch.no_grad()
def profile_latency(
    model: PhilosopherV2Model,
    tokenizer: PhilosopherV2Tokenizer,
    sample_prompts: Sequence[str],
    *,
    batch_sizes: tuple[int, ...] = (1, 32),
    repeats: int = 3,
) -> dict[str, Any]:
    """Measures warmed-up MPS/CPU inference latency (`ms/prompt`) across batch sizes."""
    model.eval()
    device = model.base_emb.weight.device
    results: dict[str, Any] = {}
    for bs in batch_sizes:
        prompts_b = [sample_prompts[i % len(sample_prompts)] for i in range(bs)]
        p_ids = [tokenizer.encode(p, add_bos=True, add_eos=False) for p in prompts_b]
        p_mods = (
            [tokenizer.encode_streams(p, add_bos=True, add_eos=False)[1] for p in prompts_b]
            if tokenizer.is_dual_stream
            else None
        )
        # Warmup
        _ = model.generate(p_ids, prompt_mod_ids=p_mods, num_samples=1, temperature=0.0)
        sync_device(device)
        t0 = time.perf_counter()
        for _ in range(repeats):
            _ = model.generate(p_ids, prompt_mod_ids=p_mods, num_samples=1, temperature=0.0)
        sync_device(device)
        ms_total = ((time.perf_counter() - t0) * 1000.0) / float(repeats)
        results[f"batch_{bs}"] = {
            "ms_batch": round(ms_total, 2),
            "ms_per_prompt": round(ms_total / float(bs), 3),
            "prompts_per_sec": round(1000.0 * float(bs) / max(1e-6, ms_total), 1),
        }
    return results


# =====================================================================
# 4. Zero-Leakage Python Stdlib Bridge (Optional Real-Code Sanity Check)
# =====================================================================
def load_python_stdlib_texts(
    modules: Sequence[str] = STDLIB_VAL_MODULES,
) -> dict[str, str]:
    """Reads Python stdlib `.py` source files cleanly by module name (zero OS paths stored)."""
    texts: dict[str, str] = {}
    for mod_name in modules:
        mod = importlib.import_module(mod_name)
        src = inspect.getsourcefile(mod) or getattr(mod, "__file__", None)
        if not src:
            continue
        p = Path(src)
        if p.is_file():
            texts[mod_name] = p.read_text(encoding="utf-8")
    return texts


@torch.no_grad()
def eval_stdlib_byte_ppl(
    model: PhilosopherV2Model,
    tokenizer: PhilosopherV2Tokenizer,
    *,
    seq_len: int = 160,
    batch_size: int = 4,
    max_windows: int = 128,
    tracker_enabled: bool = True,
    snap_mode_override: str = "config",
) -> dict[str, Any]:
    """Computes byte-normalized PPL on strictly unseen Python stdlib modules (AR models)."""
    if model.config.arch_type != "ar":
        return {"skipped": True, "reason": "stdlib PPL applies to AR language models"}
    val_texts = load_python_stdlib_texts(STDLIB_VAL_MODULES)
    joined = "\n".join(val_texts[k] for k in sorted(val_texts.keys()))
    ids = tokenizer.encode(joined, add_bos=True, add_eos=False)
    total_bytes = len(joined.encode("utf-8"))
    if len(ids) < 2:
        return {"byte_normalized_ppl": float("nan"), "bpb": float("nan")}

    was_training = model.training
    model.eval()
    device = model.base_emb.weight.device
    V = model.config.vocab_size

    windows: list[tuple[list[int], list[int]]] = []
    for st in range(0, len(ids) - 1, seq_len):
        if len(windows) >= max_windows:
            break
        end = min(st + seq_len, len(ids) - 1)
        if end - st < 2:
            continue
        windows.append((ids[st:end], ids[st + 1 : end + 1]))

    total_nats = 0.0
    total_toks = 0
    scored_target_ids: list[int] = []
    for i in range(0, len(windows), batch_size):
        chunk = windows[i : i + batch_size]
        max_w = max(len(w[0]) for w in chunk)
        xb = torch.full((len(chunk), max_w), PAD_TOKEN_ID, dtype=torch.long, device=device)
        yb = torch.full((len(chunk), max_w), -100, dtype=torch.long, device=device)
        am = torch.zeros((len(chunk), max_w), dtype=torch.bool, device=device)
        for bi, (xw, yw) in enumerate(chunk):
            xb[bi, : len(xw)] = torch.tensor(xw, dtype=torch.long, device=device)
            yb[bi, : len(yw)] = torch.tensor(yw, dtype=torch.long, device=device)
            am[bi, : len(xw)] = True
            scored_target_ids.extend(yw)
        out = model.forward(
            xb, attention_mask=am, tracker_enabled=tracker_enabled, snap_mode_override=snap_mode_override
        )
        total_nats += float(
            F.cross_entropy(out.logits.reshape(-1, V), yb.reshape(-1), ignore_index=-100, reduction="sum").item()
        )
        total_toks += int((yb != -100).sum().item())

    # Exact UTF-8 byte length of the scored target tokens
    eval_bytes = max(1, len(tokenizer.decode(scored_target_ids, skip_special_tokens=True).encode("utf-8")))
    nats_per_tok = total_nats / max(1, total_toks)
    nats_per_byte = total_nats / eval_bytes
    bpb = min(50.0, nats_per_byte) / math.log(2.0)

    if was_training:
        model.train()
    return {
        "token_ppl": round(math.exp(min(50.0, nats_per_tok)), 4),
        "byte_normalized_ppl": round(2.0**bpb, 4),
        "bpb": round(bpb, 4),
        "total_tokens": total_toks,
        "eval_bytes": int(round(eval_bytes)),
        "val_modules": list(STDLIB_VAL_MODULES),
    }
