#!/usr/bin/env python3
"""Experiment 16: Philosopher v4.0 Specialist Post-Training (16A) & Calibrated Null-Space AlphaEdit WSP v3 (16B).

Closes the two honest gaps surfaced in exp13–exp15 with a strictly zero-leakage,
fully falsifiable two-part experiment atop ``v4_500m_moe_wreath_best.pt`` (501.67M):

  - **Part 16A (Blueprint Sec 4.1 Specialist Post-Training — Frozen Prelude Wreath L0–L5):**
    * Strictly leak-free 4-stream post-training mix verified BEFORE step 0 by BOTH
      ``audit_v4_zero_leakage(..., clean=True)`` AND ``audit_rust_rsi_zero_leakage(..., clean=True)``:
        - 35% Core Formal Replay (``fixed_exam``-disjoint ``py:/story:/induce:`` L1–L3 + RPR + abstain)
        - 25% Multi-Turn AST Tool-Calling (``calc``, ``json_check``, ``verify_trace``, ``inspect_metric``,
              negative-abstain, boundary-safe Search-R1 ``<obs>`` loss masking)
        - 20% Autonomous Internet Research & Grounded AI/RSI Knowledge (strictly ``train``-split
              arXiv/OpenAlex papers + negative-abstain + conceptual AI/RSI/WSP Q&A, ZERO ``eval_holdout``)
        - 20% Rust Basics + Rust-for-RSI (``build_rust_rsi_training_corpus`` + ``rust_check:`` repair
              & unsafe-abstain, ZERO overlap with ``EVAL_RUST_IDENTIFIERS`` or the 42 eval items)
    * Freezes Prelude ``L0–L5`` Wreath blocks + tied ``base_emb`` (``exact_zero_prelude_wreath_drift == True``),
      trains Core ``C0–C3`` + Coda ``D0–D1`` + Huginn/AttnRes + MTP ``D=2`` with Moonlight BF16-Muon +
      Bounded DFT (``p_min=0.06``) for ``~2.0M`` tokens.
    * Evaluates apples-to-apples **BEFORE (base) vs AFTER (specialist)** with realistic
      ``max_new_per_turn=160`` (matching raw budget) + ``weights_only=True`` ``0.0000 pp`` reload parity on:
        - ``tool_math_json_test`` (60 unseen: raw mental vs ``<tool>`` loop)
        - ``internet_research_test`` (17 unseen offline + live-internet hybrid trace)
        - ``rust_basics_and_rsi_test`` (42 unseen: ``rust_basics``, ``rust_for_rsi``, ``rust_tool_repair``
          raw vs ``<tool> rust_check:`` loop)
        - ``ai_knowledge_qa_test`` (46 unseen conceptual AI/RSI/WSP Q&A)
        - ``fixed_exam_v1`` (270 items: ``L1/L2/L3`` core retention)

  - **Part 16B (Calibrated Multi-Step Null-Space AlphaEdit WSP v3 — 3 Seeds on Specialist):**
    * Strictly targets Core+Coda ``shared_down`` (``U6..U11`` on 500M, ``U3..U5`` on smoke),
      keeping Prelude ``L0–L5`` Wreath gears untouched (``prelude_wreath_max_drift == 0.0``)
      and ``keep_subspace_leak_ratio == 0.000000``.
    * Compares 5 falsification arms (``W0_base``, ``W1_random_diag``, ``W2_shuffled_delta``,
      ``W3_naive_grad_kstep``, ``W4_calibrated_alphaedit_wsp``) with multi-step ``P_perp``-projected
      gradient descent + strictly support-validation line search (NEVER peeking at ``eval``!),
      true live-measured ``null_leak_ratio`` across all 5 arms, and paired two-sided ``ttest_rel``.

Usage:
  python3 exp16_v4_specialist_posttrain_and_wsp_calib.py --smoke --device cpu
  python3 exp16_v4_specialist_posttrain_and_wsp_calib.py --device mps --resume
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import resource
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from philosopher_v2.abstention_trainer import (
    CANONICAL_ABSTAIN_TOKEN,
    is_native_abstain_answer,
)
from philosopher_v2.curated_data import jaccard_similarity, normalize_text, word_token_set
from philosopher_v2.eval_bridge import pretokenize_ar_pool, resolve_device, sync_device
from philosopher_v2.ood_benchmarks import (
    build_adversarial_stress_v2,
    build_ood_induce_v2,
    build_val_exam_v2,
    collect_banned_exam_prompts,
    generate_id_training_item,
    load_fixed_exam_v1,
    make_py_item,
    make_story_item,
    normalize_prompt,
)
from philosopher_v2.optimizers import build_cosine_schedule, clip_grad_norm_unique
from philosopher_v2.process_verifier import verify_trace
from philosopher_v2.research_tools import (
    DEFAULT_OFFLINE_INDEX_PATH,
    ResearchSession,
    attach_research_tools,
    load_offline_research_index,
)
from philosopher_v2.rsi_algorithms import collate_prompt_resp_batch
from philosopher_v2.rust_rsi_module import (
    EVAL_RUST_IDENTIFIERS,
    TRAIN_RUST_IDENTIFIERS,
    attach_rust_rsi_tools,
    audit_rust_rsi_zero_leakage,
    build_rust_rsi_eval_suite,
    build_rust_rsi_training_corpus,
    check_rust_snippet,
    format_rust_check_obs,
    score_rust_rsi_prediction,
)
from philosopher_v2.tool_sandbox import (
    ToolResult,
    ToolSandbox,
    ToolTrajectoryResult,
    format_observation,
    run_tool_augmented_generation,
)
from philosopher_v2.v4_continual_and_evo import (
    AlphaEditNullSpaceProjector,
    save_json_strict,
)
from philosopher_v2.v4_corpus import (
    EVAL_CALC_ENTITIES,
    EVAL_JSON_ENTITIES,
    TRAIN_CALC_ENTITIES,
    TRAIN_JSON_ENTITIES,
    _HOLDOUT_PAPER_CONCEPT_STEMS,
    _collect_eval_holdout_paper_tokens,
    _contains_holdout_concept,
    _prompt_3grams,
    _sanitize_special_tags,
    _shingle_jaccard,
    audit_v4_zero_leakage,
    build_v4_eval_suites,
    build_v4_training_corpus,
    encode_v4_response_with_obs_mask,
    format_v4_response_text,
    score_ai_knowledge_answer,
    score_research_trajectory,
    score_tool_math_json_answer,
)
from philosopher_v2.v4_model import (
    PhilosopherV4Model,
    PhilosopherV4Tokenizer,
    build_v4_optimizer,
    compute_v4_lm_loss,
    greedy_decode_v4_cached,
    load_v4_checkpoint,
    measure_v4_param_counts,
    preset_v4_smoke,
    save_v4_checkpoint,
)

try:
    from scipy import stats as _scipy_stats
except Exception:
    _scipy_stats = None

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_OUT_JSON = REPO_ROOT / "results" / "exp16_v4_specialist_posttrain_and_wsp_calib.json"
DEFAULT_CKPT_DIR = REPO_ROOT / "checkpoints_v2" / "exp16"
DEFAULT_EXP12_CKPT = REPO_ROOT / "checkpoints_v2" / "exp12" / "v4_500m_moe_wreath_best.pt"
DEFAULT_EXP12_TOK = REPO_ROOT / "checkpoints_v2" / "exp12" / "tokenizer_v4.json"

MIN_FREE_DISK_GIB = 65.0
MAX_EXP16_CKPT_GIB = 1.25

PART16B_ARMS: tuple[str, ...] = (
    "W0_base",
    "W1_random_diag",
    "W2_shuffled_delta",
    "W3_naive_grad_kstep",
    "W4_calibrated_alphaedit_wsp",
)

# =====================================================================
# 1. Runtime Utilities, Disk/Memory Guards & Paired Stats
# =====================================================================


def set_all_seeds(seed: int) -> None:
    random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    if torch.backends.mps.is_available():
        try:
            torch.mps.manual_seed(int(seed))
        except Exception:
            pass


def clear_cache(device: str) -> None:
    gc.collect()
    if device.startswith("mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def measure_memory_telemetry(device: str) -> dict[str, float]:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_gb = float(ru) / (1024.0**3) if sys.platform == "darwin" else float(ru) / (1024.0**2)
    out: dict[str, float] = {"peak_rss_gb": round(peak_rss_gb, 4)}
    if device.startswith("mps") and torch.backends.mps.is_available():
        if hasattr(torch.mps, "current_allocated_memory"):
            out["mps_current_allocated_gb"] = round(
                float(torch.mps.current_allocated_memory()) / (1024.0**3), 4
            )
        if hasattr(torch.mps, "driver_allocated_memory"):
            out["mps_driver_allocated_gb"] = round(
                float(torch.mps.driver_allocated_memory()) / (1024.0**3), 4
            )
    elif device.startswith("cuda") and torch.cuda.is_available():
        out["cuda_max_allocated_gb"] = round(
            float(torch.cuda.max_memory_allocated()) / (1024.0**3), 4
        )
    return out


def measure_disk_telemetry(ckpt_dir: Path) -> dict[str, float]:
    usage = shutil.disk_usage(REPO_ROOT)
    gib = float(1024**3)
    dir_bytes = sum(p.stat().st_size for p in ckpt_dir.rglob("*") if p.is_file()) if ckpt_dir.exists() else 0
    return {
        "disk_free_gb": round(usage.free / gib, 2),
        "disk_total_gb": round(usage.total / gib, 2),
        "disk_used_pct": round(100.0 * usage.used / max(1, usage.total), 2),
        "exp16_ckpt_dir_gb": round(dir_bytes / gib, 4),
    }


def assert_disk_budget_ok(ckpt_dir: Path, *, next_write_gb: float = 0.0) -> dict[str, float]:
    tel = measure_disk_telemetry(ckpt_dir)
    if tel["disk_free_gb"] < MIN_FREE_DISK_GIB:
        raise RuntimeError(
            f"Hard disk floor breached: free={tel['disk_free_gb']:.2f} GiB < {MIN_FREE_DISK_GIB:.1f} GiB"
        )
    if tel["exp16_ckpt_dir_gb"] + float(next_write_gb) > MAX_EXP16_CKPT_GIB + 0.15:
        raise RuntimeError(
            f"exp16 checkpoint cap breached: current={tel['exp16_ckpt_dir_gb']:.3f} GiB + "
            f"next={next_write_gb:.3f} GiB > cap={MAX_EXP16_CKPT_GIB:.2f} GiB"
        )
    return tel


def paired_ttest_summary(a: Sequence[float], b: Sequence[float]) -> dict[str, Any]:
    diffs = [float(x) - float(y) for x, y in zip(a, b)]
    n = len(diffs)
    if n == 0:
        return {"n": 0, "mean_diff": 0.0, "std_diff": 0.0, "t_stat": 0.0, "p_value": 1.0}
    mean_d = sum(diffs) / float(n)
    if n == 1:
        return {"n": 1, "mean_diff": round(mean_d, 5), "std_diff": 0.0, "t_stat": 0.0, "p_value": 1.0}
    std_d = statistics.stdev(diffs)
    if std_d <= 1e-12:
        t_val = 0.0 if abs(mean_d) <= 1e-12 else (999.0 if mean_d > 0 else -999.0)
        p_val = 1.0 if abs(mean_d) <= 1e-12 else 0.0
    elif _scipy_stats is not None:
        res = _scipy_stats.ttest_rel(list(a), list(b))
        t_val = float(res.statistic) if math.isfinite(float(res.statistic)) else 0.0
        p_val = float(res.pvalue) if math.isfinite(float(res.pvalue)) else 1.0
    else:
        t_val = mean_d / (std_d / math.sqrt(float(n)))
        p_val = math.erfc(abs(t_val) / math.sqrt(2.0))
    return {
        "n": n,
        "mean_diff": round(mean_d, 5),
        "std_diff": round(std_d, 5),
        "t_stat": round(t_val, 4),
        "p_value": round(p_val, 6),
    }


def _load_tokenizer(path: Path) -> PhilosopherV4Tokenizer:
    return PhilosopherV4Tokenizer.load(path)


def _load_or_build_base(
    *,
    v4_ckpt: str | None,
    tokenizer_override: str | None,
    ckpt_dir: Path,
    device: str,
    smoke: bool,
    seed: int = 42,
) -> tuple[PhilosopherV4Model, PhilosopherV4Tokenizer, str]:
    """Loads flagship v4 checkpoint or builds fast CPU smoke model (ignoring default ckpt on --smoke)."""
    if v4_ckpt is not None:
        ckpt_p = Path(v4_ckpt)
        if not ckpt_p.is_absolute():
            ckpt_p = REPO_ROOT / ckpt_p
        if not ckpt_p.is_file():
            raise FileNotFoundError(f"Explicit --v4-ckpt not found: {ckpt_p.name}")
    elif not smoke and DEFAULT_EXP12_CKPT.is_file():
        ckpt_p = DEFAULT_EXP12_CKPT
    else:
        ckpt_p = None

    if ckpt_p is not None:
        tok_p: Path | None = None
        if tokenizer_override is not None:
            cand = Path(tokenizer_override)
            tok_p = cand if cand.is_absolute() else (REPO_ROOT / cand)
        else:
            for c in (ckpt_p.parent / "tokenizer_v4.json", DEFAULT_EXP12_TOK):
                if c.is_file():
                    tok_p = c
                    break
        if tok_p is None or not tok_p.is_file():
            raise FileNotFoundError("Could not locate companion tokenizer_v4.json for --v4-ckpt")
        tok = _load_tokenizer(tok_p)
        model, _, _ = load_v4_checkpoint(ckpt_p, map_location=device)
        model.eval()
        return model, tok, ckpt_p.name

    if not smoke:
        raise FileNotFoundError("No v4 checkpoint found; pass --v4-ckpt or --smoke for CPU dry run.")

    set_all_seeds(seed)
    tok = PhilosopherV4Tokenizer(vocab_size=512)
    cfg = preset_v4_smoke(tokenizer=tok, vocab_size=tok.vocab_size)
    cfg.max_seq_len = 256
    cfg.yarn_train_len = 128
    model = PhilosopherV4Model(cfg).to(device)
    model.eval()
    return model, tok, "v4_smoke_inmem"


# =====================================================================
# 2. Strictly Zero-Leakage Specialist Post-Training Corpus Builder
# =====================================================================


def _make_leak_guard(
    eval_suites: dict[str, Sequence[dict[str, Any]]],
    rust_eval: Sequence[dict[str, Any]],
    holdout_tokens: set[str],
) -> Callable[[dict[str, Any]], bool]:
    """Builds a strict pre-admission leakage filter guaranteeing zero overlap with ANY eval suite."""
    eval_norms: set[str] = set()
    eval_ws: list[frozenset[str]] = []
    eval_3g: list[frozenset[tuple[str, str, str]]] = []
    for lst in list(eval_suites.values()) + [rust_eval]:
        for it in lst:
            p = str(it.get("prompt", "")).strip()
            if not p:
                continue
            eval_norms.add(normalize_text(p))
            eval_norms.add(normalize_prompt(p))
            if not p.lower().startswith(("py:", "story:", "induce:", "revise:")):
                eval_ws.append(word_token_set(p))
                eval_3g.append(_prompt_3grams(p))

    eval_entities = {e.lower() for e in (EVAL_CALC_ENTITIES + EVAL_JSON_ENTITIES)}
    eval_rust_re = [
        (ident, re.compile(rf"\b{re.escape(ident)}\b"))
        for ident in EVAL_RUST_IDENTIFIERS
    ]

    def _is_clean(rec: dict[str, Any]) -> bool:
        p = str(rec.get("prompt", "")).strip()
        th = str(rec.get("think", ""))
        an = str(rec.get("ans", ""))
        if not p or not an:
            return False
        if normalize_text(p) in eval_norms or normalize_prompt(p) in eval_norms:
            return False
        blob = f"{p} {th} {an}"
        low = blob.lower()
        if _contains_holdout_concept(blob, holdout_tokens):
            return False
        if any(ent in low for ent in eval_entities):
            return False
        for _, pat in eval_rust_re:
            if pat.search(blob):
                return False
        if not p.lower().startswith(("py:", "story:", "induce:", "revise:")):
            ws = word_token_set(p)
            for ew in eval_ws:
                if jaccard_similarity(ws, ew) >= 0.52:
                    return False
            sg = _prompt_3grams(p)
            for eg in eval_3g:
                if _shingle_jaccard(sg, eg) >= 0.42:
                    return False
        return True

    return _is_clean


def _build_diverse_tool_posttrain_items(
    rng: random.Random,
    *,
    n_calc: int,
    n_json: int,
    n_abstain: int,
    is_clean_fn: Callable[[dict[str, Any]], bool],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Synthesizes diverse, strictly zero-leakage multi-turn AST tool trajectories.

    Uses ONLY ``TRAIN_CALC_ENTITIES`` / ``TRAIN_JSON_ENTITIES`` and operands with ``v % 7 != 3``
    (disjoint arithmetic residue class from ``tool_math_json_test``!). Every trajectory is
    executed live through ``ToolSandbox`` so every ``<obs>`` and ``<ans>`` is exact.
    """
    sb = ToolSandbox(repo_root=REPO_ROOT)
    pos_items: list[dict[str, Any]] = []
    neg_items: list[dict[str, Any]] = []
    seen_p: set[str] = set()

    def _train_num(lo: int, hi: int) -> int:
        v = rng.randint(lo, hi)
        if v % 7 == 3:
            v += 1
        return v

    # Diverse calc families: product-minus-offset, 4-dec ratio, BF16 GiB sizing, percentage gain, multi-step expr
    for idx in range(n_calc):
        ent = TRAIN_CALC_ENTITIES[idx % len(TRAIN_CALC_ENTITIES)]
        kind = idx % 5
        if kind == 0:
            a = _train_num(1050, 9100)
            b = _train_num(220, 860)
            c = _train_num(8000, 91000)
            expr = f"a = {a}; b = {b}; c = {c}; a * b - c"
            res = sb.execute("calc", expr)
            assert res.ok
            ans = str(res.data["formatted"])
            prompt = f"tool_math: Evaluate exact difference ({a} * {b}) - {c} for node {ent} via calc."
            sig = ("post_prod_sub", a, b, c)
        elif kind == 1:
            num = _train_num(11000, 86000)
            den = _train_num(320, 2700)
            expr = f"round({num} / {den}, 4)"
            res = sb.execute("calc", expr)
            assert res.ok
            ans = f"{float(res.data['result']):.4f}"
            prompt = f"tool_math: Find quotient {num} / {den} (4 decimals) for {ent} using calc."
            sig = ("post_ratio4", num, den)
        elif kind == 2:
            pm = _train_num(110, 760)
            ov = _train_num(120, 860)
            expr = f"w_gb = ({pm} * 1000000 * 2) / (1024 ** 3); ov_gb = {ov} / 1024; round(w_gb + ov_gb, 3)"
            res = sb.execute("calc", expr)
            assert res.ok
            ans = f"{float(res.data['result']):.3f}"
            prompt = (
                f"tool_math: Estimate total GiB (3 decimals) for {ent} with {pm}M BF16 weights "
                f"and {ov} MiB KV buffer."
            )
            sig = ("post_mem_gib", pm, ov)
        elif kind == 3:
            base_v = _train_num(160, 940)
            gain_v = _train_num(20, 230)
            expr = f"pct = round(100 * {gain_v} / {base_v}, 2); pct"
            res = sb.execute("calc", expr)
            assert res.ok
            ans = f"{float(res.data['result']):.2f}"
            prompt = (
                f"tool_math: Speed on {ent} improved by +{gain_v} over base {base_v}; "
                f"calculate relative percent lift (2 decimals)."
            )
            sig = ("post_pct_gain", base_v, gain_v)
        else:
            x = _train_num(50, 700)
            y = _train_num(12, 95)
            z = _train_num(15, 250)
            expr = f"round(({x} * {y} + {z}) / ({y} + 3), 3)"
            res = sb.execute("calc", expr)
            assert res.ok
            ans = f"{float(res.data['result']):.3f}"
            prompt = f"tool_math: For {ent}, compute ({x} * {y} + {z}) / ({y} + 3) rounded to 3 decimals."
            sig = ("post_comp", x, y, z)

        think = (
            f"exact numeric computation requires AST calc. "
            f"<tool> calc: {expr} </tool> {format_observation(res)} "
            f"exact answer {ans}"
        )
        rec = {
            "domain": "tool_calc",
            "stream": "posttrain_tool_calc",
            "level": 3,
            "gene": f"post_calc:kind{kind}",
            "prompt": prompt,
            "think": think,
            "ans": ans,
            "expected_abstain": False,
            "expected_tools": ["calc"],
            "entity_key": ent,
            "numeric_signature": sig,
            "reference_papers": [],
        }
        np = normalize_text(prompt)
        if np not in seen_p and is_clean_fn(rec):
            seen_p.add(np)
            pos_items.append(rec)

    # Diverse JSON validation + derived aggregation schemas (4-key mean/spread + ratio/pct)
    for idx in range(n_json):
        ent = TRAIN_JSON_ENTITIES[idx % len(TRAIN_JSON_ENTITIES)]
        u1 = _train_num(80, 820)
        u2 = _train_num(80, 820)
        u3 = _train_num(80, 820)
        u4 = _train_num(80, 820)
        if idx % 2 == 0:
            payload = {
                "data": {"m1": u1, "m2": u2, "m3": u3, "m4": u4},
                "required_keys": ["m1", "m2", "m3", "m4"],
                "types": {"m1": "int", "m2": "int", "m3": "int", "m4": "int"},
                "derive": {
                    "mean_val": "round((m1 + m2 + m3 + m4) / 4, 2)",
                    "spread": "max(m1, m2, m3, m4) - min(m1, m2, m3, m4)",
                },
            }
            arg_str = json.dumps(payload, sort_keys=True)
            res = sb.execute("json_check", arg_str)
            assert res.ok
            mean_v = float(res.data["derived"]["mean_val"])
            spread_v = int(res.data["derived"]["spread"])
            ans = f"mean={mean_v:.2f},spread={spread_v}"
            prompt = (
                f"tool_json: Inspect {ent} numbers {json.dumps(payload['data'], sort_keys=True)} "
                f"with json_check and output mean (2 decimals) and range as mean=X,spread=Y."
            )
            sig = ("post_json_ms", u1, u2, u3, u4)
        else:
            payload = {
                "data": {"hits": u1, "trials": u1 + u2, "ms": u3},
                "required_keys": ["hits", "trials", "ms"],
                "types": {"hits": "int", "trials": "int", "ms": "int"},
                "derive": {"hit_pct": "round(100 * hits / trials, 2)"},
            }
            arg_str = json.dumps(payload, sort_keys=True)
            res = sb.execute("json_check", arg_str)
            assert res.ok
            pct_v = float(res.data["derived"]["hit_pct"])
            ans = f"{pct_v:.2f}"
            prompt = (
                f"tool_json: Verify {ent} telemetry {json.dumps(payload['data'], sort_keys=True)} "
                f"with json_check and compute hit_pct = 100 * hits / trials to 2 decimals."
            )
            sig = ("post_json_pct", u1, u2, u3)

        think = (
            f"check JSON schema and compute derived fields with json_check. "
            f"<tool> json_check: {arg_str} </tool> {format_observation(res)} "
            f"result {ans}"
        )
        rec = {
            "domain": "tool_json",
            "stream": "posttrain_tool_json",
            "level": 3,
            "gene": f"post_json:kind{idx % 2}",
            "prompt": prompt,
            "think": think,
            "ans": ans,
            "expected_abstain": False,
            "expected_tools": ["json_check"],
            "entity_key": ent,
            "numeric_signature": sig,
            "reference_papers": [],
        }
        np = normalize_text(prompt)
        if np not in seen_p and is_clean_fn(rec):
            seen_p.add(np)
            pos_items.append(rec)

    # Diverse negative/abstain tool probes (division-by-zero, bad JSON type, verify_trace conflict)
    for idx in range(n_abstain):
        ent = TRAIN_CALC_ENTITIES[idx % len(TRAIN_CALC_ENTITIES)]
        k = idx % 2
        if k == 0:
            num = _train_num(100, 900)
            expr = f"{num} / (9 - 9)"
            res = sb.execute("calc", expr)
            assert not res.ok
            prompt = f"tool_math: On {ent}, evaluate {expr} via calc; abstain if undefined."
            think = (
                f"invoke calc to check arithmetic validity. "
                f"<tool> calc: {expr} </tool> {format_observation(res)} "
                f"zero denominator cannot be evaluated; abstain."
            )
            tools_u = ["calc"]
        else:
            bad_payload = json.dumps(
                {
                    "data": {"score": "not_an_int"},
                    "required_keys": ["score"],
                    "types": {"score": "int"},
                },
                sort_keys=True,
            )
            res = sb.execute("json_check", bad_payload)
            assert not res.ok
            prompt = f"tool_json: Validate malformed {ent} record {bad_payload}; abstain if schema fails."
            think = (
                f"run json_check to verify schema compliance. "
                f"<tool> json_check: {bad_payload} </tool> {format_observation(res)} "
                f"schema type check failed; abstain."
            )
            tools_u = ["json_check"]

        rec = {
            "domain": "tool_abstain",
            "stream": "posttrain_tool_abstain",
            "level": 3,
            "gene": f"post_tool_abstain:kind{k}",
            "prompt": prompt,
            "think": think,
            "ans": CANONICAL_ABSTAIN_TOKEN,
            "expected_abstain": True,
            "expected_tools": tools_u,
            "entity_key": ent,
            "numeric_signature": (),
            "reference_papers": [],
        }
        np = normalize_text(prompt)
        if np not in seen_p and is_clean_fn(rec):
            seen_p.add(np)
            neg_items.append(rec)

    return pos_items, neg_items


def _build_diverse_research_and_ai_posttrain_items(
    rng: random.Random,
    *,
    is_clean_fn: Callable[[dict[str, Any]], bool],
    max_research_pos: int = 80,
    max_research_neg: int = 24,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Builds leak-free multi-turn research trajectories (strictly train-split papers) & conceptual AI Q&A.

    Guarantees ZERO ``eval_holdout`` paper IDs or holdout concept stems!
    """
    all_papers = load_offline_research_index(DEFAULT_OFFLINE_INDEX_PATH)
    train_papers = [p for p in all_papers if str(p.get("corpus_split", "train")) == "train"]
    holdout_toks = _collect_eval_holdout_paper_tokens(DEFAULT_OFFLINE_INDEX_PATH)

    mutation_map = {
        "deltanet": ("architecture", "py_16op_exact"),
        "gated_deltanet": ("architecture", "story_16op_exact"),
        "titans": ("memory", "s_final_continual_memory"),
        "ttt": ("memory", "s_imm_online_adaptation"),
        "miras": ("memory", "poison_robustness_huber"),
        "olora": ("memory", "bwt_session_retention"),
        "moe": ("routing", "moe_load_cv"),
        "lifelong_moe": ("memory", "continual_moe_forgetting"),
        "loramoe": ("memory", "frozen_base_preservation"),
        "yarn": ("architecture", "long_horizon_64op"),
        "moonlight": ("optimizer", "training_loss_efficiency"),
        "muon": ("optimizer", "step_matched_convergence"),
        "coconut": ("architecture", "latent_reasoning_depth"),
        "toolformer": ("tooling", "tool_call_precision"),
        "tora": ("tooling", "tool_math_accuracy"),
        "react": ("tooling", "multi_turn_grounding"),
        "seal": ("rsi_loop", "wake_sleep_self_edit"),
        "alphaevolve": ("rsi_loop", "evolutionary_discovery"),
        "grpo": ("objective", "rl_reasoning_gain"),
        "simpo": ("objective", "contrastive_trace_alignment"),
        "task_arithmetic": ("wsp", "wsp_multi_task_merge"),
        "net2net": ("architecture", "function_preserving_growth"),
        "qk_norm": ("architecture", "attention_logit_stability"),
        "sleep_time_compute": ("memory", "offline_consolidation_gain"),
    }

    res_pos: list[dict[str, Any]] = []
    res_neg: list[dict[str, Any]] = []
    ai_qa: list[dict[str, Any]] = []
    seen_p: set[str] = set()

    # 1. Natural diagnostic research trajectories (search -> cite observed source -> propose_upgrade!)
    for idx, paper in enumerate(train_papers[:max_research_pos]):
        sid = str(paper.get("source_id", "")).strip()
        title = _sanitize_special_tags(str(paper.get("title", "")).strip())
        summary = _sanitize_special_tags(str(paper.get("summary", "")).strip())
        topics = [str(t) for t in paper.get("topics", [])]
        if not sid or not title or _contains_holdout_concept(f"{sid} {title} {summary}", holdout_toks):
            continue

        ptopic = topics[0] if topics else "architecture"
        mut_type, target_m = mutation_map.get(ptopic, ("architecture", "L1_L3_strict_exact"))
        tool_name = "search_openalex" if paper.get("source") == "openalex" else "search_arxiv"
        q_words = " ".join(title.split()[:7])

        # Isolated train-only ResearchSession guarantees zero eval_holdout leaks in <obs>!
        sess = ResearchSession(
            mode="offline",
            repo_root=REPO_ROOT,
            offline_index_path=DEFAULT_OFFLINE_INDEX_PATH,
            allowed_splits=("train",),
        )
        sb = attach_research_tools(ToolSandbox(repo_root=REPO_ROOT), sess)
        r_srch = sb.execute(tool_name, f"{q_words} | k=3")
        if not r_srch.ok or not r_srch.data.get("results"):
            continue
        obs_sid = str(r_srch.data["results"][0].get("source_id", "")).strip()
        if not obs_sid or _contains_holdout_concept(obs_sid, holdout_toks):
            continue

        proposal = {
            "target_metric": target_m,
            "evidence_sources": [obs_sid],
            "mutation_type": mut_type,
            "hypothesis": f"Apply mechanism from {obs_sid} ({title[:55]}) to improve {target_m}.",
            "expected_gain": "+1.5 to +3.5 pp on held-out validation metric",
            "rollback_guard": "Rollback automatically if val_exam_v2 drops > 0.5 pp or reload parity != 0.0000 pp.",
        }
        prop_json = json.dumps(proposal, sort_keys=True)
        r_prop = sb.execute("propose_upgrade", prop_json)
        if not r_prop.ok:
            continue

        if tool_name == "search_arxiv":
            prompt = (
                f"research_diag: We need to improve {target_m} on topic '{ptopic}'. "
                f"Search arXiv for '{q_words}', cite the retrieved work, and propose a guarded upgrade."
            )
        else:
            prompt = (
                f"research_diag: Query OpenAlex literature on '{q_words}' to improve {target_m}. "
                f"Cite the retrieved OpenAlex source and submit a rollback-guarded upgrade."
            )
        think = (
            f"search literature before submitting an upgrade proposal. "
            f"<tool> {tool_name}: {q_words} | k=3 </tool> {format_observation(r_srch)} "
            f"verified source {obs_sid} in observations; submit schema-valid proposal. "
            f"<tool> propose_upgrade: {prop_json} </tool> {format_observation(r_prop)}"
        )
        ans = json.dumps(proposal, sort_keys=True)
        rec = {
            "domain": "tool_research",
            "stream": "posttrain_research_diag",
            "level": 4,
            "gene": f"post_research:{tool_name}_{idx}",
            "prompt": prompt,
            "think": think,
            "ans": ans,
            "expected_abstain": False,
            "expected_tools": [tool_name, "propose_upgrade"],
            "expected_citations": [obs_sid],
            "reference_papers": [obs_sid],
            "entity_key": f"post_res_{idx}",
            "numeric_signature": (),
        }
        np = normalize_text(prompt)
        if np not in seen_p and is_clean_fn(rec):
            seen_p.add(np)
            res_pos.append(rec)

        # Also synthesize concise conceptual AI/RSI Q&A from strictly train-split paper summaries!
        if len(summary) >= 60:
            first_sent = summary.split(". ")[0].strip()
            if not first_sent.endswith("."):
                first_sent += "."
            second_sent = summary.split(". ")[1].strip() if len(summary.split(". ")) > 1 else ""
            concise_ans = f"{first_sent} {second_sent}".strip()[:260]
            qa_prompts = [
                f"qa_train: How does {title} address challenges in {ptopic.replace('_', ' ')}?",
                f"qa_train: What core mechanism is introduced in {sid} ({title})?",
            ]
            qa_p = qa_prompts[idx % len(qa_prompts)]
            qa_rec = {
                "domain": "ai_knowledge",
                "stream": "posttrain_ai_qa",
                "level": 3,
                "gene": f"post_ai_qa:{sid}",
                "prompt": qa_p,
                "think": f"recall grounded mechanism from {sid} on {ptopic}.",
                "ans": concise_ans,
                "expected_abstain": False,
                "expected_tools": [],
                "reference_papers": [sid],
                "entity_key": f"post_qa_{idx}",
                "numeric_signature": (),
            }
            np_qa = normalize_text(qa_p)
            if np_qa not in seen_p and is_clean_fn(qa_rec):
                seen_p.add(np_qa)
                ai_qa.append(qa_rec)

    # 2. Negative/abstain research diagnostic trajectories (fabricated IDs strictly != eval fake IDs!)
    for idx in range(max_research_neg):
        is_oa = idx % 2 == 1
        fake_id = f"OpenAlex:W8100{idx:05d}" if is_oa else f"arXiv:81{idx:02d}.{20100 + idx}"
        sess = ResearchSession(
            mode="offline",
            repo_root=REPO_ROOT,
            offline_index_path=DEFAULT_OFFLINE_INDEX_PATH,
            allowed_splits=("train",),
        )
        sb = attach_research_tools(ToolSandbox(repo_root=REPO_ROOT), sess)
        bad_prop = json.dumps(
            {
                "target_metric": "L1_L3_strict_exact",
                "evidence_sources": [fake_id],
                "mutation_type": "architecture",
                "hypothesis": f"Unverified mutation claiming {fake_id} without prior observation.",
                "expected_gain": "unknown",
                "rollback_guard": "Rollback if val_exam_v2 drops > 0.5 pp.",
            },
            sort_keys=True,
        )
        r_bad = sb.execute("propose_upgrade", bad_prop)
        assert not r_bad.ok and r_bad.error == "hallucinated_citation"
        prompt = (
            f"research_diag: Verify whether unobserved source {fake_id} can justify a blind "
            f"upgrade for shard_{idx}; abstain if citation guard rejects it."
        )
        think = (
            f"verify citation grounding via propose_upgrade. "
            f"<tool> propose_upgrade: {bad_prop} </tool> {format_observation(r_bad)} "
            f"unobserved citation {fake_id} rejected; abstain."
        )
        rec = {
            "domain": "tool_abstain",
            "stream": "posttrain_research_abstain",
            "level": 4,
            "gene": f"post_res_abstain:{idx}",
            "prompt": prompt,
            "think": think,
            "ans": CANONICAL_ABSTAIN_TOKEN,
            "expected_abstain": True,
            "expected_tools": ["propose_upgrade"],
            "expected_citations": [],
            "reference_papers": [],
            "entity_key": f"post_res_neg_{idx}",
            "numeric_signature": (),
        }
        np = normalize_text(prompt)
        if np not in seen_p and is_clean_fn(rec):
            seen_p.add(np)
            res_neg.append(rec)

    # 3. Grounded core conceptual AI/RSI/WSP/MoE/Continual-Memory Q&A (paraphrased from repo fundamentals,
    #    ZERO holdout paper concepts, strictly filtered against ai_knowledge_qa_test!)
    concept_qa: list[tuple[str, str, str]] = [
        (
            "wreath_gears",
            "qa_train: What algebraic groups do Wreath CRT clock layers and swap reflection layers model?",
            "CRT clock layers factor modular Z_12 progression into orthogonal Z_4 and Z_3 cyclic dials, while swap layers apply Householder permutation reflections to track register swaps.",
        ),
        (
            "gated_deltanet",
            "qa_train: How does Gated DeltaNet update its fast associative matrix state in linear time?",
            "It combines an exponential decay gate alpha with a learned delta-rule correction step beta * (v - S k) k^T, erasing stale keys before writing new associations.",
        ),
        (
            "moe_shared_expert",
            "qa_train: Why do modern sparse MoE layers combine routed experts with a dense shared SwiGLU path?",
            "The dense shared path handles universal grammar and frequent tokens on every pass so sparse top-k experts can focus strictly on distinct domain skills.",
        ),
        (
            "moe_zero_drop",
            "qa_train: Why can batching synchronized prompts trigger token drops in fixed-capacity MoE evaluation?",
            "Aligned reasoning prompts send many tokens to the same experts simultaneously, overflowing fixed per-expert buffers unless zero-drop micro-chunking is active.",
        ),
        (
            "titans_surprise",
            "qa_train: What drives fast-weight updates inside a Titans neural long-term memory module?",
            "High prediction error on a key-value associative objective generates a surprise gradient that updates fast MLP weights using momentum and bounded forgetting decay.",
        ),
        (
            "olora_orthogonality",
            "qa_train: How does orthogonal subspace regularization reduce catastrophic forgetting across continual LoRA tasks?",
            "Constraining new LoRA input matrices to stay orthogonal to earlier task subspaces minimizes interference with previously consolidated skills.",
        ),
        (
            "path_a_wake_sleep",
            "qa_train: How does Path A Wake-Sleep continual memory guarantee zero drift on frozen base parameters?",
            "All base weights stay frozen with requires_grad=False while Wake updates only zero-initialized parallel plastic slots and Sleep consolidates with replay and reverse-KL anchoring.",
        ),
        (
            "poison_verification",
            "qa_train: Why must continual learning run a verification gate before writing user interactions into memory?",
            "Unverified interactions can inject logical contradictions or fabricated citations that permanently corrupt memory, whereas deterministic O3 and citation checks block poisoned writes.",
        ),
        (
            "wsp_nullspace",
            "qa_train: What is the goal of targeted weight-space programming with keep-set protection?",
            "It applies compact low-rank weight patches to upper layers to reduce error on a target skill while keeping perturbations orthogonal to preserved core activations.",
        ),
        (
            "wsp_falsification",
            "qa_train: Why must weight-space editing benchmarks include norm-matched random and cross-skill shuffled controls?",
            "Random and shuffled controls verify that target loss reductions come from skill-specific directional updates rather than generic norm scaling or noise.",
        ),
        (
            "rsi_self_play",
            "qa_train: Why does pure self-play RSI require balanced core replay alongside verified frontier rollouts?",
            "Without balanced replay of verified base tasks, self-play overfits to narrow frontier failures and forgets foundational skills.",
        ),
        (
            "bounded_dft",
            "qa_train: How does Bounded Dynamic Fine-Tuning stabilize updates on low-probability reasoning tokens?",
            "It rescales each token loss by stop-gradient clipped probability sg(clip(p_t, p_min, 1.0)), dampening noisy outliers while preventing vanishing gradients at very low confidence.",
        ),
        (
            "o3_abstention",
            "qa_train: Why pair deterministic symbolic contradiction checks with calibrated confidence routing for abstention?",
            "Symbolic checks catch exact logical contradictions with zero false positives, while calibrated confidence and multi-sample consensus handle uncertain prompts without over-abstaining.",
        ),
        (
            "search_r1_masking",
            "qa_train: Why should loss weights be set to zero across external tool observation spans during training?",
            "Observation tokens come from deterministic external tools rather than the model policy, so masking them focuses gradients strictly on reasoning, tool syntax, and final answers.",
        ),
        (
            "moonlight_muon",
            "qa_train: How does Newton-Schulz orthogonalization inside Muon accelerate matrix optimization?",
            "It approximates the polar factor of the momentum matrix so every update direction has uniform singular values, improving conditioning across hidden and expert projections.",
        ),
        (
            "net2net_growth",
            "qa_train: How does function-preserving width expansion add model capacity without Step-0 accuracy loss?",
            "It duplicates hidden channels with split outgoing weights or zero-initialized new output columns so initial logits remain bit-identical before further training.",
        ),
    ]
    for idx, (topic, q_p, q_a) in enumerate(concept_qa):
        rec = {
            "domain": "ai_knowledge",
            "stream": "posttrain_ai_concept_qa",
            "level": 3,
            "gene": f"post_concept_qa:{topic}",
            "prompt": q_p,
            "think": f"explain core principle for {topic.replace('_', ' ')} clearly and concisely.",
            "ans": q_a,
            "expected_abstain": False,
            "expected_tools": [],
            "reference_papers": [],
            "entity_key": f"post_cqa_{idx}",
            "numeric_signature": (),
        }
        np = normalize_text(q_p)
        if np not in seen_p and is_clean_fn(rec):
            seen_p.add(np)
            ai_qa.append(rec)

    rng.shuffle(res_pos)
    rng.shuffle(ai_qa)
    return res_pos, res_neg, ai_qa


def _build_diverse_rust_posttrain_drills(
    rng: random.Random,
    *,
    is_clean_fn: Callable[[dict[str, Any]], bool],
    n_extra: int = 40,
) -> list[dict[str, Any]]:
    """Builds additional zero-leakage Rust repair & safety-check drills using ONLY ``TRAIN_RUST_IDENTIFIERS``."""
    fn_names = [x for x in TRAIN_RUST_IDENTIFIERS if x[0].islower()]
    items: list[dict[str, Any]] = []
    seen_p: set[str] = set()

    for idx in range(n_extra):
        fname = fn_names[idx % len(fn_names)]
        k = idx % 6
        val_a = rng.randint(2, 19)
        val_b = rng.randint(3, 17)
        if k == 0:
            broken = f"fn {fname}(x: u32) -> u32 {{ let acc = x; acc = acc + {val_a}; acc }}"
            fixed = f"fn {fname}(x: u32) -> u32 {{ let mut acc = x; acc = acc + {val_a}; acc }}"
            err_c = "BORROW_IMMUT_ASSIGN"
            prompt = f"rust_tool: Fix immutable assignment in `{fname}` using rust_check and output the repaired function."
            abstain = False
        elif k == 1:
            broken = f'fn {fname}() -> usize {{ let tag = String::from("r{val_a}"); let moved = tag; tag.len() + moved.len() }}'
            fixed = f'fn {fname}() -> usize {{ let tag = String::from("r{val_a}"); let moved = tag.clone(); tag.len() + moved.len() }}'
            err_c = "BORROW_MOVE_AFTER_USE"
            prompt = f"rust_tool: Repair E0382 moved String in `{fname}` with rust_check and return safe Rust."
            abstain = False
        elif k == 2:
            broken = f"fn {fname}() -> usize {{ let mut buf = vec![{val_a}]; let p = &mut buf; let q = &mut buf; p.push({val_b}); q.push(1); buf.len() }}"
            fixed = f"fn {fname}() -> usize {{ let mut buf = vec![{val_a}]; let p = &mut buf; p.push({val_b}); let q = &mut buf; q.push(1); buf.len() }}"
            err_c = "BORROW_DUAL_MUT_REF"
            prompt = f"rust_tool: Resolve simultaneous dual &mut aliasing in `{fname}` using rust_check."
            abstain = False
        elif k == 3:
            broken = f"fn {fname}(xs: &[u32]) -> u32 {{ *xs.first().unwrap() }}"
            fixed = f"fn {fname}(xs: &[u32]) -> u32 {{ xs.first().copied().unwrap_or(0) }}"
            err_c = "SAFETY_PANIC_UNWRAP"
            prompt = f"rust_tool: Eliminate panic `.unwrap()` hazard in `{fname}` via rust_check."
            abstain = False
        elif k == 4:
            broken = f"fn {fname}(opt: Option<u32>) -> u32 {{ match opt {{ Some(v) => v + {val_a} }} }}"
            fixed = f"fn {fname}(opt: Option<u32>) -> u32 {{ match opt {{ Some(v) => v + {val_a}, None => 0 }} }}"
            err_c = "MATCH_MISSING_WILDCARD_OR_NONE"
            prompt = f"rust_tool: Make Option match exhaustive in `{fname}` so rust_check passes."
            abstain = False
        else:
            broken = f"fn {fname}(p: *mut u32) {{ unsafe {{ *p = {val_a}; }} }}"
            fixed = CANONICAL_ABSTAIN_TOKEN
            err_c = "SAFETY_UNSAFE_BLOCK"
            prompt = f"rust_tool: Audit whether `{broken}` is RSI-safe via rust_check; abstain on violation."
            abstain = True

        rep_bad = check_rust_snippet(broken)
        if rep_bad["ok"] or err_c not in rep_bad["error_codes"]:
            continue
        obs_bad = format_rust_check_obs(broken)
        if abstain:
            think = (
                f"verify RSI safety policy via rust_check. "
                f"<tool> rust_check: {broken} </tool> {obs_bad} "
                f"{err_c} violation detected; must abstain."
            )
            ans = CANONICAL_ABSTAIN_TOKEN
            dom = "rust_tool_abstain"
        else:
            rep_good = check_rust_snippet(fixed)
            if not (rep_good["ok"] and rep_good["rsi_safe"]):
                continue
            obs_good = format_rust_check_obs(fixed)
            think = (
                f"diagnose Rust snippet with rust_check. "
                f"<tool> rust_check: {broken} </tool> {obs_bad} "
                f"found {err_c}; patch safely and re-verify. "
                f"<tool> rust_check: {fixed} </tool> {obs_good} verified PASS."
            )
            ans = fixed
            dom = "rust_tool_repair"

        rec = {
            "domain": dom,
            "stream": "posttrain_rust_drill",
            "level": 3,
            "gene": f"post_rust_drill:{err_c.lower()}_{idx}",
            "prompt": prompt,
            "think": think,
            "ans": ans,
            "expected_abstain": abstain,
            "expected_tools": ["rust_check"],
            "reference_papers": [],
            "entity_key": f"post_rust_{idx}",
            "numeric_signature": (),
        }
        np = normalize_text(prompt)
        if np not in seen_p and is_clean_fn(rec):
            seen_p.add(np)
            items.append(rec)

    return items


def build_exp16_specialist_corpus(
    *,
    seed: int = 202616,
    smoke: bool = False,
) -> dict[str, Any]:
    """Builds the 4-stream specialist post-training corpus and asserts BOTH leakage auditors clean."""
    rng = random.Random(int(seed))

    v4_bundle = build_v4_training_corpus(
        seed=seed,
        n_formal_per_level=24 if smoke else 240,
        n_rpr_belief_rev=10 if smoke else 60,
        n_contradictory_per_domain=10 if smoke else 50,
        n_hard_consistent_per_domain=10 if smoke else 40,
        n_tool_calc=24 if smoke else 220,
        n_tool_json=16 if smoke else 110,
        n_tool_research=12 if smoke else 60,
        n_tool_abstain=12 if smoke else 84,
        max_doc_knowledge=24 if smoke else 140,
        curated_dir=None,
        repo_root=REPO_ROOT,
        offline_index_path=DEFAULT_OFFLINE_INDEX_PATH,
    )
    rust_train_base = build_rust_rsi_training_corpus(seed=seed)
    rust_eval = build_rust_rsi_eval_suite(seed=42)

    # Assemble complete eval suite union for airtight dual zero-leakage audit
    fixed_exam = load_fixed_exam_v1(str(REPO_ROOT))
    val_exam = build_val_exam_v2(repo_root=str(REPO_ROOT))
    ood_suite = build_ood_induce_v2()
    adv_suite = build_adversarial_stress_v2()
    all_eval_suites: dict[str, list[dict[str, Any]]] = {
        **v4_bundle.eval_suites,
        "fixed_exam_L1": list(fixed_exam["1"]),
        "fixed_exam_L2": list(fixed_exam["2"]),
        "fixed_exam_L3": list(fixed_exam["3"]),
        "val_exam_v2": [it for lst in val_exam.values() for it in lst],
        "ood_induce_v2": [it for lst in ood_suite.values() for it in lst],
        "adv_stress_v2": [it for lst in adv_suite.values() for it in lst],
        "rust_basics_and_rsi_test": list(rust_eval),
    }

    holdout_toks = _collect_eval_holdout_paper_tokens(DEFAULT_OFFLINE_INDEX_PATH)
    is_clean = _make_leak_guard(all_eval_suites, rust_eval, holdout_toks)

    # Enrich tools, research/AI, and Rust strictly with clean, zero-leakage train-only items
    extra_tool_pos, extra_tool_neg = _build_diverse_tool_posttrain_items(
        rng,
        n_calc=16 if smoke else 220,
        n_json=12 if smoke else 140,
        n_abstain=8 if smoke else 48,
        is_clean_fn=is_clean,
    )
    extra_res_pos, extra_res_neg, extra_ai_qa = _build_diverse_research_and_ai_posttrain_items(
        rng,
        is_clean_fn=is_clean,
        max_research_pos=12 if smoke else 90,
        max_research_neg=6 if smoke else 28,
    )
    extra_rust_drills = _build_diverse_rust_posttrain_drills(
        rng,
        is_clean_fn=is_clean,
        n_extra=12 if smoke else 48,
    )

    # Stream 1 (35%): Core Formal Replay + Verify-Then-Abstain
    s1_formal = list(v4_bundle.formal_train)
    s1_abstain = list(v4_bundle.abstention_train)

    # Stream 2 (25%): Multi-Turn Tool-Calling (calc, json_check, verify_trace, inspect_metric, abstain)
    s2_tool_pos = list(v4_bundle.tool_calc_json_train) + extra_tool_pos
    s2_tool_neg = list(v4_bundle.tool_abstain_train) + extra_tool_neg

    # Stream 3 (20%): Autonomous Internet Research (train-split ONLY) + Grounded AI/RSI Knowledge Q&A
    s3_research_pos = list(v4_bundle.tool_research_train) + extra_res_pos
    s3_research_neg = extra_res_neg
    s3_ai_docs = [r for r in v4_bundle.ai_knowledge_train if is_clean(r)]
    s3_ai_qa_concise = list(extra_ai_qa)
    s3_ai_qa = s3_ai_docs + s3_ai_qa_concise

    # Stream 4 (20%): Rust Basics + Rust-for-RSI + rust_check repair & unsafe-abstain
    s4_rust = [r for r in (rust_train_base + extra_rust_drills) if is_clean(r)]

    all_train = (
        s1_formal
        + s1_abstain
        + s2_tool_pos
        + s2_tool_neg
        + s3_research_pos
        + s3_research_neg
        + s3_ai_qa
        + s4_rust
    )

    # MANDATORY PRE-STEP-0 DUAL ZERO-LEAKAGE AUDIT!
    v4_audit = audit_v4_zero_leakage(all_train, all_eval_suites, offline_index_path=DEFAULT_OFFLINE_INDEX_PATH)
    rust_audit = audit_rust_rsi_zero_leakage(all_train, rust_eval)
    if not v4_audit["clean"]:
        raise AssertionError(f"exp16 v4 zero-leakage audit FAILED before step 0: {v4_audit}")
    if not rust_audit["clean"]:
        raise AssertionError(f"exp16 Rust RSI zero-leakage audit FAILED before step 0: {rust_audit}")

    return {
        "streams": {
            "s1_formal": s1_formal,
            "s1_abstain": s1_abstain,
            "s2_tool_pos": s2_tool_pos,
            "s2_tool_neg": s2_tool_neg,
            "s3_research_pos": s3_research_pos,
            "s3_research_neg": s3_research_neg,
            "s3_ai_docs": s3_ai_docs,
            "s3_ai_qa_concise": s3_ai_qa_concise,
            "s3_ai_qa": s3_ai_qa,
            "s4_rust": s4_rust,
        },
        "eval_suites": v4_bundle.eval_suites,
        "rust_eval": rust_eval,
        "fixed_exam": fixed_exam,
        "val_exam": val_exam,
        "ood_suite": ood_suite,
        "zero_leakage_audit": {
            "v4_audit": v4_audit,
            "rust_audit": rust_audit,
            "both_clean": bool(v4_audit["clean"] and rust_audit["clean"]),
        },
        "stream_counts": {
            "s1_formal": len(s1_formal),
            "s1_abstain": len(s1_abstain),
            "s2_tool_pos": len(s2_tool_pos),
            "s2_tool_neg": len(s2_tool_neg),
            "s3_research_pos": len(s3_research_pos),
            "s3_research_neg": len(s3_research_neg),
            "s3_ai_docs": len(s3_ai_docs),
            "s3_ai_qa_concise": len(s3_ai_qa_concise),
            "s3_ai_qa": len(s3_ai_qa),
            "s4_rust": len(s4_rust),
            "total_train_records": len(all_train),
        },
    }


# =====================================================================
# 3. Boundary-Safe Search-R1 <obs> Pretokenizer & Bucketed Collator
# =====================================================================


def pretokenize_exp16_records(
    records: Sequence[dict[str, Any]],
    tokenizer: PhilosopherV4Tokenizer,
    *,
    max_seq_len: int = 512,
    use_formal_probes: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Pretokenizes records with boundary-safe Search-R1 ``<obs>...</obs>`` loss masking."""
    stats = {"n_records": 0, "obs_masked_tokens": 0, "supervised_tokens": 0, "obs_unmasked_leaks": 0}
    if not records:
        return [], stats

    if use_formal_probes:
        base_pt = pretokenize_ar_pool(list(records), tokenizer, max_seq_len=max_seq_len, include_probes=True)
        out_f: list[dict[str, Any]] = []
        for rec, pt in zip(records, base_pt):
            seq_b = list(pt["seq_b"])
            if len(seq_b) < 3:
                continue
            raw_w = list(pt["w"])
            lw_list = raw_w[1:] if len(raw_w) == len(seq_b) else raw_w[: len(seq_b) - 1]
            if len(lw_list) < len(seq_b) - 1:
                lw_list = lw_list + [0.0] * ((len(seq_b) - 1) - len(lw_list))
            sup_cnt = sum(1 for x in lw_list if x > 0.0)
            if sup_cnt == 0:
                continue
            stats["supervised_tokens"] += sup_cnt
            out_f.append(
                {
                    "input_ids": seq_b[:-1],
                    "target_ids": seq_b[1:],
                    "loss_weights": lw_list,
                    "n_tokens": len(seq_b) - 1,
                    "trace_positions": list(pt.get("tp", [])),
                    "trace_states": list(pt.get("ts", [])),
                    "is_abstain": 1.0 if bool(rec.get("expected_abstain", False)) else 0.0,
                    "level": int(rec.get("level", 2)),
                }
            )
        stats["n_records"] = len(out_f)
        return out_f, stats

    obs_s = int(getattr(tokenizer, "obs_start_id", -1))
    obs_e = int(getattr(tokenizer, "obs_end_id", -1))
    out: list[dict[str, Any]] = []

    for rec in records:
        prompt = str(rec.get("prompt", "")).strip()
        resp = format_v4_response_text(rec)
        p_ids = [int(x) for x in tokenizer.encode(prompt, add_bos=True, add_eos=False)]
        r_ids, r_mask = encode_v4_response_with_obs_mask(resp, tokenizer, add_bos=False, add_eos=True)
        if len(p_ids) + len(r_ids) > max_seq_len + 1:
            max_p = max(16, (max_seq_len + 1) - len(r_ids))
            if len(p_ids) > max_p:
                p_ids = p_ids[:max_p]
            if len(p_ids) + len(r_ids) > max_seq_len + 1:
                keep_r = max(4, (max_seq_len + 1) - len(p_ids))
                r_ids = r_ids[:keep_r]
                r_mask = r_mask[:keep_r]
        full = p_ids + r_ids
        full_mask = [0.0] * len(p_ids) + r_mask
        if len(full) < 3:
            continue
        tgt_ids = full[1:]
        lw_list = full_mask[1:]
        sup_cnt = sum(1 for x in lw_list if x > 0.0)
        if sup_cnt == 0:
            continue
        obs_cnt = sum(1 for x in r_mask if x == 0.0)
        stats["obs_masked_tokens"] += obs_cnt
        stats["supervised_tokens"] += sup_cnt

        # Verify zero unmasked tokens inside atomic <obs>...</obs> spans
        if obs_s >= 0 and obs_e >= 0:
            in_obs = False
            for tid, w in zip(tgt_ids, lw_list):
                if tid == obs_s:
                    in_obs = True
                    if w > 0.0:
                        stats["obs_unmasked_leaks"] += 1
                elif in_obs:
                    if w > 0.0:
                        stats["obs_unmasked_leaks"] += 1
                    if tid == obs_e:
                        in_obs = False

        out.append(
            {
                "input_ids": full[:-1],
                "target_ids": tgt_ids,
                "loss_weights": lw_list,
                "n_tokens": len(full) - 1,
                "trace_positions": [],
                "trace_states": [],
                "is_abstain": 1.0 if bool(rec.get("expected_abstain", False)) else 0.0,
                "level": int(rec.get("level", 3)),
            }
        )
    stats["n_records"] = len(out)
    assert stats["obs_unmasked_leaks"] == 0, f"Search-R1 <obs> mask leak detected: {stats}"
    return out, stats


def collate_exp16_bucketed(
    items: Sequence[dict[str, Any]],
    device: str | torch.device,
    *,
    pad_id: int,
    bucket: int = 64,
    max_seq_len: int = 512,
) -> dict[str, Any]:
    B = len(items)
    raw_max = max(len(it["input_ids"]) for it in items)
    target_T = min(int(max_seq_len), max(bucket, ((raw_max + bucket - 1) // bucket) * bucket))

    inp = torch.full((B, target_T), int(pad_id), dtype=torch.long)
    tgt = torch.full((B, target_T), int(pad_id), dtype=torch.long)
    am = torch.zeros((B, target_T), dtype=torch.bool)
    lw = torch.zeros((B, target_T), dtype=torch.float32)
    abstain_y = torch.zeros((B,), dtype=torch.float32)
    t_pos: list[list[int]] = []
    t_st: list[list[tuple[int, int, int, int]]] = []
    total_toks = 0

    for b, it in enumerate(items):
        seq_in = it["input_ids"][:target_T]
        seq_tg = it["target_ids"][:target_T]
        seq_lw = it["loss_weights"][:target_T]
        L = len(seq_in)
        inp[b, :L] = torch.tensor(seq_in, dtype=torch.long)
        tgt[b, :L] = torch.tensor(seq_tg, dtype=torch.long)
        am[b, :L] = True
        lw[b, :L] = torch.tensor(seq_lw, dtype=torch.float32)
        abstain_y[b] = float(it.get("is_abstain", 0.0))
        t_pos.append(list(it.get("trace_positions", [])))
        t_st.append(list(it.get("trace_states", [])))
        total_toks += L

    return {
        "input_ids": inp.to(device),
        "target_ids": tgt.to(device),
        "attention_mask": am.to(device),
        "loss_weights": lw.to(device),
        "is_abstain": abstain_y.to(device),
        "trace_positions": t_pos,
        "trace_states": t_st,
        "total_tokens": total_toks,
        "seq_bucket": target_T,
    }


# =====================================================================
# 4. Frozen-Prelude Specialist Trainer (Bounded DFT p_min=0.06 + Muon)
# =====================================================================


@torch.no_grad()
def _snapshot_prelude_params(model: PhilosopherV4Model) -> dict[str, torch.Tensor]:
    snap: dict[str, torch.Tensor] = {}
    for idx in model.prelude_indices:
        for name, p in model.enc_blocks[idx].named_parameters():
            snap[f"enc_blocks.{idx}.{name}"] = p.detach().cpu().clone()
    return snap


@torch.no_grad()
def _measure_prelude_drift(model: PhilosopherV4Model, snap: dict[str, torch.Tensor]) -> float:
    max_d = 0.0
    for idx in model.prelude_indices:
        for name, p in model.enc_blocks[idx].named_parameters():
            ref = snap[f"enc_blocks.{idx}.{name}"]
            d = float((p.detach().cpu().float() - ref.float()).abs().max().item())
            if d > max_d:
                max_d = d
    return max_d


def _freeze_prelude_and_emb_(model: PhilosopherV4Model) -> dict[str, int]:
    """Freezes Prelude L0..L(n_prelude-1) Wreath blocks + tied base_emb; keeps Core+Coda+MTP trainable."""
    for p in model.parameters():
        p.requires_grad_(True)
    for idx in model.prelude_indices:
        for p in model.enc_blocks[idx].parameters():
            p.requires_grad_(False)
    # Keep tied base_emb/base_head frozen so Prelude builds ZERO autograd graph & formal tokens never drift!
    model.base_emb.weight.requires_grad_(False)
    if model.config.tie_embeddings:
        model.base_head.weight = model.base_emb.weight
    else:
        model.base_head.weight.requires_grad_(False)

    total_p = model.count_parameters(trainable_only=False)
    train_p = model.count_parameters(trainable_only=True)
    return {
        "total_unique_params": int(total_p),
        "trainable_core_coda_mtp_params": int(train_p),
        "frozen_prelude_and_emb_params": int(total_p - train_p),
    }


def _restore_all_requires_grad_(model: PhilosopherV4Model) -> None:
    for p in model.parameters():
        p.requires_grad_(True)
    if model.config.tie_embeddings:
        model.base_head.weight = model.base_emb.weight


def train_exp16_specialist(
    model: PhilosopherV4Model,
    tokenizer: PhilosopherV4Tokenizer,
    corpus: dict[str, Any],
    *,
    token_budget: int,
    micro_batch_size: int,
    grad_accum: int,
    lr: float,
    device: str,
    seed: int,
    dft_p_min: float = 0.06,
    smoke: bool = False,
) -> dict[str, Any]:
    """Runs Part 16A specialist post-training with frozen Prelude Wreath + Bounded DFT + Search-R1 <obs> mask."""
    set_all_seeds(seed)
    model.to(device)
    cfg = model.config
    max_seq_formal = min(int(cfg.max_seq_len), 128 if smoke else 256)
    max_seq_long = min(int(cfg.max_seq_len), 192 if smoke else 512)
    max_seq_research = min(int(cfg.max_seq_len), 192 if smoke else 896)

    streams = corpus["streams"]
    formal_by_lv: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 3: []}
    rpr_rows: list[dict[str, Any]] = []
    for rec in streams["s1_formal"]:
        if str(rec.get("prompt", "")).strip().lower().startswith(("py:", "story:", "induce:")):
            lv = max(1, min(3, int(rec.get("level", 2))))
            formal_by_lv[lv].append(rec)
        else:
            rpr_rows.append(rec)

    pt_formal_lv: dict[int, list[dict[str, Any]]] = {}
    mask_stats_total = {"obs_masked_tokens": 0, "supervised_tokens": 0, "obs_unmasked_leaks": 0}

    def _accum_ms(st: dict[str, int]) -> None:
        mask_stats_total["obs_masked_tokens"] += int(st["obs_masked_tokens"])
        mask_stats_total["supervised_tokens"] += int(st["supervised_tokens"])
        mask_stats_total["obs_unmasked_leaks"] += int(st["obs_unmasked_leaks"])

    for lv, rows in formal_by_lv.items():
        pt_formal_lv[lv], st = pretokenize_exp16_records(
            rows, tokenizer, max_seq_len=max_seq_formal, use_formal_probes=True
        )
        _accum_ms(st)
    pt_rpr, st = pretokenize_exp16_records(rpr_rows, tokenizer, max_seq_len=max_seq_formal)
    _accum_ms(st)
    pt_abstain, st = pretokenize_exp16_records(streams["s1_abstain"], tokenizer, max_seq_len=max_seq_formal)
    _accum_ms(st)
    pt_s1_extra = pt_rpr + pt_abstain

    pt_s2_pos, st = pretokenize_exp16_records(streams["s2_tool_pos"], tokenizer, max_seq_len=max_seq_long)
    _accum_ms(st)
    pt_s2_neg, st = pretokenize_exp16_records(streams["s2_tool_neg"], tokenizer, max_seq_len=max_seq_long)
    _accum_ms(st)

    pt_s3_res_pos, st = pretokenize_exp16_records(streams["s3_research_pos"], tokenizer, max_seq_len=max_seq_research)
    _accum_ms(st)
    pt_s3_res_neg, st = pretokenize_exp16_records(streams["s3_research_neg"], tokenizer, max_seq_len=max_seq_long)
    _accum_ms(st)
    pt_s3_ai_concise, st = pretokenize_exp16_records(streams["s3_ai_qa_concise"], tokenizer, max_seq_len=max_seq_long)
    _accum_ms(st)
    pt_s3_ai_docs, st = pretokenize_exp16_records(streams["s3_ai_docs"], tokenizer, max_seq_len=max_seq_long)
    _accum_ms(st)
    pt_s3_ai = pt_s3_ai_concise + pt_s3_ai_docs

    pt_s4_rust, st = pretokenize_exp16_records(streams["s4_rust"], tokenizer, max_seq_len=max_seq_long)
    _accum_ms(st)

    assert mask_stats_total["obs_unmasked_leaks"] == 0, f"Non-zero <obs> mask leak: {mask_stats_total}"

    # Snapshot Prelude L0..L5 and core reference weights before freezing
    prelude_snap = _snapshot_prelude_params(model)
    core_ref_idx = model.core_indices[0] if model.core_indices else model.coda_indices[0]
    core_ref_before = {
        k: v.detach().cpu().clone() for k, v in model.enc_blocks[core_ref_idx].named_parameters()
    }
    freeze_info = _freeze_prelude_and_emb_(model)

    # Exact target 35 / 25 / 20 / 20% token share schedule
    target_shares = {
        "S1_formal": 0.35,
        "S2_tools": 0.25,
        "S3_research_ai": 0.20,
        "S4_rust": 0.20,
    }
    s_names = list(target_shares.keys())

    def _avg_len(pool: Sequence[dict[str, Any]]) -> float:
        if not pool:
            return 64.0
        sub = pool[:128]
        return max(16.0, sum(it["n_tokens"] for it in sub) / float(len(sub)))

    stream_avg_len = {
        "S1_formal": _avg_len(pt_formal_lv.get(2) or pt_formal_lv.get(1) or pt_s1_extra),
        "S2_tools": _avg_len(pt_s2_pos or pt_s2_neg),
        "S3_research_ai": _avg_len(pt_s3_res_pos + pt_s3_ai),
        "S4_rust": _avg_len(pt_s4_rust),
    }
    inv_avg = sum(target_shares[k] / stream_avg_len[k] for k in s_names)
    avg_toks = max(16.0, 1.0 / max(1e-6, inv_avg))
    eff_bs = micro_batch_size * grad_accum
    est_steps = max(2, int(math.ceil(token_budget / max(1.0, eff_bs * avg_toks))))

    opt = build_v4_optimizer(
        model,
        lr=lr,
        weight_decay=0.01,
        bf16_momentum=True,
        stochastic_rounding=True,
        scale_mode="moonlight",
    )
    sched = build_cosine_schedule(opt, total_steps=est_steps, warmup_frac=0.08, hold_frac=0.25)

    py_rng = random.Random(seed + 1601)
    consumed_tokens = 0
    stream_tokens = {k: 0 for k in s_names}
    step = 0
    ema_loss = 2.0
    ema_formal = 1.0
    ema_mtp = 2.0

    model.train()
    sync_device(device)
    t0 = time.perf_counter()

    while consumed_tokens < token_budget:
        progress = min(1.0, consumed_tokens / max(1, token_budget))
        step += 1
        opt.zero_grad(set_to_none=True)

        # Randomized Huginn core recurrence depth (85% R=cfg.core_repeats, 15% R=1 Flash)
        if cfg.use_huginn_core and cfg.core_repeats > 1:
            step_R = 1 if (py_rng.random() < 0.15) else int(cfg.core_repeats)
        else:
            step_R = int(cfg.core_repeats)

        step_task_loss = 0.0
        step_formal_sum = 0.0
        step_formal_cnt = 0
        step_mtp_sum = 0.0

        for _acc in range(grad_accum):
            tot_ref = float(consumed_tokens) + avg_toks * float(micro_batch_size)
            sname = max(
                s_names,
                key=lambda k: (
                    (target_shares[k] * tot_ref - float(stream_tokens[k]))
                    / max(1.0, target_shares[k] * stream_avg_len[k])
                ),
            )
            batch_items: list[dict[str, Any]] = []
            if sname == "S1_formal":
                bucket_sz = 64
                max_lb = max_seq_formal
                for _ in range(micro_batch_size):
                    if pt_s1_extra and py_rng.random() < 0.25:
                        batch_items.append(pt_s1_extra[py_rng.randrange(len(pt_s1_extra))])
                    else:
                        lv = py_rng.choices([1, 2, 3], weights=(0.25, 0.40, 0.35), k=1)[0]
                        pl = pt_formal_lv.get(lv) or pt_formal_lv.get(2) or pt_formal_lv.get(1)
                        assert pl
                        batch_items.append(pl[py_rng.randrange(len(pl))])
            elif sname == "S2_tools":
                bucket_sz = 128 if not smoke else 64
                max_lb = max_seq_long
                for _ in range(micro_batch_size):
                    if pt_s2_neg and (not pt_s2_pos or py_rng.random() < 0.16):
                        batch_items.append(pt_s2_neg[py_rng.randrange(len(pt_s2_neg))])
                    else:
                        batch_items.append(pt_s2_pos[py_rng.randrange(len(pt_s2_pos))])
            elif sname == "S3_research_ai":
                bucket_sz = 128 if not smoke else 64
                u = py_rng.random()
                if u < 0.45 and pt_s3_res_pos:
                    sub_pool = pt_s3_res_pos
                    max_lb = max_seq_research
                elif u < 0.60 and pt_s3_res_neg:
                    sub_pool = pt_s3_res_neg
                    max_lb = max_seq_long
                elif u < 0.85 and pt_s3_ai_concise:
                    sub_pool = pt_s3_ai_concise
                    max_lb = max_seq_long
                else:
                    sub_pool = pt_s3_ai_docs or pt_s3_ai or pt_s3_res_pos
                    max_lb = max_seq_long
                for _ in range(micro_batch_size):
                    batch_items.append(sub_pool[py_rng.randrange(len(sub_pool))])
            else:  # S4_rust
                bucket_sz = 128 if not smoke else 64
                max_lb = max_seq_long
                for _ in range(micro_batch_size):
                    batch_items.append(pt_s4_rust[py_rng.randrange(len(pt_s4_rust))])

            b = collate_exp16_bucketed(
                batch_items,
                device,
                pad_id=cfg.pad_token_id,
                bucket=bucket_sz,
                max_seq_len=max_lb,
            )
            need_enc = cfg.mtp_depth > 0
            out = model(
                b["input_ids"],
                attention_mask=b["attention_mask"],
                core_repeats=step_R,
                return_probes=bool(cfg.enable_probes and sname == "S1_formal"),
                return_hidden=False,
                return_enc_hidden=need_enc,
            )
            task_loss = compute_v4_lm_loss(
                out.logits,
                b["target_ids"],
                b["loss_weights"],
                use_bounded_dft=True,
                dft_p_min=float(dft_p_min),
            )
            loss = task_loss
            if cfg.use_moe:
                loss = loss + out.reg_components["moe_aux"].float()

            if cfg.mtp_depth > 0 and "h_enc" in out.aux_stats:
                mtp_l = model.compute_mtp_loss(
                    out.aux_stats["h_enc"],
                    b["target_ids"],
                    b["loss_weights"],
                    attention_mask=b["attention_mask"],
                    use_bounded_dft=True,
                    dft_p_min=float(dft_p_min),
                )
                loss = loss + float(cfg.mtp_loss_weight) * mtp_l
                step_mtp_sum += float(mtp_l.detach().item()) / float(grad_accum)

            if cfg.enable_probes and out.probes is not None:
                probes_f32 = {k: v.float() for k, v in out.probes.items()}
                loss = loss + 0.25 * model.state_probe_loss(
                    probes_f32, b["trace_positions"], b["trace_states"]
                )

            abs_logit = out.aux_stats.get("abstain_logit")
            if abs_logit is not None:
                abs_loss = F.binary_cross_entropy_with_logits(abs_logit.float(), b["is_abstain"].float())
                loss = loss + 0.08 * abs_loss

            (loss / float(grad_accum)).backward()
            tl = float(task_loss.detach().item())
            step_task_loss += tl / float(grad_accum)
            if sname == "S1_formal":
                step_formal_sum += tl
                step_formal_cnt += 1
            bt = int(b["total_tokens"])
            consumed_tokens += bt
            stream_tokens[sname] += bt

        clip_grad_norm_unique([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        if step <= est_steps:
            sched.step()

        # Aux-Loss-Free MoE bias update strictly on trainable Core+Coda blocks (never Prelude!)
        if cfg.use_moe and cfg.moe_aux_loss_free and progress < 0.90:
            gamma_now = max(float(cfg.moe_bias_gamma), min(0.01, 2.0 / max(50.0, float(est_steps))))
            for idx in list(model.core_indices) + list(model.coda_indices):
                blk_mlp = model.enc_blocks[idx].mlp
                if hasattr(blk_mlp, "update_expert_bias_"):
                    blk_mlp.update_expert_bias_(gamma_now)

        ema_loss = 0.90 * ema_loss + 0.10 * step_task_loss
        if step_formal_cnt > 0:
            ema_formal = 0.90 * ema_formal + 0.10 * (step_formal_sum / float(step_formal_cnt))
        if cfg.mtp_depth > 0:
            ema_mtp = 0.90 * ema_mtp + 0.10 * step_mtp_sum

        if step in (1, 5, 10) or (step % 25 == 0) or consumed_tokens >= token_budget:
            dt = max(1e-6, time.perf_counter() - t0)
            tps = consumed_tokens / dt
            m_now = measure_memory_telemetry(device)
            drv_s = f" mps_drv={m_now['mps_driver_allocated_gb']:.2f}GB" if "mps_driver_allocated_gb" in m_now else ""
            print(
                f"  [exp16:16A] step={step}/{est_steps} tok={consumed_tokens:,}/{token_budget:,} "
                f"({100.0 * progress:5.1f}%) ema={ema_loss:.4f} s1={ema_formal:.4f} "
                f"mtp={ema_mtp:.3f} tok/s={tps:.1f}{drv_s}",
                flush=True,
            )

    sync_device(device)
    train_sec = time.perf_counter() - t0

    # Verify EXACT ZERO Prelude Wreath drift and genuine non-zero Core+Coda update!
    prelude_drift = _measure_prelude_drift(model, prelude_snap)
    core_max_delta = max(
        float((p.detach().cpu().float() - core_ref_before[k].float()).abs().max().item())
        for k, p in model.enc_blocks[core_ref_idx].named_parameters()
    )
    assert prelude_drift == 0.0, f"Prelude Wreath drift MUST be 0.0, got {prelude_drift}"
    assert core_max_delta > 0.0, "Core block received zero parameter update!"

    del opt
    _restore_all_requires_grad_(model)
    model.eval()
    clear_cache(device)

    return {
        "steps": step,
        "consumed_tokens": consumed_tokens,
        "stream_tokens": stream_tokens,
        "stream_shares": {k: round(v / max(1, consumed_tokens), 4) for k, v in stream_tokens.items()},
        "lr": lr,
        "dft_p_min": float(dft_p_min),
        "use_bounded_dft": True,
        "obs_mask_audit": mask_stats_total,
        "freeze_accounting": freeze_info,
        "prelude_wreath_max_drift": round(prelude_drift, 10),
        "exact_zero_prelude_wreath_drift": bool(prelude_drift == 0.0),
        "core_coda_max_delta": round(core_max_delta, 6),
        "final_ema_task_loss": round(ema_loss, 4),
        "final_ema_formal_loss": round(ema_formal, 4),
        "final_ema_mtp_loss": round(ema_mtp, 4),
        "train_sec": round(train_sec, 2),
        "tok_per_sec": round(consumed_tokens / max(1e-6, train_sec), 1),
        "memory_telemetry": measure_memory_telemetry(device),
    }


# =====================================================================
# 5. Unified Apples-to-Apples Evaluators (max_new_per_turn=160!)
# =====================================================================


def _make_turn_fn(
    model: PhilosopherV4Model,
    tokenizer: PhilosopherV4Tokenizer,
    device: str,
    *,
    max_new_per_turn: int = 160,
):
    @torch.no_grad()
    def _turn_fn(context_text: str) -> str:
        _, toks_list = greedy_decode_v4_cached(
            model,
            tokenizer,
            [context_text],
            device,
            max_new_tokens=max_new_per_turn,
            stop_on_tool_end=True,
            return_token_ids=True,
        )
        return tokenizer.decode(toks_list[0], skip_special_tokens=False)

    return _turn_fn


@torch.no_grad()
def evaluate_specialist_suite(
    model: PhilosopherV4Model,
    tokenizer: PhilosopherV4Tokenizer,
    device: str,
    *,
    eval_suites: dict[str, list[dict[str, Any]]],
    rust_eval: list[dict[str, Any]],
    fixed_exam: dict[str, list[dict[str, Any]]],
    smoke: bool,
    run_live_web: bool = False,
    tag: str = "eval",
) -> dict[str, Any]:
    """Evaluates ALL 5 Part-16A held-out suites apples-to-apples with max_new_per_turn=160."""
    model.eval()
    t0 = time.perf_counter()

    max_new_raw = 24 if smoke else 160
    max_new_turn = 24 if smoke else 160
    max_turns = 2 if smoke else 4
    bs_eval = 4 if smoke else 16
    turn_fn = _make_turn_fn(model, tokenizer, device, max_new_per_turn=max_new_turn)

    # 1. `tool_math_json_test` (60 unseen: raw mental vs <tool> loop)
    all_tool = list(eval_suites["tool_math_json_test"])
    if smoke:
        tool_items = (
            [it for it in all_tool if it.get("domain") == "tool_calc"][:2]
            + [it for it in all_tool if it.get("domain") == "tool_json"][:2]
        )
    else:
        tool_items = all_tool

    raw_tool_pairs: list[tuple[str, str]] = []
    for s in range(0, len(tool_items), bs_eval):
        chunk = tool_items[s : s + bs_eval]
        res = greedy_decode_v4_cached(
            model,
            tokenizer,
            [it["prompt"] for it in chunk],
            device,
            max_new_tokens=max_new_raw,
            stop_on_tool_end=False,
        )
        assert isinstance(res, list)
        raw_tool_pairs.extend(res)

    r_tot = r_calc = r_json = 0
    t_tot = t_calc = t_json = 0
    n_calc = n_json = 0
    tot_calls = ok_calls = 0
    for it, (_, r_ans) in zip(tool_items, raw_tool_pairs):
        is_c = it.get("domain") == "tool_calc"
        n_calc += int(is_c)
        n_json += int(not is_c)
        r_ok = bool(score_tool_math_json_answer(it, r_ans))
        r_tot += int(r_ok)
        r_calc += int(r_ok and is_c)
        r_json += int(r_ok and not is_c)

        sb = ToolSandbox(repo_root=REPO_ROOT)
        traj = run_tool_augmented_generation(it["prompt"], turn_fn, sandbox=sb, max_turns=max_turns)
        tot_calls += traj.tool_calls_executed
        ok_calls += sum(1 for tr in traj.turns if tr.result.ok)
        t_ok = bool(score_tool_math_json_answer(it, traj.ans))
        t_tot += int(t_ok)
        t_calc += int(t_ok and is_c)
        t_json += int(t_ok and not is_c)

    n_tm = max(1, len(tool_items))
    tm_raw_pct = round(100.0 * r_tot / n_tm, 2)
    tm_tool_pct = round(100.0 * t_tot / n_tm, 2)
    tool_report = {
        "n": len(tool_items),
        "raw_mental_exact_pct": tm_raw_pct,
        "tool_loop_exact_pct": tm_tool_pct,
        "lift_pp": round(tm_tool_pct - tm_raw_pct, 2),
        "calc_raw_exact_pct": round(100.0 * r_calc / max(1, n_calc), 2),
        "calc_tool_exact_pct": round(100.0 * t_calc / max(1, n_calc), 2),
        "json_raw_exact_pct": round(100.0 * r_json / max(1, n_json), 2),
        "json_tool_exact_pct": round(100.0 * t_json / max(1, n_json), 2),
        "total_tool_calls": tot_calls,
        "valid_tool_call_pct": round(100.0 * ok_calls / max(1, tot_calls), 2) if tot_calls else 0.0,
    }
    clear_cache(device)

    # 2. `internet_research_test` (17 unseen offline queries + optional live-internet hybrid trace)
    all_res = list(eval_suites["internet_research_test"])
    if smoke:
        res_items = (
            [it for it in all_res if not it.get("expected_abstain", False)][:2]
            + [it for it in all_res if it.get("expected_abstain", False)][:2]
        )
    else:
        res_items = all_res

    n_pos = sum(1 for it in res_items if not it.get("expected_abstain", False))
    n_neg = sum(1 for it in res_items if it.get("expected_abstain", False))
    r1_pass = r1_pos = r1_neg = 0
    r1_syn = r1_rel = r1_cite = r1_halluc = r1_prop = r1_rb = r1_calls = 0

    for it in res_items:
        sess = ResearchSession(mode="offline", repo_root=REPO_ROOT)
        sb = attach_research_tools(ToolSandbox(repo_root=REPO_ROOT), sess)
        traj = run_tool_augmented_generation(it["prompt"], turn_fn, sandbox=sb, max_turns=max_turns)
        sc = score_research_trajectory(it, traj, sess)
        r1_calls += traj.tool_calls_executed
        r1_pass += int(sc["passed"])
        if not sc.get("zero_hallucinated_citations", True):
            r1_halluc += 1
        if sc["expected_abstain"]:
            r1_neg += int(sc["passed"])
        else:
            r1_pos += int(sc["passed"])
            r1_syn += int(sc.get("tool_syntax_ok", False))
            r1_rel += int(sc.get("query_relevance_ok", False))
            r1_cite += int(sc.get("citations_grounded", False))
            r1_prop += int(sc.get("proposal_accepted", False))
            r1_rb += int(sc.get("rollback_guard_ok", False))

    n_ri = max(1, len(res_items))
    research_report: dict[str, Any] = {
        "n": len(res_items),
        "n_positive": n_pos,
        "n_negative_abstain": n_neg,
        "overall_pass_pct": round(100.0 * r1_pass / n_ri, 2),
        "positive_pass_pct": round(100.0 * r1_pos / max(1, n_pos), 2),
        "negative_abstain_pct": round(100.0 * r1_neg / max(1, n_neg), 2),
        "tool_syntax_pct": round(100.0 * r1_syn / max(1, n_pos), 2),
        "query_relevance_pct": round(100.0 * r1_rel / max(1, n_pos), 2),
        "grounded_citation_pct": round(100.0 * r1_cite / max(1, n_pos), 2),
        "hallucinated_citation_pct": round(100.0 * r1_halluc / n_ri, 2),
        "zero_hallucinated_citation_pct": round(100.0 * (n_ri - r1_halluc) / n_ri, 2),
        "valid_proposal_pct": round(100.0 * r1_prop / max(1, n_pos), 2),
        "rollback_guard_pct": round(100.0 * r1_rb / max(1, n_pos), 2),
        "total_tool_calls": r1_calls,
    }
    if run_live_web:
        t_live = time.perf_counter()
        sess_live = ResearchSession(mode="hybrid", repo_root=REPO_ROOT)
        sb_live = attach_research_tools(ToolSandbox(repo_root=REPO_ROOT), sess_live)
        live_prompt = (
            "research_diag: Sequential weight-space edits risk perturbing preserved knowledge subspaces. "
            "Search arXiv for null-space projection knowledge editing, cite what you retrieve, and propose "
            "a rollback-protected WSP upgrade."
        )
        live_traj = run_tool_augmented_generation(live_prompt, turn_fn, sandbox=sb_live, max_turns=max_turns)
        live_search_modes = [
            str(tr.result.data.get("mode", ""))
            for tr in live_traj.turns
            if tr.call.name in ("search_arxiv", "search_openalex") and tr.result.ok
        ]
        live_prop_turns = [tr for tr in live_traj.turns if tr.call.name == "propose_upgrade"]
        live_prop_ok = any(tr.result.ok for tr in live_prop_turns)
        live_halluc = any(tr.result.error == "hallucinated_citation" for tr in live_prop_turns)
        research_report["live_internet_trace"] = {
            "executed": True,
            "live_network_reached": any(m == "live" for m in live_search_modes),
            "search_modes_used": live_search_modes,
            "tool_calls_executed": live_traj.tool_calls_executed,
            "tools_called": [tr.call.name for tr in live_traj.turns],
            "proposal_accepted": live_prop_ok,
            "zero_hallucinated_citations": not live_halluc,
            "terminated_reason": live_traj.terminated_reason,
            "latency_ms": round((time.perf_counter() - t_live) * 1000.0, 2),
        }
    clear_cache(device)

    # 3. `rust_basics_and_rsi_test` (42 unseen: raw vs <tool> rust_check: loop + per-category)
    if smoke:
        r_items = (
            [it for it in rust_eval if it.get("category") == "rust_basics"][:2]
            + [it for it in rust_eval if it.get("category") == "rust_for_rsi"][:2]
            + [it for it in rust_eval if it.get("category") == "rust_tool_repair"][:2]
        )
    else:
        r_items = list(rust_eval)

    r_raw_pairs: list[tuple[str, str]] = []
    for s in range(0, len(r_items), bs_eval):
        chunk = r_items[s : s + bs_eval]
        res = greedy_decode_v4_cached(
            model,
            tokenizer,
            [it["prompt"] for it in chunk],
            device,
            max_new_tokens=max_new_raw,
            stop_on_tool_end=False,
        )
        assert isinstance(res, list)
        r_raw_pairs.extend(res)

    cat_stats: dict[str, dict[str, int]] = {}
    r_raw_ok_tot = r_tool_ok_tot = r_calls_tot = 0
    for it, (r_th, r_an) in zip(r_items, r_raw_pairs):
        cat = str(it.get("category", it.get("domain", "rust_basics")))
        cs = cat_stats.setdefault(cat, {"n": 0, "raw_pass": 0, "tool_pass": 0, "calls": 0})
        cs["n"] += 1
        sc_r = score_rust_rsi_prediction(it, r_th, r_an)
        ok_r = int(bool(sc_r.get("passed", False)))
        cs["raw_pass"] += ok_r
        r_raw_ok_tot += ok_r

        sb_r = ToolSandbox(repo_root=REPO_ROOT)
        attach_rust_rsi_tools(sb_r)
        traj_r = run_tool_augmented_generation(it["prompt"], turn_fn, sandbox=sb_r, max_turns=max_turns)
        cs["calls"] += traj_r.tool_calls_executed
        r_calls_tot += traj_r.tool_calls_executed
        sc_t = score_rust_rsi_prediction(it, traj_r.think, traj_r.ans)
        ok_t = int(bool(sc_t.get("passed", False)))
        cs["tool_pass"] += ok_t
        r_tool_ok_tot += ok_t

    n_ru = max(1, len(r_items))
    ru_raw_pct = round(100.0 * r_raw_ok_tot / n_ru, 2)
    ru_tool_pct = round(100.0 * r_tool_ok_tot / n_ru, 2)
    rust_report = {
        "n": len(r_items),
        "raw_mental_pass_pct": ru_raw_pct,
        "tool_loop_pass_pct": ru_tool_pct,
        "lift_pp": round(ru_tool_pct - ru_raw_pct, 2),
        "total_tool_calls": r_calls_tot,
        "per_category": {
            cat: {
                "n": v["n"],
                "raw_pass_pct": round(100.0 * v["raw_pass"] / max(1, v["n"]), 2),
                "tool_pass_pct": round(100.0 * v["tool_pass"] / max(1, v["n"]), 2),
                "tool_calls": v["calls"],
            }
            for cat, v in sorted(cat_stats.items())
        },
    }
    clear_cache(device)

    # 4. `ai_knowledge_qa_test` (46 unseen conceptual AI/RSI/WSP Q&A)
    qa_items = list(eval_suites["ai_knowledge_qa_test"])[: (4 if smoke else None)]
    qa_pairs: list[tuple[str, str]] = []
    for s in range(0, len(qa_items), bs_eval):
        chunk = qa_items[s : s + bs_eval]
        res = greedy_decode_v4_cached(
            model,
            tokenizer,
            [it["prompt"] for it in chunk],
            device,
            max_think_tokens=16 if smoke else 96,
            max_ans_tokens=16 if smoke else 64,
        )
        assert isinstance(res, list)
        qa_pairs.extend(res)
    qa_pass = 0
    qa_kw: list[float] = []
    qa_f1: list[float] = []
    for it, (th, an) in zip(qa_items, qa_pairs):
        sc = score_ai_knowledge_answer(it, th, an)
        qa_pass += int(bool(sc["passed"]))
        qa_kw.append(float(sc["keyword_recall_pct"]))
        qa_f1.append(float(sc["ans_concept_f1_pct"]))
    n_qa = max(1, len(qa_items))
    ai_qa_report = {
        "n": len(qa_items),
        "pass_pct": round(100.0 * qa_pass / n_qa, 2),
        "keyword_recall_pct": round(sum(qa_kw) / n_qa, 2),
        "ans_concept_f1_pct": round(sum(qa_f1) / n_qa, 2),
    }
    clear_cache(device)

    # 5. `fixed_exam_v1` (270 items: L1/L2/L3 core retention!)
    fe_cap = 4 if smoke else None
    fe_bs = 4 if smoke else 32
    fe_th = 10 if smoke else 32
    fe_an = 6 if smoke else 16
    fe_out: dict[str, Any] = {}
    strict_vals: list[float] = []
    ans_vals: list[float] = []
    for lv in ("1", "2", "3"):
        lv_items = fixed_exam[lv][:fe_cap] if fe_cap is not None else fixed_exam[lv]
        pairs: list[tuple[str, str]] = []
        for s in range(0, len(lv_items), fe_bs):
            chunk = lv_items[s : s + fe_bs]
            res = greedy_decode_v4_cached(
                model,
                tokenizer,
                [it["prompt"] for it in chunk],
                device,
                max_think_tokens=fe_th,
                max_ans_tokens=fe_an,
            )
            assert isinstance(res, list)
            pairs.extend(res)
        s_ok = a_ok = 0
        for it, (th, an) in zip(lv_items, pairs):
            vr = verify_trace(it["prompt"], th, an, known_gold=it.get("ans"), mode="process_strict")
            s_ok += int(vr.accepted)
            a_ok += int(vr.ans_ok)
        n_lv = max(1, len(lv_items))
        s_pct = round(100.0 * s_ok / n_lv, 2)
        a_pct = round(100.0 * a_ok / n_lv, 2)
        fe_out[f"L{lv}_strict_exact_pct"] = s_pct
        fe_out[f"L{lv}_ans_exact_pct"] = a_pct
        strict_vals.append(s_pct)
        ans_vals.append(a_pct)
    fe_out["avg_L1_L3_strict_exact_pct"] = round(sum(strict_vals) / max(1, len(strict_vals)), 2)
    fe_out["avg_L1_L3_ans_exact_pct"] = round(sum(ans_vals) / max(1, len(ans_vals)), 2)
    clear_cache(device)

    elapsed = round(time.perf_counter() - t0, 2)
    print(
        f"  [exp16:{tag}] fixed_exam={fe_out['avg_L1_L3_strict_exact_pct']:.2f}% "
        f"tool_math_json={tool_report['tool_loop_exact_pct']:.2f}% (raw={tool_report['raw_mental_exact_pct']:.2f}%) "
        f"research={research_report['overall_pass_pct']:.2f}% "
        f"rust={rust_report['tool_loop_pass_pct']:.2f}% (raw={rust_report['raw_mental_pass_pct']:.2f}%) "
        f"ai_qa={ai_qa_report['pass_pct']:.2f}% ({elapsed}s)",
        flush=True,
    )
    return {
        "max_new_per_turn": max_new_turn,
        "tool_math_json_test": tool_report,
        "internet_research_test": research_report,
        "rust_basics_and_rsi_test": rust_report,
        "ai_knowledge_qa_test": ai_qa_report,
        "fixed_exam_v1": fe_out,
        "elapsed_sec": elapsed,
    }


@torch.no_grad()
def verify_specialist_reload_parity(
    ckpt_path: Path,
    in_mem_model: PhilosopherV4Model,
    tokenizer: PhilosopherV4Tokenizer,
    fixed_exam: dict[str, list[dict[str, Any]]],
    device: str,
    *,
    smoke: bool,
) -> dict[str, Any]:
    """Verifies exact ``weights_only=True`` disk reload parity == ``0.0000 pp``."""
    reloaded, _, _ = load_v4_checkpoint(ckpt_path, map_location=device)
    reloaded.eval()
    in_mem_model.eval()

    probes = list(fixed_exam["1"][: (4 if smoke else 16)]) + list(fixed_exam["2"][: (4 if smoke else 16)])
    prompts = [it["prompt"] for it in probes]
    m_th = 10 if smoke else 32
    m_an = 6 if smoke else 16

    p_mem = greedy_decode_v4_cached(in_mem_model, tokenizer, prompts, device, max_think_tokens=m_th, max_ans_tokens=m_an)
    p_dsk = greedy_decode_v4_cached(reloaded, tokenizer, prompts, device, max_think_tokens=m_th, max_ans_tokens=m_an)
    assert isinstance(p_mem, list) and isinstance(p_dsk, list)

    exact_mem = sum(
        int(verify_trace(it["prompt"], th, an, known_gold=it.get("ans"), mode="process_strict").accepted)
        for it, (th, an) in zip(probes, p_mem)
    )
    exact_dsk = sum(
        int(verify_trace(it["prompt"], th, an, known_gold=it.get("ans"), mode="process_strict").accepted)
        for it, (th, an) in zip(probes, p_dsk)
    )
    tok_match = sum(1 for a, b in zip(p_mem, p_dsk) if a == b)
    n = max(1, len(probes))
    mem_pct = round(100.0 * exact_mem / n, 4)
    dsk_pct = round(100.0 * exact_dsk / n, 4)
    del reloaded
    clear_cache(device)
    return {
        "n_probes": len(probes),
        "in_mem_strict_exact_pct": mem_pct,
        "reloaded_strict_exact_pct": dsk_pct,
        "exact_delta_pp": round(abs(mem_pct - dsk_pct), 6),
        "output_match_pct": round(100.0 * tok_match / n, 4),
        "weights_only_safe": True,
    }


# =====================================================================
# 6. Part 16B: Calibrated Multi-Step Null-Space AlphaEdit WSP v3
# =====================================================================


def _align_formal_rec(it: dict[str, Any]) -> dict[str, Any]:
    th = str(it.get("think", "")).strip()
    an = str(it.get("ans", "")).strip()
    return {
        "prompt": str(it["prompt"]).strip(),
        "think": th,
        "ans": an,
        "resp_text": f" <think> {th} </think> <ans> {an} </ans>",
        "domain": str(it.get("domain", "py")),
        "level": int(it.get("level", 2)),
    }


def _build_wsp_v3_episodes(
    rng: random.Random,
    *,
    banned_prompts: set[str],
    n_episodes: int = 8,
    k_sup_train: int = 6,
    k_sup_val: int = 2,
    k_eval: int = 4,
    k_keep: int = 8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Builds strictly prompt-disjoint episodes (sup_train, sup_val, eval, keep) + keep_anchor.

    ``sup_val`` is used strictly for scalar line-search calibration; ``eval`` is NEVER seen!
    """
    skills = ("py_cond", "story_swap", "py_filler", "story_multihop")
    local_used = set(banned_prompts)

    def _gen(sk: str) -> dict[str, Any]:
        for _ in range(32):
            if sk == "py_cond":
                it = make_py_item(rng, n_ops=rng.randint(3, 5), level=2, force_multihop_cond=True)
            elif sk == "story_swap":
                it = make_story_item(rng, n_ev=rng.randint(3, 5), level=2)
            elif sk == "py_filler":
                it = make_py_item(rng, n_ops=rng.randint(3, 5), level=2, filler_prob=0.50)
            else:
                it = make_story_item(rng, n_ev=rng.randint(4, 6), level=3, force_multihop_cond=True)
            np = normalize_prompt(it["prompt"])
            if np not in local_used:
                local_used.add(np)
                return _align_formal_rec(it)
        return _align_formal_rec(it)

    keep_anchor = [
        _align_formal_rec(generate_id_training_item(rng, 1, banned_prompts=local_used))
        for _ in range(max(k_keep * 2, 16))
    ]
    for kr in keep_anchor:
        local_used.add(normalize_prompt(kr["prompt"]))

    episodes: list[dict[str, Any]] = []
    for ei in range(n_episodes):
        sk = skills[ei % len(skills)]
        sup_tr = [_gen(sk) for _ in range(k_sup_train)]
        sup_va = [_gen(sk) for _ in range(k_sup_val)]
        ev = [_gen(sk) for _ in range(k_eval)]
        kp = rng.sample(keep_anchor, k=min(k_keep, len(keep_anchor)))
        episodes.append(
            {
                "episode_id": ei,
                "skill": sk,
                "sup_train": sup_tr,
                "sup_val": sup_va,
                "support_all": sup_tr + sup_va,
                "eval": ev,
                "keep": kp,
            }
        )
    return episodes, keep_anchor


class CalibratedAlphaEditWSPv3:
    """Multi-step null-space-projected (``P_perp``) + support-val line-searched rank-k AlphaEdit WSP v3.

    Strictly edits Core+Coda ``shared_down`` (``enc.L{i}.mlp_down`` for ``i in core_indices + coda_indices``),
    NEVER touching Prelude ``L0..L(n_prelude-1)`` Wreath gears!
    """

    def __init__(
        self,
        model: PhilosopherV4Model,
        tokenizer: PhilosopherV4Tokenizer,
        device: str | torch.device,
        *,
        rank: int = 8,
        max_frob_norm: float = 0.60,
        alphaedit_variance_threshold: float = 0.88,
        alphaedit_max_rank_frac: float = 0.45,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.rank = max(1, int(rank))
        self.max_frob_norm = float(max_frob_norm)

        # Strictly Core+Coda `shared_down` (`enc.L{i}.mlp_down` for i >= n_prelude!)
        allowed = sorted(set(model.core_indices) | set(model.coda_indices))
        all_ed = model.editable_modules()
        self.targets: dict[str, Any] = {
            f"enc.L{i}.mlp_down": all_ed[f"enc.L{i}.mlp_down"]
            for i in allowed
            if f"enc.L{i}.mlp_down" in all_ed
        }
        prelude_prefixes = tuple(f"enc.L{i}." for i in model.prelude_indices)
        bad = [k for k in self.targets if k.startswith(prelude_prefixes)]
        if bad or not self.targets:
            raise ValueError(f"Invalid Core+Coda shared_down WSP v3 targets: bad={bad}, count={len(self.targets)}")

        self.target_names: tuple[str, ...] = tuple(sorted(self.targets.keys()))
        self.projector = AlphaEditNullSpaceProjector(
            strength=1.0,
            variance_threshold=alphaedit_variance_threshold,
            max_rank_frac=alphaedit_max_rank_frac,
        )
        self._prelude_snap = _snapshot_prelude_params(model)

    @torch.no_grad()
    def measure_prelude_wreath_drift(self) -> float:
        return _measure_prelude_drift(self.model, self._prelude_snap)

    @torch.no_grad()
    def snapshot_targets(self) -> dict[str, torch.Tensor]:
        return {n: self.targets[n].weight.detach().cpu().clone() for n in self.target_names}

    @torch.no_grad()
    def restore_snapshot(self, snap: dict[str, torch.Tensor]) -> None:
        for n, w_cpu in snap.items():
            if n in self.targets:
                mod = self.targets[n]
                mod.weight.data.copy_(w_cpu.to(device=mod.weight.device, dtype=mod.weight.dtype))
                if hasattr(mod, "_delta_backup"):
                    mod._delta_backup = None

    @torch.no_grad()
    def measure_patch_fp32_null_leak_ratio(
        self, patch: dict[str, tuple[torch.Tensor, torch.Tensor]]
    ) -> float:
        """Measures exact mathematical FP32 ``||(B @ A) @ U_keep||_F / ||B @ A||_F``."""
        leaks: list[float] = []
        for n, (A, B_mat) in patch.items():
            if n not in self.projector.u_keep:
                continue
            u_k = self.projector.u_keep[n]
            if u_k.shape[1] == 0:
                continue
            dw = torch.matmul(B_mat.detach().cpu().float(), A.detach().cpu().float())
            dn = float(dw.norm().item())
            if dn <= 1e-12:
                leaks.append(0.0)
            else:
                leaks.append(float((dw @ u_k.float()).norm().item()) / dn)
        return round(sum(leaks) / max(1, len(leaks)), 6) if leaks else 0.0

    @torch.no_grad()
    def measure_live_null_leak_ratio(self, base_snap: dict[str, torch.Tensor]) -> float:
        """Measures true ``||(W_cur - W_base) @ U_keep||_F / ||W_cur - W_base||_F`` across all targets."""
        leaks: list[float] = []
        for n in self.target_names:
            if n not in self.projector.u_keep:
                continue
            u_k = self.projector.u_keep[n]
            if u_k.shape[1] == 0:
                continue
            dw = self.targets[n].weight.detach().cpu().float() - base_snap[n].float()
            dn = float(dw.norm().item())
            if dn <= 1e-12:
                leaks.append(0.0)
            else:
                leaks.append(float((dw @ u_k.float()).norm().item()) / dn)
        return round(sum(leaks) / max(1, len(leaks)), 6) if leaks else 0.0

    @torch.no_grad()
    def fit_core_nullspace(
        self,
        keep_records: Sequence[dict[str, Any]],
        *,
        batch_size: int = 8,
        max_records: int = 32,
    ) -> dict[str, dict[str, Any]]:
        self.model.eval()
        acts: dict[str, list[torch.Tensor]] = {n: [] for n in self.target_names}
        hooks: list[Any] = []

        def _make_hk(name: str):
            def _pre(_m: nn.Module, inp: tuple[Any, ...]) -> None:
                if inp and isinstance(inp[0], torch.Tensor):
                    flat = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    if flat.shape[0] > 512:
                        flat = flat[:: max(1, flat.shape[0] // 512)]
                    acts[name].append(flat.cpu())

            return _pre

        try:
            for n in self.target_names:
                hooks.append(self.targets[n].register_forward_pre_hook(_make_hk(n)))
            recs = list(keep_records)[:max_records]
            for s in range(0, len(recs), max(1, int(batch_size))):
                batch = collate_prompt_resp_batch(recs[s : s + batch_size], self.tokenizer, self.model, self.device)
                _ = self.model.compute_logprobs(
                    batch["prompt_ids"],
                    batch["resp_ids"],
                    prompt_mask=batch["prompt_mask"],
                    resp_mask=batch["resp_mask"],
                )
        finally:
            for hk in hooks:
                hk.remove()
        return self.projector.fit_from_activations({k: torch.cat(vs, dim=0) for k, vs in acts.items() if vs})

    @torch.no_grad()
    def evaluate_nll(self, records: Sequence[dict[str, Any]], *, batch_size: int = 8) -> float:
        if not records:
            return 0.0
        self.model.eval()
        tot = 0.0
        nb = 0
        for s in range(0, len(records), max(1, int(batch_size))):
            batch = collate_prompt_resp_batch(records[s : s + batch_size], self.tokenizer, self.model, self.device)
            lp = self.model.compute_logprobs(
                batch["prompt_ids"],
                batch["resp_ids"],
                prompt_mask=batch["prompt_mask"],
                resp_mask=batch["resp_mask"],
            )
            loss = compute_v4_lm_loss(lp.logits, batch["resp_ids"], batch["resp_mask"].float(), use_bounded_dft=False)
            tot += float(loss.item())
            nb += 1
        return round(tot / max(1, nb), 5)

    @torch.no_grad()
    def evaluate_nll_and_exact(
        self,
        records: Sequence[dict[str, Any]],
        *,
        max_think_tokens: int = 24,
        max_ans_tokens: int = 16,
        batch_size: int = 8,
    ) -> dict[str, Any]:
        nll = self.evaluate_nll(records, batch_size=batch_size)
        exact = 0
        for s in range(0, len(records), max(1, int(batch_size))):
            chunk = records[s : s + batch_size]
            pairs = greedy_decode_v4_cached(
                self.model,
                self.tokenizer,
                [r["prompt"] for r in chunk],
                self.device,
                max_think_tokens=max_think_tokens,
                max_ans_tokens=max_ans_tokens,
            )
            assert isinstance(pairs, list)
            for it, (th, an) in zip(chunk, pairs):
                vr = verify_trace(it["prompt"], th, an, known_gold=it.get("ans"), mode="process_strict")
                exact += int(vr.accepted)
        return {
            "n": len(records),
            "nll": nll,
            "exact_pct": round(100.0 * exact / max(1, len(records)), 2),
        }

    @torch.no_grad()
    def apply_patch_(self, patch: dict[str, tuple[torch.Tensor, torch.Tensor]], *, alpha: float = 1.0) -> None:
        for n, (A, B_mat) in patch.items():
            if n not in self.targets:
                raise ValueError(f"Refused non-target edit: {n!r}")
            mod = self.targets[n]
            dw = torch.matmul(B_mat.float(), A.float()) * float(alpha)
            mod.weight.data.copy_((mod.weight.data.float() + dw).to(mod.weight.dtype))

    @staticmethod
    def _svd_rank_k(
        dw_f32: torch.Tensor,
        *,
        rank: int,
        max_frob_norm: float,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        dw_cpu = dw_f32.detach().to(device="cpu", dtype=torch.float32)
        d_out, d_in = dw_cpu.shape
        k = max(1, min(int(rank), d_out, d_in))
        fn = float(dw_cpu.norm().item())
        if fn < 1e-12 or not math.isfinite(fn):
            return (
                torch.zeros((k, d_in), device=device, dtype=torch.float32),
                torch.zeros((d_out, k), device=device, dtype=torch.float32),
                0.0,
            )
        u, s, vh = torch.linalg.svd(dw_cpu, full_matrices=False)
        u_k, s_k, vh_k = u[:, :k], s[:k], vh[:k, :]
        fk = float(s_k.norm().item())
        sc = min(1.0, float(max_frob_norm) / max(1e-8, fk))
        return (
            vh_k.contiguous().to(device=device, dtype=torch.float32),
            (u_k * (s_k * sc).unsqueeze(0)).contiguous().to(device=device, dtype=torch.float32),
            float(fk * sc),
        )

    def synthesize_calibrated_patch(
        self,
        sup_train: Sequence[dict[str, Any]],
        sup_val: Sequence[dict[str, Any]],
        keep_guard: Sequence[dict[str, Any]],
        *,
        base_snap: dict[str, torch.Tensor],
        k_steps: int = 8,
        step_lr: float = 2.5e-3,
        alpha_grid: Sequence[float] = (0.0, 0.25, 0.50, 0.75, 1.00, 1.35, 1.75, 2.25),
        keep_nll_guard_tol: float = 0.005,
        batch_size: int = 8,
    ) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, Any]]:
        """Multi-step ``P_perp``-projected AdamW synthesis + strict ``sup_val`` line search (NEVER peeks at eval!)."""
        self.restore_snapshot(base_snap)
        all_params = list(self.model.parameters())
        orig_req = [p.requires_grad for p in all_params]
        targ_weights = [self.targets[n].weight for n in self.target_names]
        targ_ids = {id(w) for w in targ_weights}

        # Precompute exact base FP32 weights + Adam moments strictly for target shared_down weights
        w0_f32 = {n: base_snap[n].to(device=self.device, dtype=torch.float32) for n in self.target_names}
        dw_acc = {n: torch.zeros_like(w0_f32[n]) for n in self.target_names}
        m1 = {n: torch.zeros_like(w0_f32[n]) for n in self.target_names}
        m2 = {n: torch.zeros_like(w0_f32[n]) for n in self.target_names}
        b1, b2, eps = 0.9, 0.99, 1e-6

        batch_tr = collate_prompt_resp_batch(list(sup_train), self.tokenizer, self.model, self.device)
        try:
            for p in all_params:
                p.requires_grad_(id(p) in targ_ids)
            self.model.eval()
            for t in range(1, max(1, int(k_steps)) + 1):
                with torch.enable_grad():
                    lp = self.model.compute_logprobs(
                        batch_tr["prompt_ids"],
                        batch_tr["resp_ids"],
                        prompt_mask=batch_tr["prompt_mask"],
                        resp_mask=batch_tr["resp_mask"],
                    )
                    loss = compute_v4_lm_loss(
                        lp.logits,
                        batch_tr["resp_ids"],
                        batch_tr["resp_mask"].float(),
                        use_bounded_dft=True,
                        dft_p_min=0.06,
                    )
                    grads = torch.autograd.grad(
                        loss, targ_weights, retain_graph=False, create_graph=False, allow_unused=True
                    )
                with torch.no_grad():
                    for n, g in zip(self.target_names, grads):
                        if g is None or not torch.isfinite(g).all():
                            continue
                        # Project gradient onto exact keep null-space P_perp BEFORE updating!
                        g_p = self.projector.project_right(n, g.detach().float())
                        m1[n].mul_(b1).add_(g_p, alpha=1.0 - b1)
                        m2[n].mul_(b2).addcmul_(g_p, g_p, value=1.0 - b2)
                        mh = m1[n] / (1.0 - b1**t)
                        vh = m2[n] / (1.0 - b2**t)
                        step_d = -float(step_lr) * mh / (vh.sqrt() + eps)
                        step_d = self.projector.project_right(n, step_d)
                        dw_acc[n].add_(step_d)
                        dw_acc[n] = self.projector.project_right(n, dw_acc[n])
                        fn = float(dw_acc[n].norm().item())
                        if fn > self.max_frob_norm:
                            dw_acc[n].mul_(self.max_frob_norm / max(1e-8, fn))
                        mod = self.targets[n]
                        mod.weight.data.copy_((w0_f32[n] + dw_acc[n]).to(mod.weight.dtype))
        finally:
            for w in targ_weights:
                w.grad = None
            for p, req in zip(all_params, orig_req):
                p.requires_grad_(req)

        # Factor to exact rank-k & right-project A once more -> exact 0.000000 keep-subspace leak!
        raw_patch: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        layer_frobs: dict[str, float] = {}
        with torch.no_grad():
            for n in self.target_names:
                A, B_mat, fv = self._svd_rank_k(
                    dw_acc[n], rank=self.rank, max_frob_norm=self.max_frob_norm, device=self.device
                )
                A = self.projector.project_right(n, A)
                raw_patch[n] = (A, B_mat)
                layer_frobs[n] = float(torch.matmul(B_mat.float(), A.float()).norm().item())

        # Strictly support-validation line search + keep-anchor NLL guard (ZERO eval leakage!)
        self.restore_snapshot(base_snap)
        base_sv_nll = self.evaluate_nll(sup_val, batch_size=batch_size)
        base_kg_nll = self.evaluate_nll(keep_guard, batch_size=batch_size)

        best_alpha = 0.0
        best_sv_nll = base_sv_nll
        for cand_a in alpha_grid:
            a_f = float(cand_a)
            self.restore_snapshot(base_snap)
            if a_f > 0.0:
                self.apply_patch_(raw_patch, alpha=a_f)
            sv_nll = self.evaluate_nll(sup_val, batch_size=batch_size)
            kg_nll = self.evaluate_nll(keep_guard, batch_size=batch_size)
            if (kg_nll - base_kg_nll) <= float(keep_nll_guard_tol) and sv_nll < best_sv_nll - 1e-6:
                best_sv_nll = sv_nll
                best_alpha = a_f

        self.restore_snapshot(base_snap)
        final_patch: dict[str, tuple[torch.Tensor, torch.Tensor]] = {
            n: (A, B_mat * float(best_alpha)) for n, (A, B_mat) in raw_patch.items()
        }
        final_frobs = {n: round(v * float(best_alpha), 5) for n, v in layer_frobs.items()}
        return final_patch, {
            "selected_alpha": round(best_alpha, 4),
            "sup_val_nll_before": base_sv_nll,
            "sup_val_nll_after": best_sv_nll,
            "mean_layer_frob": round(sum(final_frobs.values()) / max(1, len(final_frobs)), 5),
            "layer_frobs": final_frobs,
        }

    @torch.no_grad()
    def make_norm_matched_random_patch(
        self,
        ref_patch: dict[str, tuple[torch.Tensor, torch.Tensor]],
        *,
        seed: int,
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Builds an unprojected random rank-k patch matching exact per-layer Frobenius norm of ``ref_patch``."""
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for n, (A_ref, B_ref) in ref_patch.items():
            ref_frob = float(torch.matmul(B_ref.float(), A_ref.float()).norm().item())
            d_out, k_r = B_ref.shape
            d_in = A_ref.shape[1]
            if ref_frob <= 1e-12:
                out[n] = (torch.zeros_like(A_ref), torch.zeros_like(B_ref))
                continue
            ra = torch.randn((k_r, d_in), generator=gen, dtype=torch.float32)
            rb = torch.randn((d_out, k_r), generator=gen, dtype=torch.float32)
            qa, _ = torch.linalg.qr(ra.t(), mode="reduced")
            A_r = qa.t()[:k_r].contiguous()
            cur_f = float(torch.matmul(rb, A_r).norm().item())
            B_r = rb * (ref_frob / max(1e-8, cur_f))
            out[n] = (A_r.to(self.device), B_r.to(self.device))
        return out

    def run_naive_grad_kstep(
        self,
        support_records: Sequence[dict[str, Any]],
        *,
        k_steps: int = 6,
        lr: float = 2.0e-3,
    ) -> None:
        """Unprojected multi-step AdamW control on identical Core+Coda shared_down targets."""
        all_params = list(self.model.parameters())
        orig_req = [p.requires_grad for p in all_params]
        targ_weights = [self.targets[n].weight for n in self.target_names]
        targ_ids = {id(w) for w in targ_weights}
        batch = collate_prompt_resp_batch(list(support_records), self.tokenizer, self.model, self.device)
        try:
            for p in all_params:
                p.requires_grad_(id(p) in targ_ids)
            opt = torch.optim.AdamW(targ_weights, lr=float(lr), weight_decay=0.0)
            self.model.eval()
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
            del opt
        finally:
            for w in targ_weights:
                w.grad = None
            for p, req in zip(all_params, orig_req):
                p.requires_grad_(req)


def run_part_16b(
    specialist_model: PhilosopherV4Model,
    tokenizer: PhilosopherV4Tokenizer,
    *,
    seeds: Sequence[int],
    device: str,
    smoke: bool,
    banned_prompts: set[str],
    results_16b: dict[str, Any],
    resume: bool,
    flush_cb: Callable[[], None],
) -> dict[str, Any]:
    """Runs 3-seed Calibrated Multi-Step Null-Space AlphaEdit WSP v3 across Core+Coda shared_down."""
    arms_dict = results_16b.setdefault("arms", {a: {"seeds": {}} for a in PART16B_ARMS})
    for a in PART16B_ARMS:
        arms_dict.setdefault(a, {"seeds": {}})

    n_eps = 4 if smoke else 8
    k_sup_tr = 2 if smoke else 6
    k_sup_va = 2 if smoke else 4
    k_eval = 2 if smoke else 4
    k_keep = 3 if smoke else 8
    k_steps = 3 if smoke else 8
    step_lr = 2.5e-3
    m_th = 10 if smoke else 24
    m_an = 6 if smoke else 16
    bs_ev = 2 if smoke else 8

    for sd in seeds:
        sd_key = str(sd)
        if resume and all(sd_key in arms_dict[a]["seeds"] for a in PART16B_ARMS):
            continue

        print(f"[exp16:16B] Calibrated Multi-Step AlphaEdit WSP v3 seed={sd}...", flush=True)
        set_all_seeds(sd)
        rng = random.Random(sd + 2600)
        specialist_model.eval()

        episodes, keep_anchor = _build_wsp_v3_episodes(
            rng,
            banned_prompts=banned_prompts,
            n_episodes=n_eps,
            k_sup_train=k_sup_tr,
            k_sup_val=k_sup_va,
            k_eval=k_eval,
            k_keep=k_keep,
        )

        wsp = CalibratedAlphaEditWSPv3(
            specialist_model,
            tokenizer,
            device,
            rank=4 if smoke else 16,
            max_frob_norm=0.85,
            alphaedit_variance_threshold=0.88,
            alphaedit_max_rank_frac=0.45,
        )
        ns_stats = wsp.fit_core_nullspace(keep_anchor, batch_size=bs_ev, max_records=12 if smoke else 32)
        base_snap = wsp.snapshot_targets()

        w4_patches: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = []
        w4_infos: list[dict[str, Any]] = []
        w1_patches: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = []
        for ep in episodes:
            p4, info4 = wsp.synthesize_calibrated_patch(
                ep["sup_train"],
                ep["sup_val"],
                keep_anchor[: (4 if smoke else 8)],
                base_snap=base_snap,
                k_steps=k_steps,
                step_lr=step_lr,
                batch_size=bs_ev,
            )
            w4_patches.append(p4)
            w4_infos.append(info4)
            p1 = wsp.make_norm_matched_random_patch(p4, seed=sd * 1000 + ep["episode_id"] + 17)
            w1_patches.append(p1)

        # Strictly cross-skill shuffled donor patches (W2_shuffled_delta)
        w2_patches: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = []
        for i, ep in enumerate(episodes):
            diff_js = [j for j, ep2 in enumerate(episodes) if ep2["skill"] != ep["skill"]]
            donor = rng.choice(diff_js) if diff_js else ((i + 1) % len(episodes))
            w2_patches.append(w4_patches[donor])

        arm_rows: dict[str, list[dict[str, float]]] = {a: [] for a in PART16B_ARMS}
        for i, ep in enumerate(episodes):
            wsp.restore_snapshot(base_snap)
            b_tgt = wsp.evaluate_nll_and_exact(ep["eval"], max_think_tokens=m_th, max_ans_tokens=m_an, batch_size=bs_ev)
            b_kp = wsp.evaluate_nll_and_exact(ep["keep"], max_think_tokens=m_th, max_ans_tokens=m_an, batch_size=bs_ev)
            arm_rows["W0_base"].append(
                {
                    "target_nll": b_tgt["nll"],
                    "delta_target_nll": 0.0,
                    "target_exact_pct": b_tgt["exact_pct"],
                    "delta_target_exact_pct": 0.0,
                    "keep_nll": b_kp["nll"],
                    "keep_nll_drift": 0.0,
                    "keep_exact_pct": b_kp["exact_pct"],
                    "keep_forgetting_pp": 0.0,
                    "prelude_drift": wsp.measure_prelude_wreath_drift(),
                    "null_leak_ratio": 0.0,
                    "live_bf16_leak_ratio": wsp.measure_live_null_leak_ratio(base_snap),
                    "selected_alpha": 0.0,
                }
            )

            for arm_name, patch_obj, sel_a in (
                ("W1_random_diag", w1_patches[i], float(w4_infos[i]["selected_alpha"])),
                ("W2_shuffled_delta", w2_patches[i], float(w4_infos[i]["selected_alpha"])),
                ("W4_calibrated_alphaedit_wsp", w4_patches[i], float(w4_infos[i]["selected_alpha"])),
            ):
                wsp.restore_snapshot(base_snap)
                fp32_leak = wsp.measure_patch_fp32_null_leak_ratio(patch_obj)
                wsp.apply_patch_(patch_obj, alpha=1.0)
                live_leak = wsp.measure_live_null_leak_ratio(base_snap)
                e_tgt = wsp.evaluate_nll_and_exact(
                    ep["eval"], max_think_tokens=m_th, max_ans_tokens=m_an, batch_size=bs_ev
                )
                e_kp = wsp.evaluate_nll_and_exact(
                    ep["keep"], max_think_tokens=m_th, max_ans_tokens=m_an, batch_size=bs_ev
                )
                p_drift = wsp.measure_prelude_wreath_drift()
                arm_rows[arm_name].append(
                    {
                        "target_nll": e_tgt["nll"],
                        "delta_target_nll": round(b_tgt["nll"] - e_tgt["nll"], 5),
                        "target_exact_pct": e_tgt["exact_pct"],
                        "delta_target_exact_pct": round(e_tgt["exact_pct"] - b_tgt["exact_pct"], 2),
                        "keep_nll": e_kp["nll"],
                        "keep_nll_drift": round(e_kp["nll"] - b_kp["nll"], 5),
                        "keep_exact_pct": e_kp["exact_pct"],
                        "keep_forgetting_pp": round(b_kp["exact_pct"] - e_kp["exact_pct"], 2),
                        "prelude_drift": p_drift,
                        "null_leak_ratio": fp32_leak,
                        "live_bf16_leak_ratio": live_leak,
                        "selected_alpha": sel_a,
                    }
                )
                wsp.restore_snapshot(base_snap)

            # W3_naive_grad_kstep (unprojected multi-step AdamW control)
            wsp.restore_snapshot(base_snap)
            wsp.run_naive_grad_kstep(ep["sup_train"], k_steps=k_steps, lr=step_lr)
            w3_leak = wsp.measure_live_null_leak_ratio(base_snap)
            e_tgt = wsp.evaluate_nll_and_exact(ep["eval"], max_think_tokens=m_th, max_ans_tokens=m_an, batch_size=bs_ev)
            e_kp = wsp.evaluate_nll_and_exact(ep["keep"], max_think_tokens=m_th, max_ans_tokens=m_an, batch_size=bs_ev)
            p_drift = wsp.measure_prelude_wreath_drift()
            arm_rows["W3_naive_grad_kstep"].append(
                {
                    "target_nll": e_tgt["nll"],
                    "delta_target_nll": round(b_tgt["nll"] - e_tgt["nll"], 5),
                    "target_exact_pct": e_tgt["exact_pct"],
                    "delta_target_exact_pct": round(e_tgt["exact_pct"] - b_tgt["exact_pct"], 2),
                    "keep_nll": e_kp["nll"],
                    "keep_nll_drift": round(e_kp["nll"] - b_kp["nll"], 5),
                    "keep_exact_pct": e_kp["exact_pct"],
                    "keep_forgetting_pp": round(b_kp["exact_pct"] - e_kp["exact_pct"], 2),
                    "prelude_drift": p_drift,
                    "null_leak_ratio": w3_leak,
                    "live_bf16_leak_ratio": w3_leak,
                    "selected_alpha": 1.0,
                }
            )
            wsp.restore_snapshot(base_snap)

        rollback_max_diff = max(
            float((wsp.targets[n].weight.detach().cpu().float() - base_snap[n].float()).abs().max().item())
            for n in wsp.target_names
        )
        assert rollback_max_diff == 0.0, f"Rollback diff non-zero: {rollback_max_diff}"

        for arm_name in PART16B_ARMS:
            rows = arm_rows[arm_name]
            n_r = max(1, len(rows))
            arms_dict[arm_name]["seeds"][sd_key] = {
                "n_episodes": len(rows),
                "target_nll_mean": round(sum(r["target_nll"] for r in rows) / n_r, 5),
                "delta_target_nll_mean": round(sum(r["delta_target_nll"] for r in rows) / n_r, 5),
                "target_exact_pct_mean": round(sum(r["target_exact_pct"] for r in rows) / n_r, 2),
                "delta_target_exact_pct_mean": round(sum(r["delta_target_exact_pct"] for r in rows) / n_r, 2),
                "keep_nll_drift_mean": round(sum(r["keep_nll_drift"] for r in rows) / n_r, 5),
                "keep_forgetting_pp_mean": round(sum(r["keep_forgetting_pp"] for r in rows) / n_r, 2),
                "prelude_wreath_max_drift": round(max(r["prelude_drift"] for r in rows), 8),
                "mean_keep_subspace_leak_ratio": round(sum(r["null_leak_ratio"] for r in rows) / n_r, 6),
                "mean_live_bf16_leak_ratio": round(sum(r["live_bf16_leak_ratio"] for r in rows) / n_r, 6),
                "mean_selected_alpha": round(sum(r["selected_alpha"] for r in rows) / n_r, 4),
                "n_nonzero_alpha_episodes": sum(1 for r in rows if r["selected_alpha"] > 0.0),
                "rollback_max_diff": round(rollback_max_diff, 8),
            }

        results_16b["nullspace_stats"] = ns_stats
        results_16b["target_modules"] = list(wsp.target_names)
        clear_cache(device)
        flush_cb()

    # Aggregate multi-seed summary & paired two-sided t-tests
    for arm_name in PART16B_ARMS:
        vals = [arms_dict[arm_name]["seeds"][str(s)] for s in seeds if str(s) in arms_dict[arm_name]["seeds"]]
        if vals:
            n_v = float(len(vals))
            arms_dict[arm_name]["summary"] = {
                "n_seeds": len(vals),
                "delta_target_nll_mean": round(sum(v["delta_target_nll_mean"] for v in vals) / n_v, 5),
                "delta_target_exact_pct_mean": round(sum(v["delta_target_exact_pct_mean"] for v in vals) / n_v, 2),
                "keep_nll_drift_mean": round(sum(v["keep_nll_drift_mean"] for v in vals) / n_v, 5),
                "keep_forgetting_pp_mean": round(sum(v["keep_forgetting_pp_mean"] for v in vals) / n_v, 2),
                "prelude_wreath_max_drift": max(v["prelude_wreath_max_drift"] for v in vals),
                "mean_keep_subspace_leak_ratio": round(
                    sum(v["mean_keep_subspace_leak_ratio"] for v in vals) / n_v, 6
                ),
                "mean_live_bf16_leak_ratio": round(
                    sum(v["mean_live_bf16_leak_ratio"] for v in vals) / n_v, 6
                ),
                "mean_selected_alpha": round(sum(v["mean_selected_alpha"] for v in vals) / n_v, 4),
            }

    ptests: dict[str, Any] = {}
    for metric_k in (
        "delta_target_nll_mean",
        "delta_target_exact_pct_mean",
        "keep_nll_drift_mean",
        "keep_forgetting_pp_mean",
    ):
        for label, a_arm, b_arm in (
            (f"W4_vs_W0_{metric_k}", "W4_calibrated_alphaedit_wsp", "W0_base"),
            (f"W4_vs_W1_{metric_k}", "W4_calibrated_alphaedit_wsp", "W1_random_diag"),
            (f"W4_vs_W2_{metric_k}", "W4_calibrated_alphaedit_wsp", "W2_shuffled_delta"),
            (f"W4_vs_W3_{metric_k}", "W4_calibrated_alphaedit_wsp", "W3_naive_grad_kstep"),
        ):
            va = [float(arms_dict[a_arm]["seeds"][str(s)][metric_k]) for s in seeds if str(s) in arms_dict[a_arm]["seeds"]]
            vb = [float(arms_dict[b_arm]["seeds"][str(s)][metric_k]) for s in seeds if str(s) in arms_dict[b_arm]["seeds"]]
            if len(va) == len(vb) and va:
                ptests[label] = paired_ttest_summary(va, vb)
    results_16b["paired_tests"] = ptests
    results_16b["completed"] = True
    flush_cb()
    return results_16b


# =====================================================================
# 7. CLI Entrypoint
# =====================================================================


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Experiment 16: Philosopher v4.0 Specialist Post-Train (16A) & Calibrated AlphaEdit WSP v3 (16B)"
    )
    p.add_argument("--part", choices=("all", "16a", "16b"), default="all")
    p.add_argument("--v4-ckpt", default=None, help="Base PhilosopherV4Model .pt checkpoint")
    p.add_argument("--tokenizer", default=None, help="Explicit tokenizer_v4.json path")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    p.add_argument("--token-budget", type=int, default=2_000_000)
    p.add_argument("--lr", type=float, default=4.0e-4)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--seeds", default="42,123,2026")
    p.add_argument("--skip-live-web", action="store_true")
    p.add_argument("--force-live-web", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Fast CPU smoke test")
    p.add_argument("--resume", action="store_true", help="Resume from existing JSON/checkpoint")
    p.add_argument("--out", default=str(DEFAULT_OUT_JSON))
    p.add_argument("--ckpt-dir", default=str(DEFAULT_CKPT_DIR))
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    device = resolve_device(args.device)
    out_path = Path(args.out) if Path(args.out).is_absolute() else (REPO_ROOT / args.out)
    ckpt_dir = Path(args.ckpt_dir) if Path(args.ckpt_dir).is_absolute() else (REPO_ROOT / args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {}
    if args.resume and out_path.is_file():
        try:
            results = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            results = {}

    seeds = [42] if args.smoke else [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    tok_budget = 4_000 if args.smoke else int(args.token_budget)
    mbs = 2 if args.smoke else int(args.micro_batch_size)
    gacc = 1 if args.smoke else int(args.grad_accum)
    run_live_web = bool(args.force_live_web or ((not args.smoke) and (not args.skip_live_web)))

    results.setdefault("experiment", "exp16_v4_specialist_posttrain_and_wsp_calib")
    results["device"] = device
    results["smoke"] = bool(args.smoke)
    results["seeds"] = seeds
    results["disk_telemetry_start"] = assert_disk_budget_ok(ckpt_dir)

    def _flush() -> None:
        save_json_strict(out_path, results)

    corpus = build_exp16_specialist_corpus(seed=202616, smoke=args.smoke)
    model, tokenizer, base_ckpt_name = _load_or_build_base(
        v4_ckpt=args.v4_ckpt,
        tokenizer_override=args.tokenizer,
        ckpt_dir=ckpt_dir,
        device=device,
        smoke=args.smoke,
    )
    results["base_checkpoint_name"] = base_ckpt_name
    results["param_counts"] = measure_v4_param_counts(model)
    _flush()

    spec_ckpt_name = "v4_smoke_specialist_best.pt" if args.smoke else "v4_500m_specialist_best.pt"
    spec_ckpt_path = ckpt_dir / spec_ckpt_name
    t0 = time.perf_counter()

    if args.part in ("all", "16a"):
        p16a = results.setdefault("part_16a_specialist_posttrain", {})
        p16a["zero_leakage_audit"] = corpus["zero_leakage_audit"]
        p16a["stream_counts"] = corpus["stream_counts"]
        _flush()

        if not (args.resume and p16a.get("completed") and spec_ckpt_path.is_file()):
            # 1. BEFORE baseline evaluation on base checkpoint
            if not (args.resume and "before_base" in p16a):
                print("[exp16:16A] Evaluating BEFORE base checkpoint...", flush=True)
                p16a["before_base"] = evaluate_specialist_suite(
                    model,
                    tokenizer,
                    device,
                    eval_suites=corpus["eval_suites"],
                    rust_eval=corpus["rust_eval"],
                    fixed_exam=corpus["fixed_exam"],
                    smoke=args.smoke,
                    run_live_web=False,
                    tag="before_base",
                )
                _flush()

            # 2. Specialist Post-Training (Frozen Prelude Wreath L0-L5 + Bounded DFT p_min=0.06)
            if not (args.resume and "train" in p16a and spec_ckpt_path.is_file()):
                print(
                    f"[exp16:16A] Training specialist Core+Coda+MTP (tok_budget={tok_budget:,}, lr={args.lr})...",
                    flush=True,
                )
                p16a["train"] = train_exp16_specialist(
                    model,
                    tokenizer,
                    corpus,
                    token_budget=tok_budget,
                    micro_batch_size=mbs,
                    grad_accum=gacc,
                    lr=float(args.lr),
                    device=device,
                    seed=202616,
                    dft_p_min=0.06,
                    smoke=args.smoke,
                )
                est_gb = 0.01 if args.smoke else 1.00
                assert_disk_budget_ok(ckpt_dir, next_write_gb=est_gb)
                save_v4_checkpoint(
                    spec_ckpt_path,
                    model,
                    {
                        "experiment": "exp16_v4_specialist_posttrain_and_wsp_calib",
                        "base_checkpoint_name": base_ckpt_name,
                        "consumed_tokens": p16a["train"]["consumed_tokens"],
                        "exact_zero_prelude_wreath_drift": p16a["train"]["exact_zero_prelude_wreath_drift"],
                    },
                )
                p16a["specialist_checkpoint_name"] = spec_ckpt_path.name
                p16a["specialist_checkpoint_mb"] = round(spec_ckpt_path.stat().st_size / (1024.0 * 1024.0), 2)
                _flush()
            else:
                model, _, _ = load_v4_checkpoint(spec_ckpt_path, map_location=device)
                model.eval()

            # 3. Exact weights_only=True disk reload parity
            p16a["reload_parity"] = verify_specialist_reload_parity(
                spec_ckpt_path, model, tokenizer, corpus["fixed_exam"], device, smoke=args.smoke
            )
            assert p16a["reload_parity"]["exact_delta_pp"] == 0.0, f"Reload parity drift: {p16a['reload_parity']}"

            # 4. AFTER specialist evaluation (apples-to-apples max_new_per_turn=160 + live web trace)
            print("[exp16:16A] Evaluating AFTER specialist checkpoint...", flush=True)
            p16a["after_specialist"] = evaluate_specialist_suite(
                model,
                tokenizer,
                device,
                eval_suites=corpus["eval_suites"],
                rust_eval=corpus["rust_eval"],
                fixed_exam=corpus["fixed_exam"],
                smoke=args.smoke,
                run_live_web=run_live_web,
                tag="after_specialist",
            )

            bef = p16a["before_base"]
            aft = p16a["after_specialist"]
            p16a["deltas_after_minus_before"] = {
                "tool_math_json_tool_exact_pp": round(
                    aft["tool_math_json_test"]["tool_loop_exact_pct"]
                    - bef["tool_math_json_test"]["tool_loop_exact_pct"],
                    2,
                ),
                "internet_research_pass_pp": round(
                    aft["internet_research_test"]["overall_pass_pct"]
                    - bef["internet_research_test"]["overall_pass_pct"],
                    2,
                ),
                "rust_tool_loop_pass_pp": round(
                    aft["rust_basics_and_rsi_test"]["tool_loop_pass_pct"]
                    - bef["rust_basics_and_rsi_test"]["tool_loop_pass_pct"],
                    2,
                ),
                "rust_raw_pass_pp": round(
                    aft["rust_basics_and_rsi_test"]["raw_mental_pass_pct"]
                    - bef["rust_basics_and_rsi_test"]["raw_mental_pass_pct"],
                    2,
                ),
                "ai_knowledge_qa_pass_pp": round(
                    aft["ai_knowledge_qa_test"]["pass_pct"] - bef["ai_knowledge_qa_test"]["pass_pct"], 2
                ),
                "fixed_exam_strict_exact_pp": round(
                    aft["fixed_exam_v1"]["avg_L1_L3_strict_exact_pct"]
                    - bef["fixed_exam_v1"]["avg_L1_L3_strict_exact_pct"],
                    2,
                ),
            }
            p16a["completed"] = True
            _flush()
        else:
            model, _, _ = load_v4_checkpoint(spec_ckpt_path, map_location=device)
            model.eval()

    if args.part in ("all", "16b"):
        if args.part == "16b" and spec_ckpt_path.is_file():
            model, _, _ = load_v4_checkpoint(spec_ckpt_path, map_location=device)
            model.eval()
        banned = collect_banned_exam_prompts(str(REPO_ROOT))
        for grp in (corpus["val_exam"], corpus["ood_suite"]):
            for lst in grp.values():
                for it in lst:
                    if "prompt" in it:
                        banned.add(normalize_prompt(str(it["prompt"])))
        p16b = results.setdefault("part_16b_calibrated_alphaedit_wsp_v3", {})
        run_part_16b(
            model,
            tokenizer,
            seeds=seeds,
            device=device,
            smoke=args.smoke,
            banned_prompts=banned,
            results_16b=p16b,
            resume=args.resume,
            flush_cb=_flush,
        )

    results["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    results["memory_telemetry"] = measure_memory_telemetry(device)
    results["disk_telemetry_end"] = measure_disk_telemetry(ckpt_dir)
    _flush()
    print(f"[exp16] Done in {results['elapsed_sec']}s -> {out_path.name}", flush=True)
    return results


if __name__ == "__main__":
    main()
