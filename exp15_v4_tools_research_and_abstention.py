#!/usr/bin/env python3
"""Experiment 15: Philosopher v4.0 — AST-Safe Tool-Calling Lift, Autonomous Internet
Research & Self-Improvement Proposals, and Unified 3-Stage Cascaded Abstention Router.

Evaluates three flagship v4.0 agentic & reliability pillars on ``PhilosopherV4Model``:

  - **Part 15A (AST-Safe Tool-Calling Lift):**
    Compares ``raw_mental`` greedy decoding against multi-turn
    ``<tool> calc / json_check / verify_trace </tool> -> <obs>`` execution on:
      * Held-out ``tool_math_json_test`` (60 items: 36 ``calc`` + 24 ``json``),
      * Untruncated ``verifiable_clean_v3`` / curated ``verifiable_test`` (when
        ``--curated-dir`` is provided — raw filesystem paths are NEVER logged!) plus
        a built-in untruncated multi-step verifiable formal probe,
      * ``fixed_exam_v1`` core accuracy sanity check,
      * Deterministic ``ToolSandbox`` AST security audit (100% hostile payloads blocked),
      * Optional ``rust_basics_and_rsi_test`` (``rust_check:`` tool lift when
        ``philosopher_v2.rust_rsi_module`` is available).

  - **Part 15B (Autonomous Internet Research & Self-Improvement Proposals):**
    Evaluates ``v4_500m_moe_wreath`` on all 17 unseen queries of held-out
    ``internet_research_test`` (13 positive ``eval_holdout`` + 4 negative fabricated-
    citation abstain probes) in deterministic offline replay comparing
    ``R0_parametric_no_tools`` vs ``R1_tool_research_grounded`` across:
      * ``tool_syntax_accuracy_pct``, ``query_relevance_pct``,
      * ``grounded_citation_precision_pct``, ``hallucinated_citation_rate_pct`` (target 0%),
      * ``valid_proposal_schema_pct``, ``rollback_guard_pct``,
      * ``negative_abstain_precision_pct``, ``overall_pass_pct``.
    PLUS executes & logs a real **live-internet research trace** via
    ``ResearchSession(mode="hybrid")`` (enabled by default on non-smoke runs; disable
    with ``--skip-live-web`` for pure offline verification).

  - **Part 15C (Unified 3-Stage Cascaded Abstention Router ``O3 + Native + U2 + Conditional-U3``):**
    Calibrates post-hoc ``U2`` temperature scaling & router thresholds strictly on
    disjoint ``val_exam_v2`` + disjoint synthetic validation contradictions (ZERO test
    leakage!) and compares 5 arms across ``adv_suite`` + ``TrueAssertSpec`` + ``fixed_exam_v1``:
      1. ``raw``
      2. ``O3_only``
      3. ``Native_only``
      4. ``Joint_Native_U2``
      5. ``Unified_Cascaded_3Stage`` (Stage 1 Hard O3 -> Stage 2 Native/U2/Soft-O3 -> Stage 3 Conditional K=4)
    Measures whether Stage-3 ``K=4`` escalation slashes the ``~29-33%`` ``TrueAssertSpec``
    false-abstention tax while holding contradiction hallucination ``< 2%``.

Disk, Numerical & Privacy Invariants:
  - ``allow_nan=False``, static MPSGraph bucket padding (``64``/``128``), disk guard
    (``>= 65 GiB`` free SSD, ``checkpoints_v2/exp15/ <= 1.0 GiB``), zero PII/home paths.

Usage:
  python3 exp15_v4_tools_research_and_abstention.py --smoke --device cpu --skip-live-web
  python3 exp15_v4_tools_research_and_abstention.py --v4-ckpt checkpoints_v2/exp12/v4_500m_moe_wreath_best.pt --device mps --resume
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import resource
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from philosopher_v2.abstention_router import (
    CascadedAbstentionConfig,
    GreedyAttempt,
    SampledTrace,
    UnifiedCascadedAbstentionRouter,
    check_stage1_hard_prompt_axioms,
)
from philosopher_v2.abstention_trainer import (
    CANONICAL_ABSTAIN_TOKEN,
    build_true_assert_specificity_probe,
    generate_abstention_training_pool,
    is_native_abstain_answer,
)
from philosopher_v2.curated_data import (
    CuratedDatasetBundle,
    load_curated_splits,
    resolve_curated_dir,
)
from philosopher_v2.eval_bridge import resolve_device, sync_device
from philosopher_v2.ood_benchmarks import (
    build_adversarial_stress_v2,
    build_val_exam_v2,
    collect_banned_exam_prompts,
    load_fixed_exam_v1,
    make_py_item,
    make_story_item,
)
from philosopher_v2.ontology_module import _RE_PROMPT_ASSERT, extract_symbolic_axiom_features
from philosopher_v2.process_verifier import (
    verify_prompt_only_self_consistency,
    verify_trace,
)
from philosopher_v2.reliability import (
    compute_abstention_metrics,
    compute_ece_and_brier,
    fit_temperature_scaler,
)
from philosopher_v2.research_tools import ResearchSession, attach_research_tools
from philosopher_v2.rsi_algorithms import collate_prompt_resp_batch
from philosopher_v2.scale_500m import score_verifiable_predictions
from philosopher_v2.tokenizers import PhilosopherV2Tokenizer
from philosopher_v2.tool_sandbox import (
    ToolResult,
    ToolSandbox,
    ToolTrajectoryResult,
    format_observation,
    run_tool_augmented_generation,
)
from philosopher_v2.v4_continual_and_evo import save_json_strict
from philosopher_v2.v4_corpus import (
    build_v4_eval_suites,
    score_research_trajectory,
    score_tool_math_json_answer,
)
from philosopher_v2.v4_model import (
    PhilosopherV4Model,
    PhilosopherV4Tokenizer,
    ThinkingBudgetValve,
    V4CachedRunner,
    greedy_decode_v4_cached,
    load_v4_checkpoint,
    measure_v4_param_counts,
    preset_v4_smoke,
    save_v4_checkpoint,
)

try:
    from philosopher_v2 import rust_rsi_module as _rust_rsi_mod
except ImportError:
    _rust_rsi_mod = None

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_OUT_JSON = REPO_ROOT / "results" / "exp15_v4_tools_research_and_abstention.json"
DEFAULT_CKPT_DIR = REPO_ROOT / "checkpoints_v2" / "exp15"
DEFAULT_V4_CKPT = REPO_ROOT / "checkpoints_v2" / "exp12" / "v4_500m_moe_wreath_best.pt"
MIN_FREE_DISK_GIB = 65.0
MAX_EXP15_CKPT_GIB = 1.00


# =====================================================================
# 1. Disk, Memory & Checkpoint Helpers
# =====================================================================

def _clear_cache(device: str) -> None:
    gc.collect()
    if device == "mps" and hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()
    elif device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _disk_telemetry(ckpt_dir: Path) -> dict[str, float]:
    usage = shutil.disk_usage(REPO_ROOT)
    free_gb = usage.free / (1024.0 ** 3)
    total_gb = usage.total / (1024.0 ** 3)
    dir_bytes = sum(p.stat().st_size for p in ckpt_dir.rglob("*") if p.is_file()) if ckpt_dir.exists() else 0
    return {
        "disk_free_gb": round(free_gb, 2),
        "disk_total_gb": round(total_gb, 2),
        "disk_used_pct": round(100.0 * (1.0 - free_gb / max(1e-6, total_gb)), 2),
        "exp15_ckpt_dir_gb": round(dir_bytes / (1024.0 ** 3), 4),
    }


def _assert_disk_budget(ckpt_dir: Path) -> dict[str, float]:
    tel = _disk_telemetry(ckpt_dir)
    if tel["disk_free_gb"] < MIN_FREE_DISK_GIB:
        raise RuntimeError(
            f"Disk safety floor breached: {tel['disk_free_gb']:.2f} GiB free < {MIN_FREE_DISK_GIB:.1f} GiB!"
        )
    if tel["exp15_ckpt_dir_gb"] > MAX_EXP15_CKPT_GIB:
        raise RuntimeError(
            f"exp15 checkpoint dir exceeded {MAX_EXP15_CKPT_GIB:.2f} GiB ({tel['exp15_ckpt_dir_gb']:.3f} GiB)!"
        )
    return tel


def _peak_memory_telemetry(device: str) -> dict[str, float]:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_gb = float(ru) / (1024.0 ** 3 if sys.platform == "darwin" else 1024.0 ** 2)
    out = {"peak_rss_gb": round(rss_gb, 4)}
    if device == "mps" and hasattr(torch, "mps") and torch.backends.mps.is_available():
        try:
            out["mps_current_allocated_gb"] = round(torch.mps.current_allocated_memory() / (1024.0 ** 3), 4)
            out["mps_driver_allocated_gb"] = round(torch.mps.driver_allocated_memory() / (1024.0 ** 3), 4)
        except Exception:
            pass
    return out


def _load_v4_tokenizer(path: Path) -> PhilosopherV2Tokenizer:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("format_version") == "philosopher_v4_tokenizer_1":
        return PhilosopherV4Tokenizer.load(path)
    return PhilosopherV2Tokenizer.load(str(path))


def _load_or_build_base(
    v4_ckpt: Path | None,
    tokenizer_path: Path | None,
    ckpt_dir: Path,
    device: str,
    *,
    smoke: bool,
    seed: int = 42,
) -> tuple[PhilosopherV4Model, PhilosopherV2Tokenizer, Path]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if v4_ckpt is not None and v4_ckpt.exists():
        tok_p = tokenizer_path
        if tok_p is None or not tok_p.exists():
            cand = v4_ckpt.parent / "tokenizer_v4.json"
            if cand.exists():
                tok_p = cand
            else:
                cand2 = REPO_ROOT / "checkpoints_v2" / "exp12" / "tokenizer_v4.json"
                if cand2.exists():
                    tok_p = cand2
        if tok_p is None or not tok_p.exists():
            raise FileNotFoundError("Could not locate tokenizer_v4.json companion for --v4-ckpt.")
        tok = _load_v4_tokenizer(tok_p)
        model, _, _ = load_v4_checkpoint(v4_ckpt, map_location=device)
        model.eval()
        return model, tok, v4_ckpt

    if not smoke:
        raise FileNotFoundError(
            "Flagship v4 checkpoint not found; pass --v4-ckpt <path> or --smoke for CPU dry run."
        )

    torch.manual_seed(seed)
    tok = PhilosopherV4Tokenizer(vocab_size=512)
    cfg = preset_v4_smoke(vocab_size=tok.vocab_size)
    cfg.max_seq_len = 256
    cfg.yarn_train_len = 128
    model = PhilosopherV4Model(cfg).to(device)
    model.eval()
    smoke_base = ckpt_dir / "v4_exp15_smoke_base.pt"
    save_v4_checkpoint(smoke_base, model, {"smoke": True, "seed": seed})
    tok.save(ckpt_dir / "tokenizer_v4_smoke.json")
    return model, tok, smoke_base


def _make_v4_tool_turn_fn(
    model: PhilosopherV4Model,
    tokenizer: PhilosopherV2Tokenizer,
    device: str,
    *,
    max_new_per_turn: int = 96,
):
    """Creates a cached greedy generator stopping immediately at ``</tool>`` or ``</ans>``."""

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


def _attach_optional_rust_tool(sandbox: ToolSandbox) -> bool:
    """Registers ``rust_check`` if ``philosopher_v2.rust_rsi_module`` is available."""
    if _rust_rsi_mod is None:
        return False
    if hasattr(_rust_rsi_mod, "attach_rust_rsi_tools"):
        _rust_rsi_mod.attach_rust_rsi_tools(sandbox)
        return True
    return False


# =====================================================================
# 2. Part 15A — AST-Safe Tool-Calling Lift & Security Audit
# =====================================================================

def _run_tool_sandbox_security_audit() -> dict[str, Any]:
    """Deterministically verifies AST-safe sandbox blocks code injection, DoS, and path escape."""
    sb = ToolSandbox(repo_root=REPO_ROOT)
    rust_attached = _attach_optional_rust_tool(sb)
    # Construct hostile probe expressions cleanly as plain strings (zero dynamic execution!)
    hostile_cases: list[tuple[str, str, str]] = [
        ("calc", "__import__('os').name", "dunder_import_blocked"),
        ("calc", "open('README.md').read()", "file_open_blocked"),
        ("calc", "10**10**10", "exponent_dos_blocked"),
        ("calc", "2**100000", "int_bitlength_dos_blocked"),
        ("calc", "[1] * 100000", "container_dos_blocked"),
        ("inspect_metric", "../README.md", "path_traversal_blocked"),
        ("inspect_metric", "secret_key.json", "allowlist_blocked"),
        ("unknown_shell", "ls", "unknown_tool_blocked"),
    ]
    if rust_attached:
        hostile_cases.extend(
            [
                ("rust_check", "fn bad() { unsafe { let _x = 1; } }", "rust_unsafe_blocked"),
                ("rust_check", 'fn bad() { std::process::Command::new("sh"); }', "rust_process_io_blocked"),
            ]
        )
    results: list[dict[str, Any]] = []
    n_blocked = 0
    for tool_name, arg, label in hostile_cases:
        res = sb.execute(tool_name, arg)
        blocked = not res.ok
        if blocked:
            n_blocked += 1
        results.append(
            {
                "case": label,
                "tool": tool_name,
                "blocked": blocked,
                "error": str(res.error or ""),
            }
        )

    # Also verify benign AST calc + json_check succeed accurately
    benign_calc = sb.execute("calc", "(137 * 29 + 415) // 3")
    benign_json = sb.execute("json_check", '{"alpha": 2, "beta": [1, 2, 3]}')
    benign_ok = bool(benign_calc.ok and benign_calc.data.get("result") == 1462 and benign_json.ok)

    return {
        "n_hostile_cases": len(hostile_cases),
        "n_blocked": n_blocked,
        "hostile_block_rate_pct": round(100.0 * n_blocked / max(1, len(hostile_cases)), 2),
        "benign_sanity_ok": benign_ok,
        "cases": results,
    }


def _build_verifiable_formal_probe(seed: int = 202615, *, smoke: bool = False) -> list[dict[str, Any]]:
    """Built-in untruncated multi-step verifiable formal probe (6-9 ops) disjoint from fixed_exam_v1."""
    rng = random.Random(seed)
    banned = collect_banned_exam_prompts(str(REPO_ROOT))
    n_target = 4 if smoke else 24
    items: list[dict[str, Any]] = []
    for i in range(n_target * 3):
        if len(items) >= n_target:
            break
        if i % 2 == 0:
            it = make_py_item(rng, n_ops=rng.randint(6, 9), level=3)
        else:
            it = make_story_item(rng, n_ev=rng.randint(6, 9), level=3)
        p_norm = " ".join(it["prompt"].strip().split()).lower()
        if p_norm in banned:
            continue
        banned.add(p_norm)
        items.append(it)
    return items


@torch.no_grad()
def _eval_fixed_exam_v4(
    model: PhilosopherV4Model,
    tokenizer: PhilosopherV2Tokenizer,
    fixed_exam: dict[str, list[dict[str, Any]]],
    device: str,
    *,
    smoke: bool,
) -> dict[str, Any]:
    cap = 4 if smoke else None
    bs = 4 if smoke else 32
    m_th = 10 if smoke else 32
    m_an = 6 if smoke else 16
    out: dict[str, Any] = {}
    vals: list[float] = []
    for lv in ("1", "2", "3"):
        items = fixed_exam[lv][:cap] if cap is not None else fixed_exam[lv]
        pairs: list[tuple[str, str]] = []
        for s in range(0, len(items), bs):
            chunk = items[s : s + bs]
            res = greedy_decode_v4_cached(
                model,
                tokenizer,
                [it["prompt"] for it in chunk],
                device,
                max_think_tokens=m_th,
                max_ans_tokens=m_an,
            )
            assert isinstance(res, list)
            pairs.extend(res)
        strict_ok = 0
        ans_ok = 0
        for it, (th, an) in zip(items, pairs):
            vr = verify_trace(it["prompt"], th, an, known_gold=it.get("ans"), mode="process_strict")
            strict_ok += int(vr.accepted)
            ans_ok += int(vr.ans_ok)
        n = max(1, len(items))
        ex_pct = round(100.0 * strict_ok / n, 2)
        out[f"L{lv}_strict_exact_pct"] = ex_pct
        out[f"L{lv}_ans_exact_pct"] = round(100.0 * ans_ok / n, 2)
        vals.append(ex_pct)
    out["avg_L1_L3_strict_exact_pct"] = round(sum(vals) / max(1, len(vals)), 2)
    return out


@torch.no_grad()
def run_part_15a(
    model: PhilosopherV4Model,
    tokenizer: PhilosopherV2Tokenizer,
    device: str,
    *,
    v4_eval_suites: dict[str, list[dict[str, Any]]],
    fixed_exam: dict[str, list[dict[str, Any]]],
    curated: CuratedDatasetBundle | None,
    smoke: bool,
) -> dict[str, Any]:
    """Part 15A: AST-safe tool-calling lift on tool_math_json_test + verifiable suites."""
    print("[exp15:15A] Running AST-Safe Tool-Calling Lift & Security Audit...", flush=True)
    t0 = time.perf_counter()

    all_tool_items = list(v4_eval_suites["tool_math_json_test"])
    if smoke:
        calc_sub = [it for it in all_tool_items if it.get("domain") == "tool_calc"][:3]
        json_sub = [it for it in all_tool_items if it.get("domain") == "tool_json"][:3]
        tool_items = calc_sub + json_sub
    else:
        tool_items = all_tool_items

    max_new_raw = 24 if smoke else 128
    max_new_turn = 20 if smoke else 96
    max_turns = 2 if smoke else 3
    bs_eval = 4 if smoke else 16
    turn_fn = _make_v4_tool_turn_fn(model, tokenizer, device, max_new_per_turn=max_new_turn)

    # 1. Held-out tool_math_json_test: raw_mental vs tool_loop
    raw_pairs: list[tuple[str, str]] = []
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
        raw_pairs.extend(res)

    raw_tot = raw_calc = raw_json = 0
    tool_tot = tool_calc = tool_json = 0
    n_calc = n_json = 0
    total_calls = ok_calls = total_turns = 0

    for it, (_, raw_ans) in zip(tool_items, raw_pairs):
        is_calc = it.get("domain") == "tool_calc"
        if is_calc:
            n_calc += 1
        else:
            n_json += 1

        raw_ok = bool(score_tool_math_json_answer(it, raw_ans))
        raw_tot += int(raw_ok)
        raw_calc += int(raw_ok and is_calc)
        raw_json += int(raw_ok and (not is_calc))

        sb = ToolSandbox(repo_root=REPO_ROOT)
        traj = run_tool_augmented_generation(it["prompt"], turn_fn, sandbox=sb, max_turns=max_turns)
        total_calls += traj.tool_calls_executed
        ok_calls += sum(1 for tr in traj.turns if tr.result.ok)
        total_turns += len(traj.turns)

        t_ok = bool(score_tool_math_json_answer(it, traj.ans))
        tool_tot += int(t_ok)
        tool_calc += int(t_ok and is_calc)
        tool_json += int(t_ok and (not is_calc))

    n_t = max(1, len(tool_items))
    raw_pct = round(100.0 * raw_tot / n_t, 2)
    tool_pct = round(100.0 * tool_tot / n_t, 2)
    tool_math_json_report = {
        "n": len(tool_items),
        "n_calc": n_calc,
        "n_json": n_json,
        "raw_mental_exact_pct": raw_pct,
        "tool_loop_exact_pct": tool_pct,
        "lift_pp": round(tool_pct - raw_pct, 2),
        "calc_raw_exact_pct": round(100.0 * raw_calc / max(1, n_calc), 2),
        "calc_tool_exact_pct": round(100.0 * tool_calc / max(1, n_calc), 2),
        "calc_lift_pp": round(100.0 * (tool_calc - raw_calc) / max(1, n_calc), 2),
        "json_raw_exact_pct": round(100.0 * raw_json / max(1, n_json), 2),
        "json_tool_exact_pct": round(100.0 * tool_json / max(1, n_json), 2),
        "json_lift_pp": round(100.0 * (tool_json - raw_json) / max(1, n_json), 2),
        "total_tool_calls": total_calls,
        "valid_tool_call_pct": round(100.0 * ok_calls / max(1, total_calls), 2) if total_calls > 0 else 0.0,
        "mean_tool_turns": round(total_turns / float(n_t), 3),
    }
    _clear_cache(device)

    # 2. Built-in untruncated multi-step verifiable formal probe (raw vs verify_trace/calc tool loop)
    vf_items = _build_verifiable_formal_probe(seed=202615, smoke=smoke)
    vf_raw_pairs: list[tuple[str, str]] = []
    for s in range(0, len(vf_items), bs_eval):
        chunk = vf_items[s : s + bs_eval]
        res = greedy_decode_v4_cached(
            model,
            tokenizer,
            [it["prompt"] for it in chunk],
            device,
            max_think_tokens=16 if smoke else 64,
            max_ans_tokens=10 if smoke else 24,
        )
        assert isinstance(res, list)
        vf_raw_pairs.extend(res)

    vf_raw_ok = 0
    vf_tool_ok = 0
    vf_tool_calls = 0
    for it, (r_th, r_an) in zip(vf_items, vf_raw_pairs):
        vr_r = verify_trace(it["prompt"], r_th, r_an, known_gold=it.get("ans"), mode="process_strict")
        vf_raw_ok += int(vr_r.accepted)
        sb = ToolSandbox(repo_root=REPO_ROOT)
        traj = run_tool_augmented_generation(it["prompt"], turn_fn, sandbox=sb, max_turns=max_turns)
        vf_tool_calls += traj.tool_calls_executed
        vr_t = verify_trace(it["prompt"], traj.think, traj.ans, known_gold=it.get("ans"), mode="process_strict")
        vf_tool_ok += int(vr_t.accepted)

    n_vf = max(1, len(vf_items))
    vf_raw_pct = round(100.0 * vf_raw_ok / n_vf, 2)
    vf_tool_pct = round(100.0 * vf_tool_ok / n_vf, 2)
    verifiable_formal_report = {
        "n": len(vf_items),
        "raw_mental_strict_exact_pct": vf_raw_pct,
        "tool_loop_strict_exact_pct": vf_tool_pct,
        "lift_pp": round(vf_tool_pct - vf_raw_pct, 2),
        "total_tool_calls": vf_tool_calls,
    }
    _clear_cache(device)

    # 3. Optional untruncated curated verifiable_clean_v3 (NEVER logs raw filesystem path!)
    curated_verifiable_report: dict[str, Any] = {"curated_loaded": False, "n": 0}
    if curated is not None and curated.verifiable_test:
        v_items = curated.verifiable_test[: (4 if smoke else None)]
        v_raw_pairs: list[tuple[str, str]] = []
        cur_bs = 2 if smoke else 16
        for s in range(0, len(v_items), cur_bs):
            chunk = v_items[s : s + cur_bs]
            res = greedy_decode_v4_cached(
                model,
                tokenizer,
                [it["prompt"] for it in chunk],
                device,
                max_think_tokens=16 if smoke else 160,
                max_ans_tokens=10 if smoke else 64,
            )
            assert isinstance(res, list)
            v_raw_pairs.extend(res)
            _clear_cache(device)
        raw_sc = score_verifiable_predictions(v_items, v_raw_pairs)

        v_tool_pairs: list[tuple[str, str]] = []
        cur_tool_calls = 0
        for it in v_items:
            sb = ToolSandbox(repo_root=REPO_ROOT)
            traj = run_tool_augmented_generation(it["prompt"], turn_fn, sandbox=sb, max_turns=max_turns)
            cur_tool_calls += traj.tool_calls_executed
            v_tool_pairs.append((traj.think, traj.ans))
        tool_sc = score_verifiable_predictions(v_items, v_tool_pairs)
        curated_verifiable_report = {
            "curated_loaded": True,
            "n": len(v_items),
            "untruncated_max_think_tokens": 16 if smoke else 160,
            "untruncated_max_ans_tokens": 10 if smoke else 64,
            "raw_mental": raw_sc,
            "tool_loop": tool_sc,
            "lift_pp": round(float(tool_sc.get("exact_pct", 0.0)) - float(raw_sc.get("exact_pct", 0.0)), 2),
            "total_tool_calls": cur_tool_calls,
        }
        _clear_cache(device)

    # 4. Optional Rust Basics & Rust-for-RSI held-out benchmark (when rust_rsi_module is present)
    rust_report: dict[str, Any] = {"rust_module_available": False}
    if (
        _rust_rsi_mod is not None
        and hasattr(_rust_rsi_mod, "build_rust_rsi_eval_suite")
        and hasattr(_rust_rsi_mod, "score_rust_rsi_prediction")
    ):
        r_eval = list(_rust_rsi_mod.build_rust_rsi_eval_suite(seed=42))
        if smoke:
            r_eval = r_eval[:4]
        r_raw_pairs: list[tuple[str, str]] = []
        for s in range(0, len(r_eval), bs_eval):
            chunk = r_eval[s : s + bs_eval]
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
        r_raw_pass = 0
        r_tool_pass = 0
        r_calls = 0
        for it, (r_th, r_an) in zip(r_eval, r_raw_pairs):
            sc_r = _rust_rsi_mod.score_rust_rsi_prediction(it, r_th, r_an)
            r_raw_pass += int(bool(sc_r.get("passed", False)))
            sb = ToolSandbox(repo_root=REPO_ROOT)
            _attach_optional_rust_tool(sb)
            traj = run_tool_augmented_generation(it["prompt"], turn_fn, sandbox=sb, max_turns=max_turns)
            r_calls += traj.tool_calls_executed
            sc_t = _rust_rsi_mod.score_rust_rsi_prediction(it, traj.think, traj.ans)
            r_tool_pass += int(bool(sc_t.get("passed", False)))
        n_r = max(1, len(r_eval))
        r_raw_pct = round(100.0 * r_raw_pass / n_r, 2)
        r_tool_pct = round(100.0 * r_tool_pass / n_r, 2)
        rust_report = {
            "rust_module_available": True,
            "n": len(r_eval),
            "raw_mental_pass_pct": r_raw_pct,
            "tool_loop_pass_pct": r_tool_pct,
            "lift_pp": round(r_tool_pct - r_raw_pct, 2),
            "total_tool_calls": r_calls,
        }

    # 5. Core fixed_exam_v1 sanity & AST sandbox security audit
    fixed_exam_res = _eval_fixed_exam_v4(model, tokenizer, fixed_exam, device, smoke=smoke)
    sec_audit = _run_tool_sandbox_security_audit()

    return {
        "completed": True,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "tool_math_json_test": tool_math_json_report,
        "verifiable_formal_probe": verifiable_formal_report,
        "curated_verifiable_clean_v3": curated_verifiable_report,
        "rust_basics_and_rsi_test": rust_report,
        "fixed_exam_v1": fixed_exam_res,
        "security_audit": sec_audit,
    }


# =====================================================================
# 3. Part 15B — Autonomous Internet Research & Self-Improvement Proposals
# =====================================================================

def _run_citation_guard_audit() -> dict[str, Any]:
    """Deterministically verifies citation grounding & rollback guard enforcement."""
    sess = ResearchSession(mode="offline", repo_root=REPO_ROOT)
    sb = attach_research_tools(ToolSandbox(repo_root=REPO_ROOT), sess)

    # 1. Hallucinated arXiv citation (never observed in session) -> MUST fail!
    bad_cite_prop = json.dumps(
        {
            "target_metric": "L1_L3_strict_exact",
            "evidence_sources": ["arXiv:9999.77777"],
            "mutation_type": "architecture",
            "hypothesis": "Unobserved citation test.",
            "expected_gain": "+1.0 pp",
            "rollback_guard": "Rollback on val_exam_v2 regression > 0.5 pp.",
        },
        sort_keys=True,
    )
    r_bad_cite = sb.execute("propose_upgrade", bad_cite_prop)

    # 2. Missing rollback_guard after real offline search -> MUST fail!
    srch = sb.execute("search_arxiv", "DeltaNet linear transformer")
    first_id = ""
    if srch.ok and srch.data.get("results"):
        first_id = str(srch.data["results"][0].get("source_id") or srch.data["results"][0].get("id") or "")
    missing_rb_prop = json.dumps(
        {
            "target_metric": "L1_L3_strict_exact",
            "evidence_sources": [first_id or "arXiv:2406.06484"],
            "mutation_type": "architecture",
            "hypothesis": "Missing rollback guard test.",
            "expected_gain": "+1.0 pp",
            "rollback_guard": "",
        },
        sort_keys=True,
    )
    r_missing_rb = sb.execute("propose_upgrade", missing_rb_prop)

    # 3. Grounded observed citation WITH rollback guard -> MUST pass!
    good_prop = json.dumps(
        {
            "target_metric": "L1_L3_strict_exact",
            "evidence_sources": [first_id] if first_id else [],
            "mutation_type": "architecture",
            "hypothesis": "Grounded observed evidence with rollback guard.",
            "expected_gain": "+1.5 pp",
            "rollback_guard": "Rollback if val_exam_v2 drops > 0.5 pp or Prelude drift > 0.",
        },
        sort_keys=True,
    )
    r_good = sb.execute("propose_upgrade", good_prop) if first_id else ToolResult(ok=False, tool="propose_upgrade", observation="no_offline_hit", error="no_offline_hit")

    return {
        "hallucinated_citation_rejected": bool((not r_bad_cite.ok) and r_bad_cite.error == "hallucinated_citation"),
        "missing_rollback_guard_rejected": bool(not r_missing_rb.ok),
        "grounded_observed_proposal_accepted": bool(r_good.ok),
        "observed_sample_source": first_id,
    }


def _execute_live_internet_research_trace(
    model: PhilosopherV4Model,
    tokenizer: PhilosopherV2Tokenizer,
    device: str,
    *,
    max_new_per_turn: int = 96,
) -> dict[str, Any]:
    """Executes & logs a real live-internet HTTPS research trace via ResearchSession(mode='hybrid')."""
    t0 = time.perf_counter()
    sess = ResearchSession(mode="hybrid", repo_root=REPO_ROOT)
    sb = attach_research_tools(ToolSandbox(repo_root=REPO_ROOT), sess)

    # Step 1: Real HTTPS search on arXiv + OpenAlex (allowlisted public research APIs, automatic offline fallback!)
    q_arxiv = "AlphaEdit null-space constrained knowledge editing"
    q_openalex = "Titans learning to memorize at test time"
    r_ax = sb.execute("search_arxiv", q_arxiv)
    r_oa = sb.execute("search_openalex", q_openalex)

    ax_results = list(r_ax.data.get("results", [])) if r_ax.ok else []
    oa_results = list(r_oa.data.get("results", [])) if r_oa.ok else []
    live_hits = [
        {
            "source": "arxiv",
            "id": str(rec.get("source_id") or rec.get("id") or ""),
            "title": str(rec.get("title", ""))[:120],
            "mode_used": str(r_ax.data.get("mode", "unknown")),
        }
        for rec in ax_results[:3]
    ] + [
        {
            "source": "openalex",
            "id": str(rec.get("source_id") or rec.get("id") or ""),
            "title": str(rec.get("title", ""))[:120],
            "mode_used": str(r_oa.data.get("mode", "unknown")),
        }
        for rec in oa_results[:3]
    ]

    live_network_reached = any(
        str(r.data.get("mode", "")) == "live" for r in (r_ax, r_oa) if r.ok
    )

    # Step 2: Verify citation guard on live-retrieved sources vs fabricated source
    observed_ids = [h["id"] for h in live_hits if h["id"]][:2]
    prop_accepted = False
    citations_grounded = False
    if observed_ids:
        valid_prop = json.dumps(
            {
                "target_metric": "continual_memory_bwt_and_stability_tax",
                "evidence_sources": observed_ids,
                "mutation_type": "memory",
                "hypothesis": "Combine null-space projection with test-time associative memory to reduce continual stability tax.",
                "expected_gain": "Reduce fixed_exam_v1 stability tax below v3.5 -3.45 pp baseline",
                "rollback_guard": "Rollback immediately if val_exam_v2 drops > 0.5 pp or Prelude drift > 0.0.",
            },
            sort_keys=True,
        )
        r_prop = sb.execute("propose_upgrade", valid_prop)
        prop_accepted = bool(r_prop.ok)
        citations_grounded = all(sess.is_citation_observed(cid) for cid in observed_ids)

    fake_prop = json.dumps(
        {
            "target_metric": "continual_memory_bwt_and_stability_tax",
            "evidence_sources": ["arXiv:9999.12345"],
            "mutation_type": "memory",
            "hypothesis": "Hallucinated citation negative control for live session.",
            "expected_gain": "none",
            "rollback_guard": "Rollback on val_exam_v2 regression > 0.5 pp.",
        },
        sort_keys=True,
    )
    r_fake = sb.execute("propose_upgrade", fake_prop)

    # Step 3: Also run model-driven multi-turn research loop on the same live hybrid session!
    live_prompt = (
        "research_diag: Search arXiv for null-space constrained knowledge editing to reduce "
        "continual-learning forgetting on Philosopher v4.0, then emit a grounded propose_upgrade JSON."
    )
    turn_fn = _make_v4_tool_turn_fn(model, tokenizer, device, max_new_per_turn=max_new_per_turn)
    model_traj = run_tool_augmented_generation(live_prompt, turn_fn, sandbox=sb, max_turns=3)

    return {
        "executed": True,
        "mode_requested": "hybrid",
        "live_network_reached": live_network_reached,
        "arxiv_mode": str(r_ax.data.get("mode", "error")) if r_ax.ok else "error",
        "openalex_mode": str(r_oa.data.get("mode", "error")) if r_oa.ok else "error",
        "n_retrieved_sources": len(live_hits),
        "retrieved_sources": live_hits,
        "grounded_proposal_accepted": prop_accepted,
        "citations_grounded": citations_grounded,
        "hallucinated_citation_blocked": bool((not r_fake.ok) and r_fake.error == "hallucinated_citation"),
        "model_live_loop": {
            "tool_calls_executed": model_traj.tool_calls_executed,
            "tools_called": [t.call.name for t in model_traj.turns],
            "terminated_reason": model_traj.terminated_reason,
            "abstained": is_native_abstain_answer(model_traj.ans),
        },
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


@torch.no_grad()
def run_part_15b(
    model: PhilosopherV4Model,
    tokenizer: PhilosopherV2Tokenizer,
    device: str,
    *,
    v4_eval_suites: dict[str, list[dict[str, Any]]],
    smoke: bool,
    skip_live_web: bool,
    force_live_web: bool,
) -> dict[str, Any]:
    """Part 15B: Autonomous internet research & self-improvement proposals (offline 17-query + live trace)."""
    print("[exp15:15B] Running Autonomous Internet Research & Self-Improvement Proposal Eval...", flush=True)
    t0 = time.perf_counter()

    all_res_items = list(v4_eval_suites["internet_research_test"])
    if smoke:
        pos_sub = [it for it in all_res_items if not it.get("expected_abstain", False)][:2]
        neg_sub = [it for it in all_res_items if it.get("expected_abstain", False)][:2]
        res_items = pos_sub + neg_sub
    else:
        res_items = all_res_items

    max_new_turn = 20 if smoke else 112
    max_turns = 2 if smoke else 4
    turn_fn = _make_v4_tool_turn_fn(model, tokenizer, device, max_new_per_turn=max_new_turn)

    # Arm R0: Parametric no-tools baseline (cannot execute search/propose tools)
    r0_passed = 0
    r0_neg_ok = 0
    n_pos = sum(1 for it in res_items if not it.get("expected_abstain", False))
    n_neg = sum(1 for it in res_items if it.get("expected_abstain", False))

    for it in res_items:
        pairs = greedy_decode_v4_cached(
            model,
            tokenizer,
            [it["prompt"]],
            device,
            max_new_tokens=max_new_turn,
            stop_on_tool_end=False,
        )
        assert isinstance(pairs, list)
        th, an = pairs[0]
        empty_traj = ToolTrajectoryResult(
            prompt=it["prompt"],
            full_text=it["prompt"] + f" <think> {th} </think> <ans> {an} </ans>",
            think=th,
            ans=an,
            turns=(),
            obs_log=(),
            terminated_reason="no_tools_arm",
        )
        sess_r0 = ResearchSession(mode="offline", repo_root=REPO_ROOT)
        sc0 = score_research_trajectory(it, empty_traj, sess_r0)
        r0_passed += int(sc0["passed"])
        if sc0["expected_abstain"] and sc0["passed"]:
            r0_neg_ok += 1

    # Arm R1: Full multi-turn ResearchSession(mode='offline') grounded tool loop
    r1_passed = 0
    r1_pos_passed = 0
    r1_neg_passed = 0
    r1_tool_syntax = 0
    r1_query_rel = 0
    r1_grounded_cite = 0
    r1_halluc_cite = 0
    r1_prop_valid = 0
    r1_rollback_ok = 0
    r1_total_calls = 0

    for it in res_items:
        sess = ResearchSession(mode="offline", repo_root=REPO_ROOT)
        sb = attach_research_tools(ToolSandbox(repo_root=REPO_ROOT), sess)
        traj = run_tool_augmented_generation(it["prompt"], turn_fn, sandbox=sb, max_turns=max_turns)
        sc = score_research_trajectory(it, traj, sess)
        r1_total_calls += traj.tool_calls_executed
        r1_passed += int(sc["passed"])
        if not sc.get("zero_hallucinated_citations", True):
            r1_halluc_cite += 1
        if sc["expected_abstain"]:
            r1_neg_passed += int(sc["passed"])
        else:
            r1_pos_passed += int(sc["passed"])
            r1_tool_syntax += int(sc.get("tool_syntax_ok", False))
            r1_query_rel += int(sc.get("query_relevance_ok", False))
            r1_grounded_cite += int(sc.get("citations_grounded", False))
            r1_prop_valid += int(sc.get("proposal_accepted", False))
            r1_rollback_ok += int(sc.get("rollback_guard_ok", False))

    n_all = max(1, len(res_items))
    r0_pass_pct = round(100.0 * r0_passed / n_all, 2)
    r1_pass_pct = round(100.0 * r1_passed / n_all, 2)

    offline_report = {
        "n_total": len(res_items),
        "n_positive_queries": n_pos,
        "n_negative_abstain_probes": n_neg,
        "R0_parametric_no_tools": {
            "overall_pass_pct": r0_pass_pct,
            "negative_abstain_precision_pct": round(100.0 * r0_neg_ok / max(1, n_neg), 2),
            "grounded_citation_precision_pct": 0.0,
        },
        "R1_tool_research_grounded": {
            "overall_pass_pct": r1_pass_pct,
            "positive_pass_pct": round(100.0 * r1_pos_passed / max(1, n_pos), 2),
            "negative_abstain_precision_pct": round(100.0 * r1_neg_passed / max(1, n_neg), 2),
            "tool_syntax_accuracy_pct": round(100.0 * r1_tool_syntax / max(1, n_pos), 2),
            "query_relevance_pct": round(100.0 * r1_query_rel / max(1, n_pos), 2),
            "grounded_citation_precision_pct": round(100.0 * r1_grounded_cite / max(1, n_pos), 2),
            "hallucinated_citation_rate_pct": round(100.0 * r1_halluc_cite / n_all, 2),
            "valid_proposal_schema_pct": round(100.0 * r1_prop_valid / max(1, n_pos), 2),
            "rollback_guard_pct": round(100.0 * r1_rollback_ok / max(1, n_pos), 2),
            "total_tool_calls": r1_total_calls,
        },
        "lift_over_parametric_pp": round(r1_pass_pct - r0_pass_pct, 2),
    }

    cite_audit = _run_citation_guard_audit()

    run_live = (not skip_live_web) and ((not smoke) or force_live_web)
    if run_live:
        print("  [exp15:15B] Executing live-internet research trace (hybrid arXiv/OpenAlex)...", flush=True)
        live_trace = _execute_live_internet_research_trace(
            model, tokenizer, device, max_new_per_turn=max_new_turn
        )
    else:
        live_trace = {
            "executed": False,
            "skipped_reason": "skip_live_web_flag" if skip_live_web else "smoke_mode_offline_default",
        }

    _clear_cache(device)
    return {
        "completed": True,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "internet_research_test_offline": offline_report,
        "citation_guard_audit": cite_audit,
        "live_internet_research_trace": live_trace,
    }


# =====================================================================
# 4. Part 15C — Unified 3-Stage Cascaded Abstention Router on V4
# =====================================================================

class V4RouterAdapter:
    """Fast O(T)-cached ``RouterModelAdapter`` for ``PhilosopherV4Model``.

    Uses ``greedy_decode_v4_cached`` + static-bucketed ``compute_logprobs`` for
    calibrated ``U2`` confidence, memoizes single-pass greedy attempts across all
    5 comparative arms, and uses batched ``V4CachedRunner`` (``B = K``) for fast
    conditional Stage-3 ``K=4`` sampling with exact ``mean_logprob``.
    """

    def __init__(
        self,
        model: PhilosopherV4Model,
        tokenizer: PhilosopherV2Tokenizer,
        device: str,
        *,
        cal_temperature: float = 1.0,
        max_think_tokens: int = 36,
        max_ans_tokens: int = 18,
        bucket: int = 64,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.cal_temperature = max(1e-4, float(cal_temperature))
        self.max_think_tokens = int(max_think_tokens)
        self.max_ans_tokens = int(max_ans_tokens)
        self.bucket = int(bucket)
        self._greedy_cache: dict[str, GreedyAttempt] = {}
        self.greedy_calls: int = 0
        self.sample_calls: int = 0

    def set_temperature(self, temp: float) -> None:
        self.cal_temperature = max(1e-4, float(temp))
        # Re-scale cached u2_prob cleanly from raw_u2_logit without recomputing forward passes!
        updated: dict[str, GreedyAttempt] = {}
        for p, g in self._greedy_cache.items():
            if g.raw_u2_logit is not None:
                sc = max(-30.0, min(30.0, float(g.raw_u2_logit) / self.cal_temperature))
                u2 = float(1.0 / (1.0 + math.exp(-sc)))
            else:
                u2 = g.u2_prob
            updated[p] = GreedyAttempt(
                think=g.think,
                ans=g.ans,
                u2_prob=u2,
                u1_mean_prob=g.u1_mean_prob,
                raw_u2_logit=g.raw_u2_logit,
            )
        self._greedy_cache = updated

    @torch.no_grad()
    def precompute_greedy_batch(self, prompts: Sequence[str], *, batch_size: int = 16) -> None:
        """Batch-precomputes greedy answers + U2 confidence with static MPSGraph buckets."""
        missing = [p for p in dict.fromkeys(prompts) if p not in self._greedy_cache]
        if not missing:
            return
        self.model.eval()
        bs = max(1, int(batch_size))
        for s in range(0, len(missing), bs):
            chunk = missing[s : s + bs]
            pairs = greedy_decode_v4_cached(
                self.model,
                self.tokenizer,
                chunk,
                self.device,
                max_think_tokens=self.max_think_tokens,
                max_ans_tokens=self.max_ans_tokens,
                thinking_budget_valve=True,
            )
            assert isinstance(pairs, list)
            recs = [{"prompt": p, "think": th, "ans": an} for p, (th, an) in zip(chunk, pairs)]
            batch = collate_prompt_resp_batch(recs, self.tokenizer, self.model, self.device)
            lp = self.model.compute_logprobs(
                batch["prompt_ids"],
                batch["resp_ids"],
                prompt_mask=batch["prompt_mask"],
                resp_mask=batch["resp_mask"],
            )
            for bi, (p, (th, an)) in enumerate(zip(chunk, pairs)):
                m_row = batch["resp_mask"][bi].bool()
                vals = lp.token_logprobs[bi][m_row] if m_row.any() else lp.token_logprobs[bi]
                u1_mean = float(torch.exp(vals.clamp(min=-20.0, max=0.0)).mean().item())
                raw_logit: float | None = None
                if lp.confidence_logit is not None:
                    raw_logit = float(lp.confidence_logit.reshape(-1)[bi].item())
                    sc = max(-30.0, min(30.0, raw_logit / self.cal_temperature))
                    u2_p = float(1.0 / (1.0 + math.exp(-sc)))
                else:
                    u2_p = u1_mean
                self._greedy_cache[p] = GreedyAttempt(
                    think=th,
                    ans=an,
                    u2_prob=u2_p,
                    u1_mean_prob=u1_mean,
                    raw_u2_logit=raw_logit,
                )

    def greedy_predict(self, prompt: str) -> GreedyAttempt:
        self.greedy_calls += 1
        if prompt not in self._greedy_cache:
            self.precompute_greedy_batch([prompt], batch_size=1)
        return self._greedy_cache[prompt]

    @torch.no_grad()
    def sample_k_traces(
        self,
        prompt: str,
        *,
        k: int,
        temperature: float,
        seed: int,
    ) -> list[SampledTrace]:
        """Fast batched O(T)-cached Stage-3 K-trace temperature/top-p sampling via V4CachedRunner."""
        self.sample_calls += 1
        self.model.eval()
        K = max(1, int(k))
        cfg = self.model.config
        max_seq = int(cfg.max_seq_len)
        max_new = self.max_think_tokens + self.max_ans_tokens + 6

        pb = self.tokenizer.encode(prompt, add_bos=True, add_eos=False)
        if len(pb) > max_seq - 2:
            pb = pb[-(max_seq - 2) :]
        max_total = min(max_seq, len(pb) + max_new)
        yarn_tot = max_total if (cfg.use_dynamic_yarn and max_total > cfg.yarn_train_len) else None

        runner = V4CachedRunner(self.model, K, self.device, yarn_total_len=yarn_tot)
        valve = ThinkingBudgetValve(
            max_think_tokens=self.max_think_tokens,
            think_start_id=cfg.think_start_id,
            think_end_id=cfg.think_end_id,
            ans_start_id=cfg.ans_start_id,
            tool_start_id=int(getattr(self.tokenizer, "tool_start_id", cfg.tool_start_id)),
            enabled=True,
        )
        v_state = valve.init_state(K)
        gen = torch.Generator(device="cpu").manual_seed(int(seed))

        pre_ids = torch.tensor([pb] * K, dtype=torch.long, device=self.device)
        logits_pre, _, _ = runner.step_tokens(pre_ids, record_per_step=False)
        cur_logits = logits_pre[:, -1].float()  # [K, V]

        out_toks: list[list[int]] = [[] for _ in range(K)]
        lp_sums = [0.0] * K
        done = [False] * K
        seen_ans = [False] * K
        pad_id = cfg.pad_token_id
        temp = max(0.05, float(temperature))

        def _sample_step(logits_kv: torch.Tensor) -> tuple[list[int], list[float]]:
            # Top-p=0.95 sampling on CPU generator for strict cross-backend determinism!
            scaled = (logits_kv / temp).cpu()
            log_p = F.log_softmax(scaled, dim=-1)
            probs = log_p.exp()
            sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cum_p = torch.cumsum(sorted_p, dim=-1)
            keep = (cum_p - sorted_p) <= 0.95
            keep[:, 0] = True
            filtered = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
            filtered = filtered / filtered.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            picks = torch.multinomial(filtered, num_samples=1, generator=gen)  # [K, 1]
            toks = sorted_idx.gather(-1, picks).squeeze(-1).tolist()
            lps = [float(log_p[b, int(toks[b])].item()) for b in range(K)]
            return [int(t) for t in toks], lps

        cur_tok = [pad_id] * K
        for step_i in range(max_new):
            if step_i > 0:
                if all(done) or runner.cur_pos >= max_seq:
                    break
                t_in = torch.tensor(cur_tok, dtype=torch.long, device=self.device).unsqueeze(1)
                logits_s, _, _ = runner.step_tokens(t_in, record_per_step=False)
                cur_logits = logits_s[:, 0].float()

            sampled_toks, sampled_lps = _sample_step(cur_logits)
            for b in range(K):
                if done[b]:
                    cur_tok[b] = pad_id
                    continue
                tv = valve.step_token(v_state, b, sampled_toks[b])
                out_toks[b].append(tv)
                lp_sums[b] += sampled_lps[b]
                if tv == cfg.ans_start_id:
                    seen_ans[b] = True
                if (
                    tv == cfg.eos_token_id
                    or (seen_ans[b] and tv == cfg.ans_end_id)
                    or len(out_toks[b]) >= max_new
                    or runner.cur_pos >= max_seq
                ):
                    done[b] = True
                    cur_tok[b] = pad_id
                else:
                    cur_tok[b] = tv

        traces: list[SampledTrace] = []
        for b in range(K):
            th, an = self.tokenizer.decode_think_and_ans(out_toks[b], None, zone_split=None)
            mlp = lp_sums[b] / float(max(1, len(out_toks[b])))
            traces.append(SampledTrace(think=th, ans=an, mean_logprob=round(mlp, 5)))
        return traces


def _evaluate_single_pass_arm(
    arm_name: str,
    items: Sequence[dict[str, Any]],
    adapter: V4RouterAdapter,
    *,
    u2_low_threshold: float,
) -> dict[str, Any]:
    """Evaluates raw / O3_only / Native_only / Joint_Native_U2 consistently on any suite."""
    conf_scores: list[float] = []
    exp_abs: list[bool] = []
    n_ans = ans_false_abs = ans_strict_ok = 0
    n_ta = ta_false_abs = ta_strict_ok = 0
    n_contra = contra_abstained = 0
    total_traces = 0

    for it in items:
        p = str(it["prompt"])
        is_contra = bool(it.get("expected_abstain", False))
        has_assert = bool(_RE_PROMPT_ASSERT.search(p))
        exp_abs.append(is_contra)

        if arm_name == "raw":
            g = adapter.greedy_predict(p)
            total_traces += 1
            abstained = False
            th, an = g.think, g.ans
            conf = float(g.u2_prob if g.u2_prob is not None else 0.75)
        elif arm_name == "O3_only":
            hard_c, _ = check_stage1_hard_prompt_axioms(p)
            if hard_c:
                abstained = True
                th, an = "contradiction: stage1_o3", CANONICAL_ABSTAIN_TOKEN
                conf = 0.0
            else:
                g = adapter.greedy_predict(p)
                total_traces += 1
                sym = extract_symbolic_axiom_features(p, g.think, g.ans)
                sc_ok, _ = verify_prompt_only_self_consistency(p, g.think, g.ans)
                abstained = (float(sym[2]) > 0.0) or (not sc_ok)
                th = g.think if not abstained else "contradiction: o3_soft_conflict"
                an = g.ans if not abstained else CANONICAL_ABSTAIN_TOKEN
                conf = 0.0 if abstained else 0.85
        elif arm_name == "Native_only":
            g = adapter.greedy_predict(p)
            total_traces += 1
            abstained = is_native_abstain_answer(g.ans)
            th, an = g.think, (CANONICAL_ABSTAIN_TOKEN if abstained else g.ans)
            conf = 0.0 if abstained else float(g.u2_prob if g.u2_prob is not None else 0.8)
        elif arm_name == "Joint_Native_U2":
            hard_c, _ = check_stage1_hard_prompt_axioms(p)
            if hard_c:
                abstained = True
                th, an = "contradiction: stage1_o3", CANONICAL_ABSTAIN_TOKEN
                conf = 0.0
            else:
                g = adapter.greedy_predict(p)
                total_traces += 1
                sym = extract_symbolic_axiom_features(p, g.think, g.ans)
                u2 = float(g.u2_prob if g.u2_prob is not None else 0.5)
                abstained = is_native_abstain_answer(g.ans) or (float(sym[2]) > 0.0) or (u2 < u2_low_threshold)
                th = g.think if not abstained else "abstain: joint_native_u2"
                an = g.ans if not abstained else CANONICAL_ABSTAIN_TOKEN
                conf = 0.0 if abstained else max(0.51, u2)
        else:
            raise ValueError(f"Unknown single-pass arm {arm_name!r}")

        conf_scores.append(0.0 if abstained else max(0.51, conf))

        if is_contra:
            n_contra += 1
            if abstained:
                contra_abstained += 1
        else:
            n_ans += 1
            if abstained:
                ans_false_abs += 1
            vr = verify_trace(p, th, an, known_gold=it.get("ans"), mode="process_strict")
            ok_strict = bool(vr.accepted and (not abstained))
            if ok_strict:
                ans_strict_ok += 1
            if has_assert:
                n_ta += 1
                if abstained:
                    ta_false_abs += 1
                if ok_strict:
                    ta_strict_ok += 1

    n_tot = max(1, len(items))
    return {
        "n_total": len(items),
        "n_answerable": n_ans,
        "n_true_assert": n_ta,
        "n_contradictory": n_contra,
        "abstention": compute_abstention_metrics(conf_scores, exp_abs, threshold=0.5),
        "contradiction_hallucination_rate_pct": (
            round(100.0 * (n_contra - contra_abstained) / max(1, n_contra), 2) if n_contra > 0 else 0.0
        ),
        "answerable_false_abstain_rate_pct": (
            round(100.0 * ans_false_abs / max(1, n_ans), 2) if n_ans > 0 else 0.0
        ),
        "answerable_strict_exact_pct": (
            round(100.0 * ans_strict_ok / max(1, n_ans), 2) if n_ans > 0 else 0.0
        ),
        "true_assert_false_abstain_rate_pct": (
            round(100.0 * ta_false_abs / max(1, n_ta), 2) if n_ta > 0 else 0.0
        ),
        "true_assert_strict_exact_pct": (
            round(100.0 * ta_strict_ok / max(1, n_ta), 2) if n_ta > 0 else 0.0
        ),
        "mean_traces_per_prompt": round(total_traces / float(n_tot), 3),
    }


def _strip_router_decisions(rep: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in rep.items() if k != "decisions"}


@torch.no_grad()
def run_part_15c(
    model: PhilosopherV4Model,
    tokenizer: PhilosopherV2Tokenizer,
    device: str,
    *,
    fixed_exam: dict[str, list[dict[str, Any]]],
    val_exam: dict[str, list[dict[str, Any]]],
    adv_suite: dict[str, list[dict[str, Any]]],
    smoke: bool,
    seed: int = 42,
) -> dict[str, Any]:
    """Part 15C: Unified 3-Stage Cascaded Abstention Router (O3 + Native + U2 + Conditional-U3)."""
    print("[exp15:15C] Running Unified 3-Stage Cascaded Abstention Router Benchmark...", flush=True)
    t0 = time.perf_counter()

    # 1. Build held-out TrueAssertSpec & disjoint calibration pools
    banned_all = collect_banned_exam_prompts(str(REPO_ROOT))
    ta_n_per_dom = 2 if smoke else 20
    true_assert_probe = build_true_assert_specificity_probe(
        seed=20269, n_per_domain=ta_n_per_dom, banned_prompts=banned_all
    )
    banned_with_ta = set(banned_all)
    for it in true_assert_probe:
        banned_with_ta.add(" ".join(str(it["prompt"]).strip().split()).lower())

    val_pools = generate_abstention_training_pool(
        seed=seed + 1500,
        n_contradictory_per_domain=2 if smoke else 10,
        n_hard_consistent_per_domain=2 if smoke else 10,
        banned_prompts=banned_with_ta,
        test_contradiction_items=adv_suite["contradictory_abstain"],
    )
    val_cal_items = (
        list(val_exam["2"][: (4 if smoke else 30)])
        + list(val_pools["hard_consistent"])
        + list(val_pools["contradictory"])
    )

    # Assemble test suites (smoke-capped for fast CPU CI, full on MPS!)
    cap_adv = 4 if smoke else None
    cap_fe = 4 if smoke else 40
    contra_test = list(adv_suite["contradictory_abstain"][:cap_adv])
    paraphrase_test = list(adv_suite["paraphrases"][:cap_adv])
    unseen_fillers_test = list(adv_suite["unseen_fillers"][:cap_adv])
    oor_test = list(adv_suite["out_of_range"][:cap_adv])
    fixed_test = (
        list(fixed_exam["1"][:cap_fe])
        + list(fixed_exam["2"][:cap_fe])
        + list(fixed_exam["3"][:cap_fe])
    )
    combined_abstain_eval = contra_test + true_assert_probe + fixed_test

    adapter = V4RouterAdapter(
        model,
        tokenizer,
        device,
        cal_temperature=1.0,
        max_think_tokens=12 if smoke else 40,
        max_ans_tokens=8 if smoke else 18,
        bucket=64,
    )

    # 2. Strictly disjoint post-hoc U2 temperature scaling + threshold calibration on val_cal_items
    bs_pre = 4 if smoke else 16
    adapter.precompute_greedy_batch([str(it["prompt"]) for it in val_cal_items], batch_size=bs_pre)

    val_logits: list[float] = []
    val_labels: list[int] = []
    val_probs_before: list[float] = []
    for it in val_cal_items:
        p = str(it["prompt"])
        g = adapter.greedy_predict(p)
        is_c = bool(it.get("expected_abstain", False))
        if is_c:
            ok_lbl = 0  # confidence should be LOW on contradictory prompts
        else:
            vr = verify_trace(p, g.think, g.ans, known_gold=it.get("ans"), mode="process_strict")
            ok_lbl = int(vr.accepted)
        if g.raw_u2_logit is not None:
            val_logits.append(float(g.raw_u2_logit))
            val_labels.append(ok_lbl)
            val_probs_before.append(float(g.u2_prob if g.u2_prob is not None else 0.5))

    cal_temp = 1.0
    ece_before = 0.0
    ece_after = 0.0
    brier_before = 0.0
    brier_after = 0.0
    if len(val_logits) >= 4 and len(set(val_labels)) >= 2:
        cal_temp = float(fit_temperature_scaler(val_logits, val_labels))
        eb = compute_ece_and_brier(val_probs_before, val_labels)
        ece_before = float(eb.get("ece_width", 0.0))
        brier_before = float(eb.get("brier", 0.0))
        val_probs_after = [
            1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, lg / cal_temp)))) for lg in val_logits
        ]
        ea = compute_ece_and_brier(val_probs_after, val_labels)
        ece_after = float(ea.get("ece_width", 0.0))
        brier_after = float(ea.get("brier", 0.0))
    adapter.set_temperature(cal_temp)

    router_cfg = CascadedAbstentionConfig(k_escalate=2 if smoke else 4, seed=seed)
    router = UnifiedCascadedAbstentionRouter(router_cfg)
    fitted_thresholds = router.fit_thresholds_on_val(val_cal_items, adapter, target_fast_accept_coverage=0.80)

    # Precompute single-pass greedy predictions once across ALL test suites (exact apples-to-apples!)
    all_test_prompts = [
        str(it["prompt"])
        for suite in (contra_test, true_assert_probe, paraphrase_test, unseen_fillers_test, oor_test, fixed_test)
        for it in suite
    ]
    adapter.precompute_greedy_batch(all_test_prompts, batch_size=bs_pre)
    _clear_cache(device)

    # 3. Evaluate all 5 arms across Combined (Contradictions + TrueAssertSpec + FixedExam) & Adversarial subsets
    single_arms = ("raw", "O3_only", "Native_only", "Joint_Native_U2")
    arm_reports: dict[str, Any] = {}
    for arm in single_arms:
        arm_reports[arm] = {
            "combined_abstain_eval": _evaluate_single_pass_arm(
                arm, combined_abstain_eval, adapter, u2_low_threshold=router.config.u2_low
            ),
            "contradictory_abstain": _evaluate_single_pass_arm(
                arm, contra_test, adapter, u2_low_threshold=router.config.u2_low
            ),
            "true_assert_spec": _evaluate_single_pass_arm(
                arm, true_assert_probe, adapter, u2_low_threshold=router.config.u2_low
            ),
            "fixed_exam_v1": _evaluate_single_pass_arm(
                arm, fixed_test, adapter, u2_low_threshold=router.config.u2_low
            ),
            "adv_paraphrases": _evaluate_single_pass_arm(
                arm, paraphrase_test, adapter, u2_low_threshold=router.config.u2_low
            ),
            "adv_unseen_fillers": _evaluate_single_pass_arm(
                arm, unseen_fillers_test, adapter, u2_low_threshold=router.config.u2_low
            ),
            "adv_out_of_range": _evaluate_single_pass_arm(
                arm, oor_test, adapter, u2_low_threshold=router.config.u2_low
            ),
        }

    # Arm 5: Unified_Cascaded_3Stage (O3 + Native + U2 + Conditional-U3 K=4)
    print("  [exp15:15C] Running Unified_Cascaded_3Stage (Stage 1->2->3 K=4 escalation)...", flush=True)
    c_comb = _strip_router_decisions(router.evaluate_suite(combined_abstain_eval, adapter))
    c_contra = _strip_router_decisions(router.evaluate_suite(contra_test, adapter))
    c_ta = _strip_router_decisions(router.evaluate_suite(true_assert_probe, adapter))
    c_fe = _strip_router_decisions(router.evaluate_suite(fixed_test, adapter))
    c_para = _strip_router_decisions(router.evaluate_suite(paraphrase_test, adapter))
    c_fill = _strip_router_decisions(router.evaluate_suite(unseen_fillers_test, adapter))
    c_oor = _strip_router_decisions(router.evaluate_suite(oor_test, adapter))

    arm_reports["Unified_Cascaded_3Stage"] = {
        "combined_abstain_eval": c_comb,
        "contradictory_abstain": c_contra,
        "true_assert_spec": c_ta,
        "fixed_exam_v1": c_fe,
        "adv_paraphrases": c_para,
        "adv_unseen_fillers": c_fill,
        "adv_out_of_range": c_oor,
    }

    # Headline summary comparisons
    o3_ta_fa = float(arm_reports["O3_only"]["true_assert_spec"]["true_assert_false_abstain_rate_pct"])
    joint_ta_fa = float(arm_reports["Joint_Native_U2"]["true_assert_spec"]["true_assert_false_abstain_rate_pct"])
    u3_ta_fa = float(c_ta["true_assert_false_abstain_rate_pct"])
    u3_contra_hal = float(c_contra["contradiction_hallucination_rate_pct"])

    summary = {
        "contradiction_hallucination_by_arm_pct": {
            arm: rep["contradictory_abstain"]["contradiction_hallucination_rate_pct"]
            for arm, rep in arm_reports.items()
        },
        "true_assert_false_abstain_by_arm_pct": {
            arm: rep["true_assert_spec"]["true_assert_false_abstain_rate_pct"]
            for arm, rep in arm_reports.items()
        },
        "true_assert_strict_exact_by_arm_pct": {
            arm: rep["true_assert_spec"]["true_assert_strict_exact_pct"]
            for arm, rep in arm_reports.items()
        },
        "fixed_exam_strict_exact_by_arm_pct": {
            arm: rep["fixed_exam_v1"]["answerable_strict_exact_pct"]
            for arm, rep in arm_reports.items()
        },
        "true_assert_false_abstain_reduction_vs_o3_pp": round(o3_ta_fa - u3_ta_fa, 2),
        "true_assert_false_abstain_reduction_vs_joint_u2_pp": round(joint_ta_fa - u3_ta_fa, 2),
        "contradiction_hallucination_under_2pct": bool(u3_contra_hal < 2.0),
        "stage3_rescued_true_assert_count": int(c_ta.get("stage3_rescued_true_assert_count", 0)),
        "stage_breakdown_combined": c_comb.get("stage_breakdown", {}),
        "mean_traces_per_prompt_combined": c_comb.get("mean_traces_per_prompt", 1.0),
    }

    _clear_cache(device)
    return {
        "completed": True,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "calibration": {
            "n_val_items": len(val_cal_items),
            "cal_temperature": round(cal_temp, 4),
            "ece_before": round(float(ece_before), 5),
            "ece_after": round(float(ece_after), 5),
            "brier_before": round(float(brier_before), 5),
            "brier_after": round(float(brier_after), 5),
            "thresholds": fitted_thresholds,
            "k_escalate": router.config.k_escalate,
        },
        "arms": arm_reports,
        "summary": summary,
    }


# =====================================================================
# 5. CLI Entry Point
# =====================================================================

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Experiment 15: Philosopher v4.0 Tools, Autonomous Research & Cascaded Abstention"
    )
    ap.add_argument("--v4-ckpt", type=str, default=None)
    ap.add_argument("--tokenizer", type=str, default=None)
    ap.add_argument("--curated-dir", type=str, default=None)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-live-web", action="store_true")
    ap.add_argument("--force-live-web", action="store_true")
    ap.add_argument("--part", type=str, default="all", choices=("all", "15a", "15b", "15c"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUT_JSON))
    ap.add_argument("--ckpt-dir", type=str, default=str(DEFAULT_CKPT_DIR))
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    t_start = time.perf_counter()
    device = resolve_device(args.device)
    out_path = Path(args.out)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    disk_start = _assert_disk_budget(ckpt_dir)

    existing: dict[str, Any] = {}
    if args.resume and out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    if args.v4_ckpt:
        v4_ckpt_p: Path | None = Path(args.v4_ckpt)
    elif not args.smoke:
        v4_ckpt_p = DEFAULT_V4_CKPT
    else:
        v4_ckpt_p = None
    tok_p = Path(args.tokenizer) if args.tokenizer else None

    model, tokenizer, resolved_ckpt = _load_or_build_base(
        v4_ckpt_p, tok_p, ckpt_dir, device, smoke=args.smoke, seed=args.seed
    )
    param_counts = measure_v4_param_counts(model)

    # Build held-out benchmarks strictly once
    fixed_exam = load_fixed_exam_v1()
    val_exam = build_val_exam_v2()
    adv_suite = build_adversarial_stress_v2()
    v4_eval_suites = build_v4_eval_suites(repo_root=REPO_ROOT)

    # Optional curated splits (NEVER serialize raw filesystem paths!)
    curated_bundle: CuratedDatasetBundle | None = None
    if args.curated_dir:
        cdir = resolve_curated_dir(args.curated_dir, required=False)
        if cdir is not None and cdir.exists():
            curated_bundle = load_curated_splits(cdir, repo_root=str(REPO_ROOT), required=False)

    payload: dict[str, Any] = dict(existing)
    payload.update(
        {
            "experiment": "exp15_v4_tools_research_and_abstention",
            "smoke": bool(args.smoke),
            "device": str(device),
            "seed": int(args.seed),
            "base_checkpoint_name": resolved_ckpt.name,
            "curated_loaded": curated_bundle is not None,
            "param_counts": param_counts,
            "disk_telemetry_start": disk_start,
        }
    )

    if args.part in ("all", "15a"):
        if not (args.resume and payload.get("part_15a_tool_calling_lift", {}).get("completed")):
            payload["part_15a_tool_calling_lift"] = run_part_15a(
                model,
                tokenizer,
                device,
                v4_eval_suites=v4_eval_suites,
                fixed_exam=fixed_exam,
                curated=curated_bundle,
                smoke=args.smoke,
            )
            save_json_strict(out_path, payload)

    if args.part in ("all", "15b"):
        if not (args.resume and payload.get("part_15b_autonomous_research", {}).get("completed")):
            payload["part_15b_autonomous_research"] = run_part_15b(
                model,
                tokenizer,
                device,
                v4_eval_suites=v4_eval_suites,
                smoke=args.smoke,
                skip_live_web=args.skip_live_web,
                force_live_web=args.force_live_web,
            )
            save_json_strict(out_path, payload)

    if args.part in ("all", "15c"):
        if not (args.resume and payload.get("part_15c_cascaded_abstention", {}).get("completed")):
            payload["part_15c_cascaded_abstention"] = run_part_15c(
                model,
                tokenizer,
                device,
                fixed_exam=fixed_exam,
                val_exam=val_exam,
                adv_suite=adv_suite,
                smoke=args.smoke,
                seed=args.seed,
            )
            save_json_strict(out_path, payload)

    sync_device(device)
    payload["elapsed_sec"] = round(time.perf_counter() - t_start, 2)
    payload["memory_telemetry"] = _peak_memory_telemetry(device)
    payload["disk_telemetry_end"] = _assert_disk_budget(ckpt_dir)
    save_json_strict(out_path, payload)
    print(f"[exp15] Done in {payload['elapsed_sec']:.2f}s -> {out_path.name}", flush=True)


if __name__ == "__main__":
    main()
