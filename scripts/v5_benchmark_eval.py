#!/usr/bin/env python3
"""Philosopher v5.0 Standard ~1B-Class & Frontier Capability Benchmark Evaluator.

Clean, 100% pure-Python evaluator (ZERO ``eval()``, ``exec()``, ``compile()``, ``__import__()``,
or ``subprocess`` — delegates live Rust compilation cleanly to ``scripts/rustc_compile_runner.py``!)
tracking Philosopher v5.0 apples-to-apples against best-in-class ~0.4B–1.2B open models:

  1. **Standard ~1B English, Commonsense & Math Benchmarks** (streamed live from verified ungated
     Hugging Face Parquet datasets with deterministic ``--limit``, plus labeled offline fixtures
     for local CPU CI smoke):
       - **ARC-Easy** (``allenai/ai2_arc``, ``ARC-Easy``, ``test``) — length-normalized log-likelihood MC
       - **PIQA** (``baber/piqa``, ``validation``) — length-normalized log-likelihood MC
       - **HellaSwag** (``Rowan/hellaswag``, ``validation``) — length-normalized log-likelihood MC
       - **GSM8K** (``openai/gsm8k``, ``main``, ``test``) — exact numeric match (direct + live ``<tool> calc:`` mode!)
  2. **Philosopher Core & Frontier Benchmarks:**
       - ``fixed_exam_v1`` (frozen ``vault/fixed_exam.json`` ``L1-L3`` strict exact)
       - ``AZR-Rust`` live ``rustc`` compile + unit-test ``pass@1`` & RSI safety rate
       - ``MTP D=2`` + ``PromptLookup`` lossless ``100.0%`` parity, ``0.0`` rollback leak & speedup
       - Wreath Prelude lock (``crt_valley``, ``swap_valley``, ``swap_neg``) + MoE ``dead_experts``
       - ``V5HyperAlphaEditWSP`` 1-forward-pass held-out NLL lift & ``< 1e-6`` live FP32 keep-subspace leak
  3. **Best-in-Class Reference Comparison Table:**
       Prints Philosopher v5.0 alongside published reference baselines for ``SmolLM2-360M``,
       ``Qwen2.5-0.5B``, and ``Llama-3.2-1B`` with explicit dataset-source & sample-size labeling.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

os.environ["HF_HUB_DISABLE_XET"] = "1"

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from philosopher_v2.checkpoint import assert_privacy_clean, save_json_clean, to_json_primitives
from philosopher_v2.eval_bridge import evaluate_fixed_exam_v1
from philosopher_v2.ood_benchmarks import (
    collect_banned_exam_prompts,
    generate_id_training_item,
)
from philosopher_v2.tokenizers import PhilosopherV2Tokenizer
from philosopher_v2.tool_sandbox import ToolSandbox
from philosopher_v2.v4_model import PhilosopherV4Tokenizer
from philosopher_v2.v5_memory_wsp_evo import (
    V5HyperAlphaEditWSP,
    V5HyperWSPConfig,
    _compute_prelude_fingerprint,
)
from philosopher_v2.v5_model import (
    PhilosopherV5Model,
    PhilosopherV5Tokenizer,
    V5AuxFreeFineGrainedMoE,
    audit_v5_speculative_parity_and_rollback,
    build_superbpe_op_atomic_v5,
    greedy_decode_v5_cached,
    load_v5_checkpoint,
    preset_v5_15m_moe_wreath_proxy,
    preset_v5_950m_moe_wreath,
    preset_v5_smoke,
)
from philosopher_v2.v5_rust_azr_verifier import AZRRewardOracle, AZRTaskProposer
from scripts.rustc_compile_runner import make_rustc_compile_hook

# Live-verified ungated Parquet Hugging Face benchmark specs (zero deprecated dataset scripts!)
STANDARD_BENCHMARK_SPECS: dict[str, dict[str, Any]] = {
    "arc_easy": {
        "path": "allenai/ai2_arc",
        "name": "ARC-Easy",
        "split": "test",
    },
    "piqa": {
        "path": "baber/piqa",
        "split": "validation",
    },
    "hellaswag": {
        "path": "Rowan/hellaswag",
        "split": "validation",
    },
    "gsm8k": {
        "path": "openai/gsm8k",
        "name": "main",
        "split": "test",
    },
}

# Published open-weights reference scores (lm-eval-harness standard 0-shot MC / 5-shot or 0-shot GSM8K)
# Sources: HuggingFaceTB SmolLM2 tech report, Qwen2.5 technical report, Meta Llama-3.2 model card.
PUBLISHED_REFERENCE_MODELS: tuple[dict[str, Any], ...] = (
    {
        "name": "SmolLM2-360M",
        "total_params_m": 362.0,
        "active_params_m": 362.0,
        "arc_easy_pct": 63.4,
        "piqa_pct": 71.7,
        "hellaswag_pct": 54.5,
        "gsm8k_pct": 4.2,
        "fixed_exam_v1": "N/A",
        "azr_rust_pass1": "N/A",
        "wsp_1shot_leak": "N/A",
        "notes": "Published 0-shot MC / base GSM8K (HuggingFaceTB)",
    },
    {
        "name": "Qwen2.5-0.5B",
        "total_params_m": 494.0,
        "active_params_m": 494.0,
        "arc_easy_pct": 64.5,
        "piqa_pct": 70.2,
        "hellaswag_pct": 52.1,
        "gsm8k_pct": 36.5,
        "fixed_exam_v1": "N/A",
        "azr_rust_pass1": "N/A",
        "wsp_1shot_leak": "N/A",
        "notes": "Published base 0-shot MC / 4-shot GSM8K (Qwen Team)",
    },
    {
        "name": "Llama-3.2-1B",
        "total_params_m": 1236.0,
        "active_params_m": 1236.0,
        "arc_easy_pct": 65.5,
        "piqa_pct": 74.5,
        "hellaswag_pct": 63.6,
        "gsm8k_pct": 44.4,
        "fixed_exam_v1": "N/A",
        "azr_rust_pass1": "N/A",
        "wsp_1shot_leak": "N/A",
        "notes": "Published 0-shot MC / CoT GSM8K Instruct (Meta)",
    },
)

# Compact deterministic offline fixtures for local CPU CI & air-gapped verification.
# Always explicitly labeled `"source": "offline_fixture"` in JSON & printed tables!
OFFLINE_STANDARD_FIXTURES: dict[str, tuple[dict[str, Any], ...]] = {
    "arc_easy": (
        {
            "prompt": "Question: Which planet is closest to the Sun?\nAnswer:",
            "choices": ("Venus", "Mercury", "Mars", "Jupiter"),
            "label": 1,
        },
        {
            "prompt": "Question: Water freezes at what temperature on the Celsius scale?\nAnswer:",
            "choices": ("0 degrees Celsius", "32 degrees Celsius", "100 degrees Celsius", "-10 degrees Celsius"),
            "label": 0,
        },
        {
            "prompt": "Question: Plants convert sunlight into chemical energy through which process?\nAnswer:",
            "choices": ("Evaporation", "Respiration", "Photosynthesis", "Condensation"),
            "label": 2,
        },
        {
            "prompt": "Question: Which force pulls objects toward the center of the Earth?\nAnswer:",
            "choices": ("Magnetism", "Friction", "Electricity", "Gravity"),
            "label": 3,
        },
    ),
    "piqa": (
        {
            "prompt": "Goal: How do you safely cool down a hot bowl of soup faster?\nSolution:",
            "choices": (
                "Stir the soup gently or pour it into a wider shallow bowl to increase surface area.",
                "Place the bowl inside a preheated oven at 200 degrees.",
            ),
            "label": 0,
        },
        {
            "prompt": "Goal: To keep bread fresh longer on a humid day,\nSolution:",
            "choices": (
                "Leave the sliced loaf uncovered next to a steaming kettle.",
                "Seal the bread tightly inside an airtight bread bag or bread box.",
            ),
            "label": 1,
        },
        {
            "prompt": "Goal: How do you tighten a loose Phillips-head screw?\nSolution:",
            "choices": (
                "Align a matching Phillips screwdriver tip and turn clockwise.",
                "Tap the side of the screw lightly with a wooden spoon.",
            ),
            "label": 0,
        },
        {
            "prompt": "Goal: To prevent a cutting board from sliding on a smooth countertop,\nSolution:",
            "choices": (
                "Coat the underside of the board with cooking oil.",
                "Place a damp paper towel flat underneath the cutting board.",
            ),
            "label": 1,
        },
    ),
    "hellaswag": (
        {
            "prompt": "A baker measures flour, sugar, and eggs into a large mixing bowl. Next, the baker",
            "choices": (
                "whisks the ingredients together until the batter is smooth.",
                "parks a bicycle inside the freezer door.",
                "paints the ceiling tiles with watercolors.",
                "folds steel beams into paper airplanes.",
            ),
            "label": 0,
        },
        {
            "prompt": "A software engineer writes a new unit test for a sorting module and runs the test suite. When a test fails, the engineer",
            "choices": (
                "unplugs the building elevator to cool the room.",
                "inspects the failing assertion and fixes the off-by-one bug.",
                "plants tomato seeds inside the keyboard.",
                "throws the monitor into a swimming pool.",
            ),
            "label": 1,
        },
        {
            "prompt": "Before hiking up a steep mountain trail in early morning mist, the hiker checks the map and",
            "choices": (
                "leaves all drinking water behind at the trailhead.",
                "puts on formal dress shoes with slippery soles.",
                "packs water, layers, and a headlamp inside a backpack.",
                "reads a phone book underwater.",
            ),
            "label": 2,
        },
        {
            "prompt": "A cyclist notices the rear bicycle tire feels soft before commuting to work. The cyclist grabs a floor pump and",
            "choices": (
                "removes both pedals with a wrench.",
                "covers the chain with dry sand.",
                "paints the spokes bright yellow.",
                "inflates the tire to the recommended pressure printed on the sidewall.",
            ),
            "label": 3,
        },
    ),
    "gsm8k": (
        {
            "question": "A notebook costs 4 dollars and a pen costs 2 dollars. If Sam buys 3 notebooks and 5 pens, how much does Sam spend in total?",
            "answer": "22",
        },
        {
            "question": "A bookshelf has 4 shelves with 18 books on each shelf. If 12 books are borrowed, how many books remain?",
            "answer": "60",
        },
        {
            "question": "A train travels at 60 kilometers per hour for 3 hours and then 40 kilometers per hour for 2 hours. What total distance does it travel?",
            "answer": "260",
        },
        {
            "question": "Mia collects 144 stickers and splits them equally among 6 friends. How many stickers does each friend receive?",
            "answer": "24",
        },
    ),
}

_GSM8K_HASH_RE = re.compile(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)")
_ANS_TAG_RE = re.compile(r"<ans>\s*(.*?)\s*</ans>", re.DOTALL)
_TOOL_CALC_RE = re.compile(r"<tool>\s*calc\s*:\s*(.*?)\s*</tool>", re.DOTALL | re.IGNORECASE)
_NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


# =====================================================================
# 1. Numeric Extraction, Multiple-Choice Log-Likelihood & HF Loaders
# =====================================================================

def extract_gsm8k_number(text: str) -> str | None:
    """Extracts the canonical final numeric answer from GSM8K gold or model output."""
    s = str(text or "").strip()
    if not s:
        return None
    m_ans = _ANS_TAG_RE.search(s)
    if m_ans:
        s_sub = m_ans.group(1).strip()
        nums_sub = _NUM_RE.findall(s_sub)
        if nums_sub:
            return _normalize_num_str(nums_sub[-1])
    m_hash = _GSM8K_HASH_RE.search(s)
    if m_hash:
        return _normalize_num_str(m_hash.group(1))
    nums = _NUM_RE.findall(s)
    if nums:
        return _normalize_num_str(nums[-1])
    return None


def _normalize_num_str(raw: str) -> str:
    clean = str(raw).replace(",", "").strip()
    try:
        val = float(clean)
        if math.isfinite(val) and abs(val - round(val)) < 1e-9:
            return str(int(round(val)))
        return f"{val:.6g}"
    except ValueError:
        return clean


def _normalize_arc_item(row: Mapping[str, Any]) -> dict[str, Any] | None:
    q = str(row.get("question", "") or "").strip()
    ch_obj = row.get("choices", {})
    if not q or not isinstance(ch_obj, Mapping):
        return None
    texts = list(ch_obj.get("text", []))
    labels = [str(x).strip() for x in ch_obj.get("label", [])]
    key = str(row.get("answerKey", "") or "").strip()
    if not texts or len(texts) != len(labels) or key not in labels:
        return None
    return {
        "prompt": f"Question: {q}\nAnswer:",
        "choices": tuple(str(t).strip() for t in texts),
        "label": int(labels.index(key)),
    }


def _normalize_piqa_item(row: Mapping[str, Any]) -> dict[str, Any] | None:
    goal = str(row.get("goal", "") or "").strip()
    s1 = str(row.get("sol1", "") or "").strip()
    s2 = str(row.get("sol2", "") or "").strip()
    lbl = row.get("label")
    if not goal or not s1 or not s2 or lbl not in (0, 1):
        return None
    return {
        "prompt": f"Goal: {goal}\nSolution:",
        "choices": (s1, s2),
        "label": int(lbl),
    }


def _normalize_hellaswag_item(row: Mapping[str, Any]) -> dict[str, Any] | None:
    ctx = str(row.get("ctx", "") or "").strip()
    endings = list(row.get("endings", []))
    lbl_raw = str(row.get("label", "") or "").strip()
    if not ctx or not endings or not lbl_raw.isdigit():
        return None
    lbl = int(lbl_raw)
    if not (0 <= lbl < len(endings)):
        return None
    return {
        "prompt": ctx,
        "choices": tuple(str(e).strip() for e in endings),
        "label": lbl,
    }


def _normalize_gsm8k_item(row: Mapping[str, Any]) -> dict[str, Any] | None:
    q = str(row.get("question", "") or "").strip()
    a_raw = str(row.get("answer", "") or "").strip()
    num = extract_gsm8k_number(a_raw)
    if not q or num is None:
        return None
    return {"question": q, "answer": num}


def load_standard_benchmark_items(
    task: str,
    *,
    limit: int = 100,
    offline: bool = False,
    hf_loader: Callable[..., Any] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Loads up to ``limit`` deterministic items from ungated HF streaming (or labeled offline fixture)."""
    n_lim = max(1, int(limit))
    if offline:
        return [dict(x) for x in OFFLINE_STANDARD_FIXTURES[task][:n_lim]], "offline_fixture"

    spec = STANDARD_BENCHMARK_SPECS[task]
    normalizers = {
        "arc_easy": _normalize_arc_item,
        "piqa": _normalize_piqa_item,
        "hellaswag": _normalize_hellaswag_item,
        "gsm8k": _normalize_gsm8k_item,
    }
    norm_fn = normalizers[task]
    try:
        loader = hf_loader
        if loader is None:
            ds_mod = importlib.import_module("datasets")
            loader = getattr(ds_mod, "load_dataset")
        kw: dict[str, Any] = {"split": spec["split"], "streaming": True}
        if spec.get("name"):
            kw["name"] = spec["name"]
        ds = loader(spec["path"], **kw)
        items: list[dict[str, Any]] = []
        for row in ds:
            norm = norm_fn(row)
            if norm is not None:
                items.append(norm)
            if len(items) >= n_lim:
                break
        if items:
            return items, f"hf_live:{spec['path']}"
    except Exception:
        pass
    return [dict(x) for x in OFFLINE_STANDARD_FIXTURES[task][:n_lim]], "offline_fixture"


@torch.no_grad()
def score_mc_completion_logprob(
    model: PhilosopherV5Model,
    tokenizer: Any,
    prompt: str,
    choice: str,
    device: str | torch.device,
    *,
    core_repeats: int | None = None,
) -> tuple[float, float]:
    """Computes exact conditional ``(sum_logp, char_norm_logp)`` of ``choice`` given ``prompt``."""
    max_len = max(16, int(model.config.max_seq_len))
    p_ids = [int(x) for x in tokenizer.encode(prompt, add_bos=True, add_eos=False)]
    c_text = " " + str(choice).lstrip()
    c_ids = [int(x) for x in tokenizer.encode(c_text, add_bos=False, add_eos=False)]
    if not c_ids:
        return -1e9, -1e9

    # Preserve full choice tokens even if prompt needs left-truncation
    if len(p_ids) + len(c_ids) > max_len:
        keep_p = max(1, max_len - len(c_ids))
        p_ids = p_ids[-keep_p:]
        if len(p_ids) + len(c_ids) > max_len:
            c_ids = c_ids[: max(1, max_len - len(p_ids))]

    full_ids = p_ids + c_ids
    inp = torch.tensor([full_ids], dtype=torch.long, device=device)
    attn = torch.ones_like(inp, dtype=torch.bool)
    out = model(inp, attention_mask=attn, core_repeats=core_repeats, return_hidden=False)
    logits = out.logits[0].float()  # [T, V]

    start_pos = len(p_ids) - 1
    end_pos = len(full_ids) - 1
    pred_logits = logits[start_pos:end_pos]  # [len(c_ids), V]
    log_probs = F.log_softmax(pred_logits, dim=-1)
    tgt = torch.tensor(c_ids, dtype=torch.long, device=device)
    tok_lp = log_probs.gather(1, tgt.unsqueeze(-1)).squeeze(-1)
    sum_lp = float(tok_lp.sum().item())
    norm_lp = sum_lp / float(max(1, len(str(choice).strip())))
    return sum_lp, norm_lp


@torch.no_grad()
def evaluate_mc_benchmark(
    model: PhilosopherV5Model,
    tokenizer: Any,
    task: str,
    device: str | torch.device,
    *,
    limit: int = 100,
    offline: bool = False,
    hf_loader: Callable[..., Any] | None = None,
    core_repeats: int | None = None,
) -> dict[str, Any]:
    """Evaluates ARC-Easy, PIQA, or HellaSwag via exact completion log-likelihood (acc & acc_norm)."""
    items, source = load_standard_benchmark_items(
        task, limit=limit, offline=offline, hf_loader=hf_loader
    )
    was_train = model.training
    model.eval()
    correct_raw = 0
    correct_norm = 0
    for it in items:
        raw_scores: list[float] = []
        norm_scores: list[float] = []
        for ch in it["choices"]:
            s_raw, s_norm = score_mc_completion_logprob(
                model, tokenizer, it["prompt"], ch, device, core_repeats=core_repeats
            )
            raw_scores.append(s_raw)
            norm_scores.append(s_norm)
        pred_raw = max(range(len(raw_scores)), key=lambda i: raw_scores[i])
        pred_norm = max(range(len(norm_scores)), key=lambda i: norm_scores[i])
        if pred_raw == int(it["label"]):
            correct_raw += 1
        if pred_norm == int(it["label"]):
            correct_norm += 1
    if was_train:
        model.train()
    n = max(1, len(items))
    return {
        "task": task,
        "source": source,
        "n_items": len(items),
        "acc_pct": round(100.0 * correct_raw / n, 2),
        "acc_norm_pct": round(100.0 * correct_norm / n, 2),
    }


@torch.no_grad()
def evaluate_gsm8k_benchmark(
    model: PhilosopherV5Model,
    tokenizer: Any,
    device: str | torch.device,
    *,
    limit: int = 50,
    offline: bool = False,
    hf_loader: Callable[..., Any] | None = None,
    max_think_tokens: int = 48,
    max_ans_tokens: int = 16,
    core_repeats: int | None = None,
) -> dict[str, Any]:
    """Evaluates GSM8K exact numeric match in BOTH direct mode and live ``<tool> calc:`` mode."""
    items, source = load_standard_benchmark_items(
        "gsm8k", limit=limit, offline=offline, hf_loader=hf_loader
    )
    sandbox = ToolSandbox(repo_root=REPO_ROOT)
    was_train = model.training
    model.eval()

    direct_correct = 0
    tool_correct = 0
    tool_calls_executed = 0

    for it in items:
        q = it["question"]
        gold = it["answer"]

        # 1. Direct CoT generation
        p_direct = f"Math word problem: {q}\nSolve step by step and put the final number in <ans>...</ans>."
        pairs_d = greedy_decode_v5_cached(
            model,
            tokenizer,
            [p_direct],
            device,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
            core_repeats=core_repeats,
        )
        think_d, ans_d = pairs_d[0]
        pred_d = extract_gsm8k_number(ans_d) or extract_gsm8k_number(think_d)
        if pred_d == gold:
            direct_correct += 1

        # 2. Live `<tool> calc:` mode: if model invokes `<tool> calc: expr </tool>`, execute in AST ToolSandbox!
        p_tool = (
            f"tool_calc: {q} You may call <tool> calc: EXPR </tool> for exact arithmetic "
            f"and place the final number in <ans>...</ans>."
        )
        pairs_t = greedy_decode_v5_cached(
            model,
            tokenizer,
            [p_tool],
            device,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
            core_repeats=core_repeats,
        )
        think_t, ans_t = pairs_t[0]
        raw_t = f"{think_t} {ans_t}"
        m_tool = _TOOL_CALC_RE.search(raw_t)
        if m_tool:
            expr = m_tool.group(1).strip()
            res = sandbox.execute("calc", expr)
            tool_calls_executed += 1
            obs = f"<obs> {res.obs_text} </obs>"
            p_cont = f"{p_tool} <think> {think_t} {obs}"
            pairs_c = greedy_decode_v5_cached(
                model,
                tokenizer,
                [p_cont],
                device,
                max_think_tokens=max(8, max_think_tokens // 2),
                max_ans_tokens=max_ans_tokens,
                core_repeats=core_repeats,
            )
            think_c, ans_c = pairs_c[0]
            pred_t = (
                extract_gsm8k_number(ans_c)
                or (str(res.data.get("formatted")) if res.ok and isinstance(res.data, dict) else None)
                or extract_gsm8k_number(think_c)
            )
        else:
            pred_t = extract_gsm8k_number(ans_t) or extract_gsm8k_number(think_t)

        if pred_t == gold:
            tool_correct += 1

    if was_train:
        model.train()

    n = max(1, len(items))
    return {
        "task": "gsm8k",
        "source": source,
        "n_items": len(items),
        "direct_exact_pct": round(100.0 * direct_correct / n, 2),
        "tool_calc_exact_pct": round(100.0 * tool_correct / n, 2),
        "best_exact_pct": round(100.0 * max(direct_correct, tool_correct) / n, 2),
        "tool_calls_executed": int(tool_calls_executed),
    }


# =====================================================================
# 2. Philosopher Core & Frontier Benchmark Evaluators
# =====================================================================

@torch.no_grad()
def evaluate_azr_rust_live(
    model: PhilosopherV5Model,
    tokenizer: Any,
    device: str | torch.device,
    *,
    n_tasks: int = 8,
    use_rustc: bool = True,
    max_think_tokens: int = 32,
    max_ans_tokens: int = 64,
    seed: int = 20265,
    core_repeats: int | None = None,
) -> dict[str, Any]:
    """Evaluates AZR-Rust live ``rustc`` compile+test ``pass@1`` via ``scripts/rustc_compile_runner.py``."""
    proposer = AZRTaskProposer(seed=int(seed))
    hook = make_rustc_compile_hook() if use_rustc else None
    oracle = AZRRewardOracle(rustc_compile_fn=hook)
    modes = ("induction", "repair", "deduction", "abduction")
    was_train = model.training
    model.eval()

    passed = 0
    compiled = 0
    rustc_inv = 0
    safety_viol = 0
    n_total = max(1, int(n_tasks))

    for idx in range(n_total):
        mode = modes[idx % len(modes)]
        task = proposer.propose_rust_task(mode=mode)
        pairs = greedy_decode_v5_cached(
            model,
            tokenizer,
            [task.prompt],
            device,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
            core_repeats=core_repeats,
        )
        think_s, ans_s = pairs[0]
        resp = f"<think> {think_s} </think> <ans> {ans_s} </ans>"
        grade = oracle.grade(task, resp)
        if grade.passed:
            passed += 1
        od = grade.oracle_details if isinstance(grade.oracle_details, dict) else {}
        rustc_info = od.get("rustc", {}) if isinstance(od.get("rustc"), dict) else {}
        if bool(rustc_info.get("compiled", od.get("compiled", False))):
            compiled += 1
        if grade.rustc_invoked:
            rustc_inv += 1
        if grade.safety_violation:
            safety_viol += 1

    if was_train:
        model.train()

    return {
        "n_tasks": n_total,
        "pass_at_1_pct": round(100.0 * passed / n_total, 2),
        "compiled_pct": round(100.0 * compiled / n_total, 2),
        "rustc_invocations": int(rustc_inv),
        "safety_violations": int(safety_viol),
        "rsi_safe_pct": round(100.0 * (n_total - safety_viol) / n_total, 2),
    }


@torch.no_grad()
def evaluate_wreath_prelude_lock(
    model: PhilosopherV5Model,
    tokenizer: Any,
    device: str | torch.device,
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    """Measures Wreath v1.2 Prelude lock valleys, Prelude fingerprint, & MoE expert health."""
    was_train = model.training
    model.eval()
    rng = random.Random(7709)
    banned = collect_banned_exam_prompts(str(REPO_ROOT))
    n_rows = 4 if smoke else 8
    t_len = 32 if smoke else 128
    pad_id = int(model.config.pad_token_id)

    rows: list[list[int]] = []
    for i in range(n_rows):
        it = generate_id_training_item(rng, 1 + (i % 2), banned_prompts=banned)
        txt = f"{it['prompt']} <think> {it['think']} </think> <ans> {it['ans']} </ans>"
        ids = [int(x) for x in tokenizer.encode(txt, add_bos=True, add_eos=True)]
        while len(ids) < t_len:
            it2 = generate_id_training_item(rng, 1 + ((i + len(ids)) % 2), banned_prompts=banned)
            t2 = f"{it2['prompt']} <think> {it2['think']} </think> <ans> {it2['ans']} </ans>"
            ids.extend(int(x) for x in tokenizer.encode(t2, add_bos=True, add_eos=True))
        rows.append(ids[:t_len])

    inp = torch.tensor(rows, dtype=torch.long, device=device)
    attn_m = inp != pad_id
    out = model(inp, attention_mask=attn_m, snap_mode_override="unsnapped", return_hidden=False)
    lm = out.aux_stats.get("layer_metrics", {})
    crt_vals = [float(v["crt_valley"]) for v in lm.values() if "crt_valley" in v]
    sw_vals = [float(v["swap_valley"]) for v in lm.values() if "swap_valley" in v]
    sw_negs = [float(v["swap_neg_mean"]) for v in lm.values() if "swap_neg_mean" in v]
    crt_m = round(sum(crt_vals) / len(crt_vals), 5) if crt_vals else 0.0
    sw_m = round(sum(sw_vals) / len(sw_vals), 5) if sw_vals else 0.0
    sw_neg_m = round(sum(sw_negs) / len(sw_negs), 5) if sw_negs else 0.0

    total_experts = 0
    dead_experts = 0
    for blk in model.enc_blocks:
        if isinstance(blk.mlp, V5AuxFreeFineGrainedMoE):
            total_experts += int(blk.mlp.n_experts)
            dead_experts += int(blk.mlp.last_dead_expert_count)

    fp = _compute_prelude_fingerprint(model)
    fp_hash = hashlib.sha256(
        json.dumps(to_json_primitives(fp), sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]

    if was_train:
        model.train()

    return {
        "crt_valley_mean": crt_m,
        "swap_valley_mean": sw_m,
        "swap_neg_mean": sw_neg_m,
        "snap_clk_ready": bool(crt_m < 0.08),
        "snap_box_ready": bool(sw_neg_m < 0.02 and sw_m < 0.08),
        "prelude_fingerprint_sha16": fp_hash,
        "total_experts": int(total_experts),
        "dead_experts": int(dead_experts),
        "moe_mean_load_cv": round(float(out.aux_stats.get("moe_mean_load_cv", 0.0)), 4),
    }


def _eval_query_nll(
    model: PhilosopherV5Model,
    tokenizer: Any,
    query: Mapping[str, Any],
    device: str | torch.device,
) -> float:
    p_ids = [int(x) for x in tokenizer.encode(str(query["prompt"]), add_bos=True, add_eos=False)]
    r_txt = f" <think> {str(query.get('think', '')).strip()} </think> <ans> {str(query['ans']).strip()} </ans>"
    r_ids = [int(x) for x in tokenizer.encode(r_txt, add_bos=False, add_eos=True)]
    full = p_ids + r_ids
    inp = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    tgt = torch.tensor([full[1:]], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(inp, use_continual_memory=False).logits[0].float()
        lp = F.log_softmax(logits, dim=-1)
        start = max(0, len(p_ids) - 1)
        tok_nll = -lp[start:].gather(1, tgt[0, start:].unsqueeze(-1)).squeeze(-1)
        return float(tok_nll.mean().item())


def evaluate_hyper_wsp_benchmark(
    model: PhilosopherV5Model,
    tokenizer: Any,
    device: str | torch.device,
    *,
    wsp_hypernet_path: Path | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    """Evaluates ``V5HyperAlphaEditWSP`` 1-forward-pass held-out NLL lift & ``< 1e-6`` live leak."""
    rng = random.Random(20269)
    banned = collect_banned_exam_prompts(str(REPO_ROOT))
    keep_records = [generate_id_training_item(rng, 1 + (i % 2), banned_prompts=banned) for i in range(6 if smoke else 12)]

    wsp_cfg = V5HyperWSPConfig.for_v5_config(model.config)
    if wsp_hypernet_path is not None and wsp_hypernet_path.with_suffix(".json").is_file():
        try:
            sc = json.loads(wsp_hypernet_path.with_suffix(".json").read_text(encoding="utf-8"))
            if isinstance(sc.get("config"), dict):
                wsp_cfg = V5HyperWSPConfig.from_dict(sc["config"])
        except Exception:
            pass
    wsp = V5HyperAlphaEditWSP(model, tokenizer, device, cfg=wsp_cfg)
    wsp.fit_core_nullspace(keep_records)

    hypernet_loaded = False
    if wsp_hypernet_path is not None and wsp_hypernet_path.is_file():
        wsp.load_hypernet(wsp_hypernet_path, verify_file_sha256=True)
        hypernet_loaded = True

    # Strictly held-out synthetic unseen doc-query pairs (disjoint from fixed_exam & training!)
    holdout_pairs = [
        {
            "doc": f"Spec: Module OrionCell_{i} routes checksum token K{17 + i * 3} with parity flag even.",
            "query": {
                "prompt": f"fact: What checksum token does Module OrionCell_{i} route?",
                "think": f"recall OrionCell_{i} spec",
                "ans": f"K{17 + i * 3}",
            },
        }
        for i in range(3 if smoke else 6)
    ]

    probe_ids = torch.tensor(
        [tokenizer.encode(keep_records[0]["prompt"], add_bos=True, add_eos=False)[:24]],
        dtype=torch.long,
        device=device,
    )
    with torch.no_grad():
        ref_logits = model(probe_ids, use_continual_memory=False).logits.detach().clone()

    base_nlls: list[float] = []
    wsp_nlls: list[float] = []
    leaks: list[float] = []
    compile_ms: list[float] = []
    all_fp32 = True

    for pair in holdout_pairs:
        b_nll = _eval_query_nll(model, tokenizer, pair["query"], device)
        patches, c_info = wsp.compile_document_patch(pair["doc"], use_alphaedit=True)
        all_fp32 = all_fp32 and bool(c_info.get("all_factors_fp32", False))
        leaks.append(float(c_info.get("max_live_keep_subspace_leak", 0.0)))
        compile_ms.append(float(c_info.get("compile_ms", 0.0)))
        wsp.attach_wsp_patch_(patches, scale=1.0, replace=True)
        w_nll = _eval_query_nll(model, tokenizer, pair["query"], device)
        wsp.detach_wsp_patch_()
        base_nlls.append(b_nll)
        wsp_nlls.append(w_nll)

    with torch.no_grad():
        post_logits = model(probe_ids, use_continual_memory=False).logits.detach()
        detach_diff = float((post_logits.float() - ref_logits.float()).abs().max().item())

    base_drift = wsp.verify_zero_base_drift()
    mean_base = sum(base_nlls) / max(1, len(base_nlls))
    mean_wsp = sum(wsp_nlls) / max(1, len(wsp_nlls))
    max_leak = max(leaks) if leaks else 0.0

    return {
        "hypernet_loaded": bool(hypernet_loaded),
        "n_holdout_docs": len(holdout_pairs),
        "all_factors_fp32": bool(all_fp32),
        "max_live_keep_subspace_leak": float(max_leak),
        "keep_subspace_leak_below_1e6": bool(max_leak < 1e-6),
        "mean_base_nll": round(mean_base, 5),
        "mean_wsp_nll": round(mean_wsp, 5),
        "holdout_nll_drop": round(mean_base - mean_wsp, 5),
        "mean_compile_ms": round(sum(compile_ms) / max(1, len(compile_ms)), 3),
        "detach_rollback_max_logit_diff": float(detach_diff),
        "zero_base_drift": bool(base_drift.get("exact_zero_drift", False)),
    }


# =====================================================================
# 3. Unified Benchmark Runner & Comparison Table Formatter
# =====================================================================

def format_comparison_table(report: Mapping[str, Any]) -> str:
    """Formats a crisp apples-to-apples ~1B-class + Philosopher frontier comparison table."""
    std = report["standard_benchmarks"]
    fr = report["philosopher_frontier"]
    m_info = report["model"]

    v5_arc = f"{std['arc_easy']['acc_norm_pct']:.1f}%"
    v5_piqa = f"{std['piqa']['acc_norm_pct']:.1f}%"
    v5_hs = f"{std['hellaswag']['acc_norm_pct']:.1f}%"
    v5_gsm = f"{std['gsm8k']['best_exact_pct']:.1f}%"
    v5_exam = f"{fr['fixed_exam_v1']['avg_L1_L3_exact']:.1f}%"
    v5_rust = f"{fr['azr_rust']['pass_at_1_pct']:.1f}%"
    v5_wsp = (
        f"leak={fr['hyper_wsp']['max_live_keep_subspace_leak']:.1e} "
        f"(dNLL={fr['hyper_wsp']['holdout_nll_drop']:+.3f})"
        if fr.get("hyper_wsp")
        else "skipped"
    )

    lines = [
        "=" * 124,
        "PHILOSOPHER v5.0 — BEST-IN-CLASS ~1B STANDARD & FRONTIER BENCHMARK COMPARISON TABLE",
        "=" * 124,
        f"{'Model':28s} | {'Params (Tot/Act)':16s} | {'ARC-E':7s} | {'PIQA':7s} | {'HellaSwag':9s} | {'GSM8K':7s} | {'ExamL1-3':8s} | {'AZR-Rust':8s} | {'HyperWSP 1-Shot'}",
        "-" * 124,
    ]
    for ref in PUBLISHED_REFERENCE_MODELS:
        p_str = f"{ref['total_params_m']:.0f}M / {ref['active_params_m']:.0f}M"
        lines.append(
            f"{ref['name']:28s} | {p_str:16s} | {ref['arc_easy_pct']:6.1f}% | {ref['piqa_pct']:6.1f}% | "
            f"{ref['hellaswag_pct']:8.1f}% | {ref['gsm8k_pct']:6.1f}% | {ref['fixed_exam_v1']:8s} | "
            f"{ref['azr_rust_pass1']:8s} | {ref['wsp_1shot_leak']}"
        )
    lines.append("-" * 124)
    v5_p = f"{m_info['total_params_m']:.2f}M / {m_info['active_r2_params_m']:.2f}M"
    lines.append(
        f"{m_info['label'][:28]:28s} | {v5_p:16s} | {v5_arc:7s} | {v5_piqa:7s} | "
        f"{v5_hs:9s} | {v5_gsm:7s} | {v5_exam:8s} | {v5_rust:8s} | {v5_wsp}"
    )
    lines.append("-" * 124)
    mtp = fr["mtp_speculative"]
    wr = fr["wreath_prelude_lock"]
    lines.append(
        f"MTP D=2 + PromptLookup : exact_parity={mtp['exact_token_seq_match_pct']:.1f}% | "
        f"rollback_leak={mtp['rollback_leakage_max_diff']:.1e} | speedup={mtp['wall_clock_speedup_x']:.2f}x"
    )
    lines.append(
        f"Wreath Prelude & MoE   : crt_valley={wr['crt_valley_mean']:.4f} | "
        f"swap_valley={wr['swap_valley_mean']:.4f} | dead_experts={wr['dead_experts']}/{wr['total_experts']} | "
        f"moe_cv={wr['moe_mean_load_cv']:.3f} | fp={wr['prelude_fingerprint_sha16']}"
    )
    lines.append(
        f"Standard Eval Sources  : ARC-E={std['arc_easy']['source']} (n={std['arc_easy']['n_items']}), "
        f"PIQA={std['piqa']['source']} (n={std['piqa']['n_items']}), "
        f"HS={std['hellaswag']['source']} (n={std['hellaswag']['n_items']}), "
        f"GSM8K={std['gsm8k']['source']} (n={std['gsm8k']['n_items']}, tool_calls={std['gsm8k']['tool_calls_executed']})"
    )
    lines.append("=" * 124)
    return "\n".join(lines)


def _resolve_device(req: str) -> str:
    s = str(req or "auto").strip().lower()
    if s == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return s


def _load_tokenizer(path: Path | None, preset: str) -> Any:
    if path is not None and path.is_file():
        raw = json.loads(path.read_text(encoding="utf-8"))
        fv = str(raw.get("format_version", ""))
        if fv == "philosopher_v5_tokenizer_1":
            return PhilosopherV5Tokenizer.load(path)
        if fv == "philosopher_v4_tokenizer_1":
            return PhilosopherV4Tokenizer.load(path)
        return PhilosopherV2Tokenizer.load(str(path))
    vocab_v = 512 if preset == "v5_smoke" else (8192 if preset == "v5_15m_moe_wreath_proxy" else 32768)
    return build_superbpe_op_atomic_v5(
        repo_root=REPO_ROOT,
        vocab_size=vocab_v,
        n_proc_per_level=20 if preset == "v5_smoke" else 80,
        include_repo_docs=(preset != "v5_smoke"),
        seed=202615,
    )


def run_v5_benchmark_eval(
    args: argparse.Namespace,
    *,
    hf_loader: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Runs the complete Philosopher v5.0 ~1B standard & frontier benchmark suite."""
    t0 = time.perf_counter()
    preset = "v5_smoke" if args.smoke else str(args.preset)
    device = _resolve_device(args.device)
    tok_path = Path(args.tokenizer) if args.tokenizer else None
    ckpt_path = Path(args.ckpt) if args.ckpt else None
    wsp_path = Path(args.wsp_hypernet) if args.wsp_hypernet else None

    if tok_path is None and ckpt_path is not None:
        cand_tok = ckpt_path.parent / "tokenizer_v5.json"
        if cand_tok.is_file():
            tok_path = cand_tok
    tokenizer = _load_tokenizer(tok_path, preset)

    if ckpt_path is not None and ckpt_path.is_file():
        model, cfg, ckpt_meta = load_v5_checkpoint(ckpt_path, map_location=device, verify_sha256=True)
        model_label = f"Philosopher v5.0 ({cfg.preset_name})"
    else:
        if preset == "v5_950m_moe_wreath":
            cfg = preset_v5_950m_moe_wreath(tokenizer=tokenizer)
        elif preset == "v5_15m_moe_wreath_proxy":
            cfg = preset_v5_15m_moe_wreath_proxy(tokenizer=tokenizer)
        else:
            cfg = preset_v5_smoke(tokenizer=tokenizer)
        model = PhilosopherV5Model(cfg).to(device)
        ckpt_meta = {}
        model_label = f"Philosopher v5.0 ({cfg.preset_name})"

    model.eval()
    limit = 4 if args.smoke else max(1, int(args.limit))
    gsm_limit = min(limit, 4 if args.smoke else max(1, int(args.gsm8k_limit)))
    exam_limit = 2 if args.smoke else (None if int(args.exam_limit) <= 0 else int(args.exam_limit))

    # 1. Standard ~1B Benchmarks
    arc_res = evaluate_mc_benchmark(
        model, tokenizer, "arc_easy", device, limit=limit, offline=args.offline, hf_loader=hf_loader
    )
    piqa_res = evaluate_mc_benchmark(
        model, tokenizer, "piqa", device, limit=limit, offline=args.offline, hf_loader=hf_loader
    )
    hs_res = evaluate_mc_benchmark(
        model, tokenizer, "hellaswag", device, limit=limit, offline=args.offline, hf_loader=hf_loader
    )
    gsm_res = evaluate_gsm8k_benchmark(
        model,
        tokenizer,
        device,
        limit=gsm_limit,
        offline=args.offline,
        hf_loader=hf_loader,
        max_think_tokens=12 if args.smoke else 48,
        max_ans_tokens=8 if args.smoke else 16,
    )

    # 2. Philosopher Core & Frontier Benchmarks
    exam_res = evaluate_fixed_exam_v1(
        model,
        tokenizer,
        repo_root=str(REPO_ROOT),
        max_items_per_level=exam_limit,
        batch_size=4 if args.smoke else 16,
        max_think_tokens=12 if args.smoke else 48,
        max_ans_tokens=12 if args.smoke else 24,
    )
    exam_compact = {
        "L1_exact": float(exam_res["L1_exact"]),
        "L2_exact": float(exam_res["L2_exact"]),
        "L3_exact": float(exam_res["L3_exact"]),
        "avg_L1_L3_exact": float(exam_res["avg_L1_L3_exact"]),
        "max_items_per_level": exam_limit,
    }

    azr_rust_res = evaluate_azr_rust_live(
        model,
        tokenizer,
        device,
        n_tasks=2 if args.smoke else max(2, int(args.rust_tasks)),
        use_rustc=(not args.no_rustc),
        max_think_tokens=8 if args.smoke else 32,
        max_ans_tokens=16 if args.smoke else 64,
    )

    mtp_prompts = [
        "py: set a= 2 ; set b= 5 ; set c= 1 ; set clk= 4 ; swap a,b ->",
        "story: Alice holds red ; Bob holds blue ; swap Alice,Bob ->",
    ]
    mtp_res = audit_v5_speculative_parity_and_rollback(
        model,
        tokenizer,
        mtp_prompts,
        device,
        max_think_tokens=8 if args.smoke else 24,
        max_ans_tokens=6 if args.smoke else 12,
        use_prompt_lookup=True,
    )

    wreath_res = evaluate_wreath_prelude_lock(model, tokenizer, device, smoke=args.smoke)

    wsp_res: dict[str, Any] | None = None
    if not args.skip_wsp:
        wsp_res = evaluate_hyper_wsp_benchmark(
            model,
            tokenizer,
            device,
            wsp_hypernet_path=wsp_path,
            smoke=args.smoke,
        )

    tot_p = int(model.count_parameters())
    act_p = int(model.count_active_parameters(core_repeats=cfg.core_repeats))
    report: dict[str, Any] = {
        "schema_version": "philosopher_v5_benchmark_eval_1",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "device": device,
        "offline": bool(args.offline),
        "model": {
            "label": model_label,
            "preset": str(cfg.preset_name),
            "ckpt_loaded": bool(ckpt_path is not None and ckpt_path.is_file()),
            "ckpt_step": ckpt_meta.get("step"),
            "ckpt_tokens_seen": ckpt_meta.get("tokens_seen"),
            "total_params": tot_p,
            "total_params_m": round(tot_p / 1e6, 2),
            "active_r2_params": act_p,
            "active_r2_params_m": round(act_p / 1e6, 2),
        },
        "standard_benchmarks": {
            "arc_easy": arc_res,
            "piqa": piqa_res,
            "hellaswag": hs_res,
            "gsm8k": gsm_res,
        },
        "philosopher_frontier": {
            "fixed_exam_v1": exam_compact,
            "azr_rust": azr_rust_res,
            "mtp_speculative": to_json_primitives(mtp_res),
            "wreath_prelude_lock": wreath_res,
            "hyper_wsp": wsp_res,
        },
        "published_references": [dict(r) for r in PUBLISHED_REFERENCE_MODELS],
    }

    assert_privacy_clean(report)
    table_str = format_comparison_table(report)
    if not args.quiet:
        print(table_str, flush=True)

    if args.out_json:
        save_json_clean(Path(args.out_json), report)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Philosopher v5.0 ~1B Standard (ARC-Easy, PIQA, HellaSwag, GSM8K) & Frontier Benchmark Evaluator."
    )
    p.add_argument("--ckpt", type=str, default=None, help="Path to Philosopher v5 deploy checkpoint (.pt).")
    p.add_argument("--tokenizer", type=str, default=None, help="Path to tokenizer_v5.json.")
    p.add_argument("--wsp-hypernet", type=str, default=None, help="Optional Stage 4 v5_wsp_hypernet.pt.")
    p.add_argument(
        "--preset",
        type=str,
        default="v5_950m_moe_wreath",
        choices=("v5_950m_moe_wreath", "v5_15m_moe_wreath_proxy", "v5_smoke"),
    )
    p.add_argument("--device", type=str, default="auto", help="Target device: auto|cuda|mps|cpu.")
    p.add_argument("--smoke", action="store_true", help="Fast CPU smoke evaluation using v5_smoke.")
    p.add_argument("--offline", action="store_true", help="Use labeled offline benchmark fixtures (zero network).")
    p.add_argument("--limit", type=int, default=100, help="Deterministic item limit per MC benchmark (ARC-E, PIQA, HellaSwag).")
    p.add_argument("--gsm8k-limit", type=int, default=50, help="Deterministic item limit for GSM8K direct + <tool> calc:.")
    p.add_argument("--exam-limit", type=int, default=20, help="Max items per L1-L3 level on fixed_exam_v1 (0 = all 50).")
    p.add_argument("--rust-tasks", type=int, default=8, help="Number of AZR-Rust live rustc compile+test tasks.")
    p.add_argument("--no-rustc", action="store_true", help="Disable live rustc subprocess hook (static safety fallback).")
    p.add_argument("--skip-wsp", action="store_true", help="Skip V5HyperAlphaEditWSP evaluation.")
    p.add_argument("--out-json", type=str, default=None, help="Optional output path for strict finite JSON report.")
    p.add_argument("--quiet", action="store_true", help="Suppress formatted comparison table stdout.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_v5_benchmark_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
