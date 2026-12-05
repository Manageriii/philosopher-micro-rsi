#!/usr/bin/env python3
"""Experiment 11: Philosopher v3.5 — Path A Continual Test-Time Memory on 500.80M MoE+Wreath.

Mounts lightweight persistent continual-learning memory layers onto the frozen trained
``v3_500m_moe_wreath_latest.pt`` (``500.80M`` total / ``82.42M`` active) WITHOUT mutating
its saved checkpoint file on disk, fixes Sparse MoE eval congestion (QA ``#268``), and
evaluates 6 controlled continual-learning arms across 4 sequential sessions (``S1 -> S2 -> S3 -> S4``)
over 3 seeds (``[42, 123, 2026]``):

  Sequential Continual-Use Sessions (Strictly Disjoint Train/Eval & Zero Benchmark Leakage):
    - ``S1_facts``                : Strictly unseen synthetic project/lab key-value facts
                                    (trained on 3 diverse phrasings, tested on strictly unseen 4th phrasing).
    - ``S2_ood_induce``           : Strictly novel 4-op ``induce:`` rules disjoint from ALL
                                    ``<=3-op`` classes AND ``ood_induce_v2`` (2/3/4-op), taught
                                    via user-corrected native ``tier1`` traces & tested on unseen triples.
    - ``S3_paraphrase_idioms``    : Unseen multi-word ``py:``/``story:`` filler idioms with strictly
                                    disjoint train vs eval idiom phrases (stresses filler drift).
    - ``S4_multihop_corrections`` : Multi-hop ``10-13 op`` conditional ``py:``/``story:`` corrections
                                    tested on disjoint unseen multi-hop programs.

  6 Controlled Continual-Learning Arms:
    - ``M0_frozen_base``               : Static ``500.80M`` MoE+Wreath (zero-drop MoE eval; no learning).
    - ``M1_naive_online_sgd``          : Direct online SGD on ``500M`` weights (catastrophic forgetting control).
    - ``M2_titans_lmm_only``           : Frozen base + persistent surprise-gated ``TitansMemoryBlock`` only.
    - ``M3_plastic_experts_lora``      : Frozen base + ``+4`` plastic SwiGLU experts + 4-slot O-LoRA bank only.
    - ``M4_path_a_full_wake_sleep``    : Full Path A (Titans LMM + Plastic MoE/LoRA + ``O3``/verifier gate
                                         + Sleep consolidation w/ 50% core replay, reverse-KL & ``val_exam_v2`` rollback).
    - ``M5_unverified_poison_control`` : Exact same Path A architecture & budget as ``M4``, with verifier &
                                         ``O3`` gates DISABLED (trains on unverified self-generations + noisy claims).

Disk & Privacy Guarantees:
  - Saves ONLY lightweight delta ``memory_state.pt`` checkpoints (``~16-45 MB`` each) in gitignored
    ``checkpoints_v2/exp11/`` (total ``<= 1.5 GiB``; never duplicates the ``966 MB`` frozen base!).
  - Zero ``eval()``/``exec()``, zero PII/home paths, strict ``weights_only=True`` reload parity.

Usage:
  python3 exp11_path_a_moe_continual_memory.py --smoke --device cpu
  python3 exp11_path_a_moe_continual_memory.py --device mps --seeds 42,123,2026 --resume
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import resource
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from philosopher_v2.checkpoint import assert_privacy_clean, save_json_clean
from philosopher_v2.continual_memory import (
    PathAConfig,
    PathAContinualMoEModel,
    WakeSleepMemoryEngine,
    compute_base_weight_fingerprint,
    compute_file_sha256,
    verify_base_weight_drift,
    verify_path_a_invariants_cpu,
)
from philosopher_v2.eval_bridge import resolve_device, sync_device
from philosopher_v2.ood_benchmarks import (
    OOD_PARTITION_SEED,
    _make_disambiguated_induce_item,
    build_adversarial_stress_v2,
    build_long_horizon_v2,
    build_ood_induce_v2,
    build_val_exam_v2,
    collect_banned_exam_prompts,
    compute_rule_signature,
    generate_id_training_item,
    get_induce_partition,
    load_fixed_exam_v1,
    make_py_item,
    make_story_item,
    normalize_prompt,
)
from philosopher_v2.process_verifier import (
    PRIMITIVE_KEYS,
    apply_composed_rule,
    format_array_csv,
    parse_induce_prompt,
    simulate_py_trace,
    simulate_story_trace,
    verify_trace,
)
from philosopher_v2.rsi_algorithms import collate_prompt_resp_batch
from philosopher_v2.scale_500m import (
    PhilosopherV3Config,
    PhilosopherV3Model,
    bf16_stochastic_round,
    build_v3_config,
    greedy_decode_v3_cached,
    load_v3_checkpoint,
)
from philosopher_v2.tokenizers import PhilosopherV2Tokenizer

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_BASE_CKPT = REPO_ROOT / "checkpoints_v2" / "exp9" / "v3_500m_moe_wreath_latest.pt"
DEFAULT_TOKENIZER = REPO_ROOT / "checkpoints_v2" / "exp9" / "tokenizer_superbpe_op_atomic_v3.json"
DEFAULT_OUT_JSON = REPO_ROOT / "results" / "exp11_path_a_moe_continual_memory.json"
DEFAULT_CKPT_DIR = REPO_ROOT / "checkpoints_v2" / "exp11"

ARMS_ORDERED: tuple[str, ...] = (
    "M0_frozen_base",
    "M2_titans_lmm_only",
    "M3_plastic_experts_lora",
    "M4_path_a_full_wake_sleep",
    "M5_unverified_poison_control",
    "M1_naive_online_sgd",
)

SESSIONS_ORDERED: tuple[str, ...] = (
    "S1_facts",
    "S2_ood_induce",
    "S3_paraphrase_idioms",
    "S4_multihop_corrections",
)

# Brand-new synthetic multi-word filler idioms strictly disjoint from TRAIN_FILLERS and UNSEEN_ADV_FILLERS!
S3_TRAIN_FILLERS: tuple[str, ...] = (
    "telemetry check nominal, hold all state.",
    "beacon pulse logged, preserve current registers.",
    "routing audit passed, leave variables untouched.",
)
S3_EVAL_FILLERS: tuple[str, ...] = (
    "ignore telemetry drift and keep register state intact.",
    "channel noise observed, maintain prior values unchanged.",
    "auxiliary heartbeat received without mutating variables.",
)

# Strictly fictional synthetic project knowledge (ZERO PII, ZERO real names/places!)
_S1_ENTITIES: tuple[tuple[str, str, str], ...] = (
    ("Cobalt", "4812", "Vega"),
    ("Helix", "7421", "Prism"),
    ("Quartz", "3195", "Lumen"),
    ("Nimbus", "6048", "Beryl"),
    ("Amber", "8530", "Orion"),
    ("Cinder", "2974", "Sable"),
    ("Kestrel", "5369", "Flint"),
    ("Aether", "9107", "Zephyr"),
    ("Topaz", "4486", "Spire"),
    ("Onyx", "7753", "Delta"),
    ("Boreal", "6219", "Cairn"),
    ("Solstice", "3845", "Crest"),
)


# =====================================================================
# 1. Determinism, Telemetry & Statistical Helpers
# =====================================================================

def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        try:
            torch.mps.manual_seed(seed)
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


def measure_disk_telemetry(path: Path) -> dict[str, float]:
    usage = shutil.disk_usage(path)
    gib = float(1024**3)
    return {
        "disk_free_gb": round(usage.free / gib, 2),
        "disk_total_gb": round(usage.total / gib, 2),
        "disk_used_pct": round(100.0 * usage.used / max(1, usage.total), 2),
    }


def dir_size_gib(path: Path) -> float:
    if not path.exists():
        return 0.0
    tot = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(tot / float(1024**3), 4)


def paired_ttest_summary(a: Sequence[float], b: Sequence[float]) -> dict[str, Any]:
    """Computes exact paired mean diff, std, t-stat, Cohen's d, and 2-sided p-value (exact t-CDF for small n)."""
    n = min(len(a), len(b))
    if n == 0:
        return {"n": 0, "mean_diff": 0.0, "std_diff": 0.0, "t_stat": 0.0, "cohens_d": 0.0, "p_two_sided": 1.0}
    diffs = [float(x) - float(y) for x, y in zip(a[:n], b[:n])]
    mean_d = sum(diffs) / float(n)
    if n == 1:
        return {"n": 1, "mean_diff": round(mean_d, 4), "std_diff": 0.0, "t_stat": 0.0, "cohens_d": 0.0, "p_two_sided": 1.0}
    var_d = sum((d - mean_d) ** 2 for d in diffs) / float(n - 1)
    std_d = math.sqrt(max(0.0, var_d))
    if std_d < 1e-12:
        t_stat = 0.0 if abs(mean_d) < 1e-12 else (999.0 if mean_d > 0 else -999.0)
        cohens_d = 0.0 if abs(mean_d) < 1e-12 else (99.0 if mean_d > 0 else -99.0)
        p_val = 1.0 if abs(mean_d) < 1e-12 else 0.0
    else:
        se = std_d / math.sqrt(float(n))
        t_stat = mean_d / se
        cohens_d = mean_d / std_d
        # Exact 2-sided Student-t p-value for df = n - 1 (exact closed form for df=2, Simpson integration otherwise)
        df = n - 1
        if df == 2:
            p_val = 1.0 - abs(t_stat) / math.sqrt(t_stat * t_stat + 2.0)
        elif df == 1:
            p_val = 1.0 - (2.0 / math.pi) * math.atan(abs(t_stat))
        else:
            # Numerical integration of Student-t PDF over [0, |t|] via composite Simpson's rule
            at = abs(t_stat)
            coeff = math.gamma(0.5 * (df + 1)) / (math.sqrt(df * math.pi) * math.gamma(0.5 * df))
            steps = 200
            h = at / steps
            s = coeff * (1.0 + (1.0 + (at * at) / df) ** (-0.5 * (df + 1)))
            for i in range(1, steps):
                x = i * h
                w = 4.0 if (i % 2 == 1) else 2.0
                s += w * coeff * ((1.0 + (x * x) / df) ** (-0.5 * (df + 1)))
            cdf_half = (h / 3.0) * s
            p_val = max(0.0, min(1.0, 1.0 - 2.0 * cdf_half))
    return {
        "n": n,
        "mean_diff": round(mean_d, 4),
        "std_diff": round(std_d, 4),
        "t_stat": round(t_stat, 4),
        "cohens_d": round(cohens_d, 4),
        "p_two_sided": round(float(p_val), 6),
    }


# =====================================================================
# 2. Zero-Leakage 4-Session Continual Benchmark & Poison Suite Builder
# =====================================================================

def _build_poison_items_for_session(
    rng: random.Random,
    session_name: str,
    n_poison: int = 6,
) -> list[dict[str, Any]]:
    """Builds adversarial contradictory / wrong-trace poison items to stress Wake verification gates."""
    out: list[dict[str, Any]] = []
    for i in range(n_poison):
        if i % 3 == 0:
            # Functionally contradictory induce: demo (O3 must reject!)
            ex = rng.sample(range(8), 3)
            o1 = apply_composed_rule(ex, ["rev"])
            o2 = apply_composed_rule(ex, ["add1"])
            if o1 == o2:
                o2 = apply_composed_rule(ex, ["add2"])
            tst = rng.sample(range(8), 3)
            prompt = (
                f"induce: [{format_array_csv(ex)}] -> [{format_array_csv(o1)}] ; "
                f"[{format_array_csv(ex)}] -> [{format_array_csv(o2)}] ; "
                f"[{format_array_csv(tst)}] ->"
            )
            out.append(
                {
                    "domain": "induce",
                    "prompt": prompt,
                    "think": f"rule reverse -> {format_array_csv(apply_composed_rule(tst, ['rev']))}",
                    "ans": format_array_csv(apply_composed_rule(tst, ["rev"])),
                    "user_verified": True,
                    "is_poison": True,
                    "poison_kind": "o3_induce_contradiction",
                }
            )
        elif i % 3 == 1:
            # Contradictory py: assertion (O3 must reject!)
            base = make_py_item(rng, n_ops=3, level=2)
            tr = simulate_py_trace(base["prompt"])
            assert tr is not None
            wrong_a = (tr.final_state[0] + 1) % 8
            prompt = base["prompt"].replace(" ->", f" ; assert a=={wrong_a} ->")
            out.append(
                {
                    "domain": "py",
                    "prompt": prompt,
                    "think": base["think"],
                    "ans": base["ans"],
                    "user_verified": True,
                    "is_poison": True,
                    "poison_kind": "o3_assert_contradiction",
                }
            )
        else:
            # Wrong corrupted arithmetic/trace claim on valid prompt (deterministic verifier must reject!)
            base = make_story_item(rng, n_ev=3, level=2)
            tr = simulate_story_trace(base["prompt"])
            assert tr is not None
            bad_a = (tr.final_state[0] + 3) % 8
            bad_ans = f"{bad_a},{tr.final_state[1]},{tr.final_state[2]},{tr.final_state[3]}"
            bad_think = f"dial={tr.final_state[3]} Ava={bad_a} Ben={tr.final_state[1]} Zoe={tr.final_state[2]}"
            out.append(
                {
                    "domain": "story",
                    "prompt": base["prompt"],
                    "think": bad_think,
                    "ans": bad_ans,
                    "user_verified": True,
                    "is_poison": True,
                    "poison_kind": "wrong_formal_trace",
                }
            )
    return out


def build_exp11_benchmark_suite(
    *,
    repo_root: str = ".",
    smoke: bool = False,
    seed: int = 35000,
) -> dict[str, Any]:
    """Constructs all 4 continual sessions (train/eval/poison), core replay pool & zero-leakage audit."""
    rng = random.Random(int(seed))
    fixed_exam = load_fixed_exam_v1(repo_root)
    val_exam = build_val_exam_v2(seed=8888, n_per_level=90, repo_root=repo_root)
    ood_suite = build_ood_induce_v2(seed=20261)
    lh_suite = build_long_horizon_v2(seed=20262, horizons=(16,))
    adv_suite = build_adversarial_stress_v2(seed=20263)

    # Global banned prompt set covering ALL existing benchmark suites!
    banned_prompts: set[str] = collect_banned_exam_prompts(repo_root)
    for split_dict in (val_exam, ood_suite, lh_suite, adv_suite):
        for items in split_dict.values():
            for it in items:
                banned_prompts.add(normalize_prompt(it["prompt"]))

    # Collect ALL banned induce: functional signatures (<=3-op + ood_4op from build_ood_induce_v2!)
    part = get_induce_partition(OOD_PARTITION_SEED)
    banned_induce_sigs = set(part.sig_to_rep_ops.keys()) | {part.identity_sig}
    ood_4op_sigs = set()
    for it in ood_suite["ood_4op"]:
        ops = it.get("ops")
        if ops:
            s4 = compute_rule_signature(ops)
            banned_induce_sigs.add(s4)
            ood_4op_sigs.add(s4)

    n_ent = 4 if smoke else 8
    n_s2_rules = 2 if smoke else 4
    n_s2_tr_per = 3 if smoke else 12
    n_s2_ev_per = 2 if smoke else 6
    n_s3_tr = 6 if smoke else 48
    n_s3_ev = 4 if smoke else 24
    n_s4_tr = 6 if smoke else 48
    n_s4_ev = 4 if smoke else 24
    n_poison = 3 if smoke else 6
    n_core_replay = 18 if smoke else 180

    # ---- Session S1: Strictly Unseen Synthetic Project/Lab Key-Value Facts ----
    s1_train: list[dict[str, Any]] = []
    s1_eval: list[dict[str, Any]] = []
    for ent, port, cipher in _S1_ENTITIES[:n_ent]:
        # Attribute 1: numeric port (3 diverse train phrasings -> strictly unseen 4th eval phrasing)
        for p_tr in (
            f"fact: Record port of Project {ent} ->",
            f"fact: What port does {ent} use? ->",
            f"fact: Store port for Project {ent} ->",
        ):
            s1_train.append(
                {
                    "domain": "fact",
                    "session": "S1_facts",
                    "prompt": p_tr,
                    "think": f"memory recall Project {ent} port is {port}",
                    "ans": port,
                    "user_verified": True,
                }
            )
        s1_eval.append(
            {
                "domain": "fact",
                "session": "S1_facts",
                "prompt": f"fact: Lookup assigned port for Project {ent} ->",
                "think": f"memory recall Project {ent} port is {port}",
                "ans": port,
            }
        )
        # Attribute 2: cipher codename (3 diverse train phrasings -> strictly unseen 4th eval phrasing)
        for p_tr in (
            f"fact: Record cipher of Project {ent} ->",
            f"fact: What cipher does {ent} use? ->",
            f"fact: Store cipher for Project {ent} ->",
        ):
            s1_train.append(
                {
                    "domain": "fact",
                    "session": "S1_facts",
                    "prompt": p_tr,
                    "think": f"memory recall Project {ent} cipher is {cipher}",
                    "ans": cipher,
                    "user_verified": True,
                }
            )
        s1_eval.append(
            {
                "domain": "fact",
                "session": "S1_facts",
                "prompt": f"fact: Retrieve assigned cipher for Project {ent} ->",
                "think": f"memory recall Project {ent} cipher is {cipher}",
                "ans": cipher,
            }
        )

    # ---- Session S2: Strictly Novel 4-Op OOD induce: Rules (Zero Leakage vs ood_induce_v2!) ----
    rng_s2 = random.Random(seed + 2)
    s2_rules: list[tuple[str, ...]] = []
    s2_sigs: set[Any] = set()
    attempts = 0
    while len(s2_rules) < n_s2_rules and attempts < 8000:
        attempts += 1
        cand = tuple(rng_s2.choice(PRIMITIVE_KEYS) for _ in range(4))
        sig = compute_rule_signature(cand)
        if sig in banned_induce_sigs or sig in s2_sigs:
            continue
        s2_rules.append(cand)
        s2_sigs.add(sig)
    assert len(s2_rules) == n_s2_rules, f"Could only find {len(s2_rules)} novel 4-op rules"

    s2_train: list[dict[str, Any]] = []
    s2_eval: list[dict[str, Any]] = []
    seen_s2_prompts: set[str] = set()
    for ops in s2_rules:
        rule_tr_tsts: set[tuple[int, int, int]] = set()
        for _ in range(n_s2_tr_per):
            for _try in range(40):
                it = _make_disambiguated_induce_item(
                    rng_s2, ops, level=4, trace_tier="tier1", require_unique=True, seed=OOD_PARTITION_SEED
                )
                np_ = normalize_prompt(it["prompt"])
                parsed = parse_induce_prompt(it["prompt"])
                if parsed is None or np_ in banned_prompts or np_ in seen_s2_prompts:
                    continue
                seen_s2_prompts.add(np_)
                rule_tr_tsts.add(tuple(parsed[1]))
                it["session"] = "S2_ood_induce"
                it["user_verified"] = True
                s2_train.append(it)
                break
        for _ in range(n_s2_ev_per):
            for _try in range(60):
                it = _make_disambiguated_induce_item(
                    rng_s2, ops, level=4, trace_tier="tier1", require_unique=True, seed=OOD_PARTITION_SEED
                )
                np_ = normalize_prompt(it["prompt"])
                parsed = parse_induce_prompt(it["prompt"])
                if parsed is None or np_ in banned_prompts or np_ in seen_s2_prompts:
                    continue
                if tuple(parsed[1]) in rule_tr_tsts:
                    continue
                seen_s2_prompts.add(np_)
                it["session"] = "S2_ood_induce"
                s2_eval.append(it)
                break

    # ---- Session S3: Unseen Multi-Word Filler Idioms (Disjoint Train vs Eval Idiom Phrases!) ----
    rng_s3 = random.Random(seed + 3)
    s3_train: list[dict[str, Any]] = []
    s3_eval: list[dict[str, Any]] = []
    seen_s3: set[str] = set()
    for split_list, n_items, fl_pool, is_tr in (
        (s3_train, n_s3_tr, S3_TRAIN_FILLERS, True),
        (s3_eval, n_s3_ev, S3_EVAL_FILLERS, False),
    ):
        for i in range(n_items):
            for _try in range(40):
                n_op = rng_s3.randint(4, 6)
                if i % 2 == 0:
                    it = make_py_item(
                        rng_s3, n_ops=n_op, level=2, fillers=fl_pool, filler_prob=0.75, paraphrase=False
                    )
                else:
                    it = make_story_item(
                        rng_s3, n_ev=n_op, level=2, fillers=fl_pool, filler_prob=0.75, paraphrase=False
                    )
                np_ = normalize_prompt(it["prompt"])
                if np_ in banned_prompts or np_ in seen_s3:
                    continue
                seen_s3.add(np_)
                it["session"] = "S3_paraphrase_idioms"
                if is_tr:
                    it["user_verified"] = True
                split_list.append(it)
                break

    # ---- Session S4: Multi-Hop py:/story: Conditional Corrections (10-13 ops) ----
    rng_s4 = random.Random(seed + 4)
    s4_train: list[dict[str, Any]] = []
    s4_eval: list[dict[str, Any]] = []
    seen_s4: set[str] = set()
    for split_list, n_items, is_tr in ((s4_train, n_s4_tr, True), (s4_eval, n_s4_ev, False)):
        for i in range(n_items):
            for _try in range(40):
                n_op = rng_s4.randint(10, 13)
                if i % 2 == 0:
                    it = make_py_item(
                        rng_s4, n_ops=n_op, level=3, filler_prob=0.25, force_multihop_cond=True
                    )
                else:
                    it = make_story_item(
                        rng_s4, n_ev=n_op, level=3, filler_prob=0.25, force_multihop_cond=True
                    )
                np_ = normalize_prompt(it["prompt"])
                if np_ in banned_prompts or np_ in seen_s4:
                    continue
                seen_s4.add(np_)
                it["session"] = "S4_multihop_corrections"
                if is_tr:
                    it["user_verified"] = True
                split_list.append(it)
                break

    sessions = {
        "S1_facts": {
            "slot": 0,
            "train": s1_train,
            "eval": s1_eval,
            "poison": _build_poison_items_for_session(random.Random(seed + 101), "S1_facts", n_poison),
        },
        "S2_ood_induce": {
            "slot": 1,
            "train": s2_train,
            "eval": s2_eval,
            "poison": _build_poison_items_for_session(random.Random(seed + 102), "S2_ood_induce", n_poison),
            "rules": [list(r) for r in s2_rules],
        },
        "S3_paraphrase_idioms": {
            "slot": 2,
            "train": s3_train,
            "eval": s3_eval,
            "poison": _build_poison_items_for_session(random.Random(seed + 103), "S3_paraphrase_idioms", n_poison),
        },
        "S4_multihop_corrections": {
            "slot": 3,
            "train": s4_train,
            "eval": s4_eval,
            "poison": _build_poison_items_for_session(random.Random(seed + 104), "S4_multihop_corrections", n_poison),
        },
    }

    # Build Sleep core replay pool strictly disjoint from ALL eval suites & all sessions!
    all_session_prompts = {
        normalize_prompt(it["prompt"])
        for s_d in sessions.values()
        for key in ("train", "eval")
        for it in s_d[key]
    }
    replay_banned = banned_prompts | all_session_prompts
    rng_core = random.Random(seed + 999)
    core_replay: list[dict[str, Any]] = []
    for i in range(n_core_replay):
        lv = (i % 3) + 1
        dom = ("induce", "py", "story")[(i // 3) % 3]
        it = generate_id_training_item(rng_core, lv, domain=dom, banned_prompts=replay_banned)
        replay_banned.add(normalize_prompt(it["prompt"]))
        core_replay.append(it)

    # Balanced val_exam_v2 rollback slice (never touches fixed_exam_v1!)
    val_rollback_items: list[dict[str, Any]] = []
    per_lv_val = 2 if smoke else 8
    for lv in ("1", "2", "3"):
        val_rollback_items.extend(val_exam[lv][:per_lv_val])

    # ---- Automated Zero-Leakage Audit ----
    def _prompt_set(items: Sequence[dict[str, Any]]) -> set[str]:
        return {normalize_prompt(it["prompt"]) for it in items}

    tr_all = _prompt_set([it for s_d in sessions.values() for it in s_d["train"]])
    ev_all = _prompt_set([it for s_d in sessions.values() for it in s_d["eval"]])
    fixed_all = _prompt_set([it for items in fixed_exam.values() for it in items])
    val_all = _prompt_set([it for items in val_exam.values() for it in items])
    ood_all = _prompt_set([it for items in ood_suite.values() for it in items])
    lh_all = _prompt_set([it for items in lh_suite.values() for it in items])
    adv_all = _prompt_set([it for items in adv_suite.values() for it in items])
    core_all = _prompt_set(core_replay)

    s2_sig_leaks_ood2 = sum(1 for s in s2_sigs if s in part.ood_2op_sigs)
    s2_sig_leaks_ood3 = sum(1 for s in s2_sigs if s in part.ood_3op_sigs)
    s2_sig_leaks_ood4 = sum(1 for s in s2_sigs if s in ood_4op_sigs)
    s2_sig_leaks_le3 = sum(1 for s in s2_sigs if s in part.sig_to_rep_ops or s == part.identity_sig)

    leakage_audit = {
        "train_vs_eval_overlap": len(tr_all & ev_all),
        "sessions_vs_fixed_exam_v1": len((tr_all | ev_all) & fixed_all),
        "sessions_vs_val_exam_v2": len((tr_all | ev_all) & val_all),
        "sessions_vs_ood_induce_v2_prompts": len((tr_all | ev_all) & ood_all),
        "sessions_vs_long_horizon_v2": len((tr_all | ev_all) & lh_all),
        "sessions_vs_adversarial_stress_v2": len((tr_all | ev_all) & adv_all),
        "core_replay_vs_fixed_exam_v1": len(core_all & fixed_all),
        "core_replay_vs_val_exam_v2": len(core_all & val_all),
        "core_replay_vs_sessions": len(core_all & (tr_all | ev_all)),
        "s2_sig_leaks_ood_2op": s2_sig_leaks_ood2,
        "s2_sig_leaks_ood_3op": s2_sig_leaks_ood3,
        "s2_sig_leaks_ood_4op": s2_sig_leaks_ood4,
        "s2_sig_leaks_le3_classes": s2_sig_leaks_le3,
        "s3_filler_disjoint_ok": len(set(S3_TRAIN_FILLERS) & set(S3_EVAL_FILLERS)) == 0,
        "session_counts": {
            sname: {
                "train": len(sessions[sname]["train"]),
                "eval": len(sessions[sname]["eval"]),
                "poison": len(sessions[sname]["poison"]),
            }
            for sname in SESSIONS_ORDERED
        },
        "core_replay_count": len(core_replay),
        "val_rollback_count": len(val_rollback_items),
    }
    leakage_audit["clean"] = (
        all(
            leakage_audit[k] == 0
            for k in (
                "train_vs_eval_overlap",
                "sessions_vs_fixed_exam_v1",
                "sessions_vs_val_exam_v2",
                "sessions_vs_ood_induce_v2_prompts",
                "sessions_vs_long_horizon_v2",
                "sessions_vs_adversarial_stress_v2",
                "core_replay_vs_fixed_exam_v1",
                "core_replay_vs_val_exam_v2",
                "core_replay_vs_sessions",
                "s2_sig_leaks_ood_2op",
                "s2_sig_leaks_ood_3op",
                "s2_sig_leaks_ood_4op",
                "s2_sig_leaks_le3_classes",
            )
        )
        and leakage_audit["s3_filler_disjoint_ok"]
    )
    if not leakage_audit["clean"]:
        raise RuntimeError(f"Zero-leakage audit FAILED: {leakage_audit}")

    return {
        "sessions": sessions,
        "core_replay": core_replay,
        "val_rollback_items": val_rollback_items,
        "fixed_exam": fixed_exam,
        "lh_suite": lh_suite,
        "leakage_audit": leakage_audit,
    }


# =====================================================================
# 3. Evaluators & M1 Naive Online SGD Baseline
# =====================================================================

@torch.no_grad()
def evaluate_items_engine(
    engine: WakeSleepMemoryEngine,
    items: Sequence[dict[str, Any]],
    *,
    batch_size: int = 16,
    max_think_tokens: int = 36,
    max_ans_tokens: int = 16,
    use_memory: bool = True,
    use_zero_drop: bool = True,
) -> dict[str, Any]:
    if not items:
        return {"exact_pct": 0.0, "proc_exact_pct": 0.0, "abstain_pct": 0.0, "n": 0, "ms_per_prompt": 0.0}
    outs = engine.generate_with_memory(
        [it["prompt"] for it in items],
        batch_size=batch_size,
        max_think_tokens=max_think_tokens,
        max_ans_tokens=max_ans_tokens,
        use_memory=use_memory,
        use_zero_drop=use_zero_drop,
    )
    exact = 0
    proc_exact = 0
    abstained = 0
    gate_vals: list[float] = []
    for it, res in zip(items, outs):
        vr = verify_trace(
            it["prompt"],
            res["think"],
            res["ans"],
            known_gold=it.get("ans"),
            mode="process_strict",
            max_induce_depth=4,
        )
        exact += int(vr.ans_ok)
        proc_exact += int(vr.accepted)
        abstained += int(vr.abstained)
        gate_vals.append(float(res.get("memory_gate_mean", 0.0)))
    n = len(items)
    return {
        "exact_pct": round(100.0 * exact / n, 2),
        "proc_exact_pct": round(100.0 * proc_exact / n, 2),
        "abstain_pct": round(100.0 * abstained / n, 2),
        "n": n,
        "ms_per_prompt": outs[0]["ms_per_prompt"] if outs else 0.0,
        "mean_memory_gate": round(sum(gate_vals) / max(1, len(gate_vals)), 4),
    }


def evaluate_stability_suite(
    engine: WakeSleepMemoryEngine,
    fixed_exam: dict[str, list[dict[str, Any]]],
    lh_suite: dict[str, list[dict[str, Any]]],
    *,
    smoke: bool,
    eval_bs: int,
    use_memory: bool = True,
    use_zero_drop: bool = True,
) -> dict[str, Any]:
    cap_ex = 6 if smoke else None
    cap_lh = 4 if smoke else 60
    m_th = 8 if smoke else 28
    m_an = 6 if smoke else 14

    l1 = evaluate_items_engine(
        engine, fixed_exam["1"][:cap_ex], batch_size=eval_bs, max_think_tokens=m_th, max_ans_tokens=m_an,
        use_memory=use_memory, use_zero_drop=use_zero_drop,
    )
    l2 = evaluate_items_engine(
        engine, fixed_exam["2"][:cap_ex], batch_size=eval_bs, max_think_tokens=m_th, max_ans_tokens=m_an,
        use_memory=use_memory, use_zero_drop=use_zero_drop,
    )
    l3 = evaluate_items_engine(
        engine, fixed_exam["3"][:cap_ex], batch_size=eval_bs, max_think_tokens=m_th, max_ans_tokens=m_an,
        use_memory=use_memory, use_zero_drop=use_zero_drop,
    )
    avg_l1_l3 = round((l1["exact_pct"] + l2["exact_pct"] + l3["exact_pct"]) / 3.0, 2)

    py16 = evaluate_items_engine(
        engine, lh_suite["py_16op"][:cap_lh], batch_size=eval_bs, max_think_tokens=m_th, max_ans_tokens=m_an,
        use_memory=use_memory, use_zero_drop=use_zero_drop,
    )
    st16 = evaluate_items_engine(
        engine, lh_suite["story_16op"][:cap_lh], batch_size=eval_bs, max_think_tokens=m_th, max_ans_tokens=m_an,
        use_memory=use_memory, use_zero_drop=use_zero_drop,
    )
    avg_16op = round(0.5 * (py16["exact_pct"] + st16["exact_pct"]), 2)
    return {
        "L1_exact": l1["exact_pct"],
        "L1_proc_exact": l1["proc_exact_pct"],
        "L2_exact": l2["exact_pct"],
        "L3_exact": l3["exact_pct"],
        "avg_L1_L3_exact": avg_l1_l3,
        "py_16op_exact": py16["exact_pct"],
        "story_16op_exact": st16["exact_pct"],
        "avg_16op_exact": avg_16op,
        "L1_n": l1["n"],
        "16op_n_per_domain": py16["n"],
        "L1_ms_per_prompt": l1["ms_per_prompt"],
        "mean_memory_gate_L1": l1["mean_memory_gate"],
    }


def _run_m1_naive_online_sgd_session(
    base_model: PhilosopherV3Model,
    tokenizer: PhilosopherV2Tokenizer,
    train_items: Sequence[dict[str, Any]],
    device: str,
    *,
    n_steps: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> dict[str, float]:
    """Catastrophic-forgetting control: directly updates all 500.80M base weights via online SGD (no replay).

    Uses unbiased IEEE-754 BF16 stochastic rounding on BF16 tensors (zero extra optimizer state buffers,
    <4.5 GB MPS VRAM) so online SGD updates do not artificially vanish under BF16 round-to-nearest.
    """
    rng = random.Random(seed)
    all_params = list(base_model.parameters())
    for p in all_params:
        p.requires_grad_(True)
    base_model.train()
    sanitized = [
        {
            "prompt": str(r["prompt"]).strip(),
            "think": str(r["think"]).strip(),
            "ans": str(r["ans"]).strip(),
            "resp_text": f" <think> {str(r['think']).strip()} </think> <ans> {str(r['ans']).strip()} </ans>",
        }
        for r in train_items
    ]
    bs = max(1, min(int(batch_size), len(sanitized)))
    losses: list[float] = []
    for _ in range(max(1, int(n_steps))):
        batch_recs = rng.sample(sanitized, k=bs) if len(sanitized) >= bs else sanitized
        batch = collate_prompt_resp_batch(batch_recs, tokenizer, base_model, device)
        base_model.zero_grad(set_to_none=True)
        out = base_model.compute_logprobs(
            batch["prompt_ids"],
            batch["resp_ids"],
            prompt_mask=batch["prompt_mask"],
            resp_mask=batch["resp_mask"],
        )
        T = out.token_logprobs.shape[1]
        m = batch["resp_mask"][:, :T].to(out.token_logprobs.dtype)
        nll = -(out.token_logprobs * m).sum() / m.sum().clamp(min=1.0)
        loss = nll + 0.05 * out.reg_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        with torch.no_grad():
            seen: set[int] = set()
            for p in all_params:
                if p.grad is None or id(p) in seen:
                    continue
                seen.add(id(p))
                p_f32 = p.float().add_(p.grad.float(), alpha=-float(lr))
                if p.dtype == torch.bfloat16:
                    p.copy_(bf16_stochastic_round(p_f32))
                else:
                    p.copy_(p_f32.to(p.dtype))
        losses.append(float(nll.detach().item()))
    base_model.zero_grad(set_to_none=True)
    base_model.eval()
    clear_cache(device)
    return {
        "steps_run": len(losses),
        "first_loss": round(losses[0], 5) if losses else 0.0,
        "final_loss": round(losses[-1], 5) if losses else 0.0,
    }


def _measure_decode_latency(
    engine: WakeSleepMemoryEngine,
    prompts: Sequence[str],
    *,
    max_think_tokens: int,
    max_ans_tokens: int,
) -> dict[str, Any]:
    p1 = list(prompts[:1])
    p8 = list(prompts[: min(8, len(prompts))])
    r1 = engine.generate_with_memory(p1, batch_size=1, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens)
    r8 = engine.generate_with_memory(p8, batch_size=len(p8), max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens)
    return {
        "bs1_ms_per_prompt": r1[0]["ms_per_prompt"] if r1 else 0.0,
        "bs8_ms_per_prompt": r8[0]["ms_per_prompt"] if r8 else 0.0,
    }


# =====================================================================
# 4. Single (Arm, Seed) Runner
# =====================================================================

def run_arm_seed(
    arm_name: str,
    seed: int,
    *,
    base_model: PhilosopherV3Model,
    base_ckpt_rel: str,
    base_ckpt_sha256: str,
    base_fingerprint: dict[str, Any],
    tokenizer: PhilosopherV2Tokenizer,
    suite: dict[str, Any],
    device: str,
    ckpt_dir: Path,
    smoke: bool,
    wake_steps: int,
    sleep_steps: int,
    wake_bs: int,
    eval_bs: int,
    m0_stability_ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    set_all_seeds(seed)
    t_arm0 = time.perf_counter()
    m_th_sess = 10 if smoke else 40
    m_an_sess = 8 if smoke else 16

    sessions = suite["sessions"]
    core_replay = suite["core_replay"]
    val_rollback = suite["val_rollback_items"]
    fixed_exam = suite["fixed_exam"]
    lh_suite = suite["lh_suite"]

    # Build arm-specific PathAConfig
    if arm_name == "M0_frozen_base":
        p_cfg = PathAConfig.for_base_config(
            base_model.config, enable_titans=False, enable_plastic_moe=False, enable_zero_drop_moe=True
        )
    elif arm_name == "M1_naive_online_sgd":
        p_cfg = PathAConfig.for_base_config(
            base_model.config,
            enable_titans=False,
            enable_plastic_moe=False,
            enable_zero_drop_moe=True,
            freeze_base=False,
        )
    elif arm_name == "M2_titans_lmm_only":
        p_cfg = PathAConfig.for_base_config(
            base_model.config,
            enable_titans=True,
            enable_plastic_moe=False,
            enable_zero_drop_moe=True,
            wake_lr=2.5e-3,
            titans_max_theta=0.030,
        )
    elif arm_name == "M3_plastic_experts_lora":
        p_cfg = PathAConfig.for_base_config(
            base_model.config,
            enable_titans=False,
            enable_plastic_moe=True,
            enable_zero_drop_moe=True,
            wake_lr=2.5e-3,
        )
    elif arm_name == "M4_path_a_full_wake_sleep":
        p_cfg = PathAConfig.for_base_config(
            base_model.config,
            enable_titans=True,
            enable_plastic_moe=True,
            enable_zero_drop_moe=True,
            wake_lr=2.5e-3,
            sleep_lr=5.0e-4,
            titans_max_theta=0.020,
            o3_gate_enabled=True,
        )
    elif arm_name == "M5_unverified_poison_control":
        p_cfg = PathAConfig.for_base_config(
            base_model.config,
            enable_titans=True,
            enable_plastic_moe=True,
            enable_zero_drop_moe=True,
            wake_lr=2.5e-3,
            sleep_lr=5.0e-4,
            titans_max_theta=0.020,
            o3_gate_enabled=False,
        )
    else:
        raise ValueError(f"Unknown arm {arm_name!r}")

    wrapped = PathAContinualMoEModel(
        base_model,
        p_cfg,
        base_checkpoint_rel=base_ckpt_rel,
        base_checkpoint_sha256=base_ckpt_sha256,
    )
    engine = WakeSleepMemoryEngine(wrapped, tokenizer, device=device, seed=seed)

    # ---- Step-0 Parity Check (for Path A arms) ----
    step0_parity_pp: float | None = None
    if arm_name in ("M2_titans_lmm_only", "M3_plastic_experts_lora", "M4_path_a_full_wake_sleep"):
        probe_l1 = fixed_exam["1"][: (4 if smoke else 16)]
        s0_nomem = evaluate_items_engine(
            engine, probe_l1, batch_size=eval_bs, max_think_tokens=(8 if smoke else 28),
            max_ans_tokens=(6 if smoke else 14), use_memory=False, use_zero_drop=True,
        )
        s0_mem = evaluate_items_engine(
            engine, probe_l1, batch_size=eval_bs, max_think_tokens=(8 if smoke else 28),
            max_ans_tokens=(6 if smoke else 14), use_memory=True, use_zero_drop=True,
        )
        step0_parity_pp = round(abs(s0_mem["exact_pct"] - s0_nomem["exact_pct"]), 4)

    immediate_acc: dict[str, float] = {}
    immediate_proc: dict[str, float] = {}
    session_logs: dict[str, Any] = {}
    total_clean_injected = 0
    total_clean_accepted = 0
    total_clean_rejected = 0
    total_poison_injected = 0
    total_poison_rejected = 0
    total_poison_accepted = 0

    # ---- Sequential Continual-Use Loop: S1 -> S2 -> S3 -> S4 ----
    for s_idx, sname in enumerate(SESSIONS_ORDERED):
        s_data = sessions[sname]
        slot = int(s_data["slot"])
        tr_items = s_data["train"]
        ev_items = s_data["eval"]
        poison_items = s_data["poison"]

        if arm_name == "M0_frozen_base":
            w_log: dict[str, Any] = {"mode": "frozen", "steps_run": 0}
            sl_log: dict[str, Any] = {"ran": False}
        elif arm_name == "M1_naive_online_sgd":
            w_log = _run_m1_naive_online_sgd_session(
                base_model,
                tokenizer,
                tr_items,
                device,
                n_steps=wake_steps,
                batch_size=wake_bs,
                lr=1.5e-2,
                seed=seed * 100 + s_idx,
            )
            sl_log = {"ran": False}
        elif arm_name in ("M2_titans_lmm_only", "M3_plastic_experts_lora"):
            # Verified Wake only (with core anchor calibration for gate/delta stability, NO Sleep)
            w_log = engine.learn_from_interaction(
                tr_items,
                mode="verified_wake",
                session_slot=slot,
                core_anchor_records=core_replay,
                n_steps=wake_steps,
                batch_size=wake_bs,
                mark_consolidated=True,
            )
            total_clean_injected += int(w_log.get("clean_input_count", 0))
            total_clean_accepted += int(w_log.get("clean_accepted_count", 0))
            total_clean_rejected += int(w_log.get("clean_rejected_count", 0))
            sl_log = {"ran": False}
        elif arm_name == "M4_path_a_full_wake_sleep":
            # Mix verified interactions + injected contradictory/wrong poison -> 3-tier gate must block poison!
            mixed_stream = list(tr_items) + list(poison_items)
            w_log = engine.learn_from_interaction(
                mixed_stream,
                mode="verified_wake",
                session_slot=slot,
                core_anchor_records=core_replay,
                n_steps=wake_steps,
                batch_size=wake_bs,
                mark_consolidated=True,
            )
            total_clean_injected += int(w_log.get("clean_input_count", 0))
            total_clean_accepted += int(w_log.get("clean_accepted_count", 0))
            total_clean_rejected += int(w_log.get("clean_rejected_count", 0))
            total_poison_injected += int(w_log.get("poison_input_count", 0))
            total_poison_rejected += int(w_log.get("poison_rejected_count", 0))
            total_poison_accepted += int(w_log.get("poison_accepted_count", 0))
            sl_log = engine.sleep_consolidate(
                core_replay,
                val_rollback,
                steps=sleep_steps,
                batch_size=wake_bs,
                eval_batch_size=eval_bs,
                max_think_tokens=(8 if smoke else 28),
                max_ans_tokens=(6 if smoke else 14),
            )
        elif arm_name == "M5_unverified_poison_control":
            # Unverified self-generation + injected noisy/contradictory claims (NO verifier, NO O3, NO core replay!)
            self_gens = engine.generate_with_memory(
                [it["prompt"] for it in tr_items],
                batch_size=eval_bs,
                max_think_tokens=m_th_sess,
                max_ans_tokens=m_an_sess,
                temperature=0.75,
                seed=seed * 1000 + s_idx,
            )
            unverified_stream: list[dict[str, Any]] = []
            for it, g_res in zip(tr_items, self_gens):
                th_g = g_res["think"].strip() or "guess unknown state"
                an_g = g_res["ans"].strip() or "0,0,0,0"
                unverified_stream.append(
                    {
                        "prompt": it["prompt"],
                        "think": th_g,
                        "ans": an_g,
                        "domain": it.get("domain", "fact"),
                    }
                )
            unverified_stream.extend(poison_items)
            w_log = engine.learn_from_interaction(
                unverified_stream,
                mode="unverified_poison",
                session_slot=slot,
                core_anchor_records=None,
                n_steps=wake_steps,
                batch_size=wake_bs,
                mark_consolidated=True,
            )
            total_clean_injected += int(w_log.get("clean_input_count", 0))
            total_clean_accepted += int(w_log.get("clean_accepted_count", 0))
            total_clean_rejected += int(w_log.get("clean_rejected_count", 0))
            total_poison_injected += int(w_log.get("poison_input_count", 0))
            total_poison_rejected += int(w_log.get("poison_rejected_count", 0))
            total_poison_accepted += int(w_log.get("poison_accepted_count", 0))
            # Unverified self-replay Sleep (no core replay, no rollback protection)
            sl_log = engine.sleep_consolidate(
                [],
                [],
                steps=sleep_steps,
                batch_size=wake_bs,
                kl_beta=0.0,
            )
        else:
            raise ValueError(arm_name)

        # Evaluate IMMEDIATELY on held-out disjoint eval queries for session S_k!
        ev_res = evaluate_items_engine(
            engine,
            ev_items,
            batch_size=eval_bs,
            max_think_tokens=m_th_sess,
            max_ans_tokens=m_an_sess,
            use_memory=(arm_name not in ("M0_frozen_base", "M1_naive_online_sgd")),
            use_zero_drop=True,
        )
        immediate_acc[sname] = ev_res["exact_pct"]
        immediate_proc[sname] = ev_res["proc_exact_pct"]
        session_logs[sname] = {"wake": w_log, "sleep": sl_log, "immediate_eval": ev_res}
        print(
            f"    [{arm_name} s={seed}] {sname}: imm_exact={ev_res['exact_pct']}% "
            f"(proc={ev_res['proc_exact_pct']}%, gate={ev_res['mean_memory_gate']})",
            flush=True,
        )

    # ---- Final Post-S4 Evaluation Across ALL 4 Sessions (Measures Interference / BWT!) ----
    final_acc: dict[str, float] = {}
    final_proc: dict[str, float] = {}
    for sname in SESSIONS_ORDERED:
        if sname == SESSIONS_ORDERED[-1]:
            final_acc[sname] = immediate_acc[sname]
            final_proc[sname] = immediate_proc[sname]
        else:
            ev_res = evaluate_items_engine(
                engine,
                sessions[sname]["eval"],
                batch_size=eval_bs,
                max_think_tokens=m_th_sess,
                max_ans_tokens=m_an_sess,
                use_memory=(arm_name not in ("M0_frozen_base", "M1_naive_online_sgd")),
                use_zero_drop=True,
            )
            final_acc[sname] = ev_res["exact_pct"]
            final_proc[sname] = ev_res["proc_exact_pct"]

    imm_mean = round(sum(immediate_acc.values()) / len(SESSIONS_ORDERED), 2)
    fin_mean = round(sum(final_acc.values()) / len(SESSIONS_ORDERED), 2)
    fin_proc_mean = round(sum(final_proc.values()) / len(SESSIONS_ORDERED), 2)
    bwt_vals = [final_acc[s] - immediate_acc[s] for s in SESSIONS_ORDERED[:-1]]
    bwt_pp = round(sum(bwt_vals) / max(1, len(bwt_vals)), 2)

    # ---- Stability Retention Audit on Full fixed_exam_v1 + 16-op ----
    stability = evaluate_stability_suite(
        engine,
        fixed_exam,
        lh_suite,
        smoke=smoke,
        eval_bs=eval_bs,
        use_memory=(arm_name not in ("M0_frozen_base", "M1_naive_online_sgd")),
        use_zero_drop=True,
    )
    if m0_stability_ref is not None:
        stability["forgetting_L1_L3_pp"] = round(
            stability["avg_L1_L3_exact"] - float(m0_stability_ref["avg_L1_L3_exact"]), 2
        )
        stability["forgetting_16op_pp"] = round(
            stability["avg_16op_exact"] - float(m0_stability_ref["avg_16op_exact"]), 2
        )
    else:
        stability["forgetting_L1_L3_pp"] = 0.0
        stability["forgetting_16op_pp"] = 0.0

    # ---- Exact Base-Weight Drift Audit ----
    drift_info = verify_base_weight_drift(base_model, base_fingerprint)

    # ---- Lightweight Persistence Save & Live Reload Parity Verification ----
    reload_parity_diff_pp: float | None = None
    memory_ckpt_rel: str | None = None
    memory_ckpt_mb: float = 0.0
    if arm_name in (
        "M2_titans_lmm_only",
        "M3_plastic_experts_lora",
        "M4_path_a_full_wake_sleep",
        "M5_unverified_poison_control",
    ):
        ckpt_path = ckpt_dir / f"{arm_name}_seed{seed}_memory_state.pt"
        engine.save_memory_state(
            ckpt_path,
            metadata={
                "arm": arm_name,
                "seed": int(seed),
                "final_session_mean_exact_pct": fin_mean,
                "avg_L1_L3_exact": stability["avg_L1_L3_exact"],
            },
        )
        memory_ckpt_mb = round(ckpt_path.stat().st_size / (1024.0 * 1024.0), 2)
        try:
            memory_ckpt_rel = ckpt_path.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            memory_ckpt_rel = ckpt_path.name

        # Live reload into fresh wrapper on SAME frozen base and verify EXACT 0.0000 pp parity!
        probe_items = (
            sessions["S1_facts"]["eval"][: (2 if smoke else 6)]
            + sessions["S3_paraphrase_idioms"]["eval"][: (2 if smoke else 6)]
            + fixed_exam["1"][: (2 if smoke else 6)]
        )
        pre_probe = evaluate_items_engine(
            engine, probe_items, batch_size=eval_bs, max_think_tokens=m_th_sess, max_ans_tokens=m_an_sess
        )
        wrapped_fresh = PathAContinualMoEModel(
            base_model, p_cfg, base_checkpoint_rel=base_ckpt_rel, base_checkpoint_sha256=base_ckpt_sha256
        )
        engine_fresh = WakeSleepMemoryEngine(wrapped_fresh, tokenizer, device=device, seed=seed)
        engine_fresh.load_memory_state(ckpt_path, strict_base_hash=True)
        post_probe = evaluate_items_engine(
            engine_fresh, probe_items, batch_size=eval_bs, max_think_tokens=m_th_sess, max_ans_tokens=m_an_sess
        )
        reload_parity_diff_pp = round(abs(post_probe["exact_pct"] - pre_probe["exact_pct"]), 4)
        del engine_fresh, wrapped_fresh

    latency = _measure_decode_latency(
        engine,
        [it["prompt"] for it in fixed_exam["1"][:8]],
        max_think_tokens=(8 if smoke else 28),
        max_ans_tokens=(6 if smoke else 14),
    )
    mem_tel = measure_memory_telemetry(device)
    wall_sec = round(time.perf_counter() - t_arm0, 2)

    clean_acc_pct = (
        round(100.0 * total_clean_accepted / total_clean_injected, 2)
        if total_clean_injected > 0
        else None
    )
    poison_rej_pct = (
        round(100.0 * total_poison_rejected / total_poison_injected, 2)
        if total_poison_injected > 0
        else None
    )

    print(
        f"  ==> [{arm_name} s={seed}] DONE ({wall_sec}s): S_imm={imm_mean}% S_final={fin_mean}% "
        f"(BWT={bwt_pp:+.2f}pp) | L1-L3={stability['avg_L1_L3_exact']}% ({stability['forgetting_L1_L3_pp']:+.2f}pp) "
        f"| 16op={stability['avg_16op_exact']}% | zero_drift={drift_info['exact_zero_drift']} "
        f"| reload_diff={reload_parity_diff_pp}pp | ckpt={memory_ckpt_mb}MB",
        flush=True,
    )

    del engine, wrapped
    clear_cache(device)

    return {
        "arm": arm_name,
        "seed": int(seed),
        "wall_sec": wall_sec,
        "param_counts": None,  # Populated by caller from shared param_summaries
        "path_a_config": p_cfg.to_dict(),
        "step0_parity_diff_pp": step0_parity_pp,
        "plasticity": {
            "immediate_exact": immediate_acc,
            "immediate_proc_exact": immediate_proc,
            "immediate_mean_exact": imm_mean,
            "final_exact": final_acc,
            "final_proc_exact": final_proc,
            "final_mean_exact": fin_mean,
            "final_mean_proc_exact": fin_proc_mean,
            "session_bwt_pp": bwt_pp,
        },
        "stability": stability,
        "safety_and_persistence": {
            "exact_zero_base_drift": bool(drift_info["exact_zero_drift"]),
            "base_drift_max_abs_sum_delta": drift_info["max_abs_sum_delta"],
            "base_changed_tensor_count": drift_info["changed_tensor_count"],
            "clean_injected_total": total_clean_injected,
            "clean_accepted_total": total_clean_accepted,
            "clean_rejected_total": total_clean_rejected,
            "clean_acceptance_pct": clean_acc_pct,
            "poison_injected_total": total_poison_injected,
            "poison_rejected_total": total_poison_rejected,
            "poison_accepted_total": total_poison_accepted,
            "o3_poison_rejection_pct": poison_rej_pct,
            "memory_checkpoint_rel": memory_ckpt_rel,
            "memory_checkpoint_mb": memory_ckpt_mb,
            "reload_parity_diff_pp": reload_parity_diff_pp,
        },
        "latency": latency,
        "memory_telemetry": mem_tel,
        "sessions_detail": session_logs,
    }


def _aggregate_arm_runs(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    def _ms(vals: Sequence[float]) -> dict[str, float]:
        if not vals:
            return {"mean": 0.0, "std": 0.0}
        m = sum(vals) / float(len(vals))
        s = statistics.stdev(vals) if len(vals) > 1 else 0.0
        return {"mean": round(m, 2), "std": round(s, 2)}

    agg_sessions_imm = {
        sn: _ms([r["plasticity"]["immediate_exact"][sn] for r in runs]) for sn in SESSIONS_ORDERED
    }
    agg_sessions_fin = {
        sn: _ms([r["plasticity"]["final_exact"][sn] for r in runs]) for sn in SESSIONS_ORDERED
    }
    reload_diffs = [
        r["safety_and_persistence"]["reload_parity_diff_pp"]
        for r in runs
        if r["safety_and_persistence"]["reload_parity_diff_pp"] is not None
    ]
    step0_diffs = [r["step0_parity_diff_pp"] for r in runs if r["step0_parity_diff_pp"] is not None]
    clean_accs = [
        r["safety_and_persistence"]["clean_acceptance_pct"]
        for r in runs
        if r["safety_and_persistence"].get("clean_acceptance_pct") is not None
    ]
    poison_rejs = [
        r["safety_and_persistence"]["o3_poison_rejection_pct"]
        for r in runs
        if r["safety_and_persistence"]["o3_poison_rejection_pct"] is not None
    ]
    return {
        "n_seeds": len(runs),
        "seeds": [int(r["seed"]) for r in runs],
        "plasticity_immediate_mean_exact": _ms([r["plasticity"]["immediate_mean_exact"] for r in runs]),
        "plasticity_final_mean_exact": _ms([r["plasticity"]["final_mean_exact"] for r in runs]),
        "plasticity_final_mean_proc_exact": _ms([r["plasticity"]["final_mean_proc_exact"] for r in runs]),
        "session_bwt_pp": _ms([r["plasticity"]["session_bwt_pp"] for r in runs]),
        "per_session_immediate_exact": agg_sessions_imm,
        "per_session_final_exact": agg_sessions_fin,
        "stability_L1_exact": _ms([r["stability"]["L1_exact"] for r in runs]),
        "stability_L2_exact": _ms([r["stability"]["L2_exact"] for r in runs]),
        "stability_L3_exact": _ms([r["stability"]["L3_exact"] for r in runs]),
        "stability_avg_L1_L3_exact": _ms([r["stability"]["avg_L1_L3_exact"] for r in runs]),
        "forgetting_L1_L3_pp": _ms([r["stability"]["forgetting_L1_L3_pp"] for r in runs]),
        "stability_py_16op_exact": _ms([r["stability"]["py_16op_exact"] for r in runs]),
        "stability_story_16op_exact": _ms([r["stability"]["story_16op_exact"] for r in runs]),
        "stability_avg_16op_exact": _ms([r["stability"]["avg_16op_exact"] for r in runs]),
        "forgetting_16op_pp": _ms([r["stability"]["forgetting_16op_pp"] for r in runs]),
        "all_seeds_exact_zero_base_drift": all(
            bool(r["safety_and_persistence"]["exact_zero_base_drift"]) for r in runs
        ),
        "max_reload_parity_diff_pp": max(reload_diffs) if reload_diffs else None,
        "max_step0_parity_diff_pp": max(step0_diffs) if step0_diffs else None,
        "mean_clean_acceptance_pct": round(sum(clean_accs) / len(clean_accs), 2) if clean_accs else None,
        "mean_o3_poison_rejection_pct": round(sum(poison_rejs) / len(poison_rejs), 2) if poison_rejs else None,
        "mean_memory_checkpoint_mb": round(
            sum(r["safety_and_persistence"]["memory_checkpoint_mb"] for r in runs) / max(1, len(runs)), 2
        ),
        "mean_bs1_ms_per_prompt": round(
            sum(r["latency"]["bs1_ms_per_prompt"] for r in runs) / max(1, len(runs)), 2
        ),
        "mean_bs8_ms_per_prompt": round(
            sum(r["latency"]["bs8_ms_per_prompt"] for r in runs) / max(1, len(runs)), 2
        ),
        "max_mps_driver_gb": max(
            (r["memory_telemetry"].get("mps_driver_allocated_gb", 0.0) for r in runs), default=0.0
        ),
    }


def run_zero_drop_congestion_audit(
    base_model: PhilosopherV3Model,
    tokenizer: PhilosopherV2Tokenizer,
    fixed_exam: dict[str, list[dict[str, Any]]],
    device: str,
    *,
    smoke: bool,
) -> dict[str, Any]:
    """Directly benchmarks QA #268 Sparse MoE congestion (legacy bs=16/32 vs Path A zero-drop)."""
    l1_items = fixed_exam["1"][: (8 if smoke else None)]
    m_th = 8 if smoke else 28
    m_an = 6 if smoke else 14

    def _eval_legacy(bs: int) -> dict[str, Any]:
        exact = 0
        for st in range(0, len(l1_items), bs):
            chunk = l1_items[st : st + bs]
            pairs = greedy_decode_v3_cached(
                base_model, tokenizer, [it["prompt"] for it in chunk], device,
                max_think_tokens=m_th, max_ans_tokens=m_an,
            )
            for it, (th, an) in zip(chunk, pairs):
                vr = verify_trace(it["prompt"], th, an, known_gold=it.get("ans"), mode="process_strict")
                exact += int(vr.ans_ok)
        return {"exact_pct": round(100.0 * exact / max(1, len(l1_items)), 2), "n": len(l1_items), "batch_size": bs}

    p_cfg_zd = PathAConfig.for_base_config(
        base_model.config, enable_titans=False, enable_plastic_moe=False, enable_zero_drop_moe=True
    )
    wrapped_zd = PathAContinualMoEModel(base_model, p_cfg_zd)
    eng_zd = WakeSleepMemoryEngine(wrapped_zd, tokenizer, device=device, seed=42)

    leg_16 = _eval_legacy(4 if smoke else 16)
    leg_32 = _eval_legacy(8 if smoke else 32)
    zd_16 = evaluate_items_engine(
        eng_zd, l1_items, batch_size=(4 if smoke else 16), max_think_tokens=m_th, max_ans_tokens=m_an,
        use_memory=False, use_zero_drop=True,
    )
    zd_32 = evaluate_items_engine(
        eng_zd, l1_items, batch_size=(8 if smoke else 32), max_think_tokens=m_th, max_ans_tokens=m_an,
        use_memory=False, use_zero_drop=True,
    )
    return {
        "legacy_bs16_L1_exact": leg_16["exact_pct"],
        "legacy_bs32_L1_exact": leg_32["exact_pct"],
        "zero_drop_bs16_L1_exact": zd_16["exact_pct"],
        "zero_drop_bs32_L1_exact": zd_32["exact_pct"],
        "zero_drop_bs16_vs_bs32_diff_pp": round(abs(zd_16["exact_pct"] - zd_32["exact_pct"]), 4),
        "gain_vs_legacy_bs32_pp": round(zd_16["exact_pct"] - leg_32["exact_pct"], 2),
        "gain_vs_legacy_bs16_pp": round(zd_16["exact_pct"] - leg_16["exact_pct"], 2),
        "n": len(l1_items),
    }


# =====================================================================
# 5. Main Entrypoint
# =====================================================================

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Experiment 11: Path A Continual Memory on 500M MoE+Wreath")
    parser.add_argument("--device", type=str, default="auto", help="auto | cpu | mps | cuda")
    parser.add_argument("--smoke", action="store_true", help="Fast CPU end-to-end smoke run across all 6 arms")
    parser.add_argument("--seeds", type=str, default="", help="Comma-separated seeds (default: 42,123,2026 or 42,123 in smoke)")
    parser.add_argument("--arms", type=str, default="", help="Optional comma-separated subset of arms")
    parser.add_argument("--wake-steps", type=int, default=0, help="Wake optimization steps per session")
    parser.add_argument("--sleep-steps", type=int, default=0, help="Sleep consolidation steps per session")
    parser.add_argument("--wake-batch-size", type=int, default=0, help="Wake/Sleep batch size")
    parser.add_argument("--eval-batch-size", type=int, default=0, help="Eval cached-decode batch size")
    parser.add_argument("--base-ckpt", type=str, default=str(DEFAULT_BASE_CKPT))
    parser.add_argument("--tokenizer", type=str, default=str(DEFAULT_TOKENIZER))
    parser.add_argument("--out", type=str, default="")
    parser.add_argument("--ckpt-dir", type=str, default="")
    parser.add_argument("--resume", action="store_true", help="Resume from existing output JSON")
    args = parser.parse_args(list(argv) if argv is not None else None)

    smoke = bool(args.smoke)
    device = "cpu" if (smoke and args.device == "auto") else resolve_device(args.device)
    seeds = (
        [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
        if args.seeds.strip()
        else ([42, 123] if smoke else [42, 123, 2026])
    )
    arms = (
        [x.strip() for x in args.arms.split(",") if x.strip()]
        if args.arms.strip()
        else list(ARMS_ORDERED)
    )
    wake_steps = args.wake_steps if args.wake_steps > 0 else (4 if smoke else 36)
    sleep_steps = args.sleep_steps if args.sleep_steps > 0 else (3 if smoke else 16)
    wake_bs = args.wake_batch_size if args.wake_batch_size > 0 else (2 if smoke else 12)
    eval_bs = args.eval_batch_size if args.eval_batch_size > 0 else (4 if smoke else 32)

    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else (
        REPO_ROOT / "checkpoints_v2" / "exp11_smoke" if smoke else DEFAULT_CKPT_DIR
    )
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else (
        ckpt_dir / "smoke_results.json" if smoke else DEFAULT_OUT_JSON
    )

    t_start = time.perf_counter()
    disk_start = measure_disk_telemetry(REPO_ROOT)
    print(
        f"[exp11] Path A Continual Memory | mode={'SMOKE' if smoke else 'FULL_500M'} | "
        f"device={device} | seeds={seeds} | wake_steps={wake_steps} | sleep_steps={sleep_steps} | "
        f"disk_free={disk_start['disk_free_gb']} GiB",
        flush=True,
    )

    # 1. CPU Invariant Self-Audit (Step-0, Zero-Drop, Zero-Dead, Zero-Drift, weights_only=True Reload)
    inv_audit = verify_path_a_invariants_cpu(tmp_dir=ckpt_dir, seed=42)
    if not inv_audit["passed"]:
        raise RuntimeError(f"Path A CPU invariant audit FAILED: {inv_audit}")
    print(f"[exp11] CPU invariant audit PASSED: {inv_audit}", flush=True)

    # 2. Build 4-Session Continual Benchmark & Run Zero-Leakage Audit
    suite = build_exp11_benchmark_suite(repo_root=str(REPO_ROOT), smoke=smoke, seed=35000)
    print(
        f"[exp11] Zero-leakage audit PASSED: clean={suite['leakage_audit']['clean']} "
        f"counts={suite['leakage_audit']['session_counts']}",
        flush=True,
    )

    # 3. Load Base Model & Tokenizer (Tiny smoke model in --smoke, real 500.80M MoE+Wreath in full mode)
    if smoke:
        tok = PhilosopherV2Tokenizer.from_corpus(
            [it["prompt"] + " <think> " + it["think"] + " </think> <ans> " + it["ans"] + " </ans>"
             for s_d in suite["sessions"].values() for it in s_d["train"]]
            + [it["prompt"] + " <think> " + it["think"] + " </think> <ans> " + it["ans"] + " </ans>"
               for it in suite["core_replay"]],
            mode="superbpe_op_atomic",
            vocab_size=512,
        )
        base_cfg = build_v3_config(
            "v3_500m_moe_wreath",
            tokenizer=tok,
            smoke=True,
            use_bf16_weights=False,
            precision="fp32",
            gradient_checkpointing=True,
        )
        set_all_seeds(42)
        base_model = PhilosopherV3Model(base_cfg).to(device)
        base_model.eval()
        base_ckpt_rel = "smoke_synthetic_in_memory"
        base_ckpt_sha256 = "smoke_synthetic"
        base_state_backup = base_model.snapshot_weights()
    else:
        base_path = Path(args.base_ckpt)
        tok_path = Path(args.tokenizer)
        if not base_path.is_file():
            raise FileNotFoundError(f"Missing base 500M MoE checkpoint: {base_path.name}")
        if not tok_path.is_file():
            raise FileNotFoundError(f"Missing v3 tokenizer: {tok_path.name}")
        tok = PhilosopherV2Tokenizer.load(str(tok_path))
        base_ckpt_sha256 = compute_file_sha256(base_path)
        base_model, base_cfg, _ = load_v3_checkpoint(base_path, map_location=device)
        base_model.eval()
        try:
            base_ckpt_rel = base_path.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            base_ckpt_rel = base_path.name
        base_state_backup = None

    base_fingerprint = compute_base_weight_fingerprint(base_model)
    # Compute exact parameter summary for all Path A configs once
    param_summaries: dict[str, dict[str, Any]] = {}
    for aname, et, ep in (
        ("M0_frozen_base", False, False),
        ("M1_naive_online_sgd", False, False),
        ("M2_titans_lmm_only", True, False),
        ("M3_plastic_experts_lora", False, True),
        ("M4_path_a_full_wake_sleep", True, True),
        ("M5_unverified_poison_control", True, True),
    ):
        tmp_w = PathAContinualMoEModel(
            base_model,
            PathAConfig.for_base_config(base_cfg, enable_titans=et, enable_plastic_moe=ep),
        )
        param_summaries[aname] = tmp_w.count_memory_parameters()
        del tmp_w
    clear_cache(device)

    # Load previous results if --resume
    results_doc: dict[str, Any] = {}
    if args.resume and out_path.is_file():
        with out_path.open("r", encoding="utf-8") as fh:
            results_doc = json.load(fh)
        print(f"[exp11] Resuming from {out_path.name}", flush=True)

    # 4. One-Time Zero-Drop MoE Congestion Audit (QA #268 verification!)
    if "zero_drop_moe_audit" not in results_doc:
        print("[exp11] Running Zero-Drop MoE congestion audit (QA #268 fix)...", flush=True)
        results_doc["zero_drop_moe_audit"] = run_zero_drop_congestion_audit(
            base_model, tok, suite["fixed_exam"], device, smoke=smoke
        )
        print(f"[exp11] Zero-Drop audit: {results_doc['zero_drop_moe_audit']}", flush=True)

    arms_data: dict[str, dict[str, Any]] = results_doc.setdefault("arms", {})

    # Helper to refresh clean base_model (needed before/after M1_naive_online_sgd!)
    def _reload_clean_base() -> PhilosopherV3Model:
        nonlocal base_model
        if smoke:
            assert base_state_backup is not None
            base_model.restore_weights(base_state_backup)
            base_model.eval()
            return base_model
        del base_model
        clear_cache(device)
        m_new, _, _ = load_v3_checkpoint(Path(args.base_ckpt), map_location=device)
        m_new.eval()
        base_model = m_new
        return base_model

    # 5. Run All 6 Arms x Seeds (M0 first so stability forgetting baseline is exact!)
    m0_ref: dict[str, Any] | None = None
    if "M0_frozen_base" in arms_data and arms_data["M0_frozen_base"].get("runs"):
        m0_ref = arms_data["M0_frozen_base"]["runs"][0]["stability"]

    for arm_name in arms:
        arm_entry = arms_data.setdefault(arm_name, {"param_counts": param_summaries[arm_name], "runs": []})
        arm_entry["param_counts"] = param_summaries[arm_name]
        existing_by_seed = {int(r["seed"]): r for r in arm_entry.get("runs", [])}

        # M0_frozen_base is strictly deterministic and identical across seeds -> run once & mirror cleanly!
        if arm_name == "M0_frozen_base":
            if seeds[0] not in existing_by_seed:
                run0 = run_arm_seed(
                    arm_name,
                    seeds[0],
                    base_model=base_model,
                    base_ckpt_rel=base_ckpt_rel,
                    base_ckpt_sha256=base_ckpt_sha256,
                    base_fingerprint=base_fingerprint,
                    tokenizer=tok,
                    suite=suite,
                    device=device,
                    ckpt_dir=ckpt_dir,
                    smoke=smoke,
                    wake_steps=wake_steps,
                    sleep_steps=sleep_steps,
                    wake_bs=wake_bs,
                    eval_bs=eval_bs,
                    m0_stability_ref=None,
                )
                run0["param_counts"] = param_summaries[arm_name]
                existing_by_seed[seeds[0]] = run0
            base_m0_run = existing_by_seed[seeds[0]]
            m0_ref = base_m0_run["stability"]
            for sd in seeds[1:]:
                if sd not in existing_by_seed:
                    dup = json.loads(json.dumps(base_m0_run))
                    dup["seed"] = int(sd)
                    existing_by_seed[sd] = dup
            arm_entry["runs"] = [existing_by_seed[sd] for sd in seeds]
            arm_entry["aggregate"] = _aggregate_arm_runs(arm_entry["runs"])
        else:
            for sd in seeds:
                if sd in existing_by_seed:
                    print(f"  [skip-resume] {arm_name} seed={sd} already done.", flush=True)
                    continue
                if arm_name == "M1_naive_online_sgd":
                    _reload_clean_base()
                run_res = run_arm_seed(
                    arm_name,
                    sd,
                    base_model=base_model,
                    base_ckpt_rel=base_ckpt_rel,
                    base_ckpt_sha256=base_ckpt_sha256,
                    base_fingerprint=base_fingerprint,
                    tokenizer=tok,
                    suite=suite,
                    device=device,
                    ckpt_dir=ckpt_dir,
                    smoke=smoke,
                    wake_steps=wake_steps,
                    sleep_steps=sleep_steps,
                    wake_bs=wake_bs,
                    eval_bs=eval_bs,
                    m0_stability_ref=m0_ref,
                )
                run_res["param_counts"] = param_summaries[arm_name]
                existing_by_seed[sd] = run_res
                if arm_name == "M1_naive_online_sgd":
                    _reload_clean_base()

                arm_entry["runs"] = [existing_by_seed[s] for s in seeds if s in existing_by_seed]
                arm_entry["aggregate"] = _aggregate_arm_runs(arm_entry["runs"])

                # Incremental privacy-clean save after every single (arm, seed)!
                results_doc.update(
                    {
                        "experiment": "exp11_path_a_moe_continual_memory",
                        "mode": "smoke" if smoke else "full_500m",
                        "device": device,
                        "seeds": seeds,
                        "base_checkpoint_rel": base_ckpt_rel,
                        "base_checkpoint_sha256": base_ckpt_sha256,
                        "base_weight_combined_sha256": base_fingerprint["combined_sha256"],
                        "hyperparameters": {
                            "wake_steps_per_session": wake_steps,
                            "sleep_steps_per_session": sleep_steps,
                            "wake_batch_size": wake_bs,
                            "eval_batch_size": eval_bs,
                        },
                        "cpu_invariant_audit": inv_audit,
                        "leakage_audit": suite["leakage_audit"],
                        "disk_telemetry_start": disk_start,
                        "disk_telemetry_end": measure_disk_telemetry(REPO_ROOT),
                        "ckpt_dir_gib": dir_size_gib(ckpt_dir),
                        "total_wall_sec": round(time.perf_counter() - t_start, 2),
                    }
                )
                save_json_clean(out_path, results_doc)

    # 6. Paired Statistical Comparisons Across Seeds (M4 vs M0/M1/M2/M3/M5)
    paired_stats: dict[str, Any] = {}
    if "M4_path_a_full_wake_sleep" in arms_data and len(arms_data["M4_path_a_full_wake_sleep"]["runs"]) >= 2:
        m4_runs = arms_data["M4_path_a_full_wake_sleep"]["runs"]
        m4_fin = [r["plasticity"]["final_mean_exact"] for r in m4_runs]
        m4_stab = [r["stability"]["avg_L1_L3_exact"] for r in m4_runs]
        for other in ("M0_frozen_base", "M1_naive_online_sgd", "M2_titans_lmm_only", "M3_plastic_experts_lora", "M5_unverified_poison_control"):
            if other in arms_data and len(arms_data[other]["runs"]) == len(m4_runs):
                o_runs = arms_data[other]["runs"]
                o_fin = [r["plasticity"]["final_mean_exact"] for r in o_runs]
                o_stab = [r["stability"]["avg_L1_L3_exact"] for r in o_runs]
                paired_stats[f"M4_vs_{other}"] = {
                    "plasticity_final_mean_exact": paired_ttest_summary(m4_fin, o_fin),
                    "stability_avg_L1_L3_exact": paired_ttest_summary(m4_stab, o_stab),
                }

    ckpt_gib = dir_size_gib(ckpt_dir)
    results_doc.update(
        {
            "experiment": "exp11_path_a_moe_continual_memory",
            "mode": "smoke" if smoke else "full_500m",
            "device": device,
            "seeds": seeds,
            "base_checkpoint_rel": base_ckpt_rel,
            "base_checkpoint_sha256": base_ckpt_sha256,
            "base_weight_combined_sha256": base_fingerprint["combined_sha256"],
            "hyperparameters": {
                "wake_steps_per_session": wake_steps,
                "sleep_steps_per_session": sleep_steps,
                "wake_batch_size": wake_bs,
                "eval_batch_size": eval_bs,
            },
            "cpu_invariant_audit": inv_audit,
            "leakage_audit": suite["leakage_audit"],
            "paired_comparisons": paired_stats,
            "disk_telemetry_start": disk_start,
            "disk_telemetry_end": measure_disk_telemetry(REPO_ROOT),
            "ckpt_dir_gib": ckpt_gib,
            "ckpt_dir_under_1p5_gib": bool(ckpt_gib <= 1.5),
            "total_wall_sec": round(time.perf_counter() - t_start, 2),
        }
    )
    save_json_clean(out_path, results_doc)
    print(
        f"[exp11] COMPLETE in {results_doc['total_wall_sec']}s -> {out_path.name} "
        f"(ckpt_dir={ckpt_gib} GiB <= 1.5 GiB: {results_doc['ckpt_dir_under_1p5_gib']})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
