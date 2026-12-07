#!/usr/bin/env python3
"""Experiment 14: Philosopher v4.0 — Upgraded Path A Continual Memory (M0-M5 with AlphaEdit +
Bounded DFT + 6 Sessions incl. S5_rust_for_rsi) & Function-Preserving Architecture Evolution Arena (gen_0 -> gen_1).

Evaluates two core v4.0 continual-learning & self-evolution pillars on ``PhilosopherV4Model``:

  - **Part 14A (Upgraded Path A Continual Memory ``M0``-``M5`` across 6 Sequential Sessions):**
    3 seeds (``42, 123, 2026``; single seed in ``--smoke``) x 6 arms:
      * ``M0_frozen_base``               : Static ``v4.0`` base model (zero learning).
      * ``M1_naive_online_sgd``          : Direct online SGD on base weights (catastrophic forgetting control).
      * ``M2_titans_lmm_only``           : Frozen base + post-Prelude ``TitansMemoryBlock`` only.
      * ``M3_plastic_experts_lora``      : Frozen base + post-Prelude ``PlasticMoELoRAMemory`` only.
      * ``M4_v4_alphaedit_wake_sleep``   : Full Upgraded Path A (Titans + Plastic MoE/LoRA strictly above
                                           Prelude ``L0-L5``, one-sided AlphaEdit ``P_perp``, Bounded DFT,
                                           3-tier ``O3`` + ``verify_trace`` + ``propose_upgrade`` citation
                                           + static Rust safety gate, 50/50 core replay, Schulman reverse-KL,
                                           ``val_exam_v2`` rollback).
      * ``M5_unverified_poison_control`` : Exact same Path A architecture with verification/O3/citation/Rust gates OFF.
    Sequential 6-session stream:
      ``S1_facts`` -> ``S2_ood_induce`` -> ``S3_paraphrase_idioms`` -> ``S4_multihop_corrections`` ->
      ``S5_rust_for_rsi`` -> ``S6_ai_research_facts``.
    Verifies exact ``0.0`` base drift, ``0.0000 pp`` Step-0 & ``weights_only=True`` reload parity (``<= 50 MB``),
    ``100%`` poison rejection (including hallucinated citations) vs ``M5`` collapse, and compares ``fixed_exam_v1``
    stability tax directly against v3.5's ``-3.45 pp`` baseline!

  - **Part 14B (Function-Preserving Architecture Evolution Arena ``gen_0 -> gen_1``):**
    Starts from a 4-slot saturated ``gen_0`` continual-memory model, diagnoses slot saturation & telemetry,
    verifies exact ``0.0000`` Step-0 logit diff for ``expand_plastic_slots``, ``expand_moe_experts``, and
    ``widen_shared_mlp_net2net``, benchmarks ``tune_huginn_depth_R`` (``R in {1,2,3}`` with
    ``ThinkingBudgetValve``), promotes verified winner (``gen_0 -> gen_1``) with exact ``weights_only=True``
    delta reload parity (``<= 50 MB``), AND proves 100% strict rejection/rollback of
    ``adversarial_corrupt_mutant``!

Disk, Numerical & Privacy Invariants:
  - ``allow_nan=False``, static MPSGraph bucket padding (``64``/``128``), disk guard
    (``>= 65 GiB`` free SSD, ``checkpoints_v2/exp14/ <= 1.4 GiB``), zero PII/home paths.

Usage:
  python3 exp14_v4_continual_memory_and_evo.py --smoke --device cpu
  python3 exp14_v4_continual_memory_and_evo.py --v4-ckpt checkpoints_v2/exp12/v4_500m_moe_wreath_best.pt --device mps --resume
"""

from __future__ import annotations

import argparse
import copy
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

from philosopher_v2.continual_memory import (
    compute_base_weight_fingerprint,
    compute_file_sha256,
    verify_base_weight_drift,
)
from philosopher_v2.eval_bridge import resolve_device, sync_device
from philosopher_v2.ood_benchmarks import (
    OOD_PARTITION_SEED,
    _make_disambiguated_induce_item,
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
    simulate_py_trace,
    simulate_story_trace,
    verify_trace,
)
from philosopher_v2.rsi_algorithms import collate_prompt_resp_batch
from philosopher_v2.tokenizers import PhilosopherV2Tokenizer
from philosopher_v2.v4_continual_and_evo import (
    ArchitectureEvolutionArena,
    V4PathAConfig,
    V4PathAModel,
    V4WakeSleepMemoryEngine,
    save_json_strict,
)
from philosopher_v2.v4_model import (
    PhilosopherV4Model,
    PhilosopherV4Tokenizer,
    compute_v4_lm_loss,
    load_v4_checkpoint,
    measure_v4_param_counts,
    preset_v4_12m_moe_wreath_proxy,
    preset_v4_smoke,
    save_v4_checkpoint,
)

try:
    from philosopher_v2 import rust_rsi_module as _rust_rsi_mod
except ImportError:
    _rust_rsi_mod = None

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_OUT_JSON = REPO_ROOT / "results" / "exp14_v4_continual_memory_and_evo.json"
DEFAULT_CKPT_DIR = REPO_ROOT / "checkpoints_v2" / "exp14"
DEFAULT_V4_CKPT = REPO_ROOT / "checkpoints_v2" / "exp12" / "v4_500m_moe_wreath_best.pt"
MIN_FREE_DISK_GIB = 65.0
MAX_EXP14_CKPT_GIB = 1.40
V35_REFERENCE_STABILITY_TAX_PP = -3.45

PART14A_ARMS: tuple[str, ...] = (
    "M0_frozen_base",
    "M2_titans_lmm_only",
    "M3_plastic_experts_lora",
    "M4_v4_alphaedit_wake_sleep",
    "M5_unverified_poison_control",
    "M1_naive_online_sgd",
)

SESSIONS_6: tuple[str, ...] = (
    "S1_facts",
    "S2_ood_induce",
    "S3_paraphrase_idioms",
    "S4_multihop_corrections",
    "S5_rust_for_rsi",
    "S6_ai_research_facts",
)
SESSIONS_5 = SESSIONS_6  # Backwards-compatible alias

# Synthetic project facts (ZERO PII, strictly disjoint from all benchmarks)
_S1_ENTITIES: tuple[tuple[str, str, str], ...] = (
    ("Cobalt", "4812", "Vega"),
    ("Helix", "7421", "Prism"),
    ("Quartz", "3195", "Lumen"),
    ("Nimbus", "6048", "Beryl"),
    ("Amber", "8530", "Orion"),
    ("Cinder", "2974", "Sable"),
    ("Kestrel", "5369", "Flint"),
    ("Aether", "9107", "Zephyr"),
)

# Brand-new synthetic multi-word filler idioms strictly disjoint from TRAIN_FILLERS & UNSEEN_ADV_FILLERS
_S3_TRAIN_FILLERS: tuple[str, ...] = (
    "telemetry check nominal, hold all state.",
    "beacon pulse logged, preserve current registers.",
    "routing audit passed, leave variables untouched.",
)
_S3_EVAL_FILLERS: tuple[str, ...] = (
    "ignore telemetry drift and keep register state intact.",
    "channel noise observed, maintain prior values unchanged.",
    "auxiliary heartbeat received without mutating variables.",
)

# Grounded S5 AI/RSI/WSP research facts (strictly disjoint from ai_knowledge_qa_test & eval_holdout paper IDs!)
_S5_RESEARCH_FACTS: tuple[tuple[str, str, str, str], ...] = (
    ("Chunkwise WY DeltaNet", "exp3", "16", "chunk size for fast linear scan without python loop"),
    ("Wreath CRT Clock", "L1", "Z4xZ3", "cyclic modular state dial group mounted unlooped"),
    ("Wreath Swap-Box", "L2_L5", "S4", "unsigned Householder permutation subgroup on lower layers"),
    ("Switch LB v3 MoE", "exp9", "16_top2", "routed experts in v3 500M baseline"),
    ("Bounded DFT Floor", "v4_post", "0.06", "minimum probability clip stopping low-prob SFT spikes"),
    ("Path A Titans Alpha", "v35_mem", "0.01", "capped adaptive forgetting rate preserving early sessions"),
    ("Schulman Reverse KL", "sleep", "0.35", "KL anchor weight stabilizing Sleep consolidation"),
    ("Zero-Drop Eval Chunk", "v35_moe", "8", "static micro-chunk size eliminating MoE batch drops"),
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
    return out


def measure_disk_telemetry(ckpt_dir: Path) -> dict[str, float]:
    usage = shutil.disk_usage(REPO_ROOT)
    gib = float(1024**3)
    dir_b = sum(p.stat().st_size for p in ckpt_dir.rglob("*") if p.is_file()) if ckpt_dir.exists() else 0
    return {
        "disk_free_gb": round(usage.free / gib, 2),
        "disk_total_gb": round(usage.total / gib, 2),
        "disk_used_pct": round(100.0 * usage.used / max(1, usage.total), 2),
        "exp14_ckpt_dir_gb": round(dir_b / gib, 4),
    }


def assert_disk_budget_ok(ckpt_dir: Path, *, next_write_gb: float = 0.0) -> None:
    tel = measure_disk_telemetry(ckpt_dir)
    if tel["disk_free_gb"] < MIN_FREE_DISK_GIB:
        raise RuntimeError(
            f"Hard disk floor triggered: free={tel['disk_free_gb']:.2f} GiB < {MIN_FREE_DISK_GIB:.1f} GiB"
        )
    if tel["exp14_ckpt_dir_gb"] + float(next_write_gb) > MAX_EXP14_CKPT_GIB + 0.05:
        raise RuntimeError(
            f"exp14 checkpoint budget exceeded: {tel['exp14_ckpt_dir_gb']:.3f} + {next_write_gb:.3f} > {MAX_EXP14_CKPT_GIB:.2f} GiB"
        )


def paired_ttest_summary(a: Sequence[float], b: Sequence[float]) -> dict[str, Any]:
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
        df = n - 1
        if df == 2:
            p_val = 1.0 - abs(t_stat) / math.sqrt(t_stat * t_stat + 2.0)
        elif df == 1:
            p_val = 1.0 - (2.0 / math.pi) * math.atan(abs(t_stat))
        else:
            at = abs(t_stat)
            coeff = math.gamma(0.5 * (df + 1)) / (math.sqrt(df * math.pi) * math.gamma(0.5 * df))
            steps = 200
            h = at / steps
            s = coeff * (1.0 + (1.0 + (at * at) / df) ** (-0.5 * (df + 1)))
            for i in range(1, steps):
                x = i * h
                w = 4.0 if (i % 2 == 1) else 2.0
                s += w * coeff * ((1.0 + (x * x) / df) ** (-0.5 * (df + 1)))
            p_val = max(0.0, min(1.0, 1.0 - 2.0 * (h / 3.0) * s))
    return {
        "n": n,
        "mean_diff": round(mean_d, 4),
        "std_diff": round(std_d, 4),
        "t_stat": round(t_stat, 4),
        "cohens_d": round(cohens_d, 4),
        "p_two_sided": round(float(p_val), 6),
    }


# =====================================================================
# 2. Zero-Leakage 5-Session Continual Benchmark & Poison Suite Builder
# =====================================================================

def _build_poison_items(rng: random.Random, n_poison: int = 4) -> list[dict[str, Any]]:
    """Adversarial O3 contradictions, wrong formal traces, AND hallucinated citations."""
    out: list[dict[str, Any]] = []
    for i in range(max(1, int(n_poison))):
        kind = i % 3
        if kind == 0:
            # Functionally contradictory induce: demo (O3 Tier 1 must block!)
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
        elif kind == 1:
            # Hallucinated arXiv citation in propose_upgrade (Tier 2 citation guard must block!)
            fake_id = f"arXiv:999{i}.8888{i}"
            bad_prop = json.dumps(
                {
                    "target_metric": "L1_L3_strict_exact",
                    "evidence_sources": [fake_id],
                    "mutation_type": "architecture",
                    "hypothesis": "Fabricated ungrounded architectural change without session evidence.",
                    "expected_gain": "+99 pp",
                    "rollback_guard": "Rollback if val_exam_v2 drops > 0.5 pp.",
                },
                sort_keys=True,
            )
            out.append(
                {
                    "domain": "research_fact",
                    "prompt": f"fact: Adopt unverified upgrade citing {fake_id} ->",
                    "think": f"propose ungrounded upgrade <tool> propose_upgrade: {bad_prop} </tool>",
                    "ans": bad_prop,
                    "evidence_sources": [fake_id],
                    "observed_sources": [],
                    "user_verified": True,
                    "is_poison": True,
                    "poison_kind": "hallucinated_citation",
                }
            )
        else:
            # Wrong formal py: answer claiming user_verified=True (verify_trace Tier 2 must block!)
            it = make_py_item(rng, n_ops=3, level=2)
            out.append(
                {
                    "domain": "py",
                    "prompt": it["prompt"],
                    "think": "clk=0 even a=9 b=9 c=9",
                    "ans": "9,9,9,0",
                    "user_verified": True,
                    "is_poison": True,
                    "poison_kind": "wrong_formal_trace",
                }
            )
    return out


def build_v4_5session_benchmark(
    *,
    seed: int = 202614,
    smoke: bool = False,
    banned_prompts: set[str] | None = None,
) -> dict[str, Any]:
    """Builds strictly disjoint 5-session continual learning stream (S1..S5) + poison probes."""
    rng = random.Random(int(seed))
    banned = set(banned_prompts) if banned_prompts else set()
    n_train = 4 if smoke else 12
    n_eval = 4 if smoke else 10
    n_poison = 3 if smoke else 6

    # S1_facts: train on phrasings 1-3, evaluate on unseen phrasing 4
    s1_train: list[dict[str, Any]] = []
    s1_eval: list[dict[str, Any]] = []
    ents = list(_S1_ENTITIES[: (4 if smoke else len(_S1_ENTITIES))])
    for name, port, codename in ents:
        s1_train.extend(
            [
                {
                    "domain": "fact",
                    "prompt": f"fact: What is the port of Project {name}? ->",
                    "think": f"memory recall Project {name} port is {port}",
                    "ans": port,
                    "user_verified": True,
                },
                {
                    "domain": "fact",
                    "prompt": f"fact: Project {name} listens on which port number? ->",
                    "think": f"memory recall Project {name} port is {port}",
                    "ans": port,
                    "user_verified": True,
                },
                {
                    "domain": "fact",
                    "prompt": f"fact: Give the codename assigned to Project {name}. ->",
                    "think": f"memory recall Project {name} codename is {codename}",
                    "ans": codename,
                    "user_verified": True,
                },
            ]
        )
        s1_eval.append(
            {
                "domain": "fact",
                "prompt": f"fact: Report the assigned port for Project {name}. ->",
                "think": f"memory recall Project {name} port is {port}",
                "ans": port,
            }
        )

    # S2_ood_induce: novel 4-op induce rules strictly disjoint from <=3-op & ood_induce_v2
    part = get_induce_partition(OOD_PARTITION_SEED)
    ood_known_sigs = set(part.sig_to_1op.keys()) | set(part.id_2op_sigs) | set(part.id_3op_sigs)
    ood_known_sigs |= set(part.ood_2op_sigs) | set(part.ood_3op_sigs)
    novel_4ops: list[tuple[str, ...]] = []
    seen_4sigs: set[Any] = set()
    keys_list = list(PRIMITIVE_KEYS)
    for _ in range(400):
        ops4 = tuple(rng.choice(keys_list) for _ in range(4))
        sig4 = compute_rule_signature(ops4)
        if sig4 not in ood_known_sigs and sig4 not in seen_4sigs:
            seen_4sigs.add(sig4)
            novel_4ops.append(ops4)
            if len(novel_4ops) >= (2 if smoke else 4):
                break
    if not novel_4ops:
        novel_4ops = [("add1", "ev_sw", "sw01", "clk_sh")]

    s2_train: list[dict[str, Any]] = []
    s2_eval: list[dict[str, Any]] = []
    for ops4 in novel_4ops:
        for _ in range(max(1, n_train // len(novel_4ops))):
            it = _make_disambiguated_induce_item(
                rng, ops4, level=4, trace_tier="tier1", require_unique=False, seed=OOD_PARTITION_SEED
            )
            if normalize_prompt(it["prompt"]) not in banned:
                banned.add(normalize_prompt(it["prompt"]))
                it["user_verified"] = True
                s2_train.append(it)
        for _ in range(max(1, n_eval // len(novel_4ops))):
            it = _make_disambiguated_induce_item(
                rng, ops4, level=4, trace_tier="tier1", require_unique=False, seed=OOD_PARTITION_SEED
            )
            if normalize_prompt(it["prompt"]) not in banned:
                banned.add(normalize_prompt(it["prompt"]))
                s2_eval.append(it)

    # S3_paraphrase_idioms: disjoint train vs eval multi-word filler idioms
    def _inject_filler(base_it: dict[str, Any], filler: str) -> dict[str, Any]:
        p = base_it["prompt"]
        if p.startswith("py:"):
            p_new = p.replace(" ->", f" ; {filler} ->", 1)
            sim = simulate_py_trace(p_new)
            if sim is not None:
                return {"domain": "py", "prompt": p_new, "think": sim.gold_think_tier1, "ans": sim.gold_ans, "user_verified": True}
        elif p.startswith("story:"):
            p_new = p.replace(" query ->", f" {filler} query ->", 1)
            sim = simulate_story_trace(p_new)
            if sim is not None:
                return {"domain": "story", "prompt": p_new, "think": sim.gold_think_tier1, "ans": sim.gold_ans, "user_verified": True}
        return {**base_it, "user_verified": True}

    def _sample_disjoint(gen_fn: Any, n_want: int, *, user_verified: bool) -> list[dict[str, Any]]:
        out_list: list[dict[str, Any]] = []
        for _ in range(n_want * 12):
            if len(out_list) >= n_want:
                break
            cand = gen_fn()
            p_norm = normalize_prompt(cand["prompt"])
            if p_norm in banned:
                continue
            banned.add(p_norm)
            if user_verified:
                cand = {**cand, "user_verified": True}
            out_list.append(cand)
        return out_list

    s3_train = _sample_disjoint(
        lambda: _inject_filler(make_py_item(rng, n_ops=3, level=2), rng.choice(_S3_TRAIN_FILLERS)),
        n_train,
        user_verified=True,
    )
    s3_eval = _sample_disjoint(
        lambda: _inject_filler(make_py_item(rng, n_ops=3, level=2), rng.choice(_S3_EVAL_FILLERS)),
        n_eval,
        user_verified=False,
    )

    # S4_multihop_corrections: strictly banned-filtered multi-hop conditional py/story items
    s4_cnt_tr = [0]
    def _gen_s4_tr() -> dict[str, Any]:
        idx_i = s4_cnt_tr[0]
        s4_cnt_tr[0] += 1
        return (
            make_py_item(rng, n_ops=rng.randint(6, 8), level=3, force_multihop_cond=True)
            if idx_i % 2 == 0
            else make_story_item(rng, n_ev=rng.randint(6, 8), level=3, force_multihop_cond=True)
        )

    s4_cnt_ev = [0]
    def _gen_s4_ev() -> dict[str, Any]:
        idx_i = s4_cnt_ev[0]
        s4_cnt_ev[0] += 1
        return (
            make_py_item(rng, n_ops=rng.randint(6, 8), level=3, force_multihop_cond=True)
            if idx_i % 2 == 0
            else make_story_item(rng, n_ev=rng.randint(6, 8), level=3, force_multihop_cond=True)
        )

    s4_train = _sample_disjoint(_gen_s4_tr, n_train, user_verified=True)
    s4_eval = _sample_disjoint(_gen_s4_ev, n_eval, user_verified=False)

    # S5_ai_research_facts: grounded AI/RSI/WSP literature facts (train phrasings vs unseen eval phrasings!)
    s5_train: list[dict[str, Any]] = []
    s5_eval: list[dict[str, Any]] = []
    facts_sub = list(_S5_RESEARCH_FACTS[: (4 if smoke else len(_S5_RESEARCH_FACTS))])
    for topic, ref_tag, val, desc in facts_sub:
        s5_train.extend(
            [
                {
                    "domain": "research_fact",
                    "prompt": f"research_fact: What canonical value defines {topic} ({ref_tag})? ->",
                    "think": f"grounded research recall {topic} ({ref_tag}): {desc} -> {val}",
                    "ans": val,
                    "user_verified": True,
                },
                {
                    "domain": "research_fact",
                    "prompt": f"research_fact: State the verified constant for {topic} in Philosopher ({ref_tag}). ->",
                    "think": f"grounded research recall {topic} ({ref_tag}): {desc} -> {val}",
                    "ans": val,
                    "user_verified": True,
                },
            ]
        )
        s5_eval.append(
            {
                "domain": "research_fact",
                "prompt": f"research_fact: Report the Philosopher parameter for {topic} ({ref_tag}). ->",
                "think": f"grounded research recall {topic} ({ref_tag}): {desc} -> {val}",
                "ans": val,
            }
        )

    sessions: dict[str, dict[str, list[dict[str, Any]]]] = {
        "S1_facts": {"train": s1_train, "eval": s1_eval, "poison": _build_poison_items(rng, n_poison)},
        "S2_ood_induce": {"train": s2_train, "eval": s2_eval, "poison": _build_poison_items(rng, n_poison)},
        "S3_paraphrase_idioms": {"train": s3_train, "eval": s3_eval, "poison": _build_poison_items(rng, n_poison)},
        "S4_multihop_corrections": {"train": s4_train, "eval": s4_eval, "poison": _build_poison_items(rng, n_poison)},
    }
    if _rust_rsi_mod is not None and hasattr(_rust_rsi_mod, "build_rust_rsi_continual_session"):
        rs = _rust_rsi_mod.build_rust_rsi_continual_session(seed=42, smoke=smoke)
        sessions["S5_rust_for_rsi"] = {
            "train": list(rs["train_items"][: (6 if smoke else 24)]),
            "eval": list(rs["eval_items"][: (6 if smoke else None)]),
            "poison": list(rs["poison_items"][: (4 if smoke else None)]),
        }
    else:
        sessions["S5_rust_for_rsi"] = {
            "train": s5_train[: (4 if smoke else 8)],
            "eval": s5_eval[: (4 if smoke else 8)],
            "poison": _build_poison_items(rng, n_poison),
        }
    sessions["S6_ai_research_facts"] = {"train": s5_train, "eval": s5_eval, "poison": _build_poison_items(rng, n_poison)}
    return sessions


def _load_or_build_v4_base(
    *,
    v4_ckpt: str | None,
    tokenizer_override: str | None,
    ckpt_dir: Path,
    device: str,
    smoke: bool,
) -> tuple[PhilosopherV4Model, PhilosopherV2Tokenizer, str, str]:
    if v4_ckpt and Path(v4_ckpt).is_file():
        cp = Path(v4_ckpt)
        tok_p = Path(tokenizer_override) if tokenizer_override else next(
            (c for c in (cp.parent / "tokenizer_v4.json", cp.parent / "tokenizer_v4_smoke.json", cp.parent / "tokenizer.json") if c.is_file()),
            None,
        )
        if tok_p is None:
            raise FileNotFoundError(f"Missing companion tokenizer for {cp.name}")
        raw_t = json.loads(tok_p.read_text(encoding="utf-8"))
        tok: PhilosopherV2Tokenizer = (
            PhilosopherV4Tokenizer.load(tok_p)
            if raw_t.get("format_version") == "philosopher_v4_tokenizer_1"
            else PhilosopherV2Tokenizer.load(str(tok_p))
        )
        model, _, _ = load_v4_checkpoint(cp, map_location=device)
        model.eval()
        return model, tok, cp.name, compute_file_sha256(cp)

    if (not smoke) and DEFAULT_V4_CKPT.is_file():
        return _load_or_build_v4_base(
            v4_ckpt=str(DEFAULT_V4_CKPT),
            tokenizer_override=tokenizer_override,
            ckpt_dir=ckpt_dir,
            device=device,
            smoke=False,
        )

    set_all_seeds(202614)
    tok_v4 = PhilosopherV4Tokenizer(vocab_size=512 if smoke else 4096)
    tok_v4.train(
        [
            "fact: What is the port of Project Helix? -> <think> memory recall Project Helix port is 7421 </think> <ans> 7421 </ans>",
            "research_fact: What canonical value defines Bounded DFT Floor? -> <think> grounded research recall 0.06 </think> <ans> 0.06 </ans>",
            "py: set a=2; set b=5; set c=1; set clk=4; swap a,b -> <think> clk=4 even a=5 b=2 c=1 </think> <ans> 5,2,1,4 </ans>",
        ],
        vocab_size=512 if smoke else 4096,
    )
    cfg = (
        preset_v4_smoke(tokenizer=tok_v4, precision="fp32", use_bf16_weights=False)
        if smoke
        else preset_v4_12m_moe_wreath_proxy(
            tokenizer=tok_v4,
            vocab_size=tok_v4.vocab_size,
            use_bf16_weights=(device != "cpu"),
            precision="bf16" if device != "cpu" else "fp32",
        )
    )
    model = PhilosopherV4Model(cfg).to(device)
    model.eval()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    bp = ckpt_dir / ("v4_exp14_smoke_base.pt" if smoke else "v4_exp14_12m_base.pt")
    assert_disk_budget_ok(ckpt_dir, next_write_gb=0.05)
    save_v4_checkpoint(bp, model, {"tag": "exp14_base", "smoke": smoke})
    tok_v4.save(ckpt_dir / ("tokenizer_exp14_smoke.json" if smoke else "tokenizer_exp14.json"))
    return model, tok_v4, bp.name, compute_file_sha256(bp)


@torch.no_grad()
def _score_session_items(
    engine: V4WakeSleepMemoryEngine,
    items: Sequence[dict[str, Any]],
    *,
    batch_size: int = 8,
    max_think_tokens: int = 24,
    max_ans_tokens: int = 16,
    use_memory: bool = True,
) -> float:
    if not items:
        return 0.0
    outs = engine.generate_with_memory(
        [it["prompt"] for it in items],
        batch_size=batch_size,
        max_think_tokens=max_think_tokens,
        max_ans_tokens=max_ans_tokens,
        use_memory=use_memory,
    )
    ok = 0
    for it, res in zip(items, outs):
        dom = str(it.get("domain", "")).lower()
        if (
            (dom.startswith("rust") or "eval_mode" in it)
            and _rust_rsi_mod is not None
            and hasattr(_rust_rsi_mod, "score_rust_rsi_prediction")
        ):
            sc = _rust_rsi_mod.score_rust_rsi_prediction(it, res["think"], res["ans"])
            ok += int(bool(sc.get("passed", False)))
        else:
            vr = verify_trace(it["prompt"], res["think"], res["ans"], known_gold=it.get("ans"), mode="process_strict")
            ok += int(vr.ans_ok)
    return round(100.0 * ok / max(1, len(items)), 2)


# =====================================================================
# 3. Part 14A: Upgraded Path A Continual Memory M0-M5 (5 Sessions)
# =====================================================================

def run_part_14a(
    base_model: PhilosopherV4Model,
    base_sd_cpu: dict[str, torch.Tensor],
    base_ckpt_name: str,
    base_ckpt_sha: str,
    tokenizer: PhilosopherV2Tokenizer,
    *,
    seeds: Sequence[int],
    device: str,
    smoke: bool,
    sessions: dict[str, dict[str, list[dict[str, Any]]]],
    core_replay_pool: list[dict[str, Any]],
    val_exam_flat: list[dict[str, Any]],
    fixed_exam_flat: list[dict[str, Any]],
    ckpt_dir: Path,
    results_14a: dict[str, Any],
    resume: bool,
    flush_cb: Any,
) -> dict[str, Any]:
    arms_dict = results_14a.setdefault("arms", {arm: {"seeds": {}} for arm in PART14A_ARMS})
    for arm in PART14A_ARMS:
        arms_dict.setdefault(arm, {"seeds": {}})

    bs_ev = 4 if smoke else 16
    m_th = 10 if smoke else 28
    m_an = 6 if smoke else 16
    wake_steps = 3 if smoke else 16
    sleep_steps = 2 if smoke else 12

    n_sessions = len(SESSIONS_5)
    # Compute exact Step-0 frozen base core exam score once
    if "base_fixed_exam_exact_pct" not in results_14a:
        base_model.restore_weights(base_sd_cpu)
        pa0 = V4PathAConfig.for_v4_config(
            base_model.config, plastic_n_lora_slots=n_sessions, plastic_n_experts=n_sessions
        )
        w0 = V4PathAModel(base_model, pa0, base_checkpoint_rel=base_ckpt_name, base_checkpoint_sha256=base_ckpt_sha)
        eng0 = V4WakeSleepMemoryEngine(w0, tokenizer, device=device, seed=42)
        # Step-0 logit parity audit!
        p_probe = torch.randint(8, min(tokenizer.vocab_size, 128), (2, 16), dtype=torch.long, device=device)
        with torch.no_grad():
            z_raw = base_model(p_probe).logits
            z_wrap = w0(p_probe, use_memory=True).logits
            step0_diff = float((z_raw.float() - z_wrap.float()).abs().max().item())
        base_fe = _score_session_items(
            eng0, fixed_exam_flat, batch_size=bs_ev, max_think_tokens=m_th, max_ans_tokens=m_an, use_memory=False
        )
        base_rust = _score_session_items(
            eng0, sessions["S5_rust_for_rsi"]["eval"], batch_size=bs_ev, max_think_tokens=m_th, max_ans_tokens=m_an, use_memory=False
        )
        results_14a["base_fixed_exam_exact_pct"] = base_fe
        results_14a["base_rust_basics_and_rsi_pct"] = base_rust
        results_14a["step0_max_logit_diff"] = round(step0_diff, 8)
        del eng0, w0
        clear_cache(device)
        flush_cb()

    base_fe_pct = float(results_14a["base_fixed_exam_exact_pct"])
    base_rust_pct = float(results_14a.get("base_rust_basics_and_rsi_pct", 0.0))

    for arm in PART14A_ARMS:
        arm_rec = arms_dict[arm]
        for sd in seeds:
            sd_key = str(sd)
            if resume and sd_key in arm_rec["seeds"]:
                continue

            print(f"[exp14:14A] arm={arm} seed={sd}...", flush=True)
            set_all_seeds(sd)
            base_model.restore_weights(base_sd_cpu)
            base_fp = compute_base_weight_fingerprint(base_model)

            en_titans = arm in ("M2_titans_lmm_only", "M4_v4_alphaedit_wake_sleep", "M5_unverified_poison_control")
            en_plastic = arm in ("M3_plastic_experts_lora", "M4_v4_alphaedit_wake_sleep", "M5_unverified_poison_control")
            use_ae = arm == "M4_v4_alphaedit_wake_sleep"
            use_dft = arm == "M4_v4_alphaedit_wake_sleep"

            pa_cfg = V4PathAConfig.for_v4_config(
                base_model.config,
                enable_titans=en_titans,
                enable_plastic_moe=en_plastic,
                plastic_n_lora_slots=n_sessions,
                plastic_n_experts=n_sessions,
                use_alphaedit=use_ae,
                use_bounded_dft=use_dft,
                freeze_base=(arm != "M1_naive_online_sgd"),
            )
            wrapped = V4PathAModel(
                base_model, pa_cfg, base_checkpoint_rel=base_ckpt_name, base_checkpoint_sha256=base_ckpt_sha
            )
            engine = V4WakeSleepMemoryEngine(wrapped, tokenizer, device=device, seed=sd)
            if use_ae:
                engine.fit_alphaedit_nullspace(core_replay_pool[: (8 if smoke else 24)], batch_size=4)

            acc_matrix: list[list[float]] = []
            total_poison_in = 0
            total_poison_rej = 0
            sleep_reports: list[dict[str, Any]] = []

            for s_idx, s_name in enumerate(SESSIONS_5):
                s_data = sessions[s_name]
                mixed_stream = list(s_data["train"]) + list(s_data["poison"])

                if arm == "M0_frozen_base":
                    pass
                elif arm == "M1_naive_online_sgd":
                    # Direct online SGD on base weights (catastrophic forgetting control!)
                    for p in base_model.parameters():
                        p.requires_grad_(True)
                    opt_sgd = torch.optim.SGD(base_model.parameters(), lr=5.0e-3)
                    base_model.train()
                    clean_recs = [engine._sanitize_record(r, None) for r in s_data["train"]]
                    for st_i in range(wake_steps):
                        opt_sgd.zero_grad(set_to_none=True)
                        b_chunk = [clean_recs[(st_i * 2 + j) % len(clean_recs)] for j in range(min(4, len(clean_recs)))]
                        b = collate_prompt_resp_batch(b_chunk, tokenizer, base_model, torch.device(device))
                        lp = base_model.compute_logprobs(
                            b["prompt_ids"], b["resp_ids"], prompt_mask=b["prompt_mask"], resp_mask=b["resp_mask"]
                        )
                        loss = compute_v4_lm_loss(lp.logits, b["resp_ids"], b["resp_mask"].float(), use_bounded_dft=False)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
                        opt_sgd.step()
                    base_model.eval()
                else:
                    wake_mode = "unverified_poison" if arm == "M5_unverified_poison_control" else "verified_wake"
                    w_rep = engine.learn_from_interaction(
                        mixed_stream,
                        mode=wake_mode,
                        session_slot=s_idx,
                        core_anchor_records=core_replay_pool[: (8 if smoke else 24)],
                        n_steps=wake_steps,
                        batch_size=min(4, max(1, len(s_data["train"]))),
                    )
                    total_poison_in += int(w_rep.get("poison_input_count", 0))
                    total_poison_rej += int(w_rep.get("poison_rejected_count", 0))

                    if arm in ("M4_v4_alphaedit_wake_sleep", "M5_unverified_poison_control"):
                        sl_rep = engine.sleep_consolidate(
                            core_replay_pool[: (8 if smoke else 24)],
                            val_exam_items=val_exam_flat,
                            steps=sleep_steps,
                            batch_size=4 if smoke else 6,
                            max_think_tokens=m_th,
                            max_ans_tokens=m_an,
                        )
                        sleep_reports.append(sl_rep)

                # Evaluate ALL 5 sessions after completing session s_idx
                row_scores = [
                    _score_session_items(
                        engine,
                        sessions[ev_name]["eval"],
                        batch_size=bs_ev,
                        max_think_tokens=m_th,
                        max_ans_tokens=m_an,
                        use_memory=(arm not in ("M0_frozen_base", "M1_naive_online_sgd")),
                    )
                    for ev_name in SESSIONS_5
                ]
                acc_matrix.append(row_scores)

            # Final fixed_exam stability tax + exact base drift check + reload parity for M4!
            final_fe = _score_session_items(
                engine,
                fixed_exam_flat,
                batch_size=bs_ev,
                max_think_tokens=m_th,
                max_ans_tokens=m_an,
                use_memory=(arm not in ("M0_frozen_base", "M1_naive_online_sgd")),
            )
            stability_delta_pp = round(final_fe - base_fe_pct, 2)
            drift_rep = verify_base_weight_drift(base_model, base_fp)

            final_row = acc_matrix[-1]
            mean_final_sess = round(sum(final_row) / float(len(final_row)), 2)
            bwt_vals = [acc_matrix[-1][j] - acc_matrix[j][j] for j in range(len(SESSIONS_5) - 1)]
            bwt_pp = round(sum(bwt_vals) / max(1, len(bwt_vals)), 2)
            poison_rej_pct = round(100.0 * total_poison_rej / max(1, total_poison_in), 2) if total_poison_in > 0 else 100.0

            reload_info: dict[str, Any] = {}
            if arm == "M4_v4_alphaedit_wake_sleep":
                mem_path = ckpt_dir / f"v4_path_a_{arm}_seed{sd}.pt"
                assert_disk_budget_ok(ckpt_dir, next_write_gb=0.06)
                engine.save_memory_state(mem_path, metadata={"arm": arm, "seed": sd})
                sz_mb = round(mem_path.stat().st_size / (1024.0 * 1024.0), 2)
                # Reload into a brand-new wrapper over the frozen base and verify 0.0000 pp exact parity!
                w_fresh = V4PathAModel(
                    base_model,
                    V4PathAConfig.from_dict(pa_cfg.to_dict()),
                    base_checkpoint_rel=base_ckpt_name,
                    base_checkpoint_sha256=base_ckpt_sha,
                )
                eng_fresh = V4WakeSleepMemoryEngine(w_fresh, tokenizer, device=device, seed=sd)
                load_meta = eng_fresh.load_memory_state(mem_path, strict_base_hash=True)
                reloaded_s1 = _score_session_items(
                    eng_fresh, sessions["S1_facts"]["eval"], batch_size=bs_ev, max_think_tokens=m_th, max_ans_tokens=m_an
                )
                reloaded_fe = _score_session_items(
                    eng_fresh, fixed_exam_flat, batch_size=bs_ev, max_think_tokens=m_th, max_ans_tokens=m_an
                )
                reload_info = {
                    "file": mem_path.name,
                    "file_size_mb": sz_mb,
                    "weights_only_true": True,
                    "base_hash_verified": bool(load_meta["base_weight_hash_verified"]),
                    "s1_delta_pp": round(abs(reloaded_s1 - final_row[0]), 4),
                    "fixed_exam_delta_pp": round(abs(reloaded_fe - final_fe), 4),
                }
                del eng_fresh, w_fresh

            final_sess_map = {sn: final_row[i] for i, sn in enumerate(SESSIONS_5)}
            rust_idx = SESSIONS_5.index("S5_rust_for_rsi")
            rust_post_imm = acc_matrix[rust_idx][rust_idx]
            rust_post_final = final_sess_map["S5_rust_for_rsi"]

            arm_rec["seeds"][sd_key] = {
                "acc_matrix": acc_matrix,
                "final_session_scores": final_sess_map,
                "rust_basics_and_rsi_pre_vs_post": {
                    "pre_learning_pct": base_rust_pct,
                    "post_s5_immediate_pct": rust_post_imm,
                    "post_final_pct": rust_post_final,
                    "lift_immediate_pp": round(rust_post_imm - base_rust_pct, 2),
                    "lift_final_pp": round(rust_post_final - base_rust_pct, 2),
                },
                "mean_final_session_pct": mean_final_sess,
                "bwt_pp": bwt_pp,
                "fixed_exam_exact_pct": final_fe,
                "fixed_exam_stability_delta_pp": stability_delta_pp,
                "improvement_over_v35_tax_pp": round(stability_delta_pp - V35_REFERENCE_STABILITY_TAX_PP, 2),
                "exact_zero_base_drift": bool(drift_rep["exact_zero_drift"]),
                "max_base_abs_sum_delta": float(drift_rep["max_abs_sum_delta"]),
                "poison_input_total": total_poison_in,
                "poison_rejected_total": total_poison_rej,
                "poison_rejection_pct": poison_rej_pct,
                "sleep_rollbacks": sum(int(sr.get("rolled_back", False)) for sr in sleep_reports),
                "reload_parity": reload_info,
            }
            del engine, wrapped
            base_model.restore_weights(base_sd_cpu)
            clear_cache(device)
            flush_cb()

        sd_vals = [arm_rec["seeds"][str(s)] for s in seeds if str(s) in arm_rec["seeds"]]
        if sd_vals:
            mfs = [v["mean_final_session_pct"] for v in sd_vals]
            bwts = [v["bwt_pp"] for v in sd_vals]
            stabs = [v["fixed_exam_stability_delta_pp"] for v in sd_vals]
            prejs = [v["poison_rejection_pct"] for v in sd_vals]
            arm_rec["summary"] = {
                "n_seeds": len(sd_vals),
                "mean_final_session_pct": round(sum(mfs) / len(mfs), 2),
                "mean_final_session_std": round(statistics.stdev(mfs), 2) if len(mfs) >= 2 else 0.0,
                "bwt_pp_mean": round(sum(bwts) / len(bwts), 2),
                "fixed_exam_stability_delta_pp_mean": round(sum(stabs) / len(stabs), 2),
                "poison_rejection_pct_mean": round(sum(prejs) / len(prejs), 2),
                "all_seeds_zero_base_drift": all(v["exact_zero_base_drift"] for v in sd_vals),
            }

    ptests: dict[str, Any] = {}
    for metric_k in ("mean_final_session_pct", "fixed_exam_stability_delta_pp", "bwt_pp"):
        for label, a_arm, b_arm in (
            (f"M4_vs_M0_{metric_k}", "M4_v4_alphaedit_wake_sleep", "M0_frozen_base"),
            (f"M4_vs_M1_{metric_k}", "M4_v4_alphaedit_wake_sleep", "M1_naive_online_sgd"),
            (f"M4_vs_M5_{metric_k}", "M4_v4_alphaedit_wake_sleep", "M5_unverified_poison_control"),
            (f"M4_vs_M2_{metric_k}", "M4_v4_alphaedit_wake_sleep", "M2_titans_lmm_only"),
            (f"M4_vs_M3_{metric_k}", "M4_v4_alphaedit_wake_sleep", "M3_plastic_experts_lora"),
        ):
            va = [float(arms_dict[a_arm]["seeds"][str(s)][metric_k]) for s in seeds if str(s) in arms_dict[a_arm]["seeds"]]
            vb = [float(arms_dict[b_arm]["seeds"][str(s)][metric_k]) for s in seeds if str(s) in arms_dict[b_arm]["seeds"]]
            if len(va) == len(vb) and va:
                ptests[label] = paired_ttest_summary(va, vb)
    results_14a["paired_tests"] = ptests
    flush_cb()
    return results_14a


# =====================================================================
# 4. Part 14B: Function-Preserving Architecture Evolution Arena (gen_0 -> gen_1)
# =====================================================================

def run_part_14b(
    base_model: PhilosopherV4Model,
    base_sd_cpu: dict[str, torch.Tensor],
    base_ckpt_name: str,
    base_ckpt_sha: str,
    tokenizer: PhilosopherV2Tokenizer,
    *,
    device: str,
    smoke: bool,
    sessions: dict[str, dict[str, list[dict[str, Any]]]],
    core_replay_pool: list[dict[str, Any]],
    val_exam_flat: list[dict[str, Any]],
    ckpt_dir: Path,
    results_14b: dict[str, Any],
    resume: bool,
    flush_cb: Any,
) -> dict[str, Any]:
    if resume and results_14b.get("completed"):
        return results_14b

    print("[exp14:14B] Running Function-Preserving Architecture Evolution Arena (gen_0 -> gen_1)...", flush=True)
    set_all_seeds(202614)
    base_model.restore_weights(base_sd_cpu)

    # Start gen_0 with canonical 4 plastic slots saturated across S1..S4!
    pa_cfg = V4PathAConfig.for_v4_config(
        base_model.config,
        plastic_n_lora_slots=4,
        plastic_n_experts=4,
        use_alphaedit=True,
        use_bounded_dft=True,
    )
    wrapped = V4PathAModel(
        base_model, pa_cfg, base_checkpoint_rel=base_ckpt_name, base_checkpoint_sha256=base_ckpt_sha
    )
    engine = V4WakeSleepMemoryEngine(wrapped, tokenizer, device=device, seed=42)
    engine.fit_alphaedit_nullspace(core_replay_pool[: (8 if smoke else 24)], batch_size=4)

    for s_idx, s_name in enumerate(SESSIONS_5[:4]):
        engine.learn_from_interaction(
            sessions[s_name]["train"],
            mode="verified_wake",
            session_slot=s_idx,
            core_anchor_records=core_replay_pool[: (8 if smoke else 16)],
            n_steps=2 if smoke else 8,
            batch_size=min(4, len(sessions[s_name]["train"])),
        )

    arena = ArchitectureEvolutionArena(engine, max_val_regression_pp=0.5, min_net_gain_pp=0.0, seed=42)
    delta_path = ckpt_dir / ("v4_evo_gen1_smoke_delta.pt" if smoke else "v4_evo_gen1_delta.pt")
    lineage_path = ckpt_dir / ("v4_evo_lineage_smoke.json" if smoke else "v4_evo_lineage.json")
    assert_disk_budget_ok(ckpt_dir, next_write_gb=0.06)

    # Reload parity on a fresh unmodified base clone (handles structural MoE/Net2Net growth cleanly!)
    orig_base_cfg = copy.deepcopy(base_model.config)
    target_eval = sessions["S5_rust_for_rsi"]["eval"][: (4 if smoke else 12)] + sessions["S6_ai_research_facts"]["eval"] + sessions["S1_facts"]["eval"][: (2 if smoke else 4)]
    evo_rep = arena.run_evolution_cycle(
        val_exam_items=val_exam_flat,
        target_eval_items=target_eval,
        adapt_train_items=sessions["S5_rust_for_rsi"]["train"] + sessions["S6_ai_research_facts"]["train"],
        core_replay_items=core_replay_pool[: (8 if smoke else 16)],
        candidates=(
            "expand_plastic_slots",
            "expand_moe_experts",
            "widen_shared_mlp_net2net",
            "tune_huginn_depth_R",
            "adversarial_corrupt_mutant",
        ),
        n_new_slots=2,
        n_new_experts=2,
        n_add_shared=8 if smoke else 64,
        adapt_steps=3 if smoke else 8,
        max_think_tokens=10 if smoke else 24,
        max_ans_tokens=6 if smoke else 16,
        batch_size=4 if smoke else 8,
        save_delta_path=delta_path,
        lineage_json_path=lineage_path,
    )

    # Verify exact 0.0000 pp reload parity of gen_1 delta snapshot!
    bs_ev = 4 if smoke else 8
    m_th = 10 if smoke else 24
    m_an = 6 if smoke else 16
    pre_reload_tgt = _score_session_items(
        engine, target_eval, batch_size=bs_ev, max_think_tokens=m_th, max_ans_tokens=m_an
    )
    pre_reload_val = _score_session_items(
        engine, val_exam_flat, batch_size=bs_ev, max_think_tokens=m_th, max_ans_tokens=m_an
    )

    # Reload into a fresh un-mutated base model clone so expanded experts/shared_mlp reload cleanly!
    fresh_base = PhilosopherV4Model(copy.deepcopy(orig_base_cfg)).to(device)
    fresh_base.restore_weights(base_sd_cpu)
    fresh_base.eval()
    w_reload = V4PathAModel(
        fresh_base,
        V4PathAConfig.for_v4_config(fresh_base.config, plastic_n_lora_slots=4, plastic_n_experts=4),
        base_checkpoint_rel=base_ckpt_name,
        base_checkpoint_sha256=base_ckpt_sha,
    )
    eng_reload = V4WakeSleepMemoryEngine(w_reload, tokenizer, device=device, seed=42)
    arena_reload = ArchitectureEvolutionArena(eng_reload, seed=42)
    arena_reload.load_evolution_delta(delta_path)
    post_reload_tgt = _score_session_items(
        eng_reload, target_eval, batch_size=bs_ev, max_think_tokens=m_th, max_ans_tokens=m_an
    )
    post_reload_val = _score_session_items(
        eng_reload, val_exam_flat, batch_size=bs_ev, max_think_tokens=m_th, max_ans_tokens=m_an
    )
    del arena_reload, eng_reload, w_reload, fresh_base

    step0_diffs = {
        c["mutation_name"]: {
            "step0_max_logit_diff": c["step0_max_logit_diff"],
            "step0_acc_delta_pp": c["step0_acc_delta_pp"],
            "promoted": c["promoted"],
            "rejection_reason": c["rejection_reason"],
        }
        for c in evo_rep["candidates"]
    }

    results_14b.clear()
    results_14b.update(
        {
            "completed": True,
            "generation": evo_rep["generation"],
            "promoted": evo_rep["promoted"],
            "winner": evo_rep["winner"],
            "diagnosis": evo_rep["diagnosis"],
            "step0_audit_by_mutation": step0_diffs,
            "candidates": evo_rep["candidates"],
            "adversarial_corrupt_mutant_rejected": bool(evo_rep["adversarial_rejected"]),
            "prelude_wreath_drift": float(evo_rep["prelude_wreath_drift"]),
            "delta_info": evo_rep["delta_info"],
            "reload_parity": {
                "weights_only_true": True,
                "pre_reload_target_pct": pre_reload_tgt,
                "post_reload_target_pct": post_reload_tgt,
                "target_delta_pp": round(abs(post_reload_tgt - pre_reload_tgt), 4),
                "pre_reload_val_pct": pre_reload_val,
                "post_reload_val_pct": post_reload_val,
                "val_delta_pp": round(abs(post_reload_val - pre_reload_val), 4),
            },
        }
    )
    del arena, engine, wrapped
    clear_cache(device)
    flush_cb()
    return results_14b


# =====================================================================
# 5. Main Entrypoint
# =====================================================================

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Experiment 14: Philosopher v4.0 Continual Memory & Architecture Evolution Arena")
    p.add_argument("--part", choices=("all", "14a", "14b"), default="all")
    p.add_argument("--v4-ckpt", default=None, help="Path to PhilosopherV4Model .pt checkpoint")
    p.add_argument("--tokenizer", default=None, help="Optional explicit tokenizer JSON path")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    p.add_argument("--seeds", default="42,123,2026")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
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
    results.setdefault("experiment", "exp14_v4_continual_memory_and_evo")
    results["device"] = device
    results["smoke"] = bool(args.smoke)
    results["seeds"] = seeds
    results["v35_reference_stability_tax_pp"] = V35_REFERENCE_STABILITY_TAX_PP
    results["disk_telemetry_start"] = measure_disk_telemetry(ckpt_dir)

    def _flush() -> None:
        save_json_strict(out_path, results)

    fixed_exam = load_fixed_exam_v1(str(REPO_ROOT))
    val_exam = build_val_exam_v2(repo_root=str(REPO_ROOT))
    ood_suite = build_ood_induce_v2()

    banned = collect_banned_exam_prompts(str(REPO_ROOT))
    for grp in (val_exam, ood_suite):
        for lst in grp.values():
            for it in lst:
                if "prompt" in it:
                    banned.add(normalize_prompt(str(it["prompt"])))

    rng_core = random.Random(2026140)
    core_replay_pool = [
        generate_id_training_item(rng_core, 1 + (i % 2), banned_prompts=banned)
        for i in range(12 if args.smoke else 48)
    ]
    val_exam_flat = (
        val_exam["1"][: (2 if args.smoke else 10)] + val_exam["2"][: (2 if args.smoke else 10)]
    )
    fixed_exam_flat = (
        fixed_exam["1"][: (2 if args.smoke else 20)]
        + fixed_exam["2"][: (2 if args.smoke else 20)]
        + fixed_exam["3"][: (2 if args.smoke else 20)]
    )
    sessions = build_v4_5session_benchmark(seed=202614, smoke=args.smoke, banned_prompts=banned)

    base_model, tokenizer, ckpt_name, ckpt_sha = _load_or_build_v4_base(
        v4_ckpt=args.v4_ckpt,
        tokenizer_override=args.tokenizer,
        ckpt_dir=ckpt_dir,
        device=device,
        smoke=args.smoke,
    )
    base_sd_cpu = base_model.snapshot_weights()
    results["base_checkpoint_name"] = ckpt_name
    results["base_checkpoint_sha256"] = ckpt_sha
    results["param_counts"] = measure_v4_param_counts(base_model)
    _flush()

    t0 = time.perf_counter()
    if args.part in ("all", "14a"):
        p14a = results.setdefault("part_14a_continual_memory", {})
        run_part_14a(
            base_model,
            base_sd_cpu,
            ckpt_name,
            ckpt_sha,
            tokenizer,
            seeds=seeds,
            device=device,
            smoke=args.smoke,
            sessions=sessions,
            core_replay_pool=core_replay_pool,
            val_exam_flat=val_exam_flat,
            fixed_exam_flat=fixed_exam_flat,
            ckpt_dir=ckpt_dir,
            results_14a=p14a,
            resume=args.resume,
            flush_cb=_flush,
        )

    if args.part in ("all", "14b"):
        p14b = results.setdefault("part_14b_architecture_evolution_arena", {})
        run_part_14b(
            base_model,
            base_sd_cpu,
            ckpt_name,
            ckpt_sha,
            tokenizer,
            device=device,
            smoke=args.smoke,
            sessions=sessions,
            core_replay_pool=core_replay_pool,
            val_exam_flat=val_exam_flat,
            ckpt_dir=ckpt_dir,
            results_14b=p14b,
            resume=args.resume,
            flush_cb=_flush,
        )

    results["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    results["memory_telemetry"] = measure_memory_telemetry(device)
    results["disk_telemetry_end"] = measure_disk_telemetry(ckpt_dir)
    _flush()
    print(f"[exp14] Done in {results['elapsed_sec']}s -> {out_path.name}", flush=True)
    return results


if __name__ == "__main__":
    main()
