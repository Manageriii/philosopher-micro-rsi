#!/usr/bin/env python3
"""Experiment 13: Philosopher v4.0 — Genuine RSI (Ontology Skill DAG O2 + Bounded DFT) &
Targeted WSP v2 + One-Sided AlphaEdit Null-Space Projection.

Evaluates two core v4.0 self-improvement pillars on ``PhilosopherV4Model`` across 3 seeds
(``42, 123, 2026``; single seed in ``--smoke``):

  - **Part 13A (Genuine RSI + Ontology Skill DAG ``O2`` + Bounded DFT on ``v4.0``):**
    Step-matched comparison of:
      * ``R0_C0_fixed_data``                     : Fixed ID data control (matched steps).
      * ``R1_stepping_stone_sft``                : Stepping-stone verified self-distillation (standard CE).
      * ``R2_v4_ontology_dag_bounded_dft_rsi``   : Prerequisite Skill-DAG ``O2`` + Quotient novelty
                                                   + Bounded DFT (``clip(p_t, 0.06, 1.0)``)
                                                   + 50/50 balanced core replay + ``val_exam_v2`` guard.
    Paired two-sided t-tests on ``avg_L1_L3``, beyond-L1 ``(L2+L3)/2``, ``ood_induce_v2``,
    and forgetting vs base.

  - **Part 13B (Targeted WSP v2 + One-Sided AlphaEdit on ``v4.0``):**
    Strictly post-Prelude Coda edits (ZERO Prelude ``L0-L5`` Wreath gear damage!) across 5 arms:
      * ``W0_base``              : Untouched ``v4.0`` checkpoint.
      * ``W1_random_diag``       : Norm-matched random diagnosis / random orthogonal patch control.
      * ``W2_shuffled_delta``    : Norm-matched strictly cross-skill donor patch control.
      * ``W3_naive_grad_kstep``  : Unprojected multi-step gradient update (forgetting baseline).
      * ``W4_v4_alphaedit_wsp``  : Surgical rank-k activation/Fisher-conditioned edit projected
                                   strictly right-sided by AlphaEdit ``DeltaW @ P_perp``.
    Paired two-sided t-tests proving target NLL/accuracy lift with massively lower keep-set
    forgetting than naive gradient edits and exact ``0.0`` Prelude Wreath drift!

Disk, Numerical & Privacy Invariants:
  - ``allow_nan=False``, static MPSGraph bucket padding (``64``/``128``), disk guard
    (``>= 65 GiB`` free SSD, ``checkpoints_v2/exp13/ <= 1.4 GiB``), zero PII/home paths.

Usage:
  python3 exp13_v4_rsi_and_wsp.py --smoke --device cpu
  python3 exp13_v4_rsi_and_wsp.py --v4-ckpt checkpoints_v2/exp12/v4_500m_moe_wreath_best.pt --device mps --resume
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

from philosopher_v2.checkpoint import assert_privacy_clean
from philosopher_v2.eval_bridge import resolve_device, sync_device
from philosopher_v2.ontology_module import OntologySkillDAGChallenger
from philosopher_v2.ood_benchmarks import (
    OOD_PARTITION_SEED,
    build_long_horizon_v2,
    build_ood_induce_v2,
    build_val_exam_v2,
    collect_banned_exam_prompts,
    generate_id_training_item,
    load_fixed_exam_v1,
    make_py_item,
    make_story_item,
    normalize_prompt,
)
from philosopher_v2.optimizers import clip_grad_norm_unique
from philosopher_v2.process_verifier import verify_trace
from philosopher_v2.rsi_algorithms import collate_prompt_resp_batch
from philosopher_v2.tokenizers import PhilosopherV2Tokenizer
from philosopher_v2.v4_continual_and_evo import (
    V4TargetedWSP,
    save_json_strict,
)
from philosopher_v2.v4_model import (
    PhilosopherV4Model,
    PhilosopherV4Tokenizer,
    ThinkingBudgetValve,
    V4CachedRunner,
    build_v4_optimizer,
    compute_v4_lm_loss,
    greedy_decode_v4_cached,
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
DEFAULT_OUT_JSON = REPO_ROOT / "results" / "exp13_v4_rsi_and_wsp.json"
DEFAULT_CKPT_DIR = REPO_ROOT / "checkpoints_v2" / "exp13"
DEFAULT_V4_CKPT = REPO_ROOT / "checkpoints_v2" / "exp12" / "v4_500m_moe_wreath_best.pt"
MIN_FREE_DISK_GIB = 65.0
MAX_EXP13_CKPT_GIB = 1.40

PART13A_ARMS: tuple[str, ...] = (
    "R0_C0_fixed_data",
    "R1_stepping_stone_sft",
    "R2_v4_ontology_dag_bounded_dft_rsi",
)
PART13B_ARMS: tuple[str, ...] = (
    "W0_base",
    "W1_random_diag",
    "W2_shuffled_delta",
    "W3_naive_grad_kstep",
    "W4_v4_alphaedit_wsp",
)


# =====================================================================
# 1. Determinism, Disk/Memory Guards & Statistical Helpers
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
        "exp13_ckpt_dir_gb": round(dir_b / gib, 4),
    }


def assert_disk_budget_ok(ckpt_dir: Path, *, next_write_gb: float = 0.0) -> None:
    tel = measure_disk_telemetry(ckpt_dir)
    if tel["disk_free_gb"] < MIN_FREE_DISK_GIB:
        raise RuntimeError(
            f"Hard disk floor triggered: free={tel['disk_free_gb']:.2f} GiB < {MIN_FREE_DISK_GIB:.1f} GiB"
        )
    if tel["exp13_ckpt_dir_gb"] + float(next_write_gb) > MAX_EXP13_CKPT_GIB + 0.05:
        raise RuntimeError(
            f"exp13 checkpoint budget exceeded: {tel['exp13_ckpt_dir_gb']:.3f} + {next_write_gb:.3f} > {MAX_EXP13_CKPT_GIB:.2f} GiB"
        )


def paired_ttest_summary(a: Sequence[float], b: Sequence[float]) -> dict[str, Any]:
    """Paired two-sided Student-t summary with exact CDF for small n."""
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


def _load_tokenizer_for_ckpt(ckpt_path: Path, tok_override: str | None) -> PhilosopherV2Tokenizer:
    if tok_override:
        p = Path(tok_override)
    else:
        p = next(
            (
                c
                for c in (
                    ckpt_path.parent / "tokenizer_v4.json",
                    ckpt_path.parent / "tokenizer_v4_smoke.json",
                    ckpt_path.parent / "tokenizer.json",
                )
                if c.is_file()
            ),
            None,
        )
        if p is None:
            raise FileNotFoundError(f"Could not locate companion tokenizer for {ckpt_path.name}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    if raw.get("format_version") == "philosopher_v4_tokenizer_1":
        return PhilosopherV4Tokenizer.load(p)
    return PhilosopherV2Tokenizer.load(str(p))


def _prepare_base_v4_model(
    *,
    v4_ckpt: str | None,
    tokenizer_override: str | None,
    ckpt_dir: Path,
    device: str,
    smoke: bool,
    banned_prompts: set[str],
) -> tuple[PhilosopherV4Model, PhilosopherV2Tokenizer, str]:
    """Loads supplied ``--v4-ckpt`` or builds a deterministic bootstrap V4 model for standalone CPU/smoke."""
    if v4_ckpt and Path(v4_ckpt).is_file():
        cp = Path(v4_ckpt)
        tok = _load_tokenizer_for_ckpt(cp, tokenizer_override)
        model, _, _ = load_v4_checkpoint(cp, map_location=device)
        model.eval()
        return model, tok, cp.name

    if (not smoke) and DEFAULT_V4_CKPT.is_file():
        tok = _load_tokenizer_for_ckpt(DEFAULT_V4_CKPT, tokenizer_override)
        model, _, _ = load_v4_checkpoint(DEFAULT_V4_CKPT, map_location=device)
        model.eval()
        return model, tok, DEFAULT_V4_CKPT.name

    # Standalone smoke / fallback bootstrap model (zero leakage)
    set_all_seeds(202613)
    rng = random.Random(202613)
    boot_items = [
        generate_id_training_item(rng, 1 if i % 3 != 2 else 2, banned_prompts=banned_prompts)
        for i in range(24 if smoke else 240)
    ]
    vocab_sz = 512 if smoke else 4096
    tok_v4 = PhilosopherV4Tokenizer(vocab_size=vocab_sz)
    tok_v4.train(
        [f"{it['prompt']} <think> {it['think']} </think> <ans> {it['ans']} </ans>" for it in boot_items],
        vocab_size=vocab_sz,
    )
    if smoke:
        cfg = preset_v4_smoke(tokenizer=tok_v4, precision="fp32", use_bf16_weights=False)
    else:
        cfg = preset_v4_12m_moe_wreath_proxy(
            tokenizer=tok_v4,
            vocab_size=vocab_sz,
            use_bf16_weights=(device != "cpu"),
            precision="bf16" if device != "cpu" else "fp32",
        )
    model = PhilosopherV4Model(cfg).to(device)
    opt = build_v4_optimizer(model, lr=1.5e-3, scale_mode="moonlight")
    model.train()
    n_boot_steps = 4 if smoke else 30
    for st in range(n_boot_steps):
        chunk = [
            {
                "prompt": it["prompt"],
                "think": it["think"],
                "ans": it["ans"],
                "resp_text": f" <think> {it['think']} </think> <ans> {it['ans']} </ans>",
            }
            for it in rng.sample(boot_items, k=min(4, len(boot_items)))
        ]
        batch = collate_prompt_resp_batch(chunk, tok_v4, model, torch.device(device))
        opt.zero_grad(set_to_none=True)
        lp = model.compute_logprobs(
            batch["prompt_ids"], batch["resp_ids"], prompt_mask=batch["prompt_mask"], resp_mask=batch["resp_mask"]
        )
        loss = compute_v4_lm_loss(lp.logits, batch["resp_ids"], batch["resp_mask"].float(), use_bounded_dft=False)
        loss.backward()
        clip_grad_norm_unique(model.parameters(), 1.0)
        opt.step()
    model.eval()

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tok_v4.save(ckpt_dir / ("tokenizer_exp13_smoke.json" if smoke else "tokenizer_exp13_12m.json"))
    boot_path = ckpt_dir / ("v4_exp13_smoke_base.pt" if smoke else "v4_exp13_12m_base.pt")
    assert_disk_budget_ok(ckpt_dir, next_write_gb=0.05)
    save_v4_checkpoint(boot_path, model, {"tag": "exp13_bootstrap_base", "smoke": smoke})
    return model, tok_v4, boot_path.name


@torch.no_grad()
def evaluate_v4_items(
    model: PhilosopherV4Model,
    tokenizer: PhilosopherV2Tokenizer,
    items: Sequence[dict[str, Any]],
    device: str,
    *,
    batch_size: int = 8,
    max_think_tokens: int = 28,
    max_ans_tokens: int = 16,
) -> dict[str, Any]:
    if not items:
        return {"exact_pct": 0.0, "proc_exact_pct": 0.0, "n": 0}
    model.eval()
    exact = 0
    proc_exact = 0
    for start in range(0, len(items), max(1, int(batch_size))):
        chunk = items[start : start + max(1, int(batch_size))]
        pairs = greedy_decode_v4_cached(
            model,
            tokenizer,
            [it["prompt"] for it in chunk],
            device,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
        )
        assert isinstance(pairs, list)
        for it, (th, an) in zip(chunk, pairs):
            vr = verify_trace(it["prompt"], th, an, known_gold=it.get("ans"), mode="process_strict")
            exact += int(vr.ans_ok)
            proc_exact += int(vr.ans_ok and vr.proc_ok)
    n = len(items)
    return {
        "exact_pct": round(100.0 * exact / n, 2),
        "proc_exact_pct": round(100.0 * proc_exact / n, 2),
        "n": n,
    }


@torch.no_grad()
def evaluate_v4_rust_suite(
    model: PhilosopherV4Model,
    tokenizer: PhilosopherV2Tokenizer,
    items: Sequence[dict[str, Any]],
    device: str,
    *,
    batch_size: int = 8,
    max_think_tokens: int = 40,
    max_ans_tokens: int = 32,
) -> dict[str, Any]:
    if not items or _rust_rsi_mod is None or not hasattr(_rust_rsi_mod, "score_rust_rsi_prediction"):
        return {"pass_pct": 0.0, "n": 0}
    model.eval()
    passed = 0
    for start in range(0, len(items), max(1, int(batch_size))):
        chunk = items[start : start + max(1, int(batch_size))]
        pairs = greedy_decode_v4_cached(
            model,
            tokenizer,
            [it["prompt"] for it in chunk],
            device,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
        )
        assert isinstance(pairs, list)
        for it, (th, an) in zip(chunk, pairs):
            sc = _rust_rsi_mod.score_rust_rsi_prediction(it, th, an)
            passed += int(bool(sc.get("passed", False)))
    n = len(items)
    return {"pass_pct": round(100.0 * passed / n, 2), "n": n}


@torch.no_grad()
def _sample_k_rollouts_v4_cached(
    model: PhilosopherV4Model,
    tokenizer: PhilosopherV2Tokenizer,
    prompts: Sequence[str],
    device: str,
    *,
    k: int = 4,
    temperature: float = 0.65,
    top_p: float = 0.95,
    max_think_tokens: int = 28,
    max_ans_tokens: int = 16,
    seed: int = 42,
) -> tuple[list[list[str]], list[list[str]]]:
    """O(T)-cached batched K-rollout sampler via ``V4CachedRunner`` (memory-lean on 500M MPS!)."""
    model.eval()
    cfg = model.config
    K = max(1, int(k))
    max_seq = int(cfg.max_seq_len)
    max_new = int(max_think_tokens + max_ans_tokens + 6)
    pad_id = int(cfg.pad_token_id)
    temp = max(0.05, float(temperature))
    tool_start_id = int(getattr(tokenizer, "tool_start_id", cfg.tool_start_id))

    all_thinks: list[list[str]] = []
    all_ans: list[list[str]] = []
    dev = torch.device(device)

    for p_idx, prompt in enumerate(prompts):
        pb = tokenizer.encode(prompt, add_bos=True, add_eos=False)
        if len(pb) > max_seq - 2:
            pb = pb[-(max_seq - 2) :]
        max_total = min(max_seq, len(pb) + max_new)
        yarn_tot = max_total if (cfg.use_dynamic_yarn and max_total > cfg.yarn_train_len) else None

        runner = V4CachedRunner(model, K, dev, yarn_total_len=yarn_tot)
        valve = ThinkingBudgetValve(
            max_think_tokens=max_think_tokens,
            think_start_id=cfg.think_start_id,
            think_end_id=cfg.think_end_id,
            ans_start_id=cfg.ans_start_id,
            tool_start_id=tool_start_id,
            enabled=True,
        )
        v_state = valve.init_state(K)
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + p_idx * 31)

        pre_ids = torch.tensor([pb] * K, dtype=torch.long, device=dev)
        logits_pre, _, _ = runner.step_tokens(pre_ids, record_per_step=False)
        cur_logits = logits_pre[:, -1].float()

        out_toks: list[list[int]] = [[] for _ in range(K)]
        done = [False] * K
        seen_ans = [False] * K
        cur_tok = [pad_id] * K

        for step_i in range(max_new):
            if step_i > 0:
                if all(done) or runner.cur_pos >= max_seq:
                    break
                t_in = torch.tensor(cur_tok, dtype=torch.long, device=dev).unsqueeze(1)
                logits_s, _, _ = runner.step_tokens(t_in, record_per_step=False)
                cur_logits = logits_s[:, 0].float()

            scaled = (cur_logits / temp).cpu()
            probs = F.softmax(scaled, dim=-1)
            if 0.0 < top_p < 1.0:
                sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                cum_p = torch.cumsum(sorted_p, dim=-1)
                keep = (cum_p - sorted_p) <= float(top_p)
                keep[:, 0] = True
                filtered = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
                filtered = filtered / filtered.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                picks = torch.multinomial(filtered, num_samples=1, generator=gen)
                sampled = sorted_idx.gather(-1, picks).squeeze(-1).tolist()
            else:
                sampled = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1).tolist()

            for b in range(K):
                if done[b]:
                    cur_tok[b] = pad_id
                    continue
                tv = valve.step_token(v_state, b, int(sampled[b]))
                out_toks[b].append(tv)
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

        p_th: list[str] = []
        p_an: list[str] = []
        for b in range(K):
            th, an = tokenizer.decode_think_and_ans(out_toks[b], None, zone_split=None)
            p_th.append(th)
            p_an.append(an)
        all_thinks.append(p_th)
        all_ans.append(p_an)
    return all_thinks, all_ans


def _record_to_aligned(it: dict[str, Any], *, think: str | None = None, ans: str | None = None) -> dict[str, Any]:
    th = str(it.get("think", "") if think is None else think).strip()
    an = str(it.get("ans", "") if ans is None else ans).strip()
    return {
        "prompt": str(it["prompt"]).strip(),
        "think": th,
        "ans": an,
        "resp_text": f" <think> {th} </think> <ans> {an} </ans>",
        "domain": str(it.get("domain", "py")),
    }


def _train_step_v4_rsi(
    model: PhilosopherV4Model,
    tokenizer: PhilosopherV2Tokenizer,
    optimizer: torch.optim.Optimizer,
    records: Sequence[dict[str, Any]],
    device: str,
    *,
    use_bounded_dft: bool,
) -> float:
    model.train()
    dev = torch.device(device)
    batch = collate_prompt_resp_batch(records, tokenizer, model, dev)
    optimizer.zero_grad(set_to_none=True)
    lp = model.compute_logprobs(
        batch["prompt_ids"],
        batch["resp_ids"],
        prompt_mask=batch["prompt_mask"],
        resp_mask=batch["resp_mask"],
    )
    loss = compute_v4_lm_loss(
        lp.logits,
        batch["resp_ids"],
        batch["resp_mask"].float(),
        use_bounded_dft=bool(use_bounded_dft),
        dft_p_min=0.06,
    )
    loss_tot = loss + 0.05 * lp.reg_loss.float()
    loss_tot.backward()
    clip_grad_norm_unique(model.parameters(), 1.0)
    optimizer.step()
    if model.config.use_moe and model.config.moe_aux_loss_free:
        model.update_moe_biases(model.config.moe_bias_gamma)
    return float(loss.detach().item())


# =====================================================================
# 2. Part 13A: Genuine RSI + Ontology Skill DAG O2 + Bounded DFT
# =====================================================================

def run_part_13a(
    base_model: PhilosopherV4Model,
    base_sd_cpu: dict[str, torch.Tensor],
    tokenizer: PhilosopherV2Tokenizer,
    *,
    seeds: Sequence[int],
    device: str,
    smoke: bool,
    fixed_exam: dict[str, list[dict[str, Any]]],
    val_exam: dict[str, list[dict[str, Any]]],
    ood_suite: dict[str, list[dict[str, Any]]],
    lh_suite: dict[str, list[dict[str, Any]]],
    banned_prompts: set[str],
    results_13a: dict[str, Any],
    resume: bool,
    flush_cb: Any,
) -> dict[str, Any]:
    """Runs 3-seed step-matched R0 vs R1 vs R2 Ontology-DAG + Bounded-DFT RSI on v4.0."""
    cap = 4 if smoke else None
    val_items = (val_exam["1"][: (2 if smoke else 12)] + val_exam["2"][: (2 if smoke else 12)])
    l1_eval = fixed_exam["1"][:cap]
    l2_eval = fixed_exam["2"][:cap]
    l3_eval = fixed_exam["3"][:cap]
    ood2_eval = ood_suite["ood_2op"][: (4 if smoke else 30)]
    ood3_eval = ood_suite["ood_3op"][: (4 if smoke else 30)]
    lh16_eval = lh_suite["py_16op"][: (4 if smoke else 24)]
    rust_eval: list[dict[str, Any]] = []
    rust_challenge_prompts: list[dict[str, Any]] = []
    if _rust_rsi_mod is not None and hasattr(_rust_rsi_mod, "build_rust_rsi_eval_suite"):
        rust_eval = list(_rust_rsi_mod.build_rust_rsi_eval_suite(seed=42))[: (4 if smoke else None)]
        # Strictly prompt-only code-repair challenges (ZERO gold think/ans!) for pure compiler-verified self-play!
        rust_challenge_prompts = [
            {"prompt": str(r["prompt"]), "domain": str(r.get("domain", "rust_for_rsi"))}
            for r in _rust_rsi_mod.build_rust_rsi_training_corpus(seed=42)
            if str(r.get("stream", "")) == "rust_tool_repair"
        ]
    bs_eval = 4 if smoke else 16
    m_th = 10 if smoke else 28
    m_an = 6 if smoke else 16

    # Evaluate untouched base once
    if "base_metrics" not in results_13a:
        base_model.restore_weights(base_sd_cpu)
        b_l1 = evaluate_v4_items(base_model, tokenizer, l1_eval, device, batch_size=bs_eval, max_think_tokens=m_th, max_ans_tokens=m_an)["exact_pct"]
        b_l2 = evaluate_v4_items(base_model, tokenizer, l2_eval, device, batch_size=bs_eval, max_think_tokens=m_th, max_ans_tokens=m_an)["exact_pct"]
        b_l3 = evaluate_v4_items(base_model, tokenizer, l3_eval, device, batch_size=bs_eval, max_think_tokens=m_th, max_ans_tokens=m_an)["exact_pct"]
        b_o2 = evaluate_v4_items(base_model, tokenizer, ood2_eval, device, batch_size=bs_eval, max_think_tokens=m_th, max_ans_tokens=m_an)["exact_pct"]
        b_o3 = evaluate_v4_items(base_model, tokenizer, ood3_eval, device, batch_size=bs_eval, max_think_tokens=m_th, max_ans_tokens=m_an)["exact_pct"]
        b_16 = evaluate_v4_items(base_model, tokenizer, lh16_eval, device, batch_size=bs_eval, max_think_tokens=m_th, max_ans_tokens=m_an)["exact_pct"]
        b_rust = evaluate_v4_rust_suite(
            base_model, tokenizer, rust_eval, device, batch_size=bs_eval, max_think_tokens=16 if smoke else 48, max_ans_tokens=12 if smoke else 36
        )["pass_pct"]
        results_13a["base_metrics"] = {
            "L1_exact": b_l1,
            "L2_exact": b_l2,
            "L3_exact": b_l3,
            "avg_L1_L3": round((b_l1 + b_l2 + b_l3) / 3.0, 2),
            "beyond_L1_avg": round((b_l2 + b_l3) / 2.0, 2),
            "ood_2op": b_o2,
            "ood_3op": b_o3,
            "ood_avg": round((b_o2 + b_o3) / 2.0, 2),
            "py_16op": b_16,
            "rust_basics_and_rsi_pct": b_rust,
        }
        flush_cb()

    base_l1 = float(results_13a["base_metrics"]["L1_exact"])
    base_rust = float(results_13a["base_metrics"].get("rust_basics_and_rsi_pct", 0.0))
    arms_dict = results_13a.setdefault("arms", {})

    n_rounds = 2 if smoke else 6
    challenges_per_round = 4 if smoke else 16
    k_rollouts = 2 if smoke else 4
    steps_per_round = 2 if smoke else 6
    train_bs = 2 if smoke else 4
    lr_rsi = 2.0e-4 if base_model.count_parameters() > 50_000_000 else 5.0e-4

    for arm in PART13A_ARMS:
        arm_rec = arms_dict.setdefault(arm, {"seeds": {}})
        for sd in seeds:
            sd_key = str(sd)
            if resume and sd_key in arm_rec["seeds"]:
                continue

            print(f"[exp13:13A] arm={arm} seed={sd}...", flush=True)
            set_all_seeds(sd)
            rng = random.Random(sd + 1300)
            base_model.restore_weights(base_sd_cpu)

            # Strictly leakage-free core L1/ID anchor pool
            core_pool = [
                _record_to_aligned(generate_id_training_item(rng, 1, banned_prompts=banned_prompts))
                for _ in range(16 if smoke else 120)
            ]
            # Stepping-stone / DAG challengers
            dag_challenger = OntologySkillDAGChallenger(
                seed=sd + 131,
                banned_prompts=banned_prompts,
                partition_seed=OOD_PARTITION_SEED,
            )

            opt = build_v4_optimizer(base_model, lr=lr_rsi, scale_mode="moonlight")
            verified_buffer: list[dict[str, Any]] = []
            verified_rust_self_buffer: list[dict[str, Any]] = []
            total_verified_wins = 0
            total_rust_self_wins = 0
            total_steps = 0
            losses: list[float] = []
            rollbacks = 0

            for rnd in range(n_rounds):
                pre_rnd_val = evaluate_v4_items(
                    base_model, tokenizer, val_items, device, batch_size=bs_eval, max_think_tokens=m_th, max_ans_tokens=m_an
                )["exact_pct"]
                pre_rnd_snap = base_model.snapshot_weights() if arm == "R2_v4_ontology_dag_bounded_dft_rsi" else None

                # 1. Self-play challenge & deterministic verification (for R1 and R2)
                if arm in ("R1_stepping_stone_sft", "R2_v4_ontology_dag_bounded_dft_rsi"):
                    if arm == "R2_v4_ontology_dag_bounded_dft_rsi":
                        challenges = dag_challenger.sample_batch(challenges_per_round)
                    else:
                        # Flat stepping-stone L1/L2/L3 sampling
                        challenges = [
                            generate_id_training_item(
                                rng, 1 + ((rnd + ci) % 3), banned_prompts=banned_prompts
                            )
                            for ci in range(challenges_per_round)
                        ]

                    # Generate K rollouts per challenge using model's OWN policy (O(T)-cached, ZERO gold leakage!)
                    base_model.eval()
                    th_grid, an_grid = _sample_k_rollouts_v4_cached(
                        base_model,
                        tokenizer,
                        [ch["prompt"] for ch in challenges],
                        device,
                        k=k_rollouts,
                        temperature=0.65,
                        top_p=0.95,
                        max_think_tokens=m_th,
                        max_ans_tokens=m_an,
                        seed=sd + rnd * 97,
                    )
                    for ci, ch in enumerate(challenges):
                        hits = 0
                        best_win: tuple[str, str] | None = None
                        for ki in range(k_rollouts):
                            th_k = th_grid[ci][ki]
                            an_k = an_grid[ci][ki]
                            vr = verify_trace(
                                ch["prompt"], th_k, an_k, known_gold=None, mode="process_strict"
                            )
                            if vr.accepted:
                                hits += 1
                                if best_win is None:
                                    best_win = (th_k, an_k)
                        solve_frac = hits / float(max(1, k_rollouts))
                        if arm == "R2_v4_ontology_dag_bounded_dft_rsi":
                            dag_challenger.record_outcome(
                                str(ch.get("curriculum_gene", "")),
                                solve_frac,
                                verified_ops=ch.get("ops") if hits > 0 else None,
                            )
                        if best_win is not None:
                            verified_buffer.append(_record_to_aligned(ch, think=best_win[0], ans=best_win[1]))
                            total_verified_wins += 1

                    # Optional zero-gold-leakage Rust-for-RSI compiler-verified self-play (R2 only, capped share!)
                    if (
                        arm == "R2_v4_ontology_dag_bounded_dft_rsi"
                        and rust_challenge_prompts
                        and _rust_rsi_mod is not None
                        and hasattr(_rust_rsi_mod, "check_rust_snippet")
                    ):
                        n_r_ch = 1 if smoke else 2
                        r_chs = rng.sample(rust_challenge_prompts, k=min(n_r_ch, len(rust_challenge_prompts)))
                        r_th_grid, r_an_grid = _sample_k_rollouts_v4_cached(
                            base_model,
                            tokenizer,
                            [rc["prompt"] for rc in r_chs],
                            device,
                            k=k_rollouts,
                            temperature=0.65,
                            top_p=0.95,
                            max_think_tokens=m_th,
                            max_ans_tokens=m_an,
                            seed=sd + rnd * 131 + 17,
                        )
                        for rci, rc in enumerate(r_chs):
                            for ki in range(k_rollouts):
                                r_th = r_th_grid[rci][ki]
                                r_an = r_an_grid[rci][ki]
                                chk = _rust_rsi_mod.check_rust_snippet(r_an)
                                if bool(chk.get("ok", False)) and bool(chk.get("rsi_safe", False)):
                                    verified_rust_self_buffer.append(
                                        _record_to_aligned(rc, think=r_th, ans=r_an)
                                    )
                                    total_rust_self_wins += 1
                                    break

                # 2. Exact step-matched gradient updates (100% pure zero-gold self-play + core replay!)
                use_dft = (arm == "R2_v4_ontology_dag_bounded_dft_rsi")
                for _ in range(steps_per_round):
                    if arm == "R0_C0_fixed_data" or (not verified_buffer and not verified_rust_self_buffer):
                        batch_recs = rng.sample(core_pool, k=min(train_bs, len(core_pool)))
                    elif arm == "R2_v4_ontology_dag_bounded_dft_rsi":
                        # 50/50 balanced core replay + pure self-play verified DAG wins (<=25% self-play cap for Rust!)
                        n_self = max(1, train_bs // 2)
                        n_core = max(1, train_bs - n_self)
                        self_sub: list[dict[str, Any]] = []
                        if verified_rust_self_buffer and (not verified_buffer or rng.random() < 0.25):
                            self_sub.append(rng.choice(verified_rust_self_buffer))
                        rem_self = n_self - len(self_sub)
                        if rem_self > 0:
                            src_pool = verified_buffer if verified_buffer else verified_rust_self_buffer
                            self_sub.extend(
                                rng.sample(src_pool, k=min(rem_self, len(src_pool)))
                                if len(src_pool) >= rem_self
                                else [rng.choice(src_pool) for _ in range(rem_self)]
                            )
                        core_sub = rng.sample(core_pool, k=min(n_core, len(core_pool)))
                        batch_recs = self_sub + core_sub
                    else:
                        # R1 stepping-stone: 75% self-distilled wins + 25% core
                        n_self = max(1, int(round(0.75 * train_bs)))
                        n_core = max(0, train_bs - n_self)
                        self_sub = (
                            rng.sample(verified_buffer, k=min(n_self, len(verified_buffer)))
                            if len(verified_buffer) >= n_self
                            else [rng.choice(verified_buffer) for _ in range(n_self)]
                        )
                        core_sub = rng.sample(core_pool, k=min(n_core, len(core_pool))) if n_core > 0 else []
                        batch_recs = self_sub + core_sub

                    l_val = _train_step_v4_rsi(
                        base_model, tokenizer, opt, batch_recs, device, use_bounded_dft=use_dft
                    )
                    losses.append(l_val)
                    total_steps += 1

                # 3. val_exam_v2 regression guard on R2
                if arm == "R2_v4_ontology_dag_bounded_dft_rsi" and pre_rnd_snap is not None:
                    post_rnd_val = evaluate_v4_items(
                        base_model, tokenizer, val_items, device, batch_size=bs_eval, max_think_tokens=m_th, max_ans_tokens=m_an
                    )["exact_pct"]
                    if post_rnd_val < pre_rnd_val - 2.0:
                        base_model.restore_weights(pre_rnd_snap)
                        rollbacks += 1

            # Final evaluation of this arm & seed
            l1 = evaluate_v4_items(base_model, tokenizer, l1_eval, device, batch_size=bs_eval, max_think_tokens=m_th, max_ans_tokens=m_an)["exact_pct"]
            l2 = evaluate_v4_items(base_model, tokenizer, l2_eval, device, batch_size=bs_eval, max_think_tokens=m_th, max_ans_tokens=m_an)["exact_pct"]
            l3 = evaluate_v4_items(base_model, tokenizer, l3_eval, device, batch_size=bs_eval, max_think_tokens=m_th, max_ans_tokens=m_an)["exact_pct"]
            o2 = evaluate_v4_items(base_model, tokenizer, ood2_eval, device, batch_size=bs_eval, max_think_tokens=m_th, max_ans_tokens=m_an)["exact_pct"]
            o3 = evaluate_v4_items(base_model, tokenizer, ood3_eval, device, batch_size=bs_eval, max_think_tokens=m_th, max_ans_tokens=m_an)["exact_pct"]
            lh16 = evaluate_v4_items(base_model, tokenizer, lh16_eval, device, batch_size=bs_eval, max_think_tokens=m_th, max_ans_tokens=m_an)["exact_pct"]
            rust_pct = evaluate_v4_rust_suite(
                base_model, tokenizer, rust_eval, device, batch_size=bs_eval, max_think_tokens=16 if smoke else 48, max_ans_tokens=12 if smoke else 36
            )["pass_pct"]

            arm_rec["seeds"][sd_key] = {
                "steps": total_steps,
                "verified_self_wins": total_verified_wins,
                "verified_rust_self_wins": total_rust_self_wins,
                "rollbacks": rollbacks,
                "final_loss": round(losses[-1], 5) if losses else 0.0,
                "L1_exact": l1,
                "L2_exact": l2,
                "L3_exact": l3,
                "avg_L1_L3": round((l1 + l2 + l3) / 3.0, 2),
                "beyond_L1_avg": round((l2 + l3) / 2.0, 2),
                "l1_forgetting_pp": round(base_l1 - l1, 2),
                "ood_2op": o2,
                "ood_3op": o3,
                "ood_avg": round((o2 + o3) / 2.0, 2),
                "py_16op": lh16,
                "rust_basics_and_rsi_pct": rust_pct,
                "rust_basics_and_rsi_gain_pp": round(rust_pct - base_rust, 2),
                "dag_snapshot": dag_challenger.snapshot() if arm == "R2_v4_ontology_dag_bounded_dft_rsi" else None,
            }
            del opt
            base_model.zero_grad(set_to_none=True)
            clear_cache(device)
            flush_cb()

        sd_vals = [arm_rec["seeds"][str(s)] for s in seeds if str(s) in arm_rec["seeds"]]
        if sd_vals:
            avgs = [v["avg_L1_L3"] for v in sd_vals]
            bl1s = [v["beyond_L1_avg"] for v in sd_vals]
            oods = [v["ood_avg"] for v in sd_vals]
            forgs = [v["l1_forgetting_pp"] for v in sd_vals]
            rusts = [v.get("rust_basics_and_rsi_pct", 0.0) for v in sd_vals]
            arm_rec["summary"] = {
                "n_seeds": len(sd_vals),
                "avg_L1_L3_mean": round(sum(avgs) / len(avgs), 2),
                "avg_L1_L3_std": round(statistics.stdev(avgs), 2) if len(avgs) >= 2 else 0.0,
                "beyond_L1_mean": round(sum(bl1s) / len(bl1s), 2),
                "ood_avg_mean": round(sum(oods) / len(oods), 2),
                "l1_forgetting_pp_mean": round(sum(forgs) / len(forgs), 2),
                "rust_basics_and_rsi_mean": round(sum(rusts) / len(rusts), 2),
            }

    # Paired two-sided t-tests
    ptests: dict[str, Any] = {}
    for metric_k in ("avg_L1_L3", "beyond_L1_avg", "ood_avg", "rust_basics_and_rsi_pct"):
        for label, a_arm, b_arm in (
            (f"R2_vs_R0_{metric_k}", "R2_v4_ontology_dag_bounded_dft_rsi", "R0_C0_fixed_data"),
            (f"R2_vs_R1_{metric_k}", "R2_v4_ontology_dag_bounded_dft_rsi", "R1_stepping_stone_sft"),
            (f"R1_vs_R0_{metric_k}", "R1_stepping_stone_sft", "R0_C0_fixed_data"),
        ):
            va = [float(arms_dict[a_arm]["seeds"][str(s)][metric_k]) for s in seeds if str(s) in arms_dict[a_arm]["seeds"]]
            vb = [float(arms_dict[b_arm]["seeds"][str(s)][metric_k]) for s in seeds if str(s) in arms_dict[b_arm]["seeds"]]
            if len(va) == len(vb) and va:
                ptests[label] = paired_ttest_summary(va, vb)
    results_13a["paired_tests"] = ptests
    base_model.restore_weights(base_sd_cpu)
    flush_cb()
    return results_13a


# =====================================================================
# 3. Part 13B: Targeted WSP v2 + One-Sided AlphaEdit on v4.0
# =====================================================================

def _build_wsp_skill_episodes(
    rng: random.Random,
    *,
    banned_prompts: set[str],
    n_episodes: int = 8,
    k_sup: int = 4,
    k_eval: int = 4,
    k_keep: int = 6,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Builds strictly prompt-disjoint skill episodes + disjoint core keep-set anchor records."""
    skills = ("py_cond", "story_swap", "py_filler", "story_multihop")
    local_used = set(banned_prompts)

    def _gen_for_skill(sk: str) -> dict[str, Any]:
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
                return _record_to_aligned(it)
        return _record_to_aligned(it)

    keep_anchor = [
        _record_to_aligned(generate_id_training_item(rng, 1, banned_prompts=local_used))
        for _ in range(max(k_keep * 2, 16))
    ]
    for kr in keep_anchor:
        local_used.add(normalize_prompt(kr["prompt"]))

    episodes: list[dict[str, Any]] = []
    for ei in range(n_episodes):
        sk = skills[ei % len(skills)]
        sup = [_gen_for_skill(sk) for _ in range(k_sup)]
        ev = [_gen_for_skill(sk) for _ in range(k_eval)]
        kp = rng.sample(keep_anchor, k=min(k_keep, len(keep_anchor)))
        episodes.append({"episode_id": ei, "skill": sk, "support": sup, "eval": ev, "keep": kp})
    return episodes, keep_anchor


def run_part_13b(
    base_model: PhilosopherV4Model,
    base_sd_cpu: dict[str, torch.Tensor],
    tokenizer: PhilosopherV2Tokenizer,
    *,
    seeds: Sequence[int],
    device: str,
    smoke: bool,
    banned_prompts: set[str],
    results_13b: dict[str, Any],
    resume: bool,
    flush_cb: Any,
) -> dict[str, Any]:
    """Runs 3-seed Targeted WSP v2 + One-Sided AlphaEdit vs W0..W3 controls on v4.0."""
    arms_dict = results_13b.setdefault("arms", {arm: {"seeds": {}} for arm in PART13B_ARMS})
    for arm in PART13B_ARMS:
        arms_dict.setdefault(arm, {"seeds": {}})

    n_eps = 4 if smoke else 8
    k_sup = 2 if smoke else 4
    k_eval = 2 if smoke else 4
    k_keep = 3 if smoke else 6
    m_th = 10 if smoke else 24
    m_an = 6 if smoke else 16
    bs_ev = 2 if smoke else 8

    for sd in seeds:
        sd_key = str(sd)
        if resume and all(sd_key in arms_dict[a]["seeds"] for a in PART13B_ARMS):
            continue

        print(f"[exp13:13B] WSP v2 + One-Sided AlphaEdit seed={sd}...", flush=True)
        set_all_seeds(sd)
        rng = random.Random(sd + 2300)
        base_model.restore_weights(base_sd_cpu)
        base_model.eval()

        episodes, keep_anchor = _build_wsp_skill_episodes(
            rng, banned_prompts=banned_prompts, n_episodes=n_eps, k_sup=k_sup, k_eval=k_eval, k_keep=k_keep
        )

        wsp = V4TargetedWSP(
            base_model,
            tokenizer,
            device,
            include_core=False,  # Strictly Coda D0-D1, ZERO Prelude L0-L5 Wreath gears!
            rank=4 if smoke else 8,
            max_frob_norm=0.75,
            alphaedit_strength=1.0,
            alphaedit_variance_threshold=0.88,
            alphaedit_max_rank_frac=0.45,
        )
        ns_stats = wsp.fit_core_nullspace(keep_anchor, batch_size=bs_ev, max_records=12 if smoke else 32)
        base_snap = wsp.snapshot_targets()

        # Pre-synthesize W4 AlphaEdit & W1 norm-matched random patches for all episodes
        w4_patches: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = []
        w4_infos: list[dict[str, Any]] = []
        w1_patches: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = []
        w1_infos: list[dict[str, Any]] = []
        for ep in episodes:
            d4, i4 = wsp.synthesize_patch(
                ep["support"],
                step_scale=0.06,
                use_alphaedit=True,
                use_fisher_precond=True,
                use_bounded_dft=True,
            )
            w4_patches.append(d4)
            w4_infos.append(i4)
            d1, i1 = wsp.synthesize_patch(
                ep["support"],
                step_scale=0.06,
                use_alphaedit=True,
                use_fisher_precond=True,
                use_bounded_dft=True,
                random_diag_seed=sd * 100 + ep["episode_id"] + 7,
            )
            w1_patches.append(d1)
            w1_infos.append(i1)

        # Build strictly cross-skill shuffled donor patches (W2_shuffled_delta) with donor's true measured leak
        w2_patches: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = []
        w2_infos: list[dict[str, Any]] = []
        for i, ep in enumerate(episodes):
            diff_js = [j for j, ep2 in enumerate(episodes) if ep2["skill"] != ep["skill"]]
            donor = rng.choice(diff_js) if diff_js else ((i + 1) % len(episodes))
            w2_patches.append(w4_patches[donor])
            w2_infos.append(w4_infos[donor])

        def _measure_live_keep_subspace_leak() -> float:
            """Measures true ||(W_cur - W_base) @ U_keep||_F / ||W_cur - W_base||_F across all targets."""
            leaks: list[float] = []
            with torch.no_grad():
                for t_name in wsp.target_names:
                    if t_name not in wsp.projector.u_keep:
                        continue
                    u_k = wsp.projector.u_keep[t_name]
                    if u_k.shape[1] == 0:
                        continue
                    dw = wsp.targets[t_name].weight.detach().cpu().float() - base_snap[t_name].float()
                    dw_norm = float(dw.norm().item())
                    if dw_norm <= 1e-12:
                        leaks.append(0.0)
                    else:
                        leaks.append(float((dw @ u_k.float()).norm().item()) / dw_norm)
            return round(sum(leaks) / max(1, len(leaks)), 6) if leaks else 0.0

        # Score all 5 arms across all episodes
        arm_ep_stats: dict[str, list[dict[str, float]]] = {a: [] for a in PART13B_ARMS}
        for i, ep in enumerate(episodes):
            wsp.restore_snapshot(base_snap)
            b_tgt = wsp.evaluate_nll_and_exact(ep["eval"], max_think_tokens=m_th, max_ans_tokens=m_an, batch_size=bs_ev)
            b_kp = wsp.evaluate_nll_and_exact(ep["keep"], max_think_tokens=m_th, max_ans_tokens=m_an, batch_size=bs_ev)

            arm_ep_stats["W0_base"].append(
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
                }
            )

            for arm_name, patch_obj, leak_r in (
                ("W1_random_diag", w1_patches[i], float(w1_infos[i]["mean_keep_subspace_leak_ratio"])),
                ("W2_shuffled_delta", w2_patches[i], float(w2_infos[i]["mean_keep_subspace_leak_ratio"])),
                ("W4_v4_alphaedit_wsp", w4_patches[i], float(w4_infos[i]["mean_keep_subspace_leak_ratio"])),
            ):
                wsp.restore_snapshot(base_snap)
                wsp.apply_patch_(patch_obj, alpha=1.0)
                e_tgt = wsp.evaluate_nll_and_exact(ep["eval"], max_think_tokens=m_th, max_ans_tokens=m_an, batch_size=bs_ev)
                e_kp = wsp.evaluate_nll_and_exact(ep["keep"], max_think_tokens=m_th, max_ans_tokens=m_an, batch_size=bs_ev)
                p_drift = wsp.measure_prelude_wreath_drift()
                arm_ep_stats[arm_name].append(
                    {
                        "target_nll": e_tgt["nll"],
                        "delta_target_nll": round(b_tgt["nll"] - e_tgt["nll"], 5),  # positive = improvement!
                        "target_exact_pct": e_tgt["exact_pct"],
                        "delta_target_exact_pct": round(e_tgt["exact_pct"] - b_tgt["exact_pct"], 2),
                        "keep_nll": e_kp["nll"],
                        "keep_nll_drift": round(e_kp["nll"] - b_kp["nll"], 5),  # positive = forgetting!
                        "keep_exact_pct": e_kp["exact_pct"],
                        "keep_forgetting_pp": round(b_kp["exact_pct"] - e_kp["exact_pct"], 2),
                        "prelude_drift": p_drift,
                        "null_leak_ratio": leak_r,
                    }
                )
                wsp.restore_snapshot(base_snap)

            # W3_naive_grad_kstep (unprojected multi-step gradient control — measured directly from W_after - W_before!)
            wsp.restore_snapshot(base_snap)
            wsp.run_naive_grad_kstep(ep["support"], k_steps=3, lr=2.0e-3)
            w3_leak_r = _measure_live_keep_subspace_leak()
            e_tgt = wsp.evaluate_nll_and_exact(ep["eval"], max_think_tokens=m_th, max_ans_tokens=m_an, batch_size=bs_ev)
            e_kp = wsp.evaluate_nll_and_exact(ep["keep"], max_think_tokens=m_th, max_ans_tokens=m_an, batch_size=bs_ev)
            p_drift = wsp.measure_prelude_wreath_drift()
            arm_ep_stats["W3_naive_grad_kstep"].append(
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
                    "null_leak_ratio": w3_leak_r,
                }
            )
            wsp.restore_snapshot(base_snap)

        # Verify bit-exact rollback parity after all episodes
        rollback_max_diff = max(
            float((wsp.targets[n].weight.detach().cpu().float() - base_snap[n].float()).abs().max().item())
            for n in wsp.target_names
        )

        for arm_name in PART13B_ARMS:
            rows = arm_ep_stats[arm_name]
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
                "rollback_max_diff": round(rollback_max_diff, 8),
            }

        results_13b["nullspace_stats"] = ns_stats
        results_13b["target_modules"] = list(wsp.target_names)
        clear_cache(device)
        flush_cb()

    # Aggregate & paired t-tests
    for arm_name in PART13B_ARMS:
        vals = [arms_dict[arm_name]["seeds"][str(s)] for s in seeds if str(s) in arms_dict[arm_name]["seeds"]]
        if vals:
            dnlls = [v["delta_target_nll_mean"] for v in vals]
            kdrifts = [v["keep_nll_drift_mean"] for v in vals]
            dexs = [v["delta_target_exact_pct_mean"] for v in vals]
            kforgs = [v["keep_forgetting_pp_mean"] for v in vals]
            arms_dict[arm_name]["summary"] = {
                "n_seeds": len(vals),
                "delta_target_nll_mean": round(sum(dnlls) / len(dnlls), 5),
                "delta_target_exact_pct_mean": round(sum(dexs) / len(dexs), 2),
                "keep_nll_drift_mean": round(sum(kdrifts) / len(kdrifts), 5),
                "keep_forgetting_pp_mean": round(sum(kforgs) / len(kforgs), 2),
                "prelude_wreath_max_drift": max(v["prelude_wreath_max_drift"] for v in vals),
                "mean_keep_subspace_leak_ratio": round(
                    sum(v["mean_keep_subspace_leak_ratio"] for v in vals) / len(vals), 6
                ),
            }

    ptests: dict[str, Any] = {}
    for metric_k in ("delta_target_nll_mean", "keep_nll_drift_mean", "delta_target_exact_pct_mean"):
        for label, a_arm, b_arm in (
            (f"W4_vs_W0_{metric_k}", "W4_v4_alphaedit_wsp", "W0_base"),
            (f"W4_vs_W1_{metric_k}", "W4_v4_alphaedit_wsp", "W1_random_diag"),
            (f"W4_vs_W2_{metric_k}", "W4_v4_alphaedit_wsp", "W2_shuffled_delta"),
            (f"W4_vs_W3_{metric_k}", "W4_v4_alphaedit_wsp", "W3_naive_grad_kstep"),
        ):
            va = [float(arms_dict[a_arm]["seeds"][str(s)][metric_k]) for s in seeds if str(s) in arms_dict[a_arm]["seeds"]]
            vb = [float(arms_dict[b_arm]["seeds"][str(s)][metric_k]) for s in seeds if str(s) in arms_dict[b_arm]["seeds"]]
            if len(va) == len(vb) and va:
                ptests[label] = paired_ttest_summary(va, vb)
    results_13b["paired_tests"] = ptests
    base_model.restore_weights(base_sd_cpu)
    flush_cb()
    return results_13b


# =====================================================================
# 4. Main Entrypoint
# =====================================================================

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Experiment 13: Philosopher v4.0 RSI (O2 + DFT) & Targeted AlphaEdit WSP")
    p.add_argument("--part", choices=("all", "13a", "13b"), default="all")
    p.add_argument("--v4-ckpt", default=None, help="Path to PhilosopherV4Model .pt checkpoint")
    p.add_argument("--tokenizer", default=None, help="Optional explicit tokenizer JSON path")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    p.add_argument("--seeds", default="42,123,2026")
    p.add_argument("--smoke", action="store_true", help="Fast CPU smoke test")
    p.add_argument("--resume", action="store_true", help="Resume cleanly from existing results JSON")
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
    results.setdefault("experiment", "exp13_v4_rsi_and_wsp")
    results["device"] = device
    results["smoke"] = bool(args.smoke)
    results["seeds"] = seeds
    results["disk_telemetry_start"] = measure_disk_telemetry(ckpt_dir)

    def _flush() -> None:
        save_json_strict(out_path, results)

    fixed_exam = load_fixed_exam_v1(str(REPO_ROOT))
    val_exam = build_val_exam_v2(repo_root=str(REPO_ROOT))
    ood_suite = build_ood_induce_v2()
    lh_suite = build_long_horizon_v2(n_per_horizon=4 if args.smoke else 24, horizons=(16,))

    banned = collect_banned_exam_prompts(str(REPO_ROOT))
    for grp in (val_exam, ood_suite, lh_suite):
        for lst in grp.values():
            for it in lst:
                if "prompt" in it:
                    banned.add(normalize_prompt(str(it["prompt"])))

    base_model, tokenizer, ckpt_name = _prepare_base_v4_model(
        v4_ckpt=args.v4_ckpt,
        tokenizer_override=args.tokenizer,
        ckpt_dir=ckpt_dir,
        device=device,
        smoke=args.smoke,
        banned_prompts=banned,
    )
    base_sd_cpu = base_model.snapshot_weights()
    results["base_checkpoint_name"] = ckpt_name
    results["param_counts"] = measure_v4_param_counts(base_model)
    _flush()

    t0 = time.perf_counter()
    if args.part in ("all", "13a"):
        p13a = results.setdefault("part_13a_rsi_ontology_dag", {})
        run_part_13a(
            base_model,
            base_sd_cpu,
            tokenizer,
            seeds=seeds,
            device=device,
            smoke=args.smoke,
            fixed_exam=fixed_exam,
            val_exam=val_exam,
            ood_suite=ood_suite,
            lh_suite=lh_suite,
            banned_prompts=banned,
            results_13a=p13a,
            resume=args.resume,
            flush_cb=_flush,
        )

    if args.part in ("all", "13b"):
        p13b = results.setdefault("part_13b_targeted_wsp_alphaedit", {})
        run_part_13b(
            base_model,
            base_sd_cpu,
            tokenizer,
            seeds=seeds,
            device=device,
            smoke=args.smoke,
            banned_prompts=banned,
            results_13b=p13b,
            resume=args.resume,
            flush_cb=_flush,
        )

    results["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    results["memory_telemetry"] = measure_memory_telemetry(device)
    results["disk_telemetry_end"] = measure_disk_telemetry(ckpt_dir)
    _flush()
    print(f"[exp13] Done in {results['elapsed_sec']}s -> {out_path.name}", flush=True)
    return results


if __name__ == "__main__":
    main()
