#!/usr/bin/env python3
"""Experiment 2: Extreme Token-Efficiency Curves (50K -> 150K -> 500K -> 1.5M Tokens).

Plots Capability per 100K Tokens across 4 controlled axes on 5 seeds [42,123,2026,777,999],
logging BOTH cumulative tokens consumed AND cumulative UTF-8 bytes / unique examples seen:
  - Axis 2A (Tokenizers): philosopher_v1 vs superbpe_op_atomic vs bpe vs byte
  - Axis 2B (Supervision Density): ans_only vs think_plus_ans vs intermediate_state vs self_distill
  - Axis 2C (Optimizer): AdamW vs Muon vs Muon + LabelSmoothing + StdlibMix
  - Axis 2D (Sampling): Uniform vs Active Goldilocks Frontier (20%-75% solve-rate targeting)

Usage:
  python3 exp2_token_efficiency.py --smoke --device cpu
  python3 exp2_token_efficiency.py --axes 2a,2b,2c,2d --resume
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from philosopher_v2 import (
    PhilosopherV2Config,
    PhilosopherV2Model,
    PhilosopherV2Tokenizer,
    aggregate_seed_metrics,
    build_cosine_schedule,
    build_optimizer,
    clip_grad_norm_unique,
    collate_pretokenized_ar,
    evaluate_exam_items,
    evaluate_fixed_exam_v1,
    load_python_stdlib_texts,
    pretokenize_ar_pool,
    resolve_device,
    save_checkpoint,
    save_json_clean,
)
from philosopher_v2.curated_data import (
    audit_curated_zero_leakage,
    load_curated_splits,
    resolve_curated_dir,
)
from philosopher_v2.eval_bridge import STDLIB_TRAIN_MODULES, sync_device
from philosopher_v2.ood_benchmarks import (
    audit_zero_leakage,
    build_ood_induce_v2,
    collect_banned_exam_prompts,
    generate_id_training_item,
    load_fixed_exam_v1,
)

HEADLINE_SEEDS: list[int] = [42, 123, 2026, 777, 999]
DEFAULT_MILESTONES: tuple[int, ...] = (50_000, 150_000, 500_000, 1_500_000)
REPO_ROOT = Path(__file__).resolve().parent


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clear_cache(device: str) -> None:
    gc.collect()
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def build_bucketed_pool(
    n_per_bucket: int, seed: int, banned: set[str]
) -> dict[str, list[dict[str, Any]]]:
    """Builds strictly leakage-free ID training pools partitioned by (domain, level)."""
    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, Any]]] = {}
    for dom in ("induce", "py", "story"):
        for lv in (1, 2, 3):
            key = f"{dom}_L{lv}"
            buckets[key] = [
                generate_id_training_item(
                    rng, level=lv, domain=dom, trace_tier="tier1", banned_prompts=banned
                )
                for _ in range(n_per_bucket)
            ]
    return buckets


def prepare_all_tokenizers(
    buckets: dict[str, list[dict[str, Any]]], ckpt_root: Path, smoke: bool
) -> dict[str, PhilosopherV2Tokenizer]:
    toks: dict[str, PhilosopherV2Tokenizer] = {}
    toks["philosopher_v1"] = PhilosopherV2Tokenizer.from_v1_checkpoint(
        REPO_ROOT / "checkpoints" / "tokenizer.json"
    )
    corpus: list[str] = []
    for recs in buckets.values():
        for r in recs[: (30 if smoke else 250)]:
            corpus.append(f"{r['prompt']} <think> {r['think']} </think> <ans> {r['ans']} </ans>")
    stdlib_train = load_python_stdlib_texts(STDLIB_TRAIN_MODULES)
    for txt in stdlib_train.values():
        corpus.append(txt[: (2000 if smoke else 20000)])

    for mode in ("superbpe_op_atomic", "bpe", "byte"):
        p = ckpt_root / f"tok_{mode}.json"
        if p.exists() and not smoke:
            tok = PhilosopherV2Tokenizer.load(p)
        else:
            vsz = 264 if mode == "byte" else (512 if smoke else 1024)
            tok = PhilosopherV2Tokenizer.from_corpus(corpus, mode=mode, vocab_size=vsz)
            rt = tok.verify_roundtrip(corpus[:24])
            if rt < 100.0:
                raise AssertionError(f"Tokenizer {mode} roundtrip={rt:.2f}% < 100%")
            if not smoke:
                tok.save(p)
        toks[mode] = tok
    return toks


def sample_goldilocks_batch(
    buckets: dict[str, list[dict[str, Any]]],
    bucket_acc: dict[str, float],
    batch_size: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Prioritizes buckets inside the 20%-75% Goldilocks solve-rate frontier."""
    keys = sorted(buckets.keys())
    weights: list[float] = []
    for k in keys:
        acc = bucket_acc.get(k, 0.5)
        if 0.20 <= acc <= 0.75:
            w = 3.0
        elif acc < 0.20:
            w = 1.2
        else:
            w = 0.45  # Already mastered; keep replay floor to prevent forgetting
        weights.append(w)
    chosen_keys = rng.choices(keys, weights=weights, k=batch_size)
    return [buckets[k][rng.randrange(len(buckets[k]))] for k in chosen_keys]


def train_curve_run(
    *,
    variant_name: str,
    tok: PhilosopherV2Tokenizer,
    buckets: dict[str, list[dict[str, Any]]],
    milestones: tuple[int, ...],
    batch_size: int,
    seed: int,
    device: str,
    supervision_mode: str = "think_plus_ans",
    optimizer_name: str = "adamw",
    lr: float = 2.5e-3,
    label_smoothing: float = 0.0,
    use_stdlib_mix: bool = False,
    curated_records: list[dict[str, Any]] | None = None,
    active_goldilocks: bool = False,
    topology: str = "unshared_4L",
    ood_2op: list[dict[str, Any]],
    smoke: bool = False,
) -> tuple[dict[str, Any], PhilosopherV2Model, PhilosopherV2Config]:
    set_all_seeds(seed)
    include_probes = supervision_mode == "intermediate_state"
    if topology == "looped_2x4":
        cfg = PhilosopherV2Config(
            arch_type="ar",
            vocab_size=tok.vocab_size,
            mod_vocab_size=tok.mod_vocab_size,
            snap_boundary_token_ids=tok.boundary_token_ids,
            d_model=96 if smoke else 224,
            n_heads=4 if smoke else 8,
            n_layers=8,
            n_unique_blocks=2,
            loop_repeats=4,
            mlp_mult=2.85,
            attn_layers=(1,),
            wreath_clk_layers=(),
            wreath_swap_layers=(),
            use_wreath=False,
            wreath_clk_mode="none",
            wreath_swap_mode="none",
            std_alpha_max=None,
            snap_mode="none",
            attn_window=24,
            tie_embeddings=True,
            enable_probes=include_probes,
            enable_confidence_head=False,
        )
    else:
        cfg = PhilosopherV2Config.preset_ar_1_5m(
            vocab_size=tok.vocab_size,
            mod_vocab_size=tok.mod_vocab_size,
            snap_boundary_token_ids=tok.boundary_token_ids,
            enable_probes=include_probes,
            enable_confidence_head=False,
            snap_mode="none",
            std_alpha_max=None,
            d_model=96 if smoke else 160,
            n_heads=4 if smoke else 8,
            clk_wreath_heads=4 if smoke else 8,
            swap_wreath_heads=4 if smoke else 8,
        )
    model = PhilosopherV2Model(cfg).to(device)
    ema_teacher: PhilosopherV2Model | None = None
    if supervision_mode == "self_distill":
        ema_teacher = copy.deepcopy(model).eval()
        for p in ema_teacher.parameters():
            p.requires_grad_(False)

    # Pre-tokenize buckets once per run (eliminates Python tokenization overhead in MPS loop!)
    pretok_buckets = {
        bk: pretokenize_ar_pool(
            brecs, tok, supervision_mode=supervision_mode, include_probes=include_probes
        )
        for bk, brecs in buckets.items()
    }
    all_pretok = [it for v in pretok_buckets.values() for it in v]
    avg_toks = sum(it["n_tokens"] for it in all_pretok[:256]) / max(1, min(256, len(all_pretok)))
    max_budget = max(milestones)
    est_steps = max(8, int(math.ceil(max_budget / max(1.0, batch_size * avg_toks))))
    opt = build_optimizer(model, name=optimizer_name, lr=lr, weight_decay=0.01)
    sched = build_cosine_schedule(opt, total_steps=est_steps)

    stdlib_windows: list[list[int]] = []
    if use_stdlib_mix:
        st_texts = load_python_stdlib_texts(STDLIB_TRAIN_MODULES)
        joined = "\n".join(st_texts[k] for k in sorted(st_texts.keys()))
        st_ids = tok.encode(joined, add_bos=True)
        for i in range(0, max(0, len(st_ids) - 96), 96):
            stdlib_windows.append(st_ids[i : i + 96])

    pretok_curated: list[dict[str, Any]] = []
    if curated_records:
        pretok_curated = pretokenize_ar_pool(
            curated_records, tok, max_seq_len=320, supervision_mode="think_plus_ans", include_probes=False
        )

    eval_max_th = 12 if smoke else (64 if tok.mode == "byte" else 24)
    eval_max_an = 8 if smoke else (24 if tok.mode == "byte" else 14)

    py_rng = random.Random(seed + 99)
    bucket_acc = {k: 0.5 for k in buckets}
    next_m_idx = 0
    milestones_sorted = sorted(milestones)
    curve: dict[str, Any] = {}

    consumed_tokens = 0
    consumed_bytes = 0
    examples_seen = 0
    step = 0
    last_probe_tok = 0

    sync_device(device)
    t0 = time.perf_counter()

    while next_m_idx < len(milestones_sorted):
        if active_goldilocks:
            if consumed_tokens - last_probe_tok >= (1500 if smoke else 50_000):
                last_probe_tok = consumed_tokens
                for bk, brecs in buckets.items():
                    probe_sub = brecs[: (4 if smoke else 16)]
                    ev = evaluate_exam_items(
                        model, tok, probe_sub, batch_size=16,
                        max_think_tokens=eval_max_th, max_ans_tokens=eval_max_an,
                    )
                    bucket_acc[bk] = ev["exact_pct"] / 100.0
            batch_items = sample_goldilocks_batch(pretok_buckets, bucket_acc, batch_size, py_rng)
        else:
            batch_items = [all_pretok[py_rng.randrange(len(all_pretok))] for _ in range(batch_size)]

        step += 1
        model.train()
        opt.zero_grad()

        b = collate_pretokenized_ar(batch_items, device)
        out = model(
            b["input_ids"],
            mod_ids=b["mod_ids"],
            attention_mask=b["attention_mask"],
            return_probes=include_probes,
            return_hidden=False,
        )
        lw = b["loss_weights"].reshape(-1)
        denom = lw.sum().clamp(min=1.0)
        ce_b = F.cross_entropy(
            out.logits.reshape(-1, cfg.vocab_size),
            b["target_ids"].reshape(-1),
            reduction="none",
            label_smoothing=label_smoothing,
        )
        loss = (ce_b * lw).sum() / denom
        if out.mod_logits is not None and b["target_mod_ids"] is not None:
            ce_m = F.cross_entropy(
                out.mod_logits.reshape(-1, cfg.mod_vocab_size),
                b["target_mod_ids"].reshape(-1),
                reduction="none",
            )
            loss = loss + 0.5 * ((ce_m * lw).sum() / denom)

        if include_probes and out.probes is not None:
            loss = loss + 0.35 * model.state_probe_loss(
                out.probes, b["trace_positions"], b["trace_states"]
            )

        if ema_teacher is not None and step >= 10:
            with torch.no_grad():
                t_out = ema_teacher(
                    b["input_ids"],
                    mod_ids=b["mod_ids"],
                    attention_mask=b["attention_mask"],
                    return_hidden=False,
                )
            T_kl = 1.5
            s_logp = F.log_softmax(out.logits.float() / T_kl, dim=-1)
            t_prob = F.softmax(t_out.logits.float() / T_kl, dim=-1)
            kl_tok = F.kl_div(s_logp, t_prob, reduction="none").sum(dim=-1).reshape(-1)
            loss = loss + 0.25 * (T_kl * T_kl) * ((kl_tok * lw).sum() / denom)

        loss = loss + 0.02 * out.reg_loss

        # Optional 10% stdlib language modeling step every 10th step (still counted in token budget!)
        if use_stdlib_mix and stdlib_windows and (step % 10 == 0):
            s_wins = [stdlib_windows[py_rng.randrange(len(stdlib_windows))] for _ in range(max(2, batch_size // 4))]
            sx = torch.tensor([w[:-1] for w in s_wins], dtype=torch.long, device=device)
            sy = torch.tensor([w[1:] for w in s_wins], dtype=torch.long, device=device)
            s_out = model(sx, return_hidden=False)
            loss = loss + 0.25 * F.cross_entropy(s_out.logits.reshape(-1, cfg.vocab_size), sy.reshape(-1))
            consumed_tokens += int(sx.numel())

        # Optional ~15% curated reasoning mini-batch every 6th step (homogeneous lengths, zero padding bloat, counted in token budget!)
        if pretok_curated and (step % 6 == 0):
            cur_items = [pretok_curated[py_rng.randrange(len(pretok_curated))] for _ in range(max(2, batch_size // 4))]
            cb = collate_pretokenized_ar(cur_items, device)
            c_out = model(
                cb["input_ids"],
                mod_ids=cb["mod_ids"],
                attention_mask=cb["attention_mask"],
                return_hidden=False,
            )
            clw = cb["loss_weights"].reshape(-1)
            cden = clw.sum().clamp(min=1.0)
            c_ce = F.cross_entropy(
                c_out.logits.reshape(-1, cfg.vocab_size),
                cb["target_ids"].reshape(-1),
                reduction="none",
                label_smoothing=label_smoothing,
            )
            loss = loss + 0.25 * ((c_ce * clw).sum() / cden)
            consumed_tokens += int(cb["total_tokens"])
            consumed_bytes += int(cb["total_bytes"])
            examples_seen += len(cur_items)

        loss.backward()
        clip_grad_norm_unique(model.parameters(), 1.0)
        opt.step()
        if step <= est_steps:
            sched.step()

        if ema_teacher is not None:
            with torch.no_grad():
                for pe, pm in zip(ema_teacher.parameters(), model.parameters()):
                    pe.mul_(0.985).add_(pm, alpha=0.015)

        consumed_tokens += int(b["total_tokens"])
        consumed_bytes += int(b["total_bytes"])
        examples_seen += len(batch_items)

        while next_m_idx < len(milestones_sorted) and consumed_tokens >= milestones_sorted[next_m_idx]:
            m_tok = milestones_sorted[next_m_idx]
            clear_cache(device)
            eval_bs = 6 if smoke else (15 if tok.mode == "byte" else 90)
            ex_eval = evaluate_fixed_exam_v1(
                model, tok, str(REPO_ROOT),
                max_items_per_level=6 if smoke else None,
                batch_size=eval_bs,
                max_think_tokens=eval_max_th,
                max_ans_tokens=eval_max_an,
            )
            ood_eval = evaluate_exam_items(
                model, tok, ood_2op[: (6 if smoke else None)],
                batch_size=eval_bs,
                max_think_tokens=eval_max_th,
                max_ans_tokens=eval_max_an,
            )
            clear_cache(device)
            curve[str(m_tok)] = {
                "target_tokens": m_tok,
                "actual_tokens": consumed_tokens,
                "cumulative_bytes": consumed_bytes,
                "examples_seen": examples_seen,
                "steps": step,
                "L1_exact": ex_eval["L1_exact"],
                "L2_exact": ex_eval["L2_exact"],
                "L3_exact": ex_eval["L3_exact"],
                "L1_slot_pct": ex_eval["L1"]["slot_pct"],
                "L1_proc_exact": ex_eval["L1_proc_exact"],
                "avg_L1_L3_exact": ex_eval["avg_L1_L3_exact"],
                "ood_2op_exact": ood_eval["exact_pct"],
            }
            next_m_idx += 1

    sync_device(device)
    train_sec = time.perf_counter() - t0
    final_key = str(milestones_sorted[-1])
    rec = {
        "seed": seed,
        "variant": variant_name,
        "tokenizer_mode": tok.mode,
        "vocab_size": tok.vocab_size,
        "param_count": model.count_parameters(),
        "supervision_mode": supervision_mode,
        "optimizer": optimizer_name,
        "active_goldilocks": active_goldilocks,
        "train_sec": round(train_sec, 2),
        "curve": curve,
        "final_L1_exact": curve[final_key]["L1_exact"],
        "final_L2_exact": curve[final_key]["L2_exact"],
        "final_L3_exact": curve[final_key]["L3_exact"],
        "final_avg_L1_L3_exact": curve[final_key]["avg_L1_L3_exact"],
        "final_ood_2op_exact": curve[final_key]["ood_2op_exact"],
    }
    return rec, model, cfg


def run_exp2(args: argparse.Namespace) -> dict[str, Any]:
    device = resolve_device(args.device)
    out_path = REPO_ROOT / "results" / "exp2_token_efficiency.json"
    ckpt_root = REPO_ROOT / "checkpoints_v2" / "exp2"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    existing: dict[str, Any] = {}
    if args.resume and out_path.exists():
        with open(out_path, "r", encoding="utf-8") as fh:
            existing = json.load(fh)

    banned = collect_banned_exam_prompts(str(REPO_ROOT))
    fixed_exam = load_fixed_exam_v1(str(REPO_ROOT))
    ood_2op = build_ood_induce_v2(n_2op=20 if args.smoke else 90, n_3op=10, n_4op=10)["ood_2op"]
    buckets = build_bucketed_pool(40 if args.smoke else 1200, seed=27182, banned=banned)
    all_recs = [r for v in buckets.values() for r in v]
    leak = audit_zero_leakage(
        all_recs,
        {"fixed_L1": fixed_exam["1"], "fixed_L2": fixed_exam["2"], "fixed_L3": fixed_exam["3"], "ood_2op": ood_2op},
    )
    if not leak.clean:
        raise RuntimeError(f"Leakage detected in exp2 pool: {leak.details}")

    toks = prepare_all_tokenizers(buckets, ckpt_root, smoke=args.smoke)
    milestones = (
        (2000, 4000)
        if args.smoke
        else tuple(int(x) for x in args.milestones.split(","))
    )
    seeds = (
        [42]
        if args.smoke
        else ([int(s) for s in args.seeds.split(",")] if args.seeds else HEADLINE_SEEDS)
    )
    batch_size = 8 if args.smoke else int(args.batch_size)
    axes = [a.strip().lower() for a in args.axes.split(",") if a.strip()]

    curated_records: list[dict[str, Any]] | None = None
    curated_stats: dict[str, Any] | None = None
    cur_dir = resolve_curated_dir(args.curated_dir or None, required=False)
    if cur_dir is not None:
        cb = load_curated_splits(cur_dir, repo_root=str(REPO_ROOT))
        ca = audit_curated_zero_leakage(cb, repo_root=str(REPO_ROOT))
        if not ca["clean"]:
            raise RuntimeError(f"Curated leakage detected in exp2: {ca}")
        curated_records = cb.all_train
        curated_stats = {"stats": cb.stats, "leakage_audit": ca}

    payload: dict[str, Any] = {
        "experiment": "exp2_token_efficiency",
        "device": device,
        "milestones": list(milestones),
        "batch_size": batch_size,
        "topology": args.topology,
        "zero_leakage_verified": True,
        "curated_bridge": curated_stats,
        "smoke": bool(args.smoke),
        "axes": existing.get("axes", {}),
    }

    axis_specs: dict[str, list[tuple[str, dict[str, Any]]]] = {
        "2a": [
            ("tok_philosopher_v1", dict(tok_key="philosopher_v1")),
            ("tok_superbpe_op_atomic", dict(tok_key="superbpe_op_atomic")),
            ("tok_bpe", dict(tok_key="bpe")),
            ("tok_byte", dict(tok_key="byte")),
        ],
        "2b": [
            ("sup_ans_only", dict(tok_key="superbpe_op_atomic", supervision_mode="ans_only")),
            ("sup_think_plus_ans", dict(tok_key="superbpe_op_atomic", supervision_mode="think_plus_ans")),
            ("sup_intermediate_state", dict(tok_key="superbpe_op_atomic", supervision_mode="intermediate_state")),
            ("sup_self_distill", dict(tok_key="superbpe_op_atomic", supervision_mode="self_distill")),
        ],
        "2c": [
            ("opt_adamw", dict(tok_key="superbpe_op_atomic", optimizer_name="adamw", lr=2.5e-3)),
            ("opt_muon", dict(tok_key="superbpe_op_atomic", optimizer_name="muon", lr=2.5e-3)),
            (
                "opt_muon_reg_mix",
                dict(
                    tok_key="superbpe_op_atomic",
                    optimizer_name="muon",
                    lr=2.5e-3,
                    label_smoothing=0.05,
                    use_stdlib_mix=True,
                ),
            ),
        ],
        "2d": [
            ("samp_uniform", dict(tok_key="superbpe_op_atomic", optimizer_name="muon", active_goldilocks=False)),
            ("samp_goldilocks", dict(tok_key="superbpe_op_atomic", optimizer_name="muon", active_goldilocks=True)),
        ],
    }
    if curated_records is not None:
        axis_specs["2c"].append(
            (
                "opt_muon_curated_mix",
                dict(
                    tok_key="superbpe_op_atomic",
                    optimizer_name="muon",
                    lr=2.5e-3,
                    label_smoothing=0.05,
                    curated_records=curated_records,
                ),
            )
        )
    if args.smoke:
        axis_specs = {
            "2a": axis_specs["2a"][:2],
            "2b": [axis_specs["2b"][1], axis_specs["2b"][2]],
            "2c": axis_specs["2c"][:2],
            "2d": axis_specs["2d"],
        }

    t0 = time.perf_counter()
    for ax in axes:
        if ax not in axis_specs:
            continue
        ax_dict = payload["axes"].setdefault(ax, {})
        for vname, kw in axis_specs[ax]:
            v_entry = ax_dict.setdefault(vname, {"per_seed": {}})
            for seed in seeds:
                skey = str(seed)
                if args.resume and skey in v_entry["per_seed"]:
                    print(f"[exp2/{ax}] SKIP cached {vname} seed={seed}", flush=True)
                    continue
                run_kw = dict(kw)
                tok = toks[run_kw.pop("tok_key")]
                rec, model, cfg = train_curve_run(
                    variant_name=vname,
                    tok=tok,
                    buckets=buckets,
                    milestones=milestones,
                    batch_size=batch_size,
                    seed=seed,
                    device=device,
                    topology=args.topology,
                    ood_2op=ood_2op,
                    smoke=args.smoke,
                    **run_kw,
                )
                ckpt_rel = f"checkpoints_v2/exp2/{ax}_{vname}_s{seed}.pt"
                if not args.smoke:
                    save_checkpoint(REPO_ROOT / ckpt_rel, model, cfg, {"variant": vname, "seed": seed})
                    rec["checkpoint"] = ckpt_rel
                v_entry["per_seed"][skey] = rec
                v_entry["aggregate"] = aggregate_seed_metrics(list(v_entry["per_seed"].values()))
                if not args.smoke:
                    save_json_clean(out_path, payload)
                print(
                    f"[exp2/{ax}] {vname:22s} s={seed} | "
                    f"final L1={rec['final_L1_exact']:5.1f}% L2={rec['final_L2_exact']:5.1f}% "
                    f"L3={rec['final_L3_exact']:5.1f}% OOD2={rec['final_ood_2op_exact']:5.1f}% ({rec['train_sec']:.1f}s)",
                    flush=True,
                )
                del model
                clear_cache(device)
            v_entry["aggregate"] = aggregate_seed_metrics(list(v_entry["per_seed"].values()))
            if not args.smoke:
                save_json_clean(out_path, payload)

    # Compute exact Goldilocks token-speedup multiplier when 2d has both uniform & goldilocks
    ax2d = payload["axes"].get("2d", {})
    if "samp_uniform" in ax2d and "samp_goldilocks" in ax2d:
        u_runs = list(ax2d["samp_uniform"].get("per_seed", {}).values())
        g_runs = list(ax2d["samp_goldilocks"].get("per_seed", {}).values())
        if u_runs and g_runs:
            ms_sorted = sorted(milestones)
            u_curve = [
                sum(r["curve"][str(m)]["avg_L1_L3_exact"] for r in u_runs if str(m) in r["curve"]) / max(1, len(u_runs))
                for m in ms_sorted
            ]
            g_curve = [
                sum(r["curve"][str(m)]["avg_L1_L3_exact"] for r in g_runs if str(m) in r["curve"]) / max(1, len(g_runs))
                for m in ms_sorted
            ]
            target_acc = u_curve[-1]
            # Interpolate tokens needed by Goldilocks to reach uniform's final accuracy
            tok_g = None
            for i in range(len(ms_sorted)):
                if g_curve[i] >= target_acc:
                    if i == 0:
                        tok_g = float(ms_sorted[0])
                    else:
                        a0, a1 = g_curve[i - 1], g_curve[i]
                        t0_m, t1_m = float(ms_sorted[i - 1]), float(ms_sorted[i])
                        frac = (target_acc - a0) / max(1e-6, a1 - a0)
                        tok_g = t0_m + frac * (t1_m - t0_m)
                    break
            payload["goldilocks_speedup"] = {
                "milestones": list(ms_sorted),
                "uniform_mean_avg_L1_L3": [round(x, 2) for x in u_curve],
                "goldilocks_mean_avg_L1_L3": [round(x, 2) for x in g_curve],
                "uniform_final_tokens": int(ms_sorted[-1]),
                "uniform_final_acc": round(target_acc, 2),
                "goldilocks_tokens_to_match_uniform": round(tok_g, 1) if tok_g is not None else None,
                "token_speedup_multiplier": round(float(ms_sorted[-1]) / tok_g, 3) if (tok_g and tok_g > 0) else None,
            }

    payload["total_runtime_sec"] = round(time.perf_counter() - t0, 2)
    if not args.smoke:
        save_json_clean(out_path, payload)
        print(f"[exp2] Saved results -> {out_path.name} ({payload['total_runtime_sec']}s)")
    else:
        print(f"[exp2] SMOKE PASSED in {payload['total_runtime_sec']}s")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Philosopher v2 Exp2: Extreme Token-Efficiency Curves")
    parser.add_argument("--axes", type=str, default="2a,2b,2c,2d")
    parser.add_argument("--milestones", type=str, default="50000,150000,500000,1500000")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--topology", choices=("unshared_4L", "looped_2x4"), default="unshared_4L")
    parser.add_argument("--curated-dir", type=str, default="")
    parser.add_argument("--seeds", type=str, default="")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run_exp2(args)


if __name__ == "__main__":
    main()
