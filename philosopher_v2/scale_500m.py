"""Philosopher v3.0 500M-Scale Flagship Architectures, V=4096 Tokenizer & M4 Pro BF16 Primitives.

Built strictly as a brand-new module alongside existing ``philosopher_v2/*`` files
(importing existing primitives read-only, ZERO modifications to prior modules), providing:

  1. **Forensic ``verifiable_frontier`` Analyzer & ``V = 4096`` ``superbpe_op_atomic_v3``:**
     - Quantifies upstream 531-char prompt truncation vs information-complete solvable items,
       cluster-split template isolation, and token-length compression (`V=1024 -> V=4096`).
     - Preserves 100% of Philosopher's atomic reasoning operators (`MULTI_CHAR_ATOMICS` +
       digits/boundaries) while compressing English/math/JSON traces tightly into `< 512` tokens.
     - Provides a strictly zero-leakage general algorithmic/JSON transfer curriculum and
       a clean self-contained held-out verifiable benchmark (`verifiable_clean_v3`).

  2. **Apple M4 Pro 24 GB-Safe 500M Training Primitives:**
     - Per-block activation / gradient checkpointing (`torch.utils.checkpoint.checkpoint`,
       ``use_reentrant=False``) returning explicit tensor tuples for exact autograd through
       Wreath regularizers AND MoE auxiliary losses.
     - Pure-BF16 heavy weight matrices + BF16 gradients + **``BF16MuonAdamW``** (1-buffer
       BF16 Nesterov momentum + FP32 Newton-Schulz5 for BOTH 2D linear and 3D ``[E, out, in]``
       MoE expert tensors + unbiased zero-overhead IEEE-754 bitwise stochastic rounding),
       keeping static training state for 500M parameters under ``~3.0 GiB``!
     - Bucket-padded AR decode + O(T) DeltaNet/KV cached decode (zero Apple ``MPSGraph``
       dynamic-shape memory leaks).
     - BF16 weight-only ``weights_only=True`` checkpoints (`~1.0 GB` per 500M model) with
       atomic rolling writes and privacy-audited ``.json`` sidecars.

  3. **Two Verified ``~500M``-Parameter Philosopher v3.0 Flagship Architectures:**
     - ``v3_500m_moe_wreath`` (`~500.8M` total unique params, `~82.4M` active params/token):
       16L 3:1 Hybrid Chunkwise WY DeltaNet / Full Causal RoPE Attention + **Wreath v1.2
       Prime-Power CRT Clock & 2-Stage Unsigned Swap-Box** + **Fine-Grained Sparse SwiGLU MoE**
       (`16` routed experts, `top-2`, fixed-capacity fused ``bmm`` dispatch, Switch LB-loss +
       ST-MoE Z-loss) + intermediate state probes + native confidence & abstention heads.
     - ``v3_500m_dense`` (`~502.2M` dense active params):
       24L 3:1 Hybrid Chunkwise WY DeltaNet / Full Causal RoPE Attention + Dense SwiGLU +
       **Net2Net function-preserving wider+deeper upcycling** from its half-width/half-depth
       ``v3_65m_dense_seed`` parent (`65.4M -> 502.2M` with exact logit preservation!).
"""

from __future__ import annotations

import collections
import dataclasses
import gc
import json
import math
import random
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_checkpoint

from philosopher_v2.blocks import ConfidenceHead, apply_rope
from philosopher_v2.checkpoint import assert_privacy_clean, save_json_clean, to_json_primitives
from philosopher_v2.config import PhilosopherV2Config
from philosopher_v2.curated_data import (
    CuratedDatasetBundle,
    jaccard_similarity,
    normalize_text,
    word_token_set,
)
from philosopher_v2.eval_bridge import load_python_stdlib_texts
from philosopher_v2.models import ForwardOutput, GenerationOutput, LogProbOutput
from philosopher_v2.ood_benchmarks import (
    collect_banned_exam_prompts,
    generate_id_training_item,
    load_fixed_exam_v1,
)
from philosopher_v2.process_verifier import verify_trace
from philosopher_v2.quantization import cast_precision, fp8_linear, fp8_matmul, quantize_fp8_e4m3
from philosopher_v2.tokenizers import (
    MULTI_CHAR_ATOMICS,
    PhilosopherV2Tokenizer,
)
from philosopher_v2.wreath_gears import (
    LayerRole,
    WreathV2Layer,
    _cast_scan_tensor,
    _thin_op_boundaries,
    apply_address_deadzone,
    apply_alpha_gate,
    apply_deadzone_gate,
    chunk_parallel_delta_scan,
    chunk_parallel_scalar_affine_scan,
    rot2d,
    sequential_delta_scan,
    snap_rot2d_m,
    snap_to_exact_unsigned_perm,
)

V3_CHECKPOINT_FORMAT_VERSION = "philosopher_v3_ckpt_1"

V3_CORE_ATOMIC_OPS: tuple[str, ...] = (
    "if Ava even then swap Ben,Zoe",
    "if dial even then swap Ava,Ben",
    "if clk even then swap a,b",
    "if a even then swap b,c",
    "tick dial +1",
    "tick dial +2",
    "tick dial +5",
    "tick clk +1",
    "tick clk +2",
    "tick clk +5",
    "tick clk -1",
    "swap Ava,Ben",
    "swap Ben,Zoe",
    "swap a,b",
    "swap b,c",
    "reverse",
    "rotL",
    "swap01",
    "swap12",
    "+1m8",
    "+2m8",
    "if0ev_sw12",
    "+a0m12",
)

V3_SCALE_PRESETS: tuple[str, ...] = (
    "v3_500m_moe_wreath",
    "v3_500m_dense",
    "v3_65m_dense_seed",
)


# =====================================================================
# 1. V=4096 `superbpe_op_atomic_v3` Tokenizer Builder & Verifier
# =====================================================================

def build_superbpe_op_atomic_v3(
    *,
    curated: CuratedDatasetBundle | None = None,
    extra_texts: Sequence[str] = (),
    repo_root: str = ".",
    vocab_size: int = 4096,
    stage1_ratio: float = 0.72,
    min_frequency: int = 2,
    n_proc_per_level: int = 250,
    curated_repeat: int = 3,
    seed: int = 20269,
) -> PhilosopherV2Tokenizer:
    """Builds lossless ``V = 4096`` ``superbpe_op_atomic_v3`` strictly from train/stdlib corpora.

    Zero leakage guarantee: NEVER touches ``fixed_exam.json``, ``verifiable_test``,
    ``ai_think_test``, or ``ood_induce_v2``!
    """
    rng = random.Random(int(seed))
    banned = collect_banned_exam_prompts(repo_root)
    corpus: list[str] = []

    for lv in (1, 2, 3):
        for _ in range(max(1, int(n_proc_per_level))):
            it = generate_id_training_item(rng, lv, banned_prompts=banned)
            corpus.append(
                f"{it['prompt']} <think> {it['think']} </think> <ans> {it['ans']} </ans>"
            )

    if curated is not None:
        cur_rows = list(curated.all_train)
        for _ in range(max(1, int(curated_repeat))):
            for r in cur_rows:
                corpus.append(
                    f"{r['prompt']} <think> {r['think']} </think> <ans> {r['ans']} </ans>"
                )

    for txt in extra_texts:
        if txt:
            corpus.append(str(txt))

    # Balanced stdlib snippet slice (avoids drowning curated English/math vocab)
    stdlib_texts = load_python_stdlib_texts()
    for st in stdlib_texts:
        corpus.append(st[:24000])

    tok = PhilosopherV2Tokenizer.from_corpus(
        corpus,
        mode="superbpe_op_atomic",
        vocab_size=int(vocab_size),
        stage1_ratio=float(stage1_ratio),
        min_frequency=int(min_frequency),
    )
    return tok


def verify_v3_tokenizer_atomics(
    tokenizer: PhilosopherV2Tokenizer,
    sample_texts: Sequence[str] = (),
) -> dict[str, Any]:
    """Verifies 100% single-token op atomicity and 100% lossless roundtrip."""
    broken_ops: list[str] = []
    for op in V3_CORE_ATOMIC_OPS:
        ids = tokenizer.encode(op, add_bos=False, add_eos=False)
        if len(ids) != 1:
            broken_ops.append(op)
    all_multi_ok = all(
        len(tokenizer.encode(op, add_bos=False, add_eos=False)) == 1
        for op in MULTI_CHAR_ATOMICS
    )
    test_strings = list(sample_texts) or [
        "py: set a=3; set b=1; set c=5; set clk=4; tick clk +2; if clk even then swap a,b -> <think> clk=6 even a=1 b=3 c=5 </think> <ans> 1,3,5,6 </ans>",
        'reason: Output raw JSON: {"score": 0.9339, "selected": "ITEM-2"} -> <think> compute 14*17 = 238 </think> <ans> {"score":0.9339,"selected":"ITEM-2"} </ans>',
    ]
    rt_pct = tokenizer.verify_roundtrip(test_strings)
    return {
        "vocab_size": int(tokenizer.vocab_size),
        "core_ops_checked": len(V3_CORE_ATOMIC_OPS),
        "core_ops_100pct_atomic": len(broken_ops) == 0,
        "all_multi_char_atomics_ok": bool(all_multi_ok),
        "broken_ops": broken_ops,
        "roundtrip_pct": round(float(rt_pct), 4),
        "boundary_token_ids": list(tokenizer.boundary_token_ids),
    }


# =====================================================================
# 2. Forensic `verifiable_frontier` Diagnostic & Clean Verifiable Transfer
# =====================================================================

_RPR_TRUNC_PILLARS: frozenset[str] = frozenset(
    {
        "rpr_controller_audit",
        "audit_valid",
        "rpr_level2",
        "rpr_controller_l1",
        "rpr_controller_l2",
        "belief_revision_2turn",
        "realtime_research_citations",
    }
)


def classify_verifiable_row_solvability(row: dict[str, Any]) -> dict[str, Any]:
    """Deterministically classifies whether a ``verifiable_frontier`` item is solvable from its prompt."""
    p = str(row.get("prompt", ""))
    th = str(row.get("think", ""))
    an = str(row.get("ans", ""))
    pil = str(row.get("pillar", ""))
    prompt_len = len(p)
    think_len = len(th)
    truncated_prompt_wall = prompt_len >= 525
    truncated_think_wall = think_len >= 375

    try:
        ans_obj = json.loads(an)
        valid_json = isinstance(ans_obj, dict)
    except Exception:
        ans_obj = {}
        valid_json = False

    keys = set(ans_obj.keys()) if isinstance(ans_obj, dict) else set()
    reasons: list[str] = []

    has_preserved = "preserved" in keys or (
        isinstance(ans_obj.get("answer"), dict) and "preserved" in ans_obj["answer"]
    )
    has_primary = "primary" in keys or (
        isinstance(ans_obj.get("answer"), dict) and "primary" in ans_obj["answer"]
    )
    if has_preserved and not any(tok in p for tok in ("*", "ledger", "Ledger", "preserved")):
        reasons.append("missing_ledger_expr")
    if has_primary:
        if "OPT-A" not in p:
            reasons.append("missing_candidate_options")
        else:
            pre_opt = p.split("OPT-A", 1)[0].lower()
            if not any(kw in pre_opt for kw in ("budget", "limit", "rule", "mode", "profile")):
                reasons.append("missing_constraint_rules")
    if pil in _RPR_TRUNC_PILLARS and truncated_prompt_wall:
        reasons.append("truncated_evidence_or_table")

    missing_keys = [k for k in sorted(keys) if k not in p]
    if not reasons and truncated_prompt_wall and missing_keys:
        reasons.append("missing_required_json_keys")

    if reasons:
        category = (
            "unsolvable_truncated_schema"
            if reasons == ["missing_required_json_keys"]
            else "unsolvable_truncated_input"
        )
        solvable = False
    else:
        category = "solvable_complete"
        solvable = True

    return {
        "solvable": solvable,
        "category": category,
        "reasons": reasons,
        "missing_keys": missing_keys,
        "prompt_chars": prompt_len,
        "think_chars": think_len,
        "ans_chars": len(an),
        "truncated_prompt_wall": truncated_prompt_wall,
        "truncated_think_wall": truncated_think_wall,
        "valid_gold_json": valid_json,
    }


def diagnose_verifiable_frontier(
    bundle: CuratedDatasetBundle,
    *,
    tok_v1024: PhilosopherV2Tokenizer | None = None,
    tok_v4096: PhilosopherV2Tokenizer | None = None,
) -> dict[str, Any]:
    """Produces complete quantitative forensic report on why 1.5M-50M scored 0.00% on verifiable_test."""
    ver_train = bundle.verifiable_train
    ver_test = bundle.verifiable_test

    tr_cls = [classify_verifiable_row_solvability(r) for r in ver_train]
    te_cls = [classify_verifiable_row_solvability(r) for r in ver_test]

    tr_toks = [word_token_set(r["prompt"]) for r in ver_train]
    tr_prefixes = collections.Counter(r["prompt"][:35] for r in ver_train)

    te_max_jacc: list[float] = []
    solvable_max_jacc: list[float] = []
    solvable_same_prefix = 0
    pillar_summary: dict[str, dict[str, Any]] = {}
    tr_pil_cnt = collections.Counter(r["pillar"] for r in ver_train)

    for r, cl in zip(ver_test, te_cls):
        ts = word_token_set(r["prompt"])
        mj = max((jaccard_similarity(ts, tt) for tt in tr_toks), default=0.0)
        te_max_jacc.append(mj)
        if cl["solvable"]:
            solvable_max_jacc.append(mj)
            if tr_prefixes.get(r["prompt"][:35], 0) > 0:
                solvable_same_prefix += 1
        pil = str(r["pillar"])
        ps = pillar_summary.setdefault(
            pil,
            {"test_count": 0, "train_count": int(tr_pil_cnt.get(pil, 0)), "solvable": 0, "truncated_wall": 0},
        )
        ps["test_count"] += 1
        ps["solvable"] += int(cl["solvable"])
        ps["truncated_wall"] += int(cl["truncated_prompt_wall"])

    def _tok_stats(tok: PhilosopherV2Tokenizer | None) -> dict[str, Any] | None:
        if tok is None or not ver_test:
            return None
        p_l = [len(tok.encode(r["prompt"])) for r in ver_test]
        t_l = [len(tok.encode(r["think"])) for r in ver_test]
        a_l = [len(tok.encode(r["ans"])) for r in ver_test]
        tot_l = [p + t + a + 6 for p, t, a in zip(p_l, t_l, a_l)]
        tot_b = sum(len((r["prompt"] + r["think"] + r["ans"]).encode("utf-8")) for r in ver_test)
        ai_rows = bundle.ai_think_test or bundle.ai_think_train[:40]
        ai_l = [len(tok.encode(r["prompt"] + r["think"] + r["ans"])) for r in ai_rows]
        ai_b = sum(len((r["prompt"] + r["think"] + r["ans"]).encode("utf-8")) for r in ai_rows)
        return {
            "vocab_size": int(tok.vocab_size),
            "ver_test_prompt_tok_median": round(float(statistics.median(p_l)), 1),
            "ver_test_think_tok_median": round(float(statistics.median(t_l)), 1),
            "ver_test_ans_tok_median": round(float(statistics.median(a_l)), 1),
            "ver_test_total_tok_median": round(float(statistics.median(tot_l)), 1),
            "ver_test_total_tok_max": int(max(tot_l)),
            "ver_test_over_512_tok": int(sum(1 for x in tot_l if x > 512)),
            "ver_test_bytes_per_tok": round(tot_b / max(1, sum(tot_l)), 4),
            "ai_test_bytes_per_tok": round(ai_b / max(1, sum(ai_l)), 4),
        }

    n_te = max(1, len(ver_test))
    n_solv = sum(1 for c in te_cls if c["solvable"])
    n_unsolv_in = sum(1 for c in te_cls if c["category"] == "unsolvable_truncated_input")
    n_unsolv_sch = sum(1 for c in te_cls if c["category"] == "unsolvable_truncated_schema")

    tok1024_info = _tok_stats(tok_v1024)
    tok4096_info = _tok_stats(tok_v4096)
    compression_gain = None
    if tok1024_info is not None and tok4096_info is not None:
        compression_gain = round(
            tok4096_info["ver_test_bytes_per_tok"] / max(1e-6, tok1024_info["ver_test_bytes_per_tok"]),
            4,
        )

    return {
        "ver_train_count": len(ver_train),
        "ver_test_count": len(ver_test),
        "ver_train_solvable_count": int(sum(1 for c in tr_cls if c["solvable"])),
        "ver_train_truncated_wall_count": int(sum(1 for c in tr_cls if c["truncated_prompt_wall"])),
        "ver_test_solvable_count": int(n_solv),
        "ver_test_solvable_ceiling_pct": round(100.0 * n_solv / n_te, 2),
        "ver_test_unsolvable_truncated_input_count": int(n_unsolv_in),
        "ver_test_unsolvable_truncated_schema_count": int(n_unsolv_sch),
        "ver_test_truncated_wall_count": int(sum(1 for c in te_cls if c["truncated_prompt_wall"])),
        "ver_test_all_max_jaccard_median": round(float(statistics.median(te_max_jacc)), 4) if te_max_jacc else 0.0,
        "ver_test_solvable_max_jaccard_median": round(float(statistics.median(solvable_max_jacc)), 4) if solvable_max_jacc else 0.0,
        "ver_test_solvable_same_prefix_in_train": int(solvable_same_prefix),
        "tokenizer_v1024": tok1024_info,
        "tokenizer_v4096": tok4096_info,
        "v4096_vs_v1024_compression_ratio": compression_gain,
        "pillar_breakdown": dict(sorted(pillar_summary.items(), key=lambda kv: -kv[1]["test_count"])),
        "root_causes": [
            f"Upstream 531-char truncation destroys solvability on {n_unsolv_in + n_unsolv_sch}/{len(ver_test)} ({100.0 * (n_unsolv_in + n_unsolv_sch) / n_te:.1f}%) of ver_test ({n_unsolv_in} missing inputs/options/ledgers + {n_unsolv_sch} missing JSON keys), capping ANY oracle at {100.0 * n_solv / n_te:.2f}%.",
            f"Whole-cluster Jaccard>=0.70 split leaves {solvable_same_prefix}/{n_solv} same-prefix training examples for solvable ver_test items (median max-Jaccard vs ver_train = {statistics.median(solvable_max_jacc) if solvable_max_jacc else 0.0:.3f}).",
            "exp6 used attn_window=24 on 1-in-4 attention layers, making <think>/<ans> attention-blind to prompt numbers & JSON schema keys 200+ tokens earlier.",
            "exp6 V=1024 tokenizer shattered English/math into ~1.70 B/tok (528 median tokens) and under-epoched ver_train (~0.55 epochs at 50M with 0.35 loss weight), causing schema hallucination from unrelated ver_train templates.",
        ],
    }


# General-purpose, strictly zero-leakage verifiable JSON reasoning generator
# (Completely disjoint domains, nouns, and JSON keys from `verifiable_test`!)
_TRAIN_KEY_SETS = (
    ("alpha_total", "beta_delta", "ratio_val"),
    ("sum_units", "net_margin", "share_pct"),
    ("score_a", "score_b", "best_tag"),
    ("final_reg", "step_cnt", "parity_ok"),
    ("dot_prod", "norm_sq", "scaled_sum"),
    ("true_cnt", "all_hold", "any_hold"),
)
_EVAL_KEY_SETS = (
    ("total_qty", "diff_qty", "frac_val"),
    ("gross_val", "saved_val", "eff_ratio"),
    ("top_code", "top_avg", "pass_cnt"),
    ("end_val", "ops_run", "is_even"),
    ("inner_v", "sq_len", "mix_v"),
    ("sat_rows", "maj_flag", "xor_flag"),
)
_EVAL_KEY_FLAT = frozenset(k for tup in _EVAL_KEY_SETS for k in tup)
_TRAIN_KEY_PREFIXES = (
    "alpha", "beta", "gamma", "delta", "sum", "net", "rem", "base",
    "peak", "core", "span", "grid", "slot", "unit", "batch", "item",
    "lane", "rank", "mark", "cell", "node", "edge", "step", "rate",
)
_TRAIN_KEY_SUFFIXES = (
    "num", "cnt", "val", "out", "res", "sum", "gap", "pct",
    "tag", "id", "ok", "bit", "chk", "avg", "lim", "cap",
)


def _sample_train_keys(rng: random.Random, fam_idx: int) -> tuple[str, str, str]:
    """Samples 3 randomized training-only JSON keys strictly disjoint from `_EVAL_KEY_SETS`."""
    if rng.random() < 0.25:
        return _TRAIN_KEY_SETS[fam_idx]
    keys: list[str] = []
    while len(keys) < 3:
        cand = f"{rng.choice(_TRAIN_KEY_PREFIXES)}_{rng.choice(_TRAIN_KEY_SUFFIXES)}"
        if cand not in keys and cand not in _EVAL_KEY_FLAT:
            keys.append(cand)
    return (keys[0], keys[1], keys[2])


def generate_general_verifiable_item(
    rng: random.Random,
    *,
    split: Literal["train", "eval"] = "train",
    family: str | None = None,
) -> dict[str, Any]:
    """Generates a self-contained deterministic verifiable math/logic/JSON reasoning task.

    Strictly disjoint from ``verifiable_frontier`` test templates (different domains,
    formulas, entity IDs, and key names) to teach prompt-conditioned JSON schema copying,
    exact arithmetic, table constraint filtering, and register/logic tracing.
    """
    fams = (
        "arith_json",
        "ratio_json",
        "table_filter_json",
        "mod_stack_json",
        "vec_dot_json",
        "bool_count_json",
    )
    fam = family if family in fams else rng.choice(fams)
    ksets = tuple(_sample_train_keys(rng, i) for i in range(6)) if split == "train" else _EVAL_KEY_SETS

    if fam == "arith_json":
        k1, k2, k3 = ksets[0]
        a, b = rng.randint(4, 19), rng.randint(3, 18)
        c, d = rng.randint(3, 17), rng.randint(2, 16)
        sub = rng.randint(5, 45)
        p1 = a * b
        p2 = c * d
        tot = p1 + p2
        net = tot - sub
        rat = round(net / float(max(1, tot)), 4)
        noun = rng.choice(["crates", "packets", "tiles", "bolts"] if split == "train" else ["drums", "ribbons", "spools"])
        prompt = (
            f"reason: Warehouse tally for {noun}: batch one has {a} rows of {b}, batch two has {c} rows of {d}, "
            f"and {sub} damaged {noun} are removed. Compute `{k1} = {a}*{b} + {c}*{d}`, "
            f"`{k2} = {k1} - {sub}`, and `{k3} = round({k2} / {k1}, 4)`. "
            f'Return ONLY JSON: {{"{k1}": <int>, "{k2}": <int>, "{k3}": <float>}}. ->'
        )
        think = (
            f"Compute {a}*{b}={p1} and {c}*{d}={p2}; sum {p1}+{p2}={tot} ({k1}). "
            f"Subtract {sub}: {tot}-{sub}={net} ({k2}). Ratio {net}/{tot}={rat} ({k3})."
        )
        ans = json.dumps({k1: tot, k2: net, k3: rat}, separators=(",", ":"), sort_keys=True)
        return {"domain": "ai_verifiable", "pillar": "general_arith_json", "level": 2, "prompt": prompt, "think": think, "ans": ans, "source": f"synthetic_general_{split}"}

    if fam == "ratio_json":
        k1, k2, k3 = ksets[1]
        unit_sz = rng.choice([8, 16, 32, 64, 100])
        n_full = rng.randint(3, 12)
        n_part = rng.randint(1, n_full - 1)
        gross = n_full * unit_sz
        used = n_part * unit_sz
        saved = gross - used
        frac = round(saved / float(gross), 4)
        prompt = (
            f"reason: A buffer allocates {n_full} blocks of size {unit_sz} each (`{k1}`), "
            f"while a streaming pass only holds {n_part} blocks at once (`used = {used}`). "
            f"Compute `{k1}`, `{k2} = {k1} - {used}`, and `{k3} = round({k2} / {k1}, 4)`. "
            f'Return ONLY JSON: {{"{k1}": <int>, "{k2}": <int>, "{k3}": <float>}}. ->'
        )
        think = (
            f"Full allocation {n_full}*{unit_sz}={gross} ({k1}). "
            f"Streaming uses {n_part}*{unit_sz}={used}, saving {gross}-{used}={saved} ({k2}). "
            f"Fraction {saved}/{gross}={frac} ({k3})."
        )
        ans = json.dumps({k1: gross, k2: saved, k3: frac}, separators=(",", ":"), sort_keys=True)
        return {"domain": "ai_verifiable", "pillar": "general_ratio_json", "level": 2, "prompt": prompt, "think": think, "ans": ans, "source": f"synthetic_general_{split}"}

    if fam == "table_filter_json":
        k_tag, k_avg, k_cnt = (ksets[2][2], ksets[2][0], ksets[2][1]) if split == "train" else ksets[2]
        prefix = "UNIT" if split == "train" else "NODE"
        labels = [f"{prefix}-{i}" for i in range(1, 5)]
        min_x = rng.randint(50, 70)
        max_cost = rng.randint(40, 60)
        rows = []
        passing = []
        # Guarantee at least 1 passing candidate with unique best avg
        for idx, lab in enumerate(labels):
            if idx == 0:
                x = rng.randint(min_x + 2, min_x + 25)
                y = rng.randint(min_x + 2, min_x + 25)
                cost = rng.randint(20, max_cost - 2)
            else:
                x = rng.randint(min_x - 15, min_x + 25)
                y = rng.randint(min_x - 15, min_x + 25)
                cost = rng.randint(20, max_cost + 15)
            avg = round(0.5 * (x + y), 2)
            ok = (x >= min_x) and (y >= min_x) and (cost <= max_cost)
            rows.append((lab, x, y, cost, avg, ok))
            if ok:
                passing.append((avg, lab))
        rng.shuffle(rows)
        passing.sort(key=lambda t: (-t[0], t[1]))
        best_avg, best_lab = passing[0]
        row_strs = "; ".join(f"{l}: speed={x}, qual={y}, cost={c}" for l, x, y, c, _, _ in rows)
        prompt = (
            f"reason: Filter items requiring speed>={min_x}, qual>={min_x}, cost<={max_cost}, "
            f"and select the passing item maximizing `avg = round((speed + qual) / 2, 2)`. "
            f"Items: {row_strs}. "
            f'Return ONLY JSON: {{"{k_tag}": "<id>", "{k_avg}": <float>, "{k_cnt}": <int>}}. ->'
        )
        checks = "; ".join(
            f"{l}({'PASS avg=' + str(av) if ok else 'FAIL'})" for l, _, _, _, av, ok in rows
        )
        think = f"Check floors speed>={min_x}, qual>={min_x}, cost<={max_cost}: {checks}. Passing={len(passing)}, winner={best_lab} ({best_avg})."
        ans = json.dumps({k_tag: best_lab, k_avg: best_avg, k_cnt: len(passing)}, separators=(",", ":"), sort_keys=True)
        return {"domain": "ai_verifiable", "pillar": "general_table_json", "level": 2, "prompt": prompt, "think": think, "ans": ans, "source": f"synthetic_general_{split}"}

    if fam == "mod_stack_json":
        k_val, k_ops, k_par = ksets[3]
        mod_m = rng.choice([10, 12, 16, 20])
        val = rng.randint(1, mod_m - 1)
        n_ops = rng.randint(3, 4)
        ops_desc = []
        trace_desc = [f"start={val}"]
        cur = val
        for _ in range(n_ops):
            kind = rng.choice(["ADD", "MUL", "SUB"])
            k_num = rng.randint(2, 5)
            ops_desc.append(f"{kind} {k_num}")
            if kind == "ADD":
                cur = (cur + k_num) % mod_m
            elif kind == "MUL":
                cur = (cur * k_num) % mod_m
            else:
                cur = (cur - k_num) % mod_m
            trace_desc.append(f"{kind} {k_num}->{cur}")
        is_ev = (cur % 2) == 0
        prompt = (
            f"reason: Modular register starts at `r = {val}` modulo `{mod_m}`. "
            f"Execute in order: `{' ; '.join(ops_desc)}` (reducing mod `{mod_m}` after each step). "
            f"Compute final `{k_val}`, step count `{k_ops}`, and boolean `{k_par}` (`{k_val} % 2 == 0`). "
            f'Return ONLY JSON: {{"{k_val}": <int>, "{k_ops}": <int>, "{k_par}": <bool>}}. ->'
        )
        think = f"Trace mod {mod_m}: {', '.join(trace_desc)}. Final {k_val}={cur}, even={is_ev}."
        ans = json.dumps({k_val: cur, k_ops: n_ops, k_par: is_ev}, separators=(",", ":"), sort_keys=True)
        return {"domain": "ai_verifiable", "pillar": "general_mod_json", "level": 2, "prompt": prompt, "think": think, "ans": ans, "source": f"synthetic_general_{split}"}

    if fam == "vec_dot_json":
        k_dot, k_nsq, k_mix = ksets[4]
        u = [rng.randint(-5, 6) for _ in range(3)]
        v = [rng.randint(-5, 6) for _ in range(3)]
        dot = sum(a * b for a, b in zip(u, v))
        nsq = sum(a * a for a in u)
        mix = dot + nsq
        prompt = (
            f"reason: Given vectors `u = {u}` and `v = {v}`, compute `{k_dot} = u . v`, "
            f"`{k_nsq} = ||u||_2^2`, and `{k_mix} = {k_dot} + {k_nsq}`. "
            f'Return ONLY JSON: {{"{k_dot}": <int>, "{k_nsq}": <int>, "{k_mix}": <int>}}. ->'
        )
        terms = "+".join(f"({a}*{b})" for a, b in zip(u, v))
        sq_terms = "+".join(f"{a*a}" for a in u)
        think = f"Dot: {terms}={dot}. NormSq: {sq_terms}={nsq}. Sum: {dot}+{nsq}={mix}."
        ans = json.dumps({k_dot: dot, k_nsq: nsq, k_mix: mix}, separators=(",", ":"), sort_keys=True)
        return {"domain": "ai_verifiable", "pillar": "general_vec_json", "level": 2, "prompt": prompt, "think": think, "ans": ans, "source": f"synthetic_general_{split}"}

    # bool_count_json
    k_cnt, k_f1, k_f2 = ksets[5]
    a, b, c = rng.randint(0, 1), rng.randint(0, 1), rng.randint(0, 1)
    cnt = a + b + c
    f1 = cnt >= 2 if split == "eval" else (cnt == 3)
    f2 = (cnt % 2 == 1) if split == "eval" else (cnt >= 1)
    desc_f1 = "at least 2 bits are 1" if split == "eval" else "all 3 bits are 1"
    desc_f2 = "XOR parity is 1" if split == "eval" else "at least 1 bit is 1"
    prompt = (
        f"reason: Given binary flags `p={a}, q={b}, r={c}`, compute `{k_cnt} = p + q + r`, "
        f"`{k_f1}` ({desc_f1}), and `{k_f2}` ({desc_f2}). "
        f'Return ONLY JSON: {{"{k_cnt}": <int>, "{k_f1}": <bool>, "{k_f2}": <bool>}}. ->'
    )
    think = f"Sum p+q+r={a}+{b}+{c}={cnt}; {k_f1}={f1}; {k_f2}={f2}."
    ans = json.dumps({k_cnt: cnt, k_f1: f1, k_f2: f2}, separators=(",", ":"), sort_keys=True)
    return {"domain": "ai_verifiable", "pillar": "general_bool_json", "level": 2, "prompt": prompt, "think": think, "ans": ans, "source": f"synthetic_general_{split}"}


def build_general_verifiable_pool(
    n_items: int,
    *,
    seed: int = 20269,
    split: Literal["train", "eval"] = "train",
    banned_prompts: Sequence[str] = (),
    jaccard_limit: float = 0.55,
) -> list[dict[str, Any]]:
    """Builds a deduplicated, strictly zero-leakage general verifiable reasoning pool."""
    rng = random.Random(int(seed))
    banned_norm = {normalize_text(p) for p in banned_prompts if p}
    banned_toks = [word_token_set(p) for p in sorted(banned_norm)]
    seen: set[str] = set()
    items: list[dict[str, Any]] = []
    attempts = 0
    max_attempts = max(100, n_items * 15)
    while len(items) < n_items and attempts < max_attempts:
        attempts += 1
        it = generate_general_verifiable_item(rng, split=split)
        np_ = normalize_text(it["prompt"])
        if np_ in seen or np_ in banned_norm:
            continue
        ts = word_token_set(it["prompt"])
        if any(jaccard_similarity(ts, bt) >= jaccard_limit for bt in banned_toks):
            continue
        seen.add(np_)
        items.append(it)
    return items


def score_verifiable_predictions(
    items: Sequence[dict[str, Any]],
    pred_pairs: Sequence[tuple[str, str]],
) -> dict[str, Any]:
    """Multi-metric verifiable evaluator decomposing strict, solvable-subset, JSON, schema & field accuracy."""
    if not items:
        return {
            "n": 0,
            "strict_exact_pct": 0.0,
            "ans_exact_pct": 0.0,
            "proc_valid_pct": 0.0,
            "json_valid_pct": 0.0,
            "schema_key_match_pct": 0.0,
            "field_exact_pct": 0.0,
            "solvable_n": 0,
            "solvable_strict_exact_pct": 0.0,
            "solvable_schema_key_match_pct": 0.0,
            "unsolvable_n": 0,
            "unsolvable_strict_exact_pct": 0.0,
        }

    strict_ok = 0
    ans_ok = 0
    proc_ok = 0
    json_ok = 0
    schema_ok = 0
    field_hits = 0
    field_tot = 0

    solv_n = 0
    solv_strict = 0
    solv_schema = 0
    unsolv_n = 0
    unsolv_strict = 0

    for it, (th, an) in zip(items, pred_pairs):
        vr = verify_trace(
            it["prompt"], th, an, known_gold=it.get("ans"), mode="process_strict"
        )
        strict_ok += int(vr.accepted)
        ans_ok += int(vr.ans_ok)
        proc_ok += int(vr.proc_ok)

        cl = classify_verifiable_row_solvability(it)
        if cl["solvable"]:
            solv_n += 1
            solv_strict += int(vr.accepted)
        else:
            unsolv_n += 1
            unsolv_strict += int(vr.accepted)

        gold_obj = None
        pred_obj = None
        try:
            gold_obj = json.loads(str(it.get("ans", "")))
        except Exception:
            gold_obj = None
        try:
            pred_obj = json.loads(an)
            if isinstance(pred_obj, dict):
                json_ok += 1
        except Exception:
            pred_obj = None

        if isinstance(gold_obj, dict):
            g_keys = set(gold_obj.keys())
            field_tot += len(g_keys)
            if isinstance(pred_obj, dict):
                if set(pred_obj.keys()) == g_keys:
                    schema_ok += 1
                    if cl["solvable"]:
                        solv_schema += 1
                for k, gv in gold_obj.items():
                    if k in pred_obj and pred_obj[k] == gv:
                        field_hits += 1

    n = len(items)
    return {
        "n": n,
        "strict_exact_pct": round(100.0 * strict_ok / n, 2),
        "ans_exact_pct": round(100.0 * ans_ok / n, 2),
        "proc_valid_pct": round(100.0 * proc_ok / n, 2),
        "json_valid_pct": round(100.0 * json_ok / n, 2),
        "schema_key_match_pct": round(100.0 * schema_ok / n, 2),
        "field_exact_pct": round(100.0 * field_hits / max(1, field_tot), 2),
        "solvable_n": solv_n,
        "solvable_strict_exact_pct": round(100.0 * solv_strict / max(1, solv_n), 2),
        "solvable_schema_key_match_pct": round(100.0 * solv_schema / max(1, solv_n), 2),
        "unsolvable_n": unsolv_n,
        "unsolvable_strict_exact_pct": round(100.0 * unsolv_strict / max(1, unsolv_n), 2),
    }


# =====================================================================
# 3. Pure-BF16 Primitives, Stochastic Rounding & BF16 Single-Buffer Muon
# =====================================================================

def bf16_stochastic_round(x_f32: torch.Tensor) -> torch.Tensor:
    """Zero-overhead unbiased IEEE-754 float32 -> bfloat16 stochastic rounding (CPU & MPS safe)."""
    finite = torch.isfinite(x_f32)
    safe = torch.where(finite, x_f32, torch.zeros_like(x_f32))
    bits = safe.view(torch.int32)
    rand_u16 = torch.randint(0, 65536, safe.shape, dtype=torch.int32, device=safe.device)
    rounded_bits = (bits + rand_u16) & (~0xFFFF)
    out = rounded_bits.view(torch.float32).to(torch.bfloat16)
    return torch.where(finite, out, x_f32.to(torch.bfloat16))


def zeropower_via_newtonschulz5_batched(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Quintic Newton-Schulz5 orthogonalization supporting BOTH 2D `[r, c]` and 3D `[E, r, c]`."""
    if G.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D tensor for Newton-Schulz, got {tuple(G.shape)}")
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    transposed = X.shape[-2] > X.shape[-1]
    if transposed:
        X = X.transpose(-2, -1)
    norms = X.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-7)
    X = X / norms
    for _ in range(int(steps)):
        A = torch.matmul(X, X.transpose(-2, -1))
        B = b * A + c * torch.matmul(A, A)
        X = a * X + torch.matmul(B, X)
    if transposed:
        X = X.transpose(-2, -1)
    return X


def partition_v3_muon_params(
    model: nn.Module,
    min_matrix_dim: int = 8,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Partitions unique trainable params into Muon (2D hidden + 3D MoE experts) vs AdamW (other)."""
    muon_params: list[nn.Parameter] = []
    adamw_params: list[nn.Parameter] = []
    seen: set[int] = set()

    exclude_substrings = (
        "emb",
        "head",
        "norm",
        "engram",
        "probe",
        "c_probes",
        "router",
        "alpha_proj",
        "beta_proj",
        "c_beta",
        "w_clk",
        "w_hh_b",
        "c_hh_b",
        "clk_out_proj",
        "conf_head",
        "abstain_head",
        "depth_emb",
    )

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen:
            continue
        seen.add(pid)
        lname = name.lower()
        is_excluded = any(sub in lname for sub in exclude_substrings)
        if not is_excluded and param.ndim == 2 and min(param.shape[0], param.shape[1]) >= min_matrix_dim:
            muon_params.append(param)
        elif not is_excluded and param.ndim == 3 and min(param.shape[1], param.shape[2]) >= min_matrix_dim:
            muon_params.append(param)
        else:
            adamw_params.append(param)
    return muon_params, adamw_params


class BF16MuonAdamW(torch.optim.Optimizer):
    """Memory-lean BF16 Single-Buffer Muon (2D + 3D MoE) + FP32 AdamW with Stochastic Rounding.

    Memory footprint for 500M parameters (~490M Muon BF16 + ~10M AdamW FP32):
      - Weights: ~0.95 GiB (BF16 hidden/experts + FP32 emb/norms/wreath/routers)
      - Grads:   ~0.95 GiB
      - States:  ~0.91 GiB (1 BF16 momentum buffer for Muon) + ~0.08 GiB (FP32 AdamW m,v)
      - Total static state: ~2.9 GiB (vs ~7.5 GiB FP32 AdamW)!
    """

    def __init__(
        self,
        param_groups: list[dict[str, Any]],
        lr: float = 1.0e-3,
        muon_lr: float = 5.0e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        bf16_momentum: bool = True,
        stochastic_rounding: bool = True,
    ) -> None:
        defaults = dict(
            lr=lr,
            muon_lr=muon_lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            use_muon=False,
            bf16_momentum=bf16_momentum,
            stochastic_rounding=stochastic_rounding,
        )
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure: Callable[[], torch.Tensor] | None = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            use_muon = bool(group.get("use_muon", False))
            wd = float(group["weight_decay"])
            use_sr = bool(group.get("stochastic_rounding", True))
            bf16_mom = bool(group.get("bf16_momentum", True))

            if use_muon:
                lr = float(group["lr"])
                mom = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                ns_steps = int(group["ns_steps"])

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    if g.ndim not in (2, 3):
                        continue
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        buf_dtype = torch.bfloat16 if (bf16_mom and p.dtype == torch.bfloat16) else torch.float32
                        state["momentum_buffer"] = torch.zeros_like(p, dtype=buf_dtype)
                    buf = state["momentum_buffer"]

                    g_f32 = g.float()
                    buf_f32 = buf.float().mul_(mom).add_(g_f32)
                    if buf.dtype == torch.bfloat16:
                        buf.copy_(bf16_stochastic_round(buf_f32) if use_sr else buf_f32.to(torch.bfloat16))
                    else:
                        buf.copy_(buf_f32)

                    upd_in = g_f32.add(buf_f32, alpha=mom) if nesterov else buf_f32
                    ortho = zeropower_via_newtonschulz5_batched(upd_in, steps=ns_steps)
                    rows, cols = float(p.shape[-2]), float(p.shape[-1])
                    scale = math.sqrt(max(1.0, rows / max(1.0, cols)))

                    p_f32 = p.float()
                    if wd != 0.0:
                        p_f32.mul_(1.0 - lr * wd)
                    p_f32.add_(ortho, alpha=-lr * scale)

                    if p.dtype == torch.bfloat16:
                        p.copy_(bf16_stochastic_round(p_f32) if use_sr else p_f32.to(torch.bfloat16))
                    else:
                        p.copy_(p_f32.to(p.dtype))
            else:
                lr = float(group["lr"])
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g_f32 = p.grad.float()
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)

                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    state["step"] += 1
                    step_t = state["step"]

                    p_f32 = p.float()
                    if wd != 0.0 and p.ndim >= 2:
                        p_f32.mul_(1.0 - lr * wd)

                    exp_avg.mul_(beta1).add_(g_f32, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g_f32, g_f32, value=1.0 - beta2)

                    bc1 = 1.0 - beta1**step_t
                    bc2 = 1.0 - beta2**step_t
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    p_f32.addcdiv_(exp_avg, denom, value=-lr / bc1)

                    if p.dtype == torch.bfloat16:
                        p.copy_(bf16_stochastic_round(p_f32) if use_sr else p_f32.to(torch.bfloat16))
                    else:
                        p.copy_(p_f32.to(p.dtype))

        return loss


def build_v3_optimizer(
    model: nn.Module,
    *,
    lr: float = 8.0e-4,
    muon_lr: float | None = None,
    weight_decay: float = 0.01,
    bf16_momentum: bool = True,
    stochastic_rounding: bool = True,
) -> BF16MuonAdamW:
    """Constructs memory-lean ``BF16MuonAdamW`` for 500M Philosopher v3.0 models."""
    m_params, a_params = partition_v3_muon_params(model)
    eff_muon_lr = float(muon_lr) if muon_lr is not None else float(lr * 5.0)
    groups: list[dict[str, Any]] = []
    if m_params:
        groups.append(
            {
                "params": m_params,
                "use_muon": True,
                "lr": eff_muon_lr,
                "momentum": 0.95,
                "nesterov": True,
                "ns_steps": 5,
                "weight_decay": weight_decay,
                "bf16_momentum": bf16_momentum,
                "stochastic_rounding": stochastic_rounding,
            }
        )
    if a_params:
        groups.append(
            {
                "params": a_params,
                "use_muon": False,
                "lr": lr,
                "betas": (0.9, 0.95),
                "weight_decay": weight_decay,
                "stochastic_rounding": stochastic_rounding,
            }
        )
    return BF16MuonAdamW(
        groups,
        lr=lr,
        muon_lr=eff_muon_lr,
        weight_decay=weight_decay,
        bf16_momentum=bf16_momentum,
        stochastic_rounding=stochastic_rounding,
    )


# =====================================================================
# 4. BF16-Native Building Blocks & Sparse SwiGLU MoE (MPS-Safe!)
# =====================================================================

class BF16Linear(nn.Module):
    """Dtype-safe Linear supporting BF16 weights on CPU & MPS with FP32/BF16/FP8_sim overrides."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        weight_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty((self.out_features, self.in_features), dtype=weight_dtype))
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_features, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(
        self, x: torch.Tensor, precision_override: str | None = None
    ) -> torch.Tensor:
        if precision_override == "fp8_sim":
            b_cast = self.bias.to(x.dtype) if self.bias is not None else None
            return fp8_linear(x, self.weight.to(x.dtype), b_cast, use_ste=self.training)
        if precision_override == "fp32":
            b_f = self.bias.float() if self.bias is not None else None
            return F.linear(x.float(), self.weight.float(), b_f).to(x.dtype)
        w_dt = torch.bfloat16 if precision_override == "bf16" else self.weight.dtype
        b_c = self.bias.to(w_dt) if self.bias is not None else None
        y = F.linear(x.to(w_dt), self.weight.to(w_dt), b_c)
        return y.to(x.dtype)


class BF16FastWeightLinear(nn.Module):
    """BF16-native FastWeightLinear supporting 2D/3D WSP low-rank deltas & FP8/BF16/FP32 overrides."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        weight_dtype: torch.dtype = torch.bfloat16,
        init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.linear = nn.Linear(self.in_features, self.out_features, bias=bias)
        nn.init.normal_(self.linear.weight, mean=0.0, std=float(init_std))
        if weight_dtype == torch.bfloat16:
            self.linear.weight.data = self.linear.weight.data.to(torch.bfloat16)
            if self.linear.bias is not None:
                self.linear.bias.data = self.linear.bias.data.to(torch.bfloat16)
        self._backup_weight: torch.Tensor | None = None

    @property
    def weight(self) -> nn.Parameter:
        return self.linear.weight

    @property
    def bias(self) -> nn.Parameter | None:
        return self.linear.bias

    def forward(
        self,
        x: torch.Tensor,
        delta: tuple[torch.Tensor, torch.Tensor] | None = None,
        precision_override: str | None = None,
    ) -> torch.Tensor:
        w = self.linear.weight
        b = self.linear.bias
        if precision_override == "fp8_sim":
            y = fp8_linear(
                x, w.to(x.dtype), b.to(x.dtype) if b is not None else None, use_ste=self.training
            )
        elif precision_override == "fp32":
            y = F.linear(x.float(), w.float(), b.float() if b is not None else None).to(x.dtype)
        else:
            w_dt = torch.bfloat16 if precision_override == "bf16" else w.dtype
            y = F.linear(
                x.to(w_dt), w.to(w_dt), b.to(w_dt) if b is not None else None
            ).to(x.dtype)

        if delta is None:
            return y

        A, B_mat = delta
        if A.ndim == 2 and B_mat.ndim == 2:
            low = F.linear(x.float(), A.float())
            upd = F.linear(low, B_mat.float())
            return y + upd.to(y.dtype)
        if A.ndim == 3 and B_mat.ndim == 3:
            B_sz = x.shape[0]
            orig_shape = x.shape
            x_2d = x.reshape(B_sz, -1, self.in_features).float()
            low = torch.bmm(x_2d, A.float().transpose(1, 2))
            upd = torch.bmm(low, B_mat.float().transpose(1, 2))
            return y + upd.reshape(*orig_shape[:-1], self.out_features).to(y.dtype)
        raise ValueError(f"fast_delta (A, B) must be 2D or 3D, got {tuple(A.shape)}, {tuple(B_mat.shape)}")

    @torch.no_grad()
    def apply_delta_(self, A: torch.Tensor, B_mat: torch.Tensor, alpha: float = 1.0) -> None:
        if self._backup_weight is None:
            self._backup_weight = self.linear.weight.detach().clone()
        patch = (
            torch.bmm(B_mat.float(), A.float()).mean(dim=0)
            if A.ndim == 3
            else torch.matmul(B_mat.float(), A.float())
        )
        updated = self.linear.weight.float() + float(alpha) * patch
        self.linear.weight.copy_(updated.to(self.linear.weight.dtype))

    @torch.no_grad()
    def revert_delta_(self) -> bool:
        if self._backup_weight is None:
            return False
        self.linear.weight.copy_(self._backup_weight)
        self._backup_weight = None
        return True


class BF16SwiGLU(nn.Module):
    """BF16-native Dense SwiGLU feed-forward block with FastWeightLinear down-projection."""

    def __init__(
        self,
        d_model: int,
        hid: int,
        *,
        weight_dtype: torch.dtype = torch.bfloat16,
        down_init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.hid = int(hid)
        self.w12 = BF16Linear(self.d_model, 2 * self.hid, bias=False, weight_dtype=weight_dtype)
        self.w3 = BF16FastWeightLinear(
            self.hid, self.d_model, bias=False, weight_dtype=weight_dtype, init_std=down_init_std
        )

    def forward(
        self,
        x: torch.Tensor,
        mlp_down_delta: tuple[torch.Tensor, torch.Tensor] | None = None,
        precision_override: str | None = None,
    ) -> torch.Tensor:
        a, b = self.w12(x, precision_override=precision_override).chunk(2, dim=-1)
        return self.w3(
            F.silu(a) * b,
            delta=mlp_down_delta,
            precision_override=precision_override,
        )


class SparseSwiGLUMoE(nn.Module):
    """Fine-Grained Sparse SwiGLU MoE (`E=16`, `top-2`) with Fixed-Capacity MPS-Safe `bmm` Dispatch.

    Key Apple M4 Pro engineering properties:
      - Zero dynamic-shape ``MPSGraph`` leaks: capacity ``C`` depends strictly on bucketed ``N=B*T``.
      - Fused batched ``torch.bmm`` executes ONLY ``~2*N`` active slots (4x-5.3x fewer FLOPs than dense).
      - Token-indexed tiny ``bmm`` path for ``not training and N <= 8`` (reads only 2 experts in RAM!).
      - FP32 router + pad-masked Switch Load-Balancing loss + ST-MoE Z-loss -> zero expert collapse.
      - Optional small shared SwiGLU expert with ``BF16FastWeightLinear`` for WSP compatibility.
    """

    def __init__(
        self,
        d_model: int,
        n_experts: int = 16,
        top_k: int = 2,
        d_exp: int = 1216,
        d_shared: int = 128,
        *,
        capacity_factor: float = 2.0,
        router_noise_std: float = 0.05,
        weight_dtype: torch.dtype = torch.bfloat16,
        down_init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_experts = int(n_experts)
        self.top_k = min(int(top_k), self.n_experts)
        self.d_exp = int(d_exp)
        self.d_shared = int(d_shared)
        self.capacity_factor = float(capacity_factor)
        self.router_noise_std = float(router_noise_std)

        # Router always stays in FP32 with orthogonal rows for balanced Step-0 expert coverage
        self.router = nn.Linear(self.d_model, self.n_experts, bias=False)
        nn.init.orthogonal_(self.router.weight, gain=0.02)

        # Batched 3D expert tensors `[E, D, 2*d_exp]` and `[E, d_exp, D]` -> compatible with 3D BF16 Muon!
        self.exp_w12 = nn.Parameter(torch.empty((self.n_experts, self.d_model, 2 * self.d_exp), dtype=weight_dtype))
        self.exp_w3 = nn.Parameter(torch.empty((self.n_experts, self.d_exp, self.d_model), dtype=weight_dtype))
        nn.init.normal_(self.exp_w12, mean=0.0, std=0.02)
        nn.init.normal_(self.exp_w3, mean=0.0, std=float(down_init_std))

        if self.d_shared > 0:
            self.shared_w12 = BF16Linear(self.d_model, 2 * self.d_shared, bias=False, weight_dtype=weight_dtype)
            self.shared_down = BF16FastWeightLinear(
                self.d_shared, self.d_model, bias=False, weight_dtype=weight_dtype, init_std=down_init_std
            )
        else:
            self.shared_w12 = None
            self.shared_down = None

        # Per-forward transient aux losses (consumed immediately inside checkpointed block!)
        self._cur_lb_loss: torch.Tensor | None = None
        self._cur_z_loss: torch.Tensor | None = None
        self._active_pad_mask: torch.Tensor | None = None
        self._explicit_precision_override: str | None = None
        self._has_explicit_precision: bool = False
        # Detached telemetry
        self.last_expert_loads: list[float] = [1.0 / max(1, self.n_experts)] * self.n_experts
        self.last_load_cv: float = 0.0
        self.last_drop_rate: float = 0.0
        self.last_routing_entropy_norm: float = 1.0

    def pop_aux_losses(self, ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lb = self._cur_lb_loss if self._cur_lb_loss is not None else ref.new_zeros(())
        zl = self._cur_z_loss if self._cur_z_loss is not None else ref.new_zeros(())
        self._cur_lb_loss = None
        self._cur_z_loss = None
        self._active_pad_mask = None
        self._explicit_precision_override = None
        self._has_explicit_precision = False
        return lb, zl

    def forward_with_aux(
        self,
        x: torch.Tensor,
        *,
        pad_mask: torch.Tensor | None = None,
        mlp_down_delta: tuple[torch.Tensor, torch.Tensor] | None = None,
        precision_override: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        N = B * T
        E = self.n_experts
        K = self.top_k
        dev = x.device
        x_flat = x.reshape(N, D)

        # 1. FP32 Router + Switch Load-Balancing + ST-MoE Z-Loss
        r_logits = self.router(x_flat.float())  # [N, E]
        if self.training and self.router_noise_std > 0.0:
            r_logits = r_logits + torch.randn_like(r_logits) * self.router_noise_std
        r_probs = F.softmax(r_logits, dim=-1)  # [N, E]
        top_w, top_idx = torch.topk(r_probs, k=K, dim=-1)  # [N, K]
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        if pad_mask is not None:
            v_mask = pad_mask.reshape(N).float()
        else:
            v_mask = torch.ones((N,), device=dev, dtype=torch.float32)
        v_denom = v_mask.sum().clamp(min=1.0)

        dispatch_oh = F.one_hot(top_idx, num_classes=E).float().sum(dim=1)  # [N, E]
        f_e = (dispatch_oh * v_mask.unsqueeze(-1)).sum(dim=0) / (v_denom * float(K))
        p_e = (r_probs * v_mask.unsqueeze(-1)).sum(dim=0) / v_denom
        lb_loss = float(E) * (f_e * p_e).sum()

        lse = torch.logsumexp(r_logits, dim=-1)
        z_loss = ((lse * lse) * v_mask).sum() / v_denom

        # 2. Compute precision selection
        if precision_override == "fp32":
            comp_dtype = torch.float32
        elif precision_override == "bf16":
            comp_dtype = torch.bfloat16
        else:
            comp_dtype = self.exp_w12.dtype

        # 3. Sparse Expert Execution
        if (not self.training) and N <= 8:
            # Tiny-batch / B=1 decode path: gather ONLY the N*K active expert weights!
            flat_exp = top_idx.reshape(-1)  # [N*K]
            flat_w = top_w.reshape(-1) * v_mask.unsqueeze(1).expand(N, K).reshape(-1)  # [N*K]
            x_rep = x_flat.unsqueeze(1).expand(N, K, D).reshape(N * K, 1, D)
            w12_sel = self.exp_w12.index_select(0, flat_exp)  # [N*K, D, 2*d_exp]
            w3_sel = self.exp_w3.index_select(0, flat_exp)  # [N*K, d_exp, D]
            if precision_override == "fp8_sim":
                h12 = fp8_matmul(x_rep, w12_sel.to(x_rep.dtype), use_ste=False)
                a, b = h12.chunk(2, dim=-1)
                y_sel = fp8_matmul(F.silu(a) * b, w3_sel.to(x_rep.dtype), use_ste=False).squeeze(1)
            else:
                h12 = torch.bmm(x_rep.to(comp_dtype), w12_sel.to(comp_dtype))
                a, b = h12.chunk(2, dim=-1)
                y_sel = torch.bmm(F.silu(a) * b, w3_sel.to(comp_dtype)).squeeze(1)
            y_weighted = (y_sel.float() * flat_w.unsqueeze(-1)).view(N, K, D).sum(dim=1)
            out_flat = y_weighted.to(x.dtype)
            drop_rate = 0.0
        else:
            # Vectorized fixed-capacity dispatch (ZERO Python loops, ZERO dynamic MPSGraph shapes!)
            w_route = torch.zeros((N, E), device=dev, dtype=torch.float32)
            w_route.scatter_add_(1, top_idx, top_w)
            # Mask PAD tokens to 0.0 so padding NEVER steals expert capacity from real tokens!
            w_route = w_route * v_mask.unsqueeze(-1)
            w_en = w_route.transpose(0, 1)  # [E, N]

            raw_cap = int(math.ceil(self.capacity_factor * float(K * N) / float(E)))
            align = 16 if N >= 32 else 4
            cap = min(N, max(align, ((raw_cap + align - 1) // align) * align))

            cap_w, cap_tok = torch.topk(w_en, k=cap, dim=-1)  # [E, C]
            x_e = x_flat[cap_tok]  # [E, C, D]

            if precision_override == "fp8_sim":
                h12 = fp8_matmul(x_e, self.exp_w12.to(x_e.dtype), use_ste=self.training)
                a, b = h12.chunk(2, dim=-1)
                y_e = fp8_matmul(F.silu(a) * b, self.exp_w3.to(x_e.dtype), use_ste=self.training)
            else:
                h12 = torch.bmm(x_e.to(comp_dtype), self.exp_w12.to(comp_dtype))
                a, b = h12.chunk(2, dim=-1)
                y_e = torch.bmm(F.silu(a) * b, self.exp_w3.to(comp_dtype))

            y_e_f32 = y_e.float() * cap_w.unsqueeze(-1)  # [E, C, D]
            out_f32 = torch.zeros((N, D), device=dev, dtype=torch.float32)
            out_f32.index_add_(0, cap_tok.reshape(-1), y_e_f32.reshape(E * cap, D))
            out_flat = out_f32.to(x.dtype)

            with torch.no_grad():
                n_assigned = float((w_en > 0.0).float().sum().item())
                n_kept = float((cap_w > 0.0).float().sum().item())
                drop_rate = max(0.0, 1.0 - n_kept / max(1.0, n_assigned))

        routed_out = out_flat.view(B, T, D)

        # 4. Shared SwiGLU Expert (always active -> guarantees zero dropped residual signal + WSP hook)
        if self.shared_w12 is not None and self.shared_down is not None:
            sa, sb = self.shared_w12(x, precision_override=precision_override).chunk(2, dim=-1)
            sh_out = self.shared_down(
                F.silu(sa) * sb,
                delta=mlp_down_delta,
                precision_override=precision_override,
            )
            y_out = routed_out + sh_out
        else:
            y_out = routed_out

        with torch.no_grad():
            loads = f_e.detach().cpu()
            self.last_expert_loads = [round(float(v), 5) for v in loads.tolist()]
            mean_l = float(loads.mean().clamp(min=1e-6).item())
            self.last_load_cv = round(float(loads.std(unbiased=False).item()) / mean_l, 4)
            self.last_drop_rate = round(float(drop_rate), 5)
            p_clip = loads.clamp(min=1e-9)
            ent = float(-(p_clip * p_clip.log()).sum().item())
            self.last_routing_entropy_norm = round(ent / max(1e-6, math.log(float(E))), 4)

        return y_out, lb_loss, z_loss

    def forward(
        self,
        x: torch.Tensor,
        mlp_down_delta: tuple[torch.Tensor, torch.Tensor] | None = None,
        precision_override: str | None = None,
    ) -> torch.Tensor:
        eff_prec = self._explicit_precision_override if self._has_explicit_precision else precision_override
        y, lb, zl = self.forward_with_aux(
            x,
            pad_mask=self._active_pad_mask,
            mlp_down_delta=mlp_down_delta,
            precision_override=eff_prec,
        )
        self._cur_lb_loss = lb
        self._cur_z_loss = zl
        return y


# =====================================================================
# 5. V3 Backbone Blocks (BF16 DeltaNet, BF16 Full Causal Attn, Wreath+MoE)
# =====================================================================

class V3CausalAttentionBlock(nn.Module):
    """BF16-native Causal Attention (Full or Sliding RoPE) + SwiGLU or SparseSwiGLUMoE."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        pos_encoding: str = "rope",
        rope_base: float = 10000.0,
        attn_window: int | None = None,
        mlp: nn.Module,
        weight_dtype: torch.dtype = torch.bfloat16,
        out_init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.pos_encoding = pos_encoding
        self.rope_base = float(rope_base)
        self.attn_window = attn_window

        self.norm1 = nn.RMSNorm(self.d_model)
        self.qkv = BF16Linear(self.d_model, 3 * self.d_model, bias=False, weight_dtype=weight_dtype)
        self.out_proj = BF16FastWeightLinear(
            self.d_model, self.d_model, bias=False, weight_dtype=weight_dtype, init_std=out_init_std
        )
        self.norm2 = nn.RMSNorm(self.d_model)
        self.mlp = mlp

    def forward(
        self,
        x: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        precision_override: str | None = None,
        attn_o_delta: tuple[torch.Tensor, torch.Tensor] | None = None,
        mlp_down_delta: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        h = self.norm1(x.float()).to(x.dtype)
        q, k, v = self.qkv(h, precision_override=precision_override).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        if self.pos_encoding in ("rope", "rope_sliding"):
            q = apply_rope(q, base=self.rope_base)
            k = apply_rope(k, base=self.rope_base)

        if precision_override and precision_override != "fp32":
            q = cast_precision(q, precision_override, use_ste=self.training)
            k = cast_precision(k, precision_override, use_ste=self.training)
            v = cast_precision(v, precision_override, use_ste=self.training)

        window = self.attn_window
        need_explicit_mask = (attention_mask is not None) or (window is not None)
        if not need_explicit_mask:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            idx = torch.arange(T, device=x.device)
            diff = idx.unsqueeze(1) - idx.unsqueeze(0)
            allowed = diff >= 0
            if window is not None:
                allowed = allowed & (diff < int(window))
            allowed = allowed.view(1, 1, T, T).expand(B, 1, T, T)
            if attention_mask is not None:
                key_valid = attention_mask.bool().view(B, 1, 1, T)
                allowed = allowed & key_valid
                eye = torch.eye(T, device=x.device, dtype=torch.bool).view(1, 1, T, T)
                no_valid = ~allowed.any(dim=-1, keepdim=True)
                allowed = torch.where(no_valid, eye, allowed)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, is_causal=False)

        y = y.to(x.dtype).transpose(1, 2).reshape(B, T, D)
        x = x + self.out_proj(y, delta=attn_o_delta, precision_override=precision_override)

        h2 = self.norm2(x.float()).to(x.dtype)
        if isinstance(self.mlp, SparseSwiGLUMoE):
            m_out, lb_loss, z_loss = self.mlp.forward_with_aux(
                h2,
                pad_mask=attention_mask,
                mlp_down_delta=mlp_down_delta,
                precision_override=precision_override,
            )
            x = x + m_out
        else:
            x = x + self.mlp(h2, mlp_down_delta=mlp_down_delta, precision_override=precision_override)
            lb_loss = x.new_zeros(())
            z_loss = x.new_zeros(())
        return x, lb_loss, z_loss


class V3DeltaNetBlock(nn.Module):
    """BF16-native Chunkwise WY Gated DeltaNet + SwiGLU or SparseSwiGLUMoE."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        mlp: nn.Module,
        scan_chunk_size: int = 16,
        alpha_init_bias: float = -0.2,
        beta_init_bias: float = -2.0,
        std_alpha_max: float | None = None,
        scan_precision: str = "bf16",
        weight_dtype: torch.dtype = torch.bfloat16,
        out_init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.scan_chunk_size = int(scan_chunk_size)
        self.std_alpha_max = std_alpha_max
        self.scan_precision = scan_precision

        self.norm1 = nn.RMSNorm(self.d_model)
        # Conv1d + gates stay FP32 (tiny param count, high numerical stability)
        self.conv = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=4, padding=3, groups=self.d_model
        )
        self.qkv = BF16Linear(self.d_model, 3 * self.d_model, bias=False, weight_dtype=weight_dtype)
        self.alpha_proj = nn.Linear(self.d_model, self.n_heads)
        nn.init.constant_(self.alpha_proj.bias, float(alpha_init_bias))
        self.beta_proj = nn.Linear(self.d_model, self.n_heads)
        nn.init.constant_(self.beta_proj.bias, float(beta_init_bias))
        self.out_proj = BF16FastWeightLinear(
            self.d_model, self.d_model, bias=False, weight_dtype=weight_dtype, init_std=out_init_std
        )
        self.norm2 = nn.RMSNorm(self.d_model)
        self.mlp = mlp

    def forward(
        self,
        x: torch.Tensor,
        *,
        pad_mask: torch.Tensor | None = None,
        precision_override: str | None = None,
        wreath_out_delta: tuple[torch.Tensor, torch.Tensor] | None = None,
        mlp_down_delta: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        h_f32 = self.norm1(x.float())
        h_conv = F.silu(self.conv(h_f32.transpose(1, 2))[:, :, :T].transpose(1, 2))

        q, k, v = self.qkv(h_conv.to(x.dtype), precision_override=precision_override).chunk(3, dim=-1)
        q = F.normalize(q.view(B, T, self.n_heads, self.d_head).float(), dim=-1).to(x.dtype)
        k = F.normalize(k.view(B, T, self.n_heads, self.d_head).float(), dim=-1).to(x.dtype)
        v = v.view(B, T, self.n_heads, self.d_head)

        alpha = apply_alpha_gate(self.alpha_proj(h_f32), zone=0.0, mode="none")
        if self.std_alpha_max is not None:
            alpha = alpha.clamp(max=float(self.std_alpha_max))
        beta = torch.sigmoid(self.beta_proj(h_f32))
        if pad_mask is not None:
            pm = pad_mask.to(alpha.dtype).unsqueeze(-1)
            alpha = alpha * pm + (1.0 - pm)
            beta = beta * pm

        eff_prec = precision_override if precision_override is not None else self.scan_precision
        if eff_prec == "fp8_sim" and not self.training:
            y = sequential_delta_scan(k, v, q, alpha, beta, precision="fp8_sim", training=False)
        else:
            y = chunk_parallel_delta_scan(
                k,
                v,
                q,
                alpha,
                beta,
                precision=eff_prec,
                training=self.training,
                chunk_size=self.scan_chunk_size,
            )
        y = y.to(x.dtype).reshape(B, T, D)
        x = x + self.out_proj(y, delta=wreath_out_delta, precision_override=precision_override)

        h2 = self.norm2(x.float()).to(x.dtype)
        if isinstance(self.mlp, SparseSwiGLUMoE):
            m_out, lb_loss, z_loss = self.mlp.forward_with_aux(
                h2,
                pad_mask=pad_mask,
                mlp_down_delta=mlp_down_delta,
                precision_override=precision_override,
            )
            x = x + m_out
        else:
            x = x + self.mlp(h2, mlp_down_delta=mlp_down_delta, precision_override=precision_override)
            lb_loss = x.new_zeros(())
            z_loss = x.new_zeros(())
        return x, lb_loss, z_loss


# =====================================================================
# 6. PhilosopherV3Config & Flagship 500M Presets
# =====================================================================

@dataclass
class PhilosopherV3Config:
    """Unified configuration for Philosopher v3.0 500M Dense & Sparse-MoE+Wreath models."""

    preset_name: str = "v3_500m_moe_wreath"
    arch_type: str = "ar"
    precision: Literal["fp32", "bf16", "fp8_sim"] = "bf16"
    use_bf16_weights: bool = True
    gradient_checkpointing: bool = True

    # Vocabulary & special IDs (100% compatible with PhilosopherV2Tokenizer V=4096)
    vocab_size: int = 4096
    mod_vocab_size: int = 0
    pad_token_id: int = 0
    mask_token_id: int = 1
    bos_token_id: int = 2
    eos_token_id: int = 3
    think_start_id: int = 4
    think_end_id: int = 5
    ans_start_id: int = 6
    ans_end_id: int = 7
    max_seq_len: int = 1024
    think_len: int = 28
    ans_len: int = 12

    # Backbone geometry
    d_model: int = 512
    n_heads: int = 16
    n_layers: int = 16
    n_unique_blocks: int = 16
    loop_repeats: int = 1
    mlp_mult: float = 2.85
    mlp_hid: int = 0  # If > 0, overrides round(d_model * mlp_mult) for exact alignment
    tie_embeddings: bool = True
    emb_init_std: float = 0.02

    # Attention geometry (Full Causal RoPE by default so <think>/<ans> see full 512-tok prompts!)
    attn_layers: tuple[int, ...] = (3, 7, 11, 15)
    pos_encoding: Literal["rope", "rope_sliding", "nope"] = "rope"
    rope_base: float = 10000.0
    attn_window: int | None = None

    # Sparse SwiGLU MoE settings
    use_moe: bool = True
    moe_n_experts: int = 16
    moe_top_k: int = 2
    moe_d_exp: int = 1216
    moe_d_shared: int = 128
    moe_capacity_factor: float = 2.0
    moe_aux_lb_weight: float = 0.02
    moe_z_loss_weight: float = 0.001

    # Wreath v1.2 Prime-Power CRT Clock & 2-Stage Unsigned Swap-Box settings
    use_wreath: bool = True
    wreath_clk_mode: Literal["crt_dials", "householder_torus", "none"] = "crt_dials"
    wreath_swap_mode: Literal["unsigned_householder", "signed_householder", "none"] = "unsigned_householder"
    wreath_clk_layers: tuple[int, ...] = (1,)
    wreath_swap_layers: tuple[int, ...] = (2, 5)
    clk_wreath_heads: int = 8
    swap_wreath_heads: int = 8
    clock_moduli: tuple[int, ...] = (4, 3)
    d_swap: int = 4
    n_swap_reflections: int = 2
    std_alpha_max: float | None = 0.45
    wreath_alpha_one: bool = True
    snap_mode: Literal["op_boundary", "fixed_chunk", "token", "none"] = "op_boundary"
    snap_chunk_size: int | None = 8
    snap_boundary_token_ids: tuple[int, ...] = ()
    scan_chunk_size: int = 16

    # Auxiliary heads
    enable_probes: bool = True
    probe_n_vals: int = 12
    enable_confidence_head: bool = True
    conf_detach_backbone: bool = True
    enable_abstention_head: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must divide by n_heads ({self.n_heads})")
        self.n_unique_blocks = self.n_layers
        self.attn_layers = tuple(int(i) for i in self.attn_layers)
        self.wreath_clk_layers = tuple(int(i) for i in self.wreath_clk_layers)
        self.wreath_swap_layers = tuple(int(i) for i in self.wreath_swap_layers)
        self.clock_moduli = tuple(int(m) for m in self.clock_moduli)
        self.snap_boundary_token_ids = tuple(int(t) for t in self.snap_boundary_token_ids)

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    @property
    def effective_mlp_hid(self) -> int:
        return int(self.mlp_hid) if self.mlp_hid > 0 else max(16, int(round(self.d_model * self.mlp_mult)))

    @property
    def is_dual_stream(self) -> bool:
        return self.mod_vocab_size > 0

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PhilosopherV3Config":
        cleaned = dict(data)
        for tkey in (
            "attn_layers",
            "wreath_clk_layers",
            "wreath_swap_layers",
            "clock_moduli",
            "snap_boundary_token_ids",
        ):
            if tkey in cleaned and cleaned[tkey] is not None:
                cleaned[tkey] = tuple(int(x) for x in cleaned[tkey])
        valid = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in cleaned.items() if k in valid})

    def to_wreath_v2_subconfig(self) -> PhilosopherV2Config:
        """Builds a compatible ``PhilosopherV2Config`` for instantiating ``WreathV2Layer`` gears."""
        return PhilosopherV2Config(
            arch_type="ar",
            precision="fp32",  # Keep Wreath algebraic gears rock-solid in FP32!
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
            n_unique_blocks=self.n_layers,
            loop_repeats=1,
            mlp_mult=0.25,  # Immediately replaced by SparseSwiGLUMoE / BF16SwiGLU
            attn_layers=self.attn_layers,
            pos_encoding="rope",
            attn_window=self.attn_window,
            use_wreath=self.use_wreath,
            wreath_clk_mode=self.wreath_clk_mode,
            wreath_swap_mode=self.wreath_swap_mode,
            wreath_clk_layers=self.wreath_clk_layers,
            wreath_swap_layers=self.wreath_swap_layers,
            clk_wreath_heads=self.clk_wreath_heads,
            swap_wreath_heads=self.swap_wreath_heads,
            clock_moduli=self.clock_moduli,
            d_swap=self.d_swap,
            n_swap_reflections=self.n_swap_reflections,
            std_alpha_max=self.std_alpha_max,
            wreath_alpha_one=self.wreath_alpha_one,
            snap_mode=self.snap_mode,
            snap_chunk_size=self.snap_chunk_size,
            snap_boundary_token_ids=self.snap_boundary_token_ids,
            scan_chunk_size=self.scan_chunk_size,
        )


def _sync_v3_tokenizer_kwargs(
    tokenizer: Any | None, vocab_size: int
) -> dict[str, Any]:
    kw: dict[str, Any] = {"vocab_size": int(vocab_size)}
    if tokenizer is not None:
        kw["vocab_size"] = int(tokenizer.vocab_size)
        for attr in (
            "pad_token_id",
            "mask_token_id",
            "bos_token_id",
            "eos_token_id",
            "think_start_id",
            "think_end_id",
            "ans_start_id",
            "ans_end_id",
        ):
            val = getattr(tokenizer, attr, None)
            if val is not None:
                kw[attr] = int(val)
        b_ids = getattr(tokenizer, "boundary_token_ids", None)
        if b_ids is not None:
            kw["snap_boundary_token_ids"] = tuple(int(x) for x in b_ids)
    return kw


def preset_v3_500m_moe_wreath(
    *,
    tokenizer: Any | None = None,
    vocab_size: int = 4096,
    smoke: bool = False,
    **overrides: Any,
) -> PhilosopherV3Config:
    """~500.8M total (~82.4M active) 16L Sparse SwiGLU MoE + Wreath v1.2 CRT/Swap-Box flagship."""
    kw = _sync_v3_tokenizer_kwargs(tokenizer, vocab_size)
    kw.update(
        preset_name="v3_500m_moe_wreath",
        d_model=64 if smoke else 512,
        n_heads=4 if smoke else 16,  # d_head = 32
        n_layers=4 if smoke else 16,
        attn_layers=(3,) if smoke else (3, 7, 11, 15),
        pos_encoding="rope",
        attn_window=None,
        use_moe=True,
        moe_n_experts=4 if smoke else 16,
        moe_top_k=2,
        moe_d_exp=48 if smoke else 1216,
        moe_d_shared=32 if smoke else 128,
        moe_capacity_factor=2.0,
        moe_aux_lb_weight=0.02,
        moe_z_loss_weight=0.001,
        use_wreath=True,
        wreath_clk_mode="crt_dials",
        wreath_swap_mode="unsigned_householder",
        wreath_clk_layers=(1,),
        wreath_swap_layers=(2,) if smoke else (2, 5),
        clk_wreath_heads=2 if smoke else 8,
        swap_wreath_heads=2 if smoke else 8,
        clock_moduli=(4, 3),
        d_swap=4,
        n_swap_reflections=2,
        std_alpha_max=0.45,
        wreath_alpha_one=True,
        precision="bf16",
        use_bf16_weights=True,
        gradient_checkpointing=True,
        enable_probes=True,
        enable_confidence_head=True,
        enable_abstention_head=True,
    )
    kw.update(overrides)
    return PhilosopherV3Config(**kw)


def preset_v3_500m_dense(
    *,
    tokenizer: Any | None = None,
    vocab_size: int = 4096,
    smoke: bool = False,
    **overrides: Any,
) -> PhilosopherV3Config:
    """~502.2M dense active 24L 3:1 Hybrid Chunkwise WY DeltaNet + Full Causal RoPE Attention."""
    kw = _sync_v3_tokenizer_kwargs(tokenizer, vocab_size)
    kw.update(
        preset_name="v3_500m_dense",
        d_model=64 if smoke else 1280,
        n_heads=4 if smoke else 20,  # d_head = 64
        n_layers=4 if smoke else 24,
        attn_layers=(1, 3) if smoke else (3, 7, 11, 15, 19, 23),
        pos_encoding="rope",
        attn_window=None,
        mlp_mult=2.85,
        mlp_hid=160 if smoke else 3648,
        use_moe=False,
        use_wreath=False,
        wreath_clk_mode="none",
        wreath_swap_mode="none",
        wreath_clk_layers=(),
        wreath_swap_layers=(),
        std_alpha_max=None,
        precision="bf16",
        use_bf16_weights=True,
        gradient_checkpointing=True,
        enable_probes=True,
        enable_confidence_head=True,
        enable_abstention_head=True,
    )
    kw.update(overrides)
    return PhilosopherV3Config(**kw)


def preset_v3_65m_dense_seed(
    *,
    tokenizer: Any | None = None,
    vocab_size: int = 4096,
    smoke: bool = False,
    **overrides: Any,
) -> PhilosopherV3Config:
    """~65.4M exact half-width/half-depth Net2Net parent of ``v3_500m_dense``."""
    kw = _sync_v3_tokenizer_kwargs(tokenizer, vocab_size)
    kw.update(
        preset_name="v3_65m_dense_seed",
        d_model=32 if smoke else 640,
        n_heads=2 if smoke else 10,  # d_head = 64 (identical to 500M dense!)
        n_layers=2 if smoke else 12,
        attn_layers=(1,) if smoke else (3, 7, 11),
        pos_encoding="rope",
        attn_window=None,
        mlp_mult=2.85,
        mlp_hid=80 if smoke else 1824,
        use_moe=False,
        use_wreath=False,
        wreath_clk_mode="none",
        wreath_swap_mode="none",
        wreath_clk_layers=(),
        wreath_swap_layers=(),
        std_alpha_max=None,
        precision="bf16",
        use_bf16_weights=True,
        gradient_checkpointing=True,
        enable_probes=True,
        enable_confidence_head=True,
        enable_abstention_head=True,
    )
    kw.update(overrides)
    return PhilosopherV3Config(**kw)


def build_v3_config(
    preset_name: str,
    *,
    tokenizer: Any | None = None,
    vocab_size: int = 4096,
    smoke: bool = False,
    **overrides: Any,
) -> PhilosopherV3Config:
    key = preset_name.strip()
    reg = {
        "v3_500m_moe_wreath": preset_v3_500m_moe_wreath,
        "v3_500m_dense": preset_v3_500m_dense,
        "v3_65m_dense_seed": preset_v3_65m_dense_seed,
    }
    if key not in reg:
        raise ValueError(f"Unknown v3 preset {preset_name!r}; expected one of {sorted(reg)}")
    return reg[key](tokenizer=tokenizer, vocab_size=vocab_size, smoke=smoke, **overrides)


# =====================================================================
# 7. Unified PhilosopherV3Model (100% Drop-In Compatible with V2 APIs!)
# =====================================================================

class PhilosopherV3Model(nn.Module):
    """500M-Scale Philosopher v3.0 Model (Pure-BF16 + Gradient Checkpointing + Sparse MoE + Wreath)."""

    def __init__(self, config: PhilosopherV3Config) -> None:
        super().__init__()
        self.config = config
        D = config.d_model
        w_dtype = torch.bfloat16 if config.use_bf16_weights else torch.float32
        down_std = 0.02 / math.sqrt(float(max(1, 2 * config.n_layers)))

        # Embeddings & output norm stay FP32 (~2-5M params = <20 MB) for crisp logits & weight tying
        self.base_emb = nn.Embedding(config.vocab_size, D)
        nn.init.normal_(self.base_emb.weight, mean=0.0, std=float(config.emb_init_std))
        self.mod_emb = None
        self.engram = None
        self.specialist_bank = None
        self.mod_head = None

        w2_subcfg = config.to_wreath_v2_subconfig() if config.use_wreath else None

        self.enc_blocks = nn.ModuleList()
        self.enc_block_types: list[str] = []

        for idx in range(config.n_layers):
            mlp: nn.Module
            if config.use_moe:
                mlp = SparseSwiGLUMoE(
                    d_model=D,
                    n_experts=config.moe_n_experts,
                    top_k=config.moe_top_k,
                    d_exp=config.moe_d_exp,
                    d_shared=config.moe_d_shared,
                    capacity_factor=config.moe_capacity_factor,
                    weight_dtype=w_dtype,
                    down_init_std=down_std,
                )
            else:
                mlp = BF16SwiGLU(
                    D, config.effective_mlp_hid, weight_dtype=w_dtype, down_init_std=down_std
                )

            if idx in config.attn_layers:
                blk = V3CausalAttentionBlock(
                    d_model=D,
                    n_heads=config.n_heads,
                    pos_encoding=config.pos_encoding,
                    rope_base=config.rope_base,
                    attn_window=config.attn_window,
                    mlp=mlp,
                    weight_dtype=w_dtype,
                    out_init_std=down_std,
                )
                self.enc_blocks.append(blk)
                self.enc_block_types.append("attn")
            elif config.use_wreath and idx in config.wreath_clk_layers and config.wreath_clk_mode != "none":
                assert w2_subcfg is not None
                role: LayerRole = "clock_torus" if config.wreath_clk_mode == "householder_torus" else "clock_crt"
                wblk = WreathV2Layer(w2_subcfg, role=role, layer_idx=idx)
                wblk.mlp = mlp
                self.enc_blocks.append(wblk)
                self.enc_block_types.append(role)
            elif config.use_wreath and idx in config.wreath_swap_layers and config.wreath_swap_mode != "none":
                assert w2_subcfg is not None
                role = "swap_unsigned" if config.wreath_swap_mode == "unsigned_householder" else "swap_signed"
                wblk = WreathV2Layer(w2_subcfg, role=role, layer_idx=idx)
                wblk.mlp = mlp
                self.enc_blocks.append(wblk)
                self.enc_block_types.append(role)
            else:
                dblk = V3DeltaNetBlock(
                    d_model=D,
                    n_heads=config.n_heads,
                    mlp=mlp,
                    scan_chunk_size=config.scan_chunk_size,
                    std_alpha_max=config.std_alpha_max,
                    scan_precision=config.precision,
                    weight_dtype=w_dtype,
                    out_init_std=down_std,
                )
                self.enc_blocks.append(dblk)
                self.enc_block_types.append("deltanet")

        self.enc_norm_f = nn.RMSNorm(D)
        self.out_norm = nn.RMSNorm(D)
        self.base_head = nn.Linear(D, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.base_head.weight = self.base_emb.weight

        if config.enable_probes:
            nv = int(config.probe_n_vals)
            self.probe_a = nn.Linear(D, nv)
            self.probe_b = nn.Linear(D, nv)
            self.probe_c = nn.Linear(D, nv)
            self.probe_t = nn.Linear(D, 12)
        else:
            self.probe_a = None

        self.conf_head = (
            ConfidenceHead(D, detach_backbone=config.conf_detach_backbone)
            if config.enable_confidence_head
            else None
        )
        self.abstain_head = (
            ConfidenceHead(D, detach_backbone=False)
            if config.enable_abstention_head
            else None
        )

    def count_parameters(self, trainable_only: bool = False) -> int:
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if trainable_only and not p.requires_grad:
                continue
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        return total

    def count_active_parameters(self) -> int:
        """Exact unique parameters activated per token (accounting for top-k Sparse MoE)."""
        seen: set[int] = set()
        active = 0
        cfg = self.config
        for name, p in self.named_parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            n = int(p.numel())
            if cfg.use_moe and (name.endswith(".exp_w12") or name.endswith(".exp_w3")):
                active += int(round(n * (float(cfg.moe_top_k) / float(max(1, cfg.moe_n_experts)))))
            else:
                active += n
        return active

    # ---- WSP Compatibility Hooks ----
    def editable_modules(self) -> dict[str, Any]:
        targets: dict[str, Any] = {}
        for idx, (blk, btype) in enumerate(zip(self.enc_blocks, self.enc_block_types)):
            if btype == "attn":
                targets[f"enc.L{idx}.attn_o"] = blk.out_proj
            else:
                targets[f"enc.L{idx}.wreath_out"] = blk.out_proj
            if hasattr(blk.mlp, "w3"):
                targets[f"enc.L{idx}.mlp_down"] = blk.mlp.w3
            elif hasattr(blk.mlp, "shared_down") and blk.mlp.shared_down is not None:
                targets[f"enc.L{idx}.mlp_down"] = blk.mlp.shared_down
        return targets

    def lora_target_specs(self) -> dict[str, tuple[int, int]]:
        return {n: (m.in_features, m.out_features) for n, m in self.editable_modules().items()}

    @torch.no_grad()
    def apply_fast_deltas_(
        self, fast_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]], alpha: float = 1.0
    ) -> list[str]:
        targets = self.editable_modules()
        applied = []
        for name, (A, B_mat) in fast_deltas.items():
            if name in targets:
                targets[name].apply_delta_(A, B_mat, alpha=alpha)
                applied.append(name)
        return applied

    merge_lora_deltas = apply_fast_deltas_

    @torch.no_grad()
    def revert_fast_deltas_(self) -> int:
        return sum(1 for m in self.editable_modules().values() if m.revert_delta_())

    @torch.no_grad()
    def snapshot_weights(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}

    @torch.no_grad()
    def restore_weights(self, snapshot: dict[str, torch.Tensor]) -> None:
        device = self.base_emb.weight.device
        self.load_state_dict({k: v.to(device) for k, v in snapshot.items()}, strict=True)
        if self.config.tie_embeddings:
            self.base_head.weight = self.base_emb.weight

    # ---- Backbone & Forward ----
    def _build_boundary_mask(self, input_ids: torch.Tensor) -> torch.Tensor | None:
        b_ids = self.config.snap_boundary_token_ids
        if not b_ids:
            return None
        mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for tid in b_ids:
            mask = mask | (input_ids == int(tid))
        return mask

    def _run_single_block(
        self,
        idx: int,
        x: torch.Tensor,
        pad_mask: torch.Tensor | None,
        boundary_mask: torch.Tensor | None,
        *,
        tracker_enabled: bool,
        snap_mode_override: str,
        snap_chunk: int | None,
        precision_override: str | None,
        train_overrides: dict[str, Any] | None,
        deltas: dict[str, tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        blk = self.enc_blocks[idx]
        btype = self.enc_block_types[idx]
        zero = x.new_zeros(())

        if btype == "attn":
            assert isinstance(blk, V3CausalAttentionBlock)
            x_out, lb_l, z_l = blk(
                x,
                attention_mask=pad_mask,
                precision_override=precision_override,
                attn_o_delta=deltas.get(f"enc.L{idx}.attn_o"),
                mlp_down_delta=deltas.get(f"enc.L{idx}.mlp_down"),
            )
            return x_out, zero, lb_l, z_l

        if btype == "deltanet":
            assert isinstance(blk, V3DeltaNetBlock)
            x_out, lb_l, z_l = blk(
                x,
                pad_mask=pad_mask,
                precision_override=precision_override,
                wreath_out_delta=deltas.get(f"enc.L{idx}.wreath_out"),
                mlp_down_delta=deltas.get(f"enc.L{idx}.mlp_down"),
            )
            return x_out, zero, lb_l, z_l

        # Wreath v1.2 Gear Layer (CRT Clock or Unsigned Swap-Box in FP32, MLP stays native BF16 unless overridden!)
        assert isinstance(blk, WreathV2Layer)
        if isinstance(blk.mlp, SparseSwiGLUMoE):
            blk.mlp._active_pad_mask = pad_mask
            blk.mlp._explicit_precision_override = precision_override
            blk.mlp._has_explicit_precision = True
        x_w, reg_l, _ = blk(
            x.float(),
            tracker_enabled=tracker_enabled,
            snap_mode_override=snap_mode_override,
            snap_chunk=snap_chunk,
            pad_mask=pad_mask,
            boundary_mask=boundary_mask,
            precision_override=precision_override if precision_override == "fp8_sim" else "fp32",
            train_overrides=train_overrides,
            wreath_out_delta=deltas.get(f"enc.L{idx}.wreath_out"),
            mlp_down_delta=deltas.get(f"enc.L{idx}.mlp_down"),
        )
        if isinstance(blk.mlp, SparseSwiGLUMoE):
            lb_l, z_l = blk.mlp.pop_aux_losses(x_w)
        else:
            lb_l, z_l = zero, zero
        return x_w.to(x.dtype), reg_l.float(), lb_l.float(), z_l.float()

    def _pool_last_valid(
        self, h: torch.Tensor, mask: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = h.shape
        if mask is None:
            return h[:, -1], h.mean(dim=1)
        m_f = mask.to(h.dtype).unsqueeze(-1)
        mean_h = (h * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
        pos = torch.arange(T, device=h.device).unsqueeze(0).expand(B, T)
        last_idx = torch.where(mask.bool(), pos, torch.zeros_like(pos)).amax(dim=1)
        last_h = h[torch.arange(B, device=h.device), last_idx]
        return last_h, mean_h

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        mod_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        tracker_enabled: bool = True,
        snap_mode_override: str = "config",
        snap_chunk: int | None = None,
        precision_override: str | None = None,
        think_corrupt: str = "none",
        explore_temp: float = 0.0,
        fast_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        lora_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        train_overrides: dict[str, Any] | None = None,
        return_probes: bool = False,
        return_hidden: bool = True,
        generator: torch.Generator | None = None,
    ) -> ForwardOutput:
        cfg = self.config
        deltas = fast_deltas if fast_deltas is not None else (lora_deltas or {})
        pad_mask = (
            attention_mask.bool()
            if attention_mask is not None
            else (input_ids != cfg.pad_token_id)
        )
        boundary_mask = self._build_boundary_mask(input_ids)

        x = self.base_emb(input_ids)
        if pad_mask is not None:
            x = x * pad_mask.to(x.dtype).unsqueeze(-1)
        if cfg.use_bf16_weights and precision_override != "fp32":
            x = x.to(torch.bfloat16)

        zero_f = torch.zeros((), device=input_ids.device, dtype=torch.float32)
        total_wreath_reg = zero_f
        total_moe_lb = zero_f
        total_moe_z = zero_f
        n_moe_layers = 0

        use_ckpt = bool(cfg.gradient_checkpointing and self.training and torch.is_grad_enabled() and not deltas)

        for idx in range(cfg.n_layers):
            if use_ckpt:
                def _ckpt_fn(
                    x_in: torch.Tensor,
                    _idx: int = idx,
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                    return self._run_single_block(
                        _idx,
                        x_in,
                        pad_mask,
                        boundary_mask,
                        tracker_enabled=tracker_enabled,
                        snap_mode_override=snap_mode_override,
                        snap_chunk=snap_chunk,
                        precision_override=precision_override,
                        train_overrides=train_overrides,
                        deltas=deltas,
                    )

                x, r_l, lb_l, z_l = _torch_checkpoint(_ckpt_fn, x, use_reentrant=False)
            else:
                x, r_l, lb_l, z_l = self._run_single_block(
                    idx,
                    x,
                    pad_mask,
                    boundary_mask,
                    tracker_enabled=tracker_enabled,
                    snap_mode_override=snap_mode_override,
                    snap_chunk=snap_chunk,
                    precision_override=precision_override,
                    train_overrides=train_overrides,
                    deltas=deltas,
                )
            total_wreath_reg = total_wreath_reg + r_l
            if cfg.use_moe:
                total_moe_lb = total_moe_lb + lb_l
                total_moe_z = total_moe_z + z_l
                n_moe_layers += 1

        h_enc = self.enc_norm_f(x.float())
        last_h, mean_h = self._pool_last_valid(h_enc, pad_mask)
        h_out = self.out_norm(h_enc)
        logits = self.base_head(h_out)

        probes = None
        if return_probes and cfg.enable_probes and self.probe_a is not None:
            probes = {
                "a": self.probe_a(h_enc),
                "b": self.probe_b(h_enc),
                "c": self.probe_c(h_enc),
                "t": self.probe_t(h_enc),
            }

        conf_logit = self.conf_head(mean_h, last_h) if self.conf_head is not None else None
        abstain_logit = self.abstain_head(mean_h, last_h) if self.abstain_head is not None else None

        moe_lb_mean = total_moe_lb / float(max(1, n_moe_layers))
        moe_z_mean = total_moe_z / float(max(1, n_moe_layers))
        moe_aux_loss = (
            cfg.moe_aux_lb_weight * moe_lb_mean + cfg.moe_z_loss_weight * moe_z_mean
            if cfg.use_moe
            else zero_f
        )

        # Collect detached layer metrics (Wreath lock + MoE load balance)
        layer_metrics: dict[str, Any] = {}
        moe_cvs: list[float] = []
        moe_drops: list[float] = []
        moe_ents: list[float] = []
        min_expert_load = 1.0
        for idx, (blk, btype) in enumerate(zip(self.enc_blocks, self.enc_block_types)):
            if isinstance(blk, WreathV2Layer) and blk.last_metrics:
                layer_metrics[f"L{idx}_{btype}"] = dict(blk.last_metrics)
            if isinstance(blk.mlp, SparseSwiGLUMoE):
                moe_cvs.append(blk.mlp.last_load_cv)
                moe_drops.append(blk.mlp.last_drop_rate)
                moe_ents.append(blk.mlp.last_routing_entropy_norm)
                if blk.mlp.last_expert_loads:
                    min_expert_load = min(min_expert_load, min(blk.mlp.last_expert_loads))

        aux_stats: dict[str, Any] = {
            "layer_metrics": layer_metrics,
            "abstain_logit": abstain_logit,
        }
        if cfg.use_moe:
            aux_stats["moe_mean_load_cv"] = round(sum(moe_cvs) / max(1, len(moe_cvs)), 4)
            aux_stats["moe_mean_drop_rate"] = round(sum(moe_drops) / max(1, len(moe_drops)), 5)
            aux_stats["moe_mean_routing_entropy_norm"] = round(sum(moe_ents) / max(1, len(moe_ents)), 4)
            aux_stats["moe_min_expert_load"] = round(float(min_expert_load), 5)

        reg_components = {
            "wreath_reg": total_wreath_reg,
            "moe_lb": moe_lb_mean,
            "moe_z": moe_z_mean,
            "moe_aux": moe_aux_loss,
        }
        return ForwardOutput(
            logits=logits,
            mod_logits=None,
            pass_logits=None,
            hidden=h_out if return_hidden else h_out.detach(),
            confidence_logit=conf_logit,
            reg_loss=total_wreath_reg,
            reg_components=reg_components,
            probes=probes,
            aux_stats=aux_stats,
            prompt_state=last_h,
        )

    def state_probe_loss(
        self,
        probes: dict[str, torch.Tensor],
        trace_positions: list[list[int]],
        trace_states: list[list[tuple[int, int, int, int]]],
    ) -> torch.Tensor:
        pa, pb, pc, pt = probes["a"], probes["b"], probes["c"], probes["t"]
        device = pa.device
        la, lb, lc, lt = [], [], [], []
        ta, tb, tc, tt = [], [], [], []
        for b, (pos_list, st_list) in enumerate(zip(trace_positions, trace_states)):
            for pos, (va, vb, vc, vt) in zip(pos_list, st_list):
                if 0 <= pos < pa.shape[1]:
                    la.append(pa[b, pos])
                    lb.append(pb[b, pos])
                    lc.append(pc[b, pos])
                    lt.append(pt[b, pos])
                    ta.append(int(va) % self.config.probe_n_vals)
                    tb.append(int(vb) % self.config.probe_n_vals)
                    tc.append(int(vc) % self.config.probe_n_vals)
                    tt.append(int(vt) % 12)
        if not la:
            return pa.new_zeros(())
        return (
            F.cross_entropy(torch.stack(la), torch.tensor(ta, dtype=torch.long, device=device))
            + F.cross_entropy(torch.stack(lb), torch.tensor(tb, dtype=torch.long, device=device))
            + F.cross_entropy(torch.stack(lc), torch.tensor(tc, dtype=torch.long, device=device))
            + F.cross_entropy(torch.stack(lt), torch.tensor(tt, dtype=torch.long, device=device))
        ) * 0.25

    def compute_logprobs(
        self,
        prompt_ids: torch.Tensor,
        resp_ids: torch.Tensor,
        *,
        prompt_mask: torch.Tensor | None = None,
        resp_mask: torch.Tensor | None = None,
        prompt_mod_ids: torch.Tensor | None = None,
        resp_mod_ids: torch.Tensor | None = None,
        tracker_enabled: bool = True,
        snap_mode_override: str = "config",
        fast_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        lora_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        return_hidden: bool = False,
    ) -> LogProbOutput:
        """Drop-in exact differentiable per-token & sequence logprobs (bucketed, zero PAD gap)."""
        cfg = self.config
        B = prompt_ids.shape[0]
        Lr = resp_ids.shape[1]
        device = prompt_ids.device
        deltas = fast_deltas if fast_deltas is not None else lora_deltas

        p_mask = prompt_mask.bool() if prompt_mask is not None else (prompt_ids != cfg.pad_token_id)
        r_mask = resp_mask.bool() if resp_mask is not None else (resp_ids != cfg.pad_token_id)

        p_lens_list: list[int] = []
        real_prompts: list[torch.Tensor] = []
        for b in range(B):
            valid_idx = torch.nonzero(p_mask[b], as_tuple=False).squeeze(-1)
            rp = prompt_ids[b, :1] if valid_idx.numel() == 0 else prompt_ids[b, valid_idx]
            real_prompts.append(rp)
            p_lens_list.append(int(rp.numel()))

        max_p_real = max(p_lens_list)
        raw_total = max_p_real + Lr
        # Bucket total length to multiple of 64 to keep Apple MPSGraph allocations bounded!
        total_len = min(int(cfg.max_seq_len) + 1, max(raw_total, ((raw_total + 63) // 64) * 64 + 1))
        packed_ids = torch.full((B, total_len), cfg.pad_token_id, dtype=prompt_ids.dtype, device=device)
        packed_mask = torch.zeros((B, total_len), dtype=torch.bool, device=device)
        for b in range(B):
            pl_b = p_lens_list[b]
            end_r = min(total_len, pl_b + Lr)
            use_r = max(0, end_r - pl_b)
            packed_ids[b, :pl_b] = real_prompts[b][:total_len]
            packed_mask[b, :pl_b] = True
            if use_r > 0:
                packed_ids[b, pl_b : pl_b + use_r] = resp_ids[b, :use_r]
                packed_mask[b, pl_b : pl_b + use_r] = r_mask[b, :use_r]

        out = self.forward(
            packed_ids[:, :-1],
            attention_mask=packed_mask[:, :-1],
            tracker_enabled=tracker_enabled,
            snap_mode_override=snap_mode_override,
            fast_deltas=deltas,
            return_hidden=True,
        )
        T_in = out.logits.shape[1]
        p_lens_t = torch.tensor(p_lens_list, dtype=torch.long, device=device)
        pos = ((p_lens_t - 1).unsqueeze(1) + torch.arange(Lr, device=device).unsqueeze(0)).clamp(0, T_in - 1)
        V = out.logits.shape[-1]
        D = out.hidden.shape[-1]
        resp_logits = out.logits.gather(1, pos.unsqueeze(-1).expand(B, Lr, V))
        log_p = F.log_softmax(resp_logits.float(), dim=-1)
        tok_lp = log_p.gather(-1, resp_ids.unsqueeze(-1)).squeeze(-1)
        probs = log_p.exp()
        tok_ent = -(probs * log_p).sum(dim=-1)

        r_f = r_mask.to(tok_lp.dtype)
        tok_lp = tok_lp * r_f
        tok_ent = tok_ent * r_f
        seq_lp = tok_lp.sum(dim=-1)

        p_state = out.hidden[torch.arange(B, device=device), (p_lens_t - 1).clamp(0, T_in - 1)]
        resp_h = out.hidden.gather(1, pos.unsqueeze(-1).expand(B, Lr, D))
        pooled_h = (resp_h * r_f.unsqueeze(-1)).sum(dim=1) / r_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        conf_logit = self.conf_head(p_state, pooled_h) if self.conf_head is not None else None

        reg_tot = out.reg_loss + out.reg_components.get("moe_aux", out.reg_loss.new_zeros(()))
        return LogProbOutput(
            token_logprobs=tok_lp,
            seq_logprob=seq_lp,
            token_entropy=tok_ent,
            logits=resp_logits,
            mod_logits=None,
            reg_loss=reg_tot,
            confidence_logit=conf_logit,
            pooled_hidden=pooled_h if return_hidden else None,
            prompt_state=p_state if return_hidden else None,
        )

    compute_sequence_logprobs = compute_logprobs

    def extract_diagnosis_embedding(
        self,
        prompt_ids: torch.Tensor,
        resp_ids: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        lp_out = self.compute_logprobs(prompt_ids, resp_ids, return_hidden=True, **kwargs)
        assert lp_out.pooled_hidden is not None
        return lp_out.pooled_hidden

    @staticmethod
    def _sample_from_logits(
        logits: torch.Tensor,
        temperature: float,
        top_p: float,
        generator: torch.Generator | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        log_probs = F.log_softmax(logits.float(), dim=-1)
        probs_orig = log_probs.exp()
        entropy = -(probs_orig * log_probs).sum(dim=-1)
        if temperature <= 0.0:
            next_tok = logits.argmax(dim=-1)
            next_lp = log_probs.gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)
            return next_tok, next_lp, entropy

        scaled = logits.float() / float(temperature)
        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
            cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            remove = cum_probs > float(top_p)
            remove[..., 1:] = remove[..., :-1].clone()
            remove[..., 0] = False
            sorted_logits = sorted_logits.masked_fill(remove, -1e9)
            scaled = torch.empty_like(scaled).scatter_(-1, sorted_idx, sorted_logits)
        sample_probs = F.softmax(scaled, dim=-1)
        if generator is not None and sample_probs.device.type == "mps":
            next_tok = (
                torch.multinomial(sample_probs.cpu(), num_samples=1, generator=generator)
                .squeeze(-1)
                .to(sample_probs.device)
            )
        else:
            next_tok = torch.multinomial(sample_probs, num_samples=1, generator=generator).squeeze(-1)
        next_lp = log_probs.gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)
        return next_tok, next_lp, entropy

    def _compute_zone_masks_ar(
        self, token_ids: torch.Tensor, resp_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.config
        flat_ids = token_ids.reshape(-1, token_ids.shape[-1]).cpu().tolist()
        flat_m = resp_mask.reshape(-1, resp_mask.shape[-1]).cpu().tolist()
        th_flat = torch.zeros((len(flat_ids), token_ids.shape[-1]), dtype=torch.bool)
        an_flat = torch.zeros((len(flat_ids), token_ids.shape[-1]), dtype=torch.bool)
        for row_i, (seq, m_seq) in enumerate(zip(flat_ids, flat_m)):
            mode = 0
            for t, (tid, valid) in enumerate(zip(seq, m_seq)):
                if not valid:
                    break
                if tid == cfg.think_start_id:
                    mode = 1
                    th_flat[row_i, t] = True
                elif tid == cfg.think_end_id:
                    th_flat[row_i, t] = True
                    mode = 0
                elif tid == cfg.ans_start_id:
                    mode = 2
                    an_flat[row_i, t] = True
                elif tid == cfg.ans_end_id:
                    an_flat[row_i, t] = True
                    mode = 0
                elif mode == 1:
                    th_flat[row_i, t] = True
                elif mode == 2:
                    an_flat[row_i, t] = True
        return th_flat.view_as(resp_mask).to(token_ids.device), an_flat.view_as(resp_mask).to(token_ids.device)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor | list[list[int]],
        *,
        prompt_mod_ids: torch.Tensor | list[list[int]] | None = None,
        tokenizer: Any | None = None,
        num_samples: int = 1,
        k: int | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_new_tokens: int | None = None,
        max_think_tokens: int = 28,
        max_ans_tokens: int = 12,
        seed: int | None = None,
        tracker_enabled: bool = True,
        snap_mode_override: str = "config",
        snap_mode: str | None = None,
        snap_chunk: int | None = None,
        precision_override: str | None = None,
        think_corrupt: str = "none",
        corrupt_think_mode: str | None = None,
        fast_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        lora_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        return_logprobs: bool = True,
        return_confidence: bool = True,
        return_conf: bool | None = None,
        bucket: int = 64,
    ) -> GenerationOutput:
        """Bucket-padded MPSGraph-safe vectorized greedy & K-rollout generation."""
        was_training = self.training
        self.eval()
        cfg = self.config
        device = self.base_emb.weight.device
        K = int(k if k is not None else num_samples)
        eff_snap_mode = snap_mode if snap_mode is not None else snap_mode_override
        eff_corrupt = corrupt_think_mode if corrupt_think_mode is not None else think_corrupt
        eff_ret_conf = return_confidence if return_conf is None else bool(return_conf)
        deltas = fast_deltas if fast_deltas is not None else lora_deltas
        pad_id = cfg.pad_token_id

        gen: torch.Generator | None = None
        if seed is not None:
            gen = torch.Generator(device="cpu" if device.type == "mps" else device)
            gen.manual_seed(int(seed))

        if isinstance(prompt_ids, torch.Tensor):
            raw_p = [prompt_ids.tolist()] if prompt_ids.dim() == 1 else prompt_ids.tolist()
        else:
            raw_p = [list(p) for p in prompt_ids]

        B = len(raw_p)
        prompts_clean: list[list[int]] = []
        for p_row in raw_p:
            end = len(p_row)
            while end > 1 and p_row[end - 1] == pad_id:
                end -= 1
            prompts_clean.append(p_row[:end])

        exp_deltas = None
        if deltas is not None:
            exp_deltas = {
                dk: (
                    (A.repeat_interleave(K, dim=0), Bm.repeat_interleave(K, dim=0))
                    if (A.ndim == 3 and A.shape[0] == B and K > 1)
                    else (A, Bm)
                )
                for dk, (A, Bm) in deltas.items()
            }

        max_new = (
            int(max_new_tokens)
            if max_new_tokens is not None
            else int(max_think_tokens + max_ans_tokens + 6)
        )
        max_p = max(len(p) for p in prompts_clean)
        BK = B * K
        max_total = min(int(cfg.max_seq_len), max_p + max_new)
        buf_cap = min(int(cfg.max_seq_len), max(bucket, ((max_total + bucket - 1) // bucket) * bucket))

        buf = torch.full((BK, buf_cap), pad_id, dtype=torch.long, device=device)
        buf_mask = torch.zeros((BK, buf_cap), dtype=torch.bool, device=device)
        cur_lens: list[int] = []
        prompt_lens_bk: list[int] = []
        for b, pc in enumerate(prompts_clean):
            if len(pc) > buf_cap - 1:
                pc = pc[-(buf_cap - 1) :]
            p_t = torch.tensor(pc, dtype=torch.long, device=device)
            for ki in range(K):
                row = b * K + ki
                buf[row, : len(pc)] = p_t
                buf_mask[row, : len(pc)] = True
                cur_lens.append(len(pc))
                prompt_lens_bk.append(len(pc))

        out_toks = torch.full((BK, max_new), pad_id, dtype=torch.long, device=device)
        out_lps = torch.zeros((BK, max_new), dtype=torch.float32, device=device)
        out_ents = torch.zeros((BK, max_new), dtype=torch.float32, device=device)
        out_valid = torch.zeros((BK, max_new), dtype=torch.bool, device=device)
        done = [False] * BK
        seen_ans = [False] * BK
        corrupted_done = [False] * BK
        prompt_state_saved: torch.Tensor | None = None
        last_hidden_saved = torch.zeros((BK, cfg.d_model), device=device, dtype=torch.float32)
        ar_rows = torch.arange(BK, device=device)

        for step in range(max_new):
            if all(done):
                break
            cur_max = max(cur_lens)
            step_T = min(buf_cap, max(bucket, ((cur_max + bucket - 1) // bucket) * bucket))
            out = self.forward(
                buf[:, :step_T],
                attention_mask=buf_mask[:, :step_T],
                tracker_enabled=tracker_enabled,
                snap_mode_override=eff_snap_mode,
                snap_chunk=snap_chunk,
                precision_override=precision_override,
                fast_deltas=exp_deltas,
                return_hidden=True,
            )
            pos_idx = torch.tensor([cl - 1 for cl in cur_lens], dtype=torch.long, device=device)
            step_logits = out.logits[ar_rows, pos_idx]
            step_h = out.hidden[ar_rows, pos_idx]
            if step == 0:
                prompt_state_saved = step_h.detach().clone()

            nxt_tok, nxt_lp, nxt_ent = self._sample_from_logits(
                step_logits, temperature=float(temperature), top_p=float(top_p), generator=gen
            )
            nxt_list = nxt_tok.tolist()
            for row in range(BK):
                if done[row]:
                    continue
                t_val = int(nxt_list[row])
                out_toks[row, step] = t_val
                out_lps[row, step] = nxt_lp[row]
                out_ents[row, step] = nxt_ent[row]
                out_valid[row, step] = True
                last_hidden_saved[row] = step_h[row].float()
                if t_val == cfg.ans_start_id:
                    seen_ans[row] = True
                if (
                    t_val == cfg.eos_token_id
                    or (eff_corrupt == "none" and seen_ans[row] and t_val == cfg.ans_end_id)
                    or cur_lens[row] >= buf_cap
                ):
                    done[row] = True
                else:
                    buf[row, cur_lens[row]] = t_val
                    buf_mask[row, cur_lens[row]] = True
                    cur_lens[row] += 1
                    if eff_corrupt != "none" and not corrupted_done[row] and t_val == cfg.think_end_id:
                        corrupted_done[row] = True
                        p0 = prompt_lens_bk[row]
                        p1 = cur_lens[row] - 1
                        if p1 > p0:
                            prefix_slice = buf[row, p0:p1]
                            hits = torch.nonzero(prefix_slice == cfg.think_start_id, as_tuple=False).squeeze(-1)
                            c_start = p0 + int(hits[0].item()) + 1 if hits.numel() > 0 else p0
                            if p1 > c_start:
                                span = buf[row, c_start:p1]
                                if eff_corrupt in ("mask", "zero"):
                                    buf[row, c_start:p1] = cfg.mask_token_id
                                elif eff_corrupt == "shuffle":
                                    buf[row, c_start:p1] = torch.flip(span, dims=[0])

        toks_3d = out_toks.view(B, K, max_new)
        lps_3d = out_lps.view(B, K, max_new)
        ents_3d = out_ents.view(B, K, max_new)
        resp_mask_3d = out_valid.view(B, K, max_new)
        think_mask_3d, ans_mask_3d = self._compute_zone_masks_ar(toks_3d, resp_mask_3d)
        seq_lps_2d = (lps_3d * resp_mask_3d.to(lps_3d.dtype)).sum(dim=-1)

        conf_l, conf_s = None, None
        if eff_ret_conf and self.conf_head is not None and prompt_state_saved is not None:
            conf_l = self.conf_head(prompt_state_saved.float(), last_hidden_saved).view(B, K)
            conf_s = torch.sigmoid(conf_l)
        p_state_b = prompt_state_saved.view(B, K, -1)[:, 0] if prompt_state_saved is not None else None

        texts, th_texts, an_texts = None, None, None
        if tokenizer is not None:
            texts, th_texts, an_texts = [], [], []
            for b in range(B):
                bt, bth, ban = [], [], []
                for ki in range(K):
                    t_row = toks_3d[b, ki].cpu().tolist()
                    th_s, an_s = tokenizer.decode_think_and_ans(t_row, None, zone_split=None)
                    bt.append(tokenizer.decode(t_row, None, skip_special_tokens=False))
                    bth.append(th_s)
                    ban.append(an_s)
                texts.append(bt)
                th_texts.append(bth)
                an_texts.append(ban)

        if was_training:
            self.train()
        return GenerationOutput(
            token_ids=toks_3d,
            mod_ids=None,
            texts=texts,
            think_texts=th_texts,
            ans_texts=an_texts,
            token_logprobs=lps_3d if return_logprobs else None,
            seq_logprobs=seq_lps_2d if return_logprobs else None,
            resp_mask=resp_mask_3d,
            think_mask=think_mask_3d,
            ans_mask=ans_mask_3d,
            conf_logits=conf_l,
            confidence_scores=conf_s,
            token_entropies=ents_3d if return_logprobs else None,
            prompt_state=p_state_b,
        )

    generate_rollouts = generate


# =====================================================================
# 8. Exact O(T) Cached AR Greedy Decode for Dense & DeltaNet V3 Models
# =====================================================================

@torch.no_grad()
def _delta_wy_prefill_with_state(
    k: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    scan_precision: str,
    chunk_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Chunkwise WY DeltaNet prefill returning `(y [B, T, H, d_v], S_end [B, H, d_v, d_k])`."""
    B, T, H_n, d_k = k.shape
    d_v = v.shape[-1]
    device = k.device
    C = int(chunk_size)
    assert T > 0 and (T % C == 0), f"prefill len {T} must divide by chunk_size {C}"
    nc = T // C
    K_t = _cast_scan_tensor(k.permute(0, 2, 1, 3), scan_precision, False).reshape(B, H_n, nc, C, d_k)
    V_t = _cast_scan_tensor(v.permute(0, 2, 1, 3), scan_precision, False).reshape(B, H_n, nc, C, d_v)
    Q_t = _cast_scan_tensor(q.permute(0, 2, 1, 3), scan_precision, False).reshape(B, H_n, nc, C, d_k)
    A_t = _cast_scan_tensor(alpha.permute(0, 2, 1), scan_precision, False).reshape(B, H_n, nc, C)
    Be_t = _cast_scan_tensor(beta.permute(0, 2, 1), scan_precision, False).reshape(B, H_n, nc, C)
    A32 = A_t.float()
    idx_c = torch.arange(C, device=device)
    tril_m = idx_c.unsqueeze(1) >= idx_c.unsqueeze(0)
    stril_m = idx_c.unsqueeze(1) > idx_c.unsqueeze(0)
    pos_m = A32 > 1e-12
    zc = torch.cumsum((~pos_m).to(torch.int32), dim=-1)
    no_z = (zc.unsqueeze(-1) - zc.unsqueeze(-2)) == 0
    slog = torch.where(pos_m, torch.log(A32.clamp(min=1e-12)), torch.zeros_like(A32))
    cs = torch.cumsum(slog, dim=-1)
    cs_diff = (cs.unsqueeze(-1) - cs.unsqueeze(-2)).clamp(max=0.0)
    D_m = torch.where(tril_m & no_z, torch.exp(cs_diff), torch.zeros_like(cs_diff)).to(K_t.dtype)
    gam = torch.cumprod(A32, dim=-1).to(K_t.dtype)
    KK = torch.matmul(K_t, K_t.transpose(-1, -2))
    L_m = (Be_t.unsqueeze(-1) * D_m * KK) * stril_m.to(K_t.dtype)
    I_c = torch.eye(C, device=device, dtype=K_t.dtype)
    M_m = I_c - L_m
    P_m = torch.matmul(L_m, L_m)
    M_m = torch.matmul(I_c + P_m, M_m)
    P_m = torch.matmul(P_m, P_m)
    M_m = torch.matmul(I_c + P_m, M_m)
    P_m = torch.matmul(P_m, P_m)
    M_m = torch.matmul(I_c + P_m, M_m)
    U0 = torch.matmul(M_m, V_t * Be_t.unsqueeze(-1))
    W_m = torch.matmul(M_m, K_t * (Be_t * gam).unsqueeze(-1))
    QK_d = torch.matmul(Q_t, K_t.transpose(-1, -2)) * D_m
    Q_g = Q_t * gam.unsqueeze(-1)
    K_end = K_t * D_m[..., -1, :].unsqueeze(-1)
    g_end = gam[..., -1:].unsqueeze(-1)
    S = torch.zeros((B, H_n, d_v, d_k), device=device, dtype=K_t.dtype)
    outs = []
    for c_i in range(nc):
        St = S.transpose(-1, -2)
        Uc = U0[:, :, c_i] - torch.matmul(W_m[:, :, c_i], St)
        outs.append(torch.matmul(Q_g[:, :, c_i], St) + torch.matmul(QK_d[:, :, c_i], Uc))
        S = g_end[:, :, c_i] * S + torch.matmul(Uc.transpose(-1, -2), K_end[:, :, c_i])
    y = torch.cat(outs, dim=2).permute(0, 2, 1, 3)  # [B, T, H, d_v]
    return y, S


@torch.no_grad()
def _delta_single_step(
    S: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    scan_precision: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-token exact DeltaNet recurrence step: `k,q: [B,H,d_k]`, `v: [B,H,d_v]`."""
    B, H_n, _ = k.shape
    kc = _cast_scan_tensor(k, scan_precision, False)
    vc = _cast_scan_tensor(v, scan_precision, False)
    qc = _cast_scan_tensor(q, scan_precision, False)
    ac = _cast_scan_tensor(alpha, scan_precision, False).view(B, H_n, 1, 1)
    bc = _cast_scan_tensor(beta, scan_precision, False).view(B, H_n, 1)
    S = ac * S
    if scan_precision == "fp8_sim":
        S = quantize_fp8_e4m3(S, use_ste=False)
        pred_v = fp8_matmul(S, kc.unsqueeze(-1), use_ste=False).squeeze(-1)
        delta = quantize_fp8_e4m3((vc - pred_v) * bc, use_ste=False)
        S = quantize_fp8_e4m3(
            S + quantize_fp8_e4m3(delta.unsqueeze(-1) * kc.unsqueeze(-2), use_ste=False),
            use_ste=False,
        )
        y = fp8_matmul(S, qc.unsqueeze(-1), use_ste=False).squeeze(-1)
        return y, S
    pred_v = torch.matmul(S, kc.unsqueeze(-1)).squeeze(-1)
    delta = (vc - pred_v) * bc
    S = S + delta.unsqueeze(-1) * kc.unsqueeze(-2)
    y = torch.matmul(S, qc.unsqueeze(-1)).squeeze(-1)
    return y, S


@torch.no_grad()
def _group_prefill_with_seg_state(
    G: torch.Tensor,
    snap_mode: str,
    snap_c: int | None,
    boundary_mask: torch.Tensor | None,
    snap_fn: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """Exact group scan over `[B, M, T, d, d]` returning `(U_all, U_seg_base, P_seg, last_snap_pos)`."""
    B, M, T, d, _ = G.shape
    device = G.device
    G_f = G.float()
    eye = torch.eye(d, device=device, dtype=torch.float32).view(1, 1, d, d).expand(B, M, d, d).clone()
    use_snap = snap_c is not None and snap_c > 0 and snap_mode != "none"
    sc = int(snap_c) if (snap_c is not None and snap_c > 0) else 0
    thinned = (
        _thin_op_boundaries(boundary_mask, sc)
        if (use_snap and snap_mode == "op_boundary" and boundary_mask is not None)
        else None
    )
    U_base = eye.clone()
    P_seg = eye.clone()
    last_snap = [-sc] * B
    outs = []
    for t in range(T):
        P_seg = torch.matmul(G_f[:, :, t], P_seg)
        if use_snap:
            if thinned is not None:
                bm_t = thinned[:, t]
                if bm_t.any():
                    snapped_p = snap_fn(P_seg[bm_t].reshape(-1, d, d)).reshape(-1, M, d, d)
                    new_base = snap_fn(
                        torch.matmul(snapped_p, U_base[bm_t]).reshape(-1, d, d)
                    ).reshape(-1, M, d, d)
                    U_base = U_base.clone()
                    P_seg = P_seg.clone()
                    U_base[bm_t] = new_base
                    P_seg[bm_t] = eye[bm_t]
                    for b_i in torch.nonzero(bm_t, as_tuple=False).squeeze(-1).tolist():
                        last_snap[int(b_i)] = t
                U_t = torch.matmul(P_seg, U_base)
            elif (t + 1) % sc == 0:
                snapped_p = snap_fn(P_seg.reshape(-1, d, d)).reshape(B, M, d, d)
                U_base = snap_fn(torch.matmul(snapped_p, U_base).reshape(-1, d, d)).reshape(B, M, d, d)
                P_seg = eye.clone()
                U_t = U_base
                last_snap = [t] * B
            else:
                U_t = torch.matmul(P_seg, U_base)
        else:
            U_t = P_seg
        outs.append(U_t)
    return torch.stack(outs, dim=2), U_base, P_seg, last_snap


@torch.no_grad()
def _group_single_step(
    G_t: torch.Tensor,
    U_base: torch.Tensor,
    P_seg: torch.Tensor,
    last_snap: list[int],
    t: int,
    tok_ids_list: list[int],
    *,
    snap_mode: str,
    snap_c: int | None,
    boundary_set: set[int],
    snap_fn: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-token exact group recurrence matching `chunk_parallel_group_scan`."""
    B, M, d, _ = G_t.shape
    eye = torch.eye(d, device=G_t.device, dtype=torch.float32).view(1, 1, d, d)
    P_seg = torch.matmul(G_t.float(), P_seg)
    use_snap = snap_c is not None and snap_c > 0 and snap_mode != "none"
    if not use_snap:
        return P_seg, U_base, P_seg
    sc = int(snap_c)
    if snap_mode == "op_boundary" and boundary_set:
        snap_rows = [
            b for b in range(B)
            if (tok_ids_list[b] in boundary_set) and ((t - last_snap[b]) >= sc)
        ]
        if snap_rows:
            idx_t = torch.tensor(snap_rows, dtype=torch.long, device=G_t.device)
            sp = snap_fn(P_seg[idx_t].reshape(-1, d, d)).reshape(-1, M, d, d)
            nb = snap_fn(torch.matmul(sp, U_base[idx_t]).reshape(-1, d, d)).reshape(-1, M, d, d)
            U_base = U_base.clone()
            P_seg = P_seg.clone()
            U_base[idx_t] = nb
            P_seg[idx_t] = eye.expand(len(snap_rows), M, d, d)
            for b in snap_rows:
                last_snap[b] = t
        return torch.matmul(P_seg, U_base), U_base, P_seg
    if (t + 1) % sc == 0:
        sp = snap_fn(P_seg.reshape(-1, d, d)).reshape(B, M, d, d)
        U_base = snap_fn(torch.matmul(sp, U_base).reshape(-1, d, d)).reshape(B, M, d, d)
        P_seg = eye.expand(B, M, d, d).clone()
        for b in range(B):
            last_snap[b] = t
        return U_base, U_base, P_seg
    return torch.matmul(P_seg, U_base), U_base, P_seg


def _run_wreath_mlp_exact(blk: WreathV2Layer, x_w: torch.Tensor) -> torch.Tensor:
    if isinstance(blk.mlp, SparseSwiGLUMoE):
        blk.mlp._active_pad_mask = None
        blk.mlp._explicit_precision_override = None
        blk.mlp._has_explicit_precision = True
        y_m = blk.mlp(blk.norm2(x_w), precision_override="fp32")
        blk.mlp.pop_aux_losses(x_w)
        return y_m
    return blk.mlp(blk.norm2(x_w), precision_override="fp32")


@torch.no_grad()
def greedy_decode_v3_cached(
    model: PhilosopherV3Model,
    tokenizer: PhilosopherV2Tokenizer,
    prompts: Sequence[str],
    device: str | torch.device,
    *,
    max_think_tokens: int = 28,
    max_ans_tokens: int = 14,
    snap_mode_override: str = "config",
    snap_chunk: int | None = None,
    precision_override: str | None = None,
) -> list[tuple[str, str]]:
    """Fast exact O(T) recurrent DeltaNet + Wreath v1.2 (CRT Clock & Swap-Box) + KV-cached AR decode."""
    if not prompts:
        return []
    supported_types = ("attn", "deltanet", "clock_crt", "swap_unsigned")
    can_fast = (
        all(bt in supported_types for bt in model.enc_block_types)
        and all(
            (not isinstance(blk, WreathV2Layer)) or (blk.config.wreath_refine_passes <= 1)
            for blk in model.enc_blocks
        )
        and (precision_override is None or (precision_override == "fp8_sim" and not model.config.use_wreath))
    )
    if not can_fast:
        p_seqs = [tokenizer.encode(p, add_bos=True, add_eos=False) for p in prompts]
        g = model.generate(
            p_seqs,
            tokenizer=tokenizer,
            num_samples=1,
            temperature=0.0,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
            snap_mode_override=snap_mode_override,
            snap_chunk=snap_chunk,
            precision_override=precision_override,
            return_logprobs=False,
            return_confidence=False,
        )
        assert g.think_texts is not None and g.ans_texts is not None
        return [(g.think_texts[i][0], g.ans_texts[i][0]) for i in range(len(prompts))]

    was_train = model.training
    model.eval()
    cfg = model.config
    pad_id = cfg.pad_token_id
    max_seq = int(cfg.max_seq_len)
    x_dt = torch.bfloat16 if cfg.use_bf16_weights else torch.float32
    boundary_set = {int(tid) for tid in cfg.snap_boundary_token_ids}

    p_seqs = []
    for p in prompts:
        pb = tokenizer.encode(p, add_bos=True, add_eos=False)
        if len(pb) > max_seq - 1:
            pb = pb[-(max_seq - 1) :]
        p_seqs.append(pb)

    B = len(p_seqs)
    max_new = int(max_think_tokens + max_ans_tokens + 6)
    p_lens = [len(s) for s in p_seqs]
    min_p = min(p_lens)
    max_p = max(p_lens)
    pre_len = 0 if precision_override == "fp8_sim" else (((max(0, min_p - 1)) // 16) * 16)
    states: list[Any] = [None] * cfg.n_layers

    # 1. Exact parallel prefill over shared prefix [0 : pre_len]
    if pre_len > 0:
        pre_ids = torch.tensor([s[:pre_len] for s in p_seqs], dtype=torch.long, device=device)
        bmask_pre = model._build_boundary_mask(pre_ids)
        x = model.base_emb(pre_ids).to(x_dt)
        for li in range(cfg.n_layers):
            blk = model.enc_blocks[li]
            btype = model.enc_block_types[li]
            if btype == "attn":
                assert isinstance(blk, V3CausalAttentionBlock)
                h = blk.norm1(x.float()).to(x.dtype)
                q, k, v = blk.qkv(h).chunk(3, dim=-1)
                q = q.view(B, pre_len, blk.n_heads, blk.d_head).transpose(1, 2)
                k = k.view(B, pre_len, blk.n_heads, blk.d_head).transpose(1, 2)
                v = v.view(B, pre_len, blk.n_heads, blk.d_head).transpose(1, 2)
                if blk.pos_encoding in ("rope", "rope_sliding"):
                    q = apply_rope(q, base=blk.rope_base)
                    k = apply_rope(k, base=blk.rope_base)
                if blk.attn_window is not None:
                    idx_w = torch.arange(pre_len, device=device)
                    diff_w = idx_w.unsqueeze(1) - idx_w.unsqueeze(0)
                    allowed_w = (diff_w >= 0) & (diff_w < int(blk.attn_window))
                    y = F.scaled_dot_product_attention(
                        q, k, v, attn_mask=allowed_w.view(1, 1, pre_len, pre_len), is_causal=False
                    )
                    keep = int(blk.attn_window)
                    states[li] = (k[:, :, -keep:].contiguous(), v[:, :, -keep:].contiguous())
                else:
                    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                    states[li] = (k.contiguous(), v.contiguous())
                y = y.to(x.dtype).transpose(1, 2).reshape(B, pre_len, blk.d_model)
                x = x + blk.out_proj(y)
                h2 = blk.norm2(x.float()).to(x.dtype)
                x = x + (blk.mlp.forward_with_aux(h2)[0] if isinstance(blk.mlp, SparseSwiGLUMoE) else blk.mlp(h2))
            elif btype == "deltanet":
                assert isinstance(blk, V3DeltaNetBlock)
                h_f32 = blk.norm1(x.float())
                ks = blk.conv.kernel_size[0]
                ht = h_f32.transpose(1, 2)
                h_c = F.silu(blk.conv(ht)[:, :, :pre_len].transpose(1, 2))
                cbuf = ht[:, :, -(ks - 1) :].contiguous() if pre_len >= ks - 1 else F.pad(ht, (ks - 1 - pre_len, 0))
                q, k, v = blk.qkv(h_c.to(x.dtype)).chunk(3, dim=-1)
                q = F.normalize(q.view(B, pre_len, blk.n_heads, blk.d_head).float(), dim=-1).to(x.dtype)
                k = F.normalize(k.view(B, pre_len, blk.n_heads, blk.d_head).float(), dim=-1).to(x.dtype)
                v = v.view(B, pre_len, blk.n_heads, blk.d_head)
                alpha = apply_alpha_gate(blk.alpha_proj(h_f32), zone=0.0, mode="none")
                if blk.std_alpha_max is not None:
                    alpha = alpha.clamp(max=float(blk.std_alpha_max))
                beta = torch.sigmoid(blk.beta_proj(h_f32))
                y_d, S = _delta_wy_prefill_with_state(k, v, q, alpha, beta, blk.scan_precision, chunk_size=16)
                y = y_d.to(x.dtype).reshape(B, pre_len, blk.d_model)
                states[li] = (cbuf, S)
                x = x + blk.out_proj(y)
                h2 = blk.norm2(x.float()).to(x.dtype)
                x = x + (blk.mlp.forward_with_aux(h2)[0] if isinstance(blk.mlp, SparseSwiGLUMoE) else blk.mlp(h2))
            elif btype == "clock_crt":
                assert isinstance(blk, WreathV2Layer)
                wcfg = blk.config
                smode, sc = blk._resolve_snap(snap_mode_override, snap_chunk)
                x_w = x.float()
                h = blk.norm1(x_w)
                C_w = blk.n_wreath_heads
                D_d = blk.n_dials
                th = wcfg.max_clk_angle * torch.tanh(blk.w_clk_th(h * float(wcfg.wreath_gate_scale))).view(
                    B, pre_len, C_w, D_d
                )
                R_clk = rot2d(th)  # [B, pre_len, C_w, D_d, 2, 2]
                u_dials = []
                dial_states: list[tuple[torch.Tensor, torch.Tensor, list[int]]] = []
                for m_idx, M_val in enumerate(wcfg.clock_moduli):
                    R_m = R_clk[:, :, :, m_idx].permute(0, 2, 1, 3, 4)  # [B, C_w, pre_len, 2, 2]
                    snap_m = lambda U_in, _M=int(M_val): snap_rot2d_m(U_in, M=_M)
                    U_m, ub_m, ps_m, ls_m = _group_prefill_with_seg_state(R_m, smode, sc, bmask_pre, snap_m)
                    u_dials.append(U_m.permute(0, 2, 1, 3, 4))
                    dial_states.append((ub_m, ps_m, ls_m))
                U_clk = torch.stack(u_dials, dim=3)  # [B, pre_len, C_w, D_d, 2, 2]
                phi = wcfg.max_clk_angle * torch.tanh(blk.w_clk_phi(h)).view(B, pre_len, C_w, D_d)
                c_beta = apply_deadzone_gate(
                    blk.w_clk_beta(h).view(B, pre_len, C_w, D_d),
                    zone=wcfg.clk_beta_deadzone,
                    active=(wcfg.clk_beta_deadzone > 0.0),
                )
                reset_hand = torch.stack([torch.cos(phi), torch.sin(phi)], dim=-1)
                w_hand = torch.einsum("btwdji,btwdj->btwdi", U_clk, reset_hand)
                init_hand = torch.zeros((B, C_w * D_d, 2), device=device, dtype=torch.float32)
                init_hand[..., 0] = 1.0
                S_clk = chunk_parallel_scalar_affine_scan(
                    c_beta.reshape(B, pre_len, C_w * D_d),
                    w_hand.reshape(B, pre_len, C_w * D_d, 2),
                    init_hand,
                    precision="fp32",
                    training=False,
                    chunk_size=wcfg.scan_chunk_size,
                ).view(B, pre_len, C_w, D_d, 2)
                S_clk_end = S_clk[:, -1].contiguous()
                cur_hand = F.normalize(torch.einsum("btwdij,btwdj->btwdi", U_clk, S_clk), dim=-1, eps=1e-6)
                y_clk = blk.clk_out_proj(cur_hand.reshape(B, pre_len, C_w, 2 * D_d)).reshape(
                    B, pre_len, C_w * blk.d_head
                )
                std_state = None
                if blk.n_std_heads > 0:
                    ks = blk.conv.kernel_size[0]
                    ht = h.transpose(1, 2)
                    h_c = F.silu(blk.conv(ht)[:, :, :pre_len].transpose(1, 2))
                    cbuf = ht[:, :, -(ks - 1) :].contiguous() if pre_len >= ks - 1 else F.pad(ht, (ks - 1 - pre_len, 0))
                    h_g = h_c if wcfg.use_conv_in_gates else h
                    q_s, k_s, v_s = blk.qkv(h_c).chunk(3, dim=-1)
                    q_s = F.normalize(q_s.view(B, pre_len, blk.n_std_heads, blk.d_head), dim=-1)
                    k_s = F.normalize(k_s.view(B, pre_len, blk.n_std_heads, blk.d_head), dim=-1)
                    v_s = v_s.view(B, pre_len, blk.n_std_heads, blk.d_head)
                    alpha_s = apply_alpha_gate(
                        blk.alpha_proj(h_g), zone=wcfg.alpha_deadzone, mode=wcfg.alpha_deadzone_mode
                    )
                    if wcfg.std_alpha_max is not None:
                        alpha_s = alpha_s.clamp(max=float(wcfg.std_alpha_max))
                    beta_s = torch.sigmoid(blk.beta_proj(h_g))
                    y_std, S_std = _delta_wy_prefill_with_state(k_s, v_s, q_s, alpha_s, beta_s, "fp32", chunk_size=16)
                    y = torch.cat([y_clk, y_std.reshape(B, pre_len, blk.n_std_heads * blk.d_head)], dim=-1)
                    std_state = (cbuf, S_std)
                else:
                    y = y_clk
                states[li] = (dial_states, S_clk_end, std_state)
                x_w = x_w + blk.out_proj(y, precision_override="fp32")
                x_w = x_w + _run_wreath_mlp_exact(blk, x_w)
                x = x_w.to(x_dt)
            else:  # swap_unsigned
                assert isinstance(blk, WreathV2Layer)
                wcfg = blk.config
                smode, sc = blk._resolve_snap(snap_mode_override, snap_chunk)
                x_w = x.float()
                h = blk.norm1(x_w)
                if blk._need_conv:
                    ks = blk.conv.kernel_size[0]
                    ht = h.transpose(1, 2)
                    h_c = F.silu(blk.conv(ht)[:, :, :pre_len].transpose(1, 2))
                    cbuf = ht[:, :, -(ks - 1) :].contiguous() if pre_len >= ks - 1 else F.pad(ht, (ks - 1 - pre_len, 0))
                else:
                    h_c = h
                    cbuf = None
                h_w = h_c if wcfg.use_conv_in_wreath else h
                h_g = h_c if wcfg.use_conv_in_gates else h
                q_u, k_u, v_u = blk.qkv(h_w).chunk(3, dim=-1)
                q_all = q_u.view(B, pre_len, blk.n_heads, blk.d_head)
                k_all = k_u.view(B, pre_len, blk.n_heads, blk.d_head)
                v_all = v_u.view(B, pre_len, blk.n_heads, blk.d_head)
                S_w = blk.n_wreath_heads
                d_s = blk.d_swap
                R_n = blk.n_reflections
                if wcfg.wreath_alpha_one:
                    alpha_w = h.new_ones((B, pre_len, S_w))
                    alpha_s_raw = (
                        apply_alpha_gate(blk.alpha_proj(h_g), zone=wcfg.alpha_deadzone, mode=wcfg.alpha_deadzone_mode)
                        if blk.n_std_heads > 0
                        else None
                    )
                else:
                    alpha_all = apply_alpha_gate(
                        blk.alpha_proj(h_g), zone=wcfg.alpha_deadzone, mode=wcfg.alpha_deadzone_mode
                    )
                    alpha_w = alpha_all[:, :, :S_w]
                    alpha_s_raw = alpha_all[:, :, S_w:] if blk.n_std_heads > 0 else None
                beta_all = apply_deadzone_gate(
                    blk.beta_proj(h_g), zone=wcfg.beta_deadzone, active=(wcfg.beta_deadzone > 0.0)
                )
                k_swap = F.normalize(k_all[:, :, :S_w, :d_s], dim=-1)
                q_swap = F.normalize(q_all[:, :, :S_w, :d_s], dim=-1)
                if wcfg.addr_deadzone > 0.0:
                    k_swap = apply_address_deadzone(k_swap, active=True, hard_snap=wcfg.addr_hard_snap, thresh=wcfg.addr_deadzone)
                    q_swap = apply_address_deadzone(q_swap, active=True, hard_snap=wcfg.addr_hard_snap, thresh=wcfg.addr_deadzone)
                hk = F.normalize(blk.w_hh_k(h_w).view(B, pre_len, S_w, R_n, d_s), dim=-1)
                hb = 2.0 * apply_deadzone_gate(
                    blk.w_hh_b(h_w).view(B, pre_len, S_w, R_n), zone=wcfg.hb_deadzone, active=(wcfg.hb_deadzone > 0.0)
                )
                eye_s = torch.eye(d_s, device=device, dtype=torch.float32).view(1, 1, 1, d_s, d_s)
                G = eye_s.expand(B, pre_len, S_w, d_s, d_s)
                for r in range(R_n):
                    hk_r = hk[..., r, :]
                    hb_r = hb[..., r].unsqueeze(-1).unsqueeze(-1)
                    H_r = eye_s - hb_r * (hk_r.unsqueeze(-1) * hk_r.unsqueeze(-2))
                    G = H_r if r == 0 else torch.matmul(H_r, G)
                U_sw, ub_sw, ps_sw, ls_sw = _group_prefill_with_seg_state(
                    G.permute(0, 2, 1, 3, 4), smode, sc, bmask_pre, snap_to_exact_unsigned_perm
                )
                U_sw = U_sw.permute(0, 2, 1, 3, 4)
                bk_eff = torch.einsum("btwij,btwi->btwj", U_sw, k_swap)
                bq_eff = torch.einsum("btwij,btwi->btwj", U_sw, q_swap)
                y_swap, S_swap = _delta_wy_prefill_with_state(
                    bk_eff, v_all[:, :, :S_w], bq_eff, alpha_w, beta_all[:, :, :S_w], "fp32", chunk_size=16
                )
                S_std = None
                if blk.n_std_heads > 0:
                    q_c, k_c, v_c = blk.qkv(h_c).chunk(3, dim=-1)
                    q_s = F.normalize(q_c.view(B, pre_len, blk.n_heads, blk.d_head)[:, :, S_w:], dim=-1)
                    k_s = F.normalize(k_c.view(B, pre_len, blk.n_heads, blk.d_head)[:, :, S_w:], dim=-1)
                    v_s = v_c.view(B, pre_len, blk.n_heads, blk.d_head)[:, :, S_w:]
                    assert alpha_s_raw is not None
                    alpha_s = alpha_s_raw.clamp(max=float(wcfg.std_alpha_max)) if wcfg.std_alpha_max is not None else alpha_s_raw
                    y_std, S_std = _delta_wy_prefill_with_state(
                        k_s, v_s, q_s, alpha_s, beta_all[:, :, S_w:], "fp32", chunk_size=16
                    )
                    y = torch.cat([y_swap, y_std], dim=2).reshape(B, pre_len, blk.d_model)
                else:
                    y = y_swap.reshape(B, pre_len, blk.d_model)
                states[li] = ((ub_sw, ps_sw, ls_sw), S_swap, cbuf, S_std)
                x_w = x_w + blk.out_proj(y, precision_override="fp32")
                x_w = x_w + _run_wreath_mlp_exact(blk, x_w)
                x = x_w.to(x_dt)

    # 2. Fixed-shape (B, 1) single-token recurrent/KV step
    def _step_one(tok_ids_list: list[int], t: int) -> torch.Tensor:
        tok_ids_b = torch.tensor(tok_ids_list, dtype=torch.long, device=device)
        x_t = model.base_emb(tok_ids_b).unsqueeze(1).to(x_dt)
        for li in range(cfg.n_layers):
            blk = model.enc_blocks[li]
            btype = model.enc_block_types[li]
            if btype == "attn":
                assert isinstance(blk, V3CausalAttentionBlock)
                h = blk.norm1(x_t.float()).to(x_t.dtype)
                q, k, v = blk.qkv(h, precision_override=precision_override).chunk(3, dim=-1)
                q = q.view(B, 1, blk.n_heads, blk.d_head).transpose(1, 2)
                k = k.view(B, 1, blk.n_heads, blk.d_head).transpose(1, 2)
                v = v.view(B, 1, blk.n_heads, blk.d_head).transpose(1, 2)
                if blk.pos_encoding in ("rope", "rope_sliding"):
                    q = apply_rope(q, base=blk.rope_base, offset=t)
                    k = apply_rope(k, base=blk.rope_base, offset=t)
                if states[li] is None:
                    k_buf, v_buf = k, v
                else:
                    k_buf = torch.cat([states[li][0], k], dim=2)
                    v_buf = torch.cat([states[li][1], v], dim=2)
                    if blk.attn_window is not None and k_buf.shape[2] > blk.attn_window:
                        k_buf = k_buf[:, :, -blk.attn_window :]
                        v_buf = v_buf[:, :, -blk.attn_window :]
                states[li] = (k_buf, v_buf)
                y = F.scaled_dot_product_attention(q, k_buf, v_buf, is_causal=False)
                y = y.to(x_t.dtype).transpose(1, 2).reshape(B, 1, blk.d_model)
                x_t = x_t + blk.out_proj(y, precision_override=precision_override)
                h2 = blk.norm2(x_t.float()).to(x_t.dtype)
                x_t = x_t + (
                    blk.mlp.forward_with_aux(h2, precision_override=precision_override)[0]
                    if isinstance(blk.mlp, SparseSwiGLUMoE)
                    else blk.mlp(h2, precision_override=precision_override)
                )
            elif btype == "deltanet":
                assert isinstance(blk, V3DeltaNetBlock)
                h_f32 = blk.norm1(x_t.float())
                ks = blk.conv.kernel_size[0]
                ht = h_f32.transpose(1, 2)
                eff_sp = precision_override if precision_override is not None else blk.scan_precision
                if states[li] is None:
                    cbuf = torch.zeros((B, blk.d_model, ks - 1), device=device, dtype=torch.float32)
                    s_dt = _cast_scan_tensor(x_t, eff_sp, False).dtype
                    S = torch.zeros((B, blk.n_heads, blk.d_head, blk.d_head), device=device, dtype=s_dt)
                else:
                    cbuf, S = states[li]
                cin = torch.cat([cbuf, ht], dim=2)
                w_c = blk.conv.weight.squeeze(1)
                hc_raw = (cin * w_c.unsqueeze(0)).sum(dim=2)
                if blk.conv.bias is not None:
                    hc_raw = hc_raw + blk.conv.bias.unsqueeze(0)
                h_c = F.silu(hc_raw).unsqueeze(1)
                cbuf_new = cin[:, :, 1:] if ks > 1 else cbuf
                q, k, v = blk.qkv(h_c.to(x_t.dtype), precision_override=precision_override).chunk(3, dim=-1)
                q = F.normalize(q.view(B, blk.n_heads, blk.d_head).float(), dim=-1).to(x_t.dtype)
                k = F.normalize(k.view(B, blk.n_heads, blk.d_head).float(), dim=-1).to(x_t.dtype)
                v = v.view(B, blk.n_heads, blk.d_head)
                alpha = apply_alpha_gate(blk.alpha_proj(h_f32).squeeze(1), zone=0.0, mode="none")
                if blk.std_alpha_max is not None:
                    alpha = alpha.clamp(max=float(blk.std_alpha_max))
                beta = torch.sigmoid(blk.beta_proj(h_f32).squeeze(1))
                y_d, S = _delta_single_step(S, k, v, q, alpha, beta, eff_sp)
                y = y_d.to(x_t.dtype).reshape(B, 1, blk.d_model)
                states[li] = (cbuf_new, S)
                x_t = x_t + blk.out_proj(y, precision_override=precision_override)
                h2 = blk.norm2(x_t.float()).to(x_t.dtype)
                x_t = x_t + (
                    blk.mlp.forward_with_aux(h2, precision_override=precision_override)[0]
                    if isinstance(blk.mlp, SparseSwiGLUMoE)
                    else blk.mlp(h2, precision_override=precision_override)
                )
            elif btype == "clock_crt":
                assert isinstance(blk, WreathV2Layer)
                wcfg = blk.config
                smode, sc = blk._resolve_snap(snap_mode_override, snap_chunk)
                x_w = x_t.float()
                h = blk.norm1(x_w)
                C_w = blk.n_wreath_heads
                D_d = blk.n_dials
                if states[li] is None:
                    sc_init = int(sc) if (sc is not None and sc > 0) else 0
                    eye2 = torch.eye(2, device=device, dtype=torch.float32).view(1, 1, 2, 2).expand(B, C_w, 2, 2).clone()
                    dial_states = [(eye2.clone(), eye2.clone(), [-sc_init] * B) for _ in range(D_d)]
                    S_clk_st = torch.zeros((B, C_w, D_d, 2), device=device, dtype=torch.float32)
                    S_clk_st[..., 0] = 1.0
                    std_state = (
                        (
                            torch.zeros((B, blk.d_model, blk.conv.kernel_size[0] - 1), device=device, dtype=torch.float32),
                            torch.zeros((B, blk.n_std_heads, blk.d_head, blk.d_head), device=device, dtype=torch.float32),
                        )
                        if blk.n_std_heads > 0
                        else None
                    )
                else:
                    dial_states, S_clk_st, std_state = states[li]

                th = wcfg.max_clk_angle * torch.tanh(blk.w_clk_th(h * float(wcfg.wreath_gate_scale))).view(B, C_w, D_d)
                R_clk = rot2d(th)  # [B, C_w, D_d, 2, 2]
                u_d_list = []
                new_dial_states = []
                for m_idx, M_val in enumerate(wcfg.clock_moduli):
                    ub_m, ps_m, ls_m = dial_states[m_idx]
                    snap_m = lambda U_in, _M=int(M_val): snap_rot2d_m(U_in, M=_M)
                    U_m, ub_m, ps_m = _group_single_step(
                        R_clk[:, :, m_idx],
                        ub_m,
                        ps_m,
                        ls_m,
                        t,
                        tok_ids_list,
                        snap_mode=smode,
                        snap_c=sc,
                        boundary_set=boundary_set,
                        snap_fn=snap_m,
                    )
                    u_d_list.append(U_m)
                    new_dial_states.append((ub_m, ps_m, ls_m))
                U_clk_t = torch.stack(u_d_list, dim=2)  # [B, C_w, D_d, 2, 2]
                phi = wcfg.max_clk_angle * torch.tanh(blk.w_clk_phi(h)).view(B, C_w, D_d)
                c_beta = apply_deadzone_gate(
                    blk.w_clk_beta(h).view(B, C_w, D_d),
                    zone=wcfg.clk_beta_deadzone,
                    active=(wcfg.clk_beta_deadzone > 0.0),
                )
                reset_hand = torch.stack([torch.cos(phi), torch.sin(phi)], dim=-1)
                w_hand = torch.einsum("bwdji,bwdj->bwdi", U_clk_t, reset_hand)
                S_clk_st = (1.0 - c_beta.unsqueeze(-1)) * S_clk_st + c_beta.unsqueeze(-1) * w_hand
                cur_hand = F.normalize(torch.einsum("bwdij,bwdj->bwdi", U_clk_t, S_clk_st), dim=-1, eps=1e-6)
                y_clk = blk.clk_out_proj(cur_hand.reshape(B, 1, C_w, 2 * D_d)).reshape(B, 1, C_w * blk.d_head)
                new_std_state = None
                if blk.n_std_heads > 0:
                    assert std_state is not None
                    cbuf, S_std = std_state
                    ks = blk.conv.kernel_size[0]
                    cin = torch.cat([cbuf, h.transpose(1, 2)], dim=2)
                    hc_raw = (cin * blk.conv.weight.squeeze(1).unsqueeze(0)).sum(dim=2)
                    if blk.conv.bias is not None:
                        hc_raw = hc_raw + blk.conv.bias.unsqueeze(0)
                    h_c = F.silu(hc_raw).unsqueeze(1)
                    cbuf_new = cin[:, :, 1:] if ks > 1 else cbuf
                    h_g = h_c if wcfg.use_conv_in_gates else h
                    q_s, k_s, v_s = blk.qkv(h_c).chunk(3, dim=-1)
                    q_s = F.normalize(q_s.view(B, blk.n_std_heads, blk.d_head), dim=-1)
                    k_s = F.normalize(k_s.view(B, blk.n_std_heads, blk.d_head), dim=-1)
                    v_s = v_s.view(B, blk.n_std_heads, blk.d_head)
                    alpha_s = apply_alpha_gate(
                        blk.alpha_proj(h_g).squeeze(1), zone=wcfg.alpha_deadzone, mode=wcfg.alpha_deadzone_mode
                    )
                    if wcfg.std_alpha_max is not None:
                        alpha_s = alpha_s.clamp(max=float(wcfg.std_alpha_max))
                    beta_s = torch.sigmoid(blk.beta_proj(h_g).squeeze(1))
                    y_std, S_std = _delta_single_step(S_std, k_s, v_s, q_s, alpha_s, beta_s, "fp32")
                    y = torch.cat([y_clk, y_std.reshape(B, 1, blk.n_std_heads * blk.d_head)], dim=-1)
                    new_std_state = (cbuf_new, S_std)
                else:
                    y = y_clk
                states[li] = (new_dial_states, S_clk_st, new_std_state)
                x_w = x_w + blk.out_proj(y, precision_override="fp32")
                x_w = x_w + _run_wreath_mlp_exact(blk, x_w)
                x_t = x_w.to(x_dt)
            else:  # swap_unsigned
                assert isinstance(blk, WreathV2Layer)
                wcfg = blk.config
                smode, sc = blk._resolve_snap(snap_mode_override, snap_chunk)
                x_w = x_t.float()
                h = blk.norm1(x_w)
                S_w = blk.n_wreath_heads
                d_s = blk.d_swap
                R_n = blk.n_reflections
                if states[li] is None:
                    sc_init = int(sc) if (sc is not None and sc > 0) else 0
                    eye_sw = torch.eye(d_s, device=device, dtype=torch.float32).view(1, 1, d_s, d_s).expand(B, S_w, d_s, d_s).clone()
                    sw_grp = (eye_sw.clone(), eye_sw.clone(), [-sc_init] * B)
                    S_swap = torch.zeros((B, S_w, blk.d_head, d_s), device=device, dtype=torch.float32)
                    cbuf = (
                        torch.zeros((B, blk.d_model, blk.conv.kernel_size[0] - 1), device=device, dtype=torch.float32)
                        if blk._need_conv
                        else None
                    )
                    S_std = (
                        torch.zeros((B, blk.n_std_heads, blk.d_head, blk.d_head), device=device, dtype=torch.float32)
                        if blk.n_std_heads > 0
                        else None
                    )
                else:
                    sw_grp, S_swap, cbuf, S_std = states[li]
                if blk._need_conv:
                    assert cbuf is not None
                    ks = blk.conv.kernel_size[0]
                    cin = torch.cat([cbuf, h.transpose(1, 2)], dim=2)
                    hc_raw = (cin * blk.conv.weight.squeeze(1).unsqueeze(0)).sum(dim=2)
                    if blk.conv.bias is not None:
                        hc_raw = hc_raw + blk.conv.bias.unsqueeze(0)
                    h_c = F.silu(hc_raw).unsqueeze(1)
                    cbuf_new = cin[:, :, 1:] if ks > 1 else cbuf
                else:
                    h_c = h
                    cbuf_new = None
                h_w = h_c if wcfg.use_conv_in_wreath else h
                h_g = h_c if wcfg.use_conv_in_gates else h
                q_u, k_u, v_u = blk.qkv(h_w).chunk(3, dim=-1)
                q_all = q_u.view(B, blk.n_heads, blk.d_head)
                k_all = k_u.view(B, blk.n_heads, blk.d_head)
                v_all = v_u.view(B, blk.n_heads, blk.d_head)
                if wcfg.wreath_alpha_one:
                    alpha_w = h.new_ones((B, S_w))
                    alpha_s_raw = (
                        apply_alpha_gate(blk.alpha_proj(h_g).squeeze(1), zone=wcfg.alpha_deadzone, mode=wcfg.alpha_deadzone_mode)
                        if blk.n_std_heads > 0
                        else None
                    )
                else:
                    alpha_all = apply_alpha_gate(
                        blk.alpha_proj(h_g).squeeze(1), zone=wcfg.alpha_deadzone, mode=wcfg.alpha_deadzone_mode
                    )
                    alpha_w = alpha_all[:, :S_w]
                    alpha_s_raw = alpha_all[:, S_w:] if blk.n_std_heads > 0 else None
                beta_all = apply_deadzone_gate(
                    blk.beta_proj(h_g).squeeze(1), zone=wcfg.beta_deadzone, active=(wcfg.beta_deadzone > 0.0)
                )
                k_swap = F.normalize(k_all[:, :S_w, :d_s], dim=-1)
                q_swap = F.normalize(q_all[:, :S_w, :d_s], dim=-1)
                if wcfg.addr_deadzone > 0.0:
                    k_swap = apply_address_deadzone(k_swap, active=True, hard_snap=wcfg.addr_hard_snap, thresh=wcfg.addr_deadzone)
                    q_swap = apply_address_deadzone(q_swap, active=True, hard_snap=wcfg.addr_hard_snap, thresh=wcfg.addr_deadzone)
                hk = F.normalize(blk.w_hh_k(h_w).view(B, S_w, R_n, d_s), dim=-1)
                hb = 2.0 * apply_deadzone_gate(
                    blk.w_hh_b(h_w).view(B, S_w, R_n), zone=wcfg.hb_deadzone, active=(wcfg.hb_deadzone > 0.0)
                )
                eye_s = torch.eye(d_s, device=device, dtype=torch.float32).view(1, 1, d_s, d_s)
                G_t = eye_s.expand(B, S_w, d_s, d_s)
                for r in range(R_n):
                    hk_r = hk[..., r, :]
                    hb_r = hb[..., r].unsqueeze(-1).unsqueeze(-1)
                    H_r = eye_s - hb_r * (hk_r.unsqueeze(-1) * hk_r.unsqueeze(-2))
                    G_t = H_r if r == 0 else torch.matmul(H_r, G_t)
                ub_sw, ps_sw, ls_sw = sw_grp
                U_sw_t, ub_sw, ps_sw = _group_single_step(
                    G_t,
                    ub_sw,
                    ps_sw,
                    ls_sw,
                    t,
                    tok_ids_list,
                    snap_mode=smode,
                    snap_c=sc,
                    boundary_set=boundary_set,
                    snap_fn=snap_to_exact_unsigned_perm,
                )
                bk_eff = torch.einsum("bwij,bwi->bwj", U_sw_t, k_swap)
                bq_eff = torch.einsum("bwij,bwi->bwj", U_sw_t, q_swap)
                y_swap, S_swap = _delta_single_step(S_swap, bk_eff, v_all[:, :S_w], bq_eff, alpha_w, beta_all[:, :S_w], "fp32")
                if blk.n_std_heads > 0:
                    assert S_std is not None and alpha_s_raw is not None
                    q_c, k_c, v_c = blk.qkv(h_c).chunk(3, dim=-1)
                    q_s = F.normalize(q_c.view(B, blk.n_heads, blk.d_head)[:, S_w:], dim=-1)
                    k_s = F.normalize(k_c.view(B, blk.n_heads, blk.d_head)[:, S_w:], dim=-1)
                    v_s = v_c.view(B, blk.n_heads, blk.d_head)[:, S_w:]
                    alpha_s = alpha_s_raw.clamp(max=float(wcfg.std_alpha_max)) if wcfg.std_alpha_max is not None else alpha_s_raw
                    y_std, S_std = _delta_single_step(S_std, k_s, v_s, q_s, alpha_s, beta_all[:, S_w:], "fp32")
                    y = torch.cat([y_swap, y_std], dim=1).reshape(B, 1, blk.d_model)
                else:
                    y = y_swap.reshape(B, 1, blk.d_model)
                states[li] = ((ub_sw, ps_sw, ls_sw), S_swap, cbuf_new, S_std)
                x_w = x_w + blk.out_proj(y, precision_override="fp32")
                x_w = x_w + _run_wreath_mlp_exact(blk, x_w)
                x_t = x_w.to(x_dt)
        h_f = model.out_norm(model.enc_norm_f(x_t.float()))
        return model.base_head(h_f)[:, 0, :]

    out_toks: list[list[int]] = [[pad_id] * max_new for _ in range(B)]
    gen_idx = [0] * B
    done = [False] * B
    seen_ans = [False] * B
    cur_tok = [p_seqs[b][pre_len] for b in range(B)]
    max_total_steps = (max_p - pre_len) + max_new
    for offset in range(max_total_steps):
        if all(done):
            break
        t = pre_len + offset
        logits = _step_one(cur_tok, t)
        nxt = logits.argmax(dim=-1).tolist()
        for b in range(B):
            if done[b]:
                cur_tok[b] = pad_id
            elif t + 1 < p_lens[b]:
                cur_tok[b] = p_seqs[b][t + 1]
            else:
                tv = int(nxt[b])
                gi = gen_idx[b]
                if gi < max_new:
                    out_toks[b][gi] = tv
                    gen_idx[b] = gi + 1
                if tv == cfg.ans_start_id:
                    seen_ans[b] = True
                if (
                    tv == cfg.eos_token_id
                    or (seen_ans[b] and tv == cfg.ans_end_id)
                    or gen_idx[b] >= max_new
                    or (t + 1) >= max_seq
                ):
                    done[b] = True
                    cur_tok[b] = pad_id
                else:
                    cur_tok[b] = tv

    pairs = [tokenizer.decode_think_and_ans(row, None, zone_split=None) for row in out_toks]
    if was_train:
        model.train()
    return pairs


# =====================================================================
# 9. Net2Net Function-Preserving Upcycling (65M Dense -> 502M Dense!)
# =====================================================================

@torch.no_grad()
def net2net_upcycle_dense_v3(
    parent: PhilosopherV3Model,
    child_cfg: PhilosopherV3Config,
    *,
    upper_layer_eps: float = 1e-4,
    symmetry_noise_std: float = 0.0,
) -> PhilosopherV3Model:
    """Exact Net2WiderNet (2x width) + Net2DeeperNet (2x depth) upcycling (`65M -> 502M` dense).

    Mathematical preservation proof:
      - ``base_emb`` widens `[V, D] -> [V, 2D]` as `[E, E]`.
      - Because ``RMSNorm([x, x]) == [RMSNorm(x), RMSNorm(x)]``, every widened lower layer
        duplicates rows and halves columns (`0.5 * [[W, W], [W, W]]`), preserving `[h, h]`!
      - Upper layers (`n_parent .. 2*n_parent - 1`) scale residual outputs (`out_proj`, `mlp.w3`)
        by ``upper_layer_eps`` (`0.0` for exact bit-level preservation, `1e-4` for instant
        nonzero step-1 gradients with `< 1e-3` logit drift!).
      - ``out_norm.weight`` scales by `0.5 * [w, w]` so tied ``base_head`` computes
        `0.5*(h @ E.T) + 0.5*(h @ E.T) == h @ E.T`!
    """
    p_cfg = parent.config
    if p_cfg.use_moe or child_cfg.use_moe or p_cfg.use_wreath or child_cfg.use_wreath:
        raise ValueError("net2net_upcycle_dense_v3 applies strictly to dense non-Wreath models.")
    if child_cfg.d_model != 2 * p_cfg.d_model or child_cfg.n_heads != 2 * p_cfg.n_heads:
        raise ValueError("Child must have exact 2x d_model and 2x n_heads of parent.")
    if child_cfg.effective_mlp_hid != 2 * p_cfg.effective_mlp_hid:
        raise ValueError("Child must have exact 2x effective_mlp_hid of parent.")
    if child_cfg.n_layers < p_cfg.n_layers or child_cfg.vocab_size != p_cfg.vocab_size:
        raise ValueError("Child must have >= parent n_layers and identical vocab_size.")

    child = PhilosopherV3Model(child_cfg)

    def _widen_2x_mat(w: torch.Tensor) -> torch.Tensor:
        # [out, in] -> [2*out, 2*in] with 0.5 col scaling so W_wide @ [x, x] == [W @ x, W @ x]
        wf = w.float() * 0.5
        row_cat = torch.cat([wf, wf], dim=0)
        return torch.cat([row_cat, row_cat], dim=1)

    def _widen_qkv(w_qkv: torch.Tensor) -> torch.Tensor:
        # Preserve Q, K, V chunks separately!
        wq, wk, wv = w_qkv.float().chunk(3, dim=0)
        return torch.cat([_widen_2x_mat(wq), _widen_2x_mat(wk), _widen_2x_mat(wv)], dim=0)

    def _widen_w12(w12: torch.Tensor) -> torch.Tensor:
        # Preserve SwiGLU gate (a) and value (b) chunks separately!
        wa, wb = w12.float().chunk(2, dim=0)
        return torch.cat([_widen_2x_mat(wa), _widen_2x_mat(wb)], dim=0)

    def _widen_vec(v: torch.Tensor) -> torch.Tensor:
        vf = v.float()
        return torch.cat([vf, vf], dim=0)

    # 1. Tied Embedding + Final Norms
    child.base_emb.weight.copy_(torch.cat([parent.base_emb.weight.float(), parent.base_emb.weight.float()], dim=1))
    if child_cfg.tie_embeddings:
        child.base_head.weight = child.base_emb.weight
    child.enc_norm_f.weight.copy_(_widen_vec(parent.enc_norm_f.weight))
    child.out_norm.weight.copy_(_widen_vec(parent.out_norm.weight) * 0.5)

    # 2. Lower `p_cfg.n_layers` blocks: exact 2x Net2WiderNet copy
    for i in range(p_cfg.n_layers):
        pb = parent.enc_blocks[i]
        cb = child.enc_blocks[i]
        if parent.enc_block_types[i] != child.enc_block_types[i]:
            raise ValueError(
                f"Block type mismatch at L{i}: parent={parent.enc_block_types[i]}, child={child.enc_block_types[i]}"
            )
        cb.norm1.weight.copy_(_widen_vec(pb.norm1.weight))
        cb.norm2.weight.copy_(_widen_vec(pb.norm2.weight))
        cb.qkv.weight.copy_(_widen_qkv(pb.qkv.weight).to(cb.qkv.weight.dtype))
        cb.out_proj.weight.copy_(_widen_2x_mat(pb.out_proj.weight).to(cb.out_proj.weight.dtype))
        if isinstance(pb, V3DeltaNetBlock) and isinstance(cb, V3DeltaNetBlock):
            cb.conv.weight.copy_(torch.cat([pb.conv.weight.float(), pb.conv.weight.float()], dim=0))
            if pb.conv.bias is not None and cb.conv.bias is not None:
                cb.conv.bias.copy_(_widen_vec(pb.conv.bias))
            cb.alpha_proj.weight.copy_(_widen_2x_mat(pb.alpha_proj.weight))
            cb.alpha_proj.bias.copy_(_widen_vec(pb.alpha_proj.bias))
            cb.beta_proj.weight.copy_(_widen_2x_mat(pb.beta_proj.weight))
            cb.beta_proj.bias.copy_(_widen_vec(pb.beta_proj.bias))
        assert isinstance(pb.mlp, BF16SwiGLU) and isinstance(cb.mlp, BF16SwiGLU)
        cb.mlp.w12.weight.copy_(_widen_w12(pb.mlp.w12.weight).to(cb.mlp.w12.weight.dtype))
        cb.mlp.w3.weight.copy_(_widen_2x_mat(pb.mlp.w3.weight).to(cb.mlp.w3.weight.dtype))

        if symmetry_noise_std > 0.0:
            # Tiny symmetry-breaking perturbation ONLY on second half if requested
            D_p = p_cfg.d_model
            noise = torch.randn_like(cb.mlp.w12.weight[p_cfg.effective_mlp_hid : 2 * p_cfg.effective_mlp_hid].float())
            cb.mlp.w12.weight[p_cfg.effective_mlp_hid : 2 * p_cfg.effective_mlp_hid].add_(
                (noise * symmetry_noise_std).to(cb.mlp.w12.weight.dtype)
            )

    # 3. Upper `child_cfg.n_layers - p_cfg.n_layers` blocks: near-identity residual passthrough
    for i in range(p_cfg.n_layers, child_cfg.n_layers):
        cb = child.enc_blocks[i]
        cb.out_proj.weight.mul_(float(upper_layer_eps))
        assert isinstance(cb.mlp, BF16SwiGLU)
        cb.mlp.w3.weight.mul_(float(upper_layer_eps))

    # 4. Auxiliary probe heads (`[nv, D] -> [nv, 2D]` halved cols -> exact parity!)
    if parent.probe_a is not None and child.probe_a is not None:
        for attr in ("probe_a", "probe_b", "probe_c", "probe_t"):
            pm = getattr(parent, attr)
            cm = getattr(child, attr)
            cm.weight.copy_(torch.cat([pm.weight.float() * 0.5, pm.weight.float() * 0.5], dim=1))
            cm.bias.copy_(pm.bias.float())

    return child


# =====================================================================
# 10. Exact Parameter Accounting, BF16 Memory Estimator & Zero-Dead Auditor
# =====================================================================

def measure_v3_param_counts(
    model_or_cfg: PhilosopherV3Model | PhilosopherV3Config,
) -> dict[str, Any]:
    """Computes exact unique total & active parameter counts and BF16/FP32 partition."""
    model = model_or_cfg if isinstance(model_or_cfg, PhilosopherV3Model) else PhilosopherV3Model(model_or_cfg)
    cfg = model.config

    seen: set[int] = set()
    total_unique = 0
    bf16_params = 0
    fp32_params = 0
    emb_params = 0
    expert_params = 0
    shared_ffn_params = 0
    mixer_params = 0
    aux_head_params = 0

    for name, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        n = int(p.numel())
        total_unique += n
        if p.dtype == torch.bfloat16:
            bf16_params += n
        else:
            fp32_params += n
        if name.startswith("base_emb"):
            emb_params += n
        elif ".exp_w12" in name or ".exp_w3" in name or ".router." in name:
            expert_params += n
        elif ".mlp." in name:
            shared_ffn_params += n
        elif name.startswith(("probe_", "conf_head", "abstain_head")):
            aux_head_params += n
        else:
            mixer_params += n

    active_unique = model.count_active_parameters()
    m_ps, a_ps = partition_v3_muon_params(model)
    muon_params = sum(int(p.numel()) for p in m_ps)
    adamw_params = sum(int(p.numel()) for p in a_ps)
    tied_ok = (not cfg.tie_embeddings) or (model.base_head.weight is model.base_emb.weight)

    return {
        "preset_name": cfg.preset_name,
        "total_unique_params": total_unique,
        "total_millions": round(total_unique / 1e6, 4),
        "active_unique_params": active_unique,
        "active_millions": round(active_unique / 1e6, 4),
        "active_fraction": round(active_unique / max(1, total_unique), 4),
        "bf16_weight_params": bf16_params,
        "fp32_weight_params": fp32_params,
        "embedding_params": emb_params,
        "mixer_params": mixer_params,
        "moe_expert_and_router_params": expert_params,
        "shared_or_dense_ffn_params": shared_ffn_params,
        "aux_head_params": aux_head_params,
        "muon_params": muon_params,
        "adamw_params": adamw_params,
        "muon_param_fraction": round(muon_params / max(1, total_unique), 4),
        "weight_tying_verified": bool(tied_ok),
        "architecture": {
            "d_model": cfg.d_model,
            "n_heads": cfg.n_heads,
            "d_head": cfg.d_head,
            "n_layers": cfg.n_layers,
            "vocab_size": cfg.vocab_size,
            "use_moe": cfg.use_moe,
            "moe_n_experts": cfg.moe_n_experts if cfg.use_moe else 0,
            "moe_top_k": cfg.moe_top_k if cfg.use_moe else 0,
            "use_wreath": cfg.use_wreath,
            "attn_window": cfg.attn_window,
            "gradient_checkpointing": cfg.gradient_checkpointing,
            "use_bf16_weights": cfg.use_bf16_weights,
            "block_types": list(model.enc_block_types),
        },
    }


def estimate_v3_memory_gb(
    model_or_cfg: PhilosopherV3Model | PhilosopherV3Config,
    *,
    micro_batch_size: int = 2,
    seq_len: int = 256,
    device_memory_gb: float = 24.0,
) -> dict[str, Any]:
    """Exact static + checkpointed-activation memory model for 500M training on 24 GB M4 Pro."""
    counts = measure_v3_param_counts(model_or_cfg)
    arch = counts["architecture"]
    n_bf16 = int(counts["bf16_weight_params"])
    n_fp32 = int(counts["fp32_weight_params"])
    n_muon = int(counts["muon_params"])
    n_adam = int(counts["adamw_params"])
    n_tot = int(counts["total_unique_params"])

    gib = float(1024**3)
    w_gb = (n_bf16 * 2.0 + n_fp32 * 4.0) / gib
    g_gb = w_gb  # Gradients match parameter dtype!
    # BF16 Single-Buffer Muon (2 B/param) + FP32 2-Buffer AdamW (8 B/param)
    opt_bf16_muon_gb = (n_muon * 2.0 + n_adam * 8.0) / gib
    opt_fp32_adamw_gb = (n_tot * 8.0) / gib
    static_v3_gb = w_gb + g_gb + opt_bf16_muon_gb
    static_fp32_adamw_gb = (n_tot * 16.0) / gib

    B = int(micro_batch_size)
    T = int(seq_len)
    L = int(arch["n_layers"])
    D = int(arch["d_model"])
    H = int(arch["n_heads"])
    dh = int(arch["d_head"])
    V = int(arch["vocab_size"])

    # With per-block gradient checkpointing: store L residual streams `[B, T, D]` in BF16
    # + ONLY 1 active block's intermediates + FP32 logits `[B, T, V]`
    ckpt_residuals_gb = (L * B * T * D * 2.0) / gib
    ffn_width = 2 * 1216 * 2 if arch["use_moe"] else 3 * 3648
    one_block_gb = (B * T * (10 * D + ffn_width) * 2.0 + B * H * max(1, T // 16) * (dh * dh + 16 * dh) * 2.0) / gib
    logits_gb = (B * T * V * 8.0) / gib  # logits + log_softmax in fp32
    act_ckpt_gb = ckpt_residuals_gb + one_block_gb + logits_gb
    act_no_ckpt_gb = L * one_block_gb + logits_gb

    # Include generous 1.4x Metal allocator fragmentation overhead + ~1.5 GB MPSGraph cache
    peak_v3_ckpt_gb = static_v3_gb * 1.15 + act_ckpt_gb * 1.40 + 1.50
    peak_no_ckpt_gb = static_v3_gb * 1.15 + act_no_ckpt_gb * 1.40 + 1.50
    ckpt_weight_disk_gb = (n_tot * 2.0) / gib
    usable_gb = max(1.0, float(device_memory_gb) - 4.0)

    return {
        "assumptions": {
            "micro_batch_size": B,
            "seq_len": T,
            "device_memory_gb": float(device_memory_gb),
            "usable_budget_gb": usable_gb,
        },
        "weights_gb": round(w_gb, 4),
        "grads_gb": round(g_gb, 4),
        "optimizer_bf16_muon_gb": round(opt_bf16_muon_gb, 4),
        "static_v3_bf16_muon_gb": round(static_v3_gb, 4),
        "static_baseline_fp32_adamw_gb": round(static_fp32_adamw_gb, 4),
        "static_savings_vs_fp32_adamw_x": round(static_fp32_adamw_gb / max(1e-6, static_v3_gb), 2),
        "activations_ckpt_gb": round(act_ckpt_gb, 4),
        "activations_no_ckpt_gb": round(act_no_ckpt_gb, 4),
        "activation_savings_x": round(act_no_ckpt_gb / max(1e-6, act_ckpt_gb), 2),
        "est_peak_mps_train_gb": round(peak_v3_ckpt_gb, 3),
        "est_peak_mps_no_ckpt_gb": round(peak_no_ckpt_gb, 3),
        "checkpoint_bf16_disk_gb": round(ckpt_weight_disk_gb, 4),
        "fits_m4_pro_24gb": bool(peak_v3_ckpt_gb <= usable_gb),
        "headroom_gb": round(usable_gb - peak_v3_ckpt_gb, 3),
    }


def verify_zero_dead_parameters_v3(
    model_or_cfg: PhilosopherV3Model | PhilosopherV3Config,
    *,
    batch_size: int = 4,
    seq_len: int = 32,
    seed: int = 0,
) -> dict[str, Any]:
    """CPU-only forward/backward gradient audit verifying ZERO dead parameters (including ALL MoE experts!)."""
    torch.manual_seed(int(seed))
    model = model_or_cfg if isinstance(model_or_cfg, PhilosopherV3Model) else PhilosopherV3Model(model_or_cfg)
    model = model.to("cpu")
    model.train()
    cfg = model.config
    V = cfg.vocab_size

    # Run 2 diverse batches in Pass 1/2 so all 16 sparse experts receive tokens cleanly
    xs = [torch.randint(8, max(9, min(V, 256)), (batch_size, seq_len), dtype=torch.long) for _ in range(2)]
    ys = [torch.randint(8, max(9, min(V, 256)), (batch_size, seq_len), dtype=torch.long) for _ in range(2)]
    mask = torch.ones((batch_size, seq_len), dtype=torch.bool)

    # Pass 1: Backbone + Wreath + MoE aux only (excluding probe/conf/abstain heads)
    model.zero_grad(set_to_none=True)
    loss1_val = 0.0
    for x, y in zip(xs, ys):
        out1 = model(x, attention_mask=mask, return_probes=False, return_hidden=True)
        loss1 = F.cross_entropy(out1.logits.float().reshape(-1, V), y.reshape(-1))
        if cfg.use_wreath:
            loss1 = loss1 + 0.1 * out1.reg_loss.float()
        if cfg.use_moe:
            loss1 = loss1 + out1.reg_components["moe_aux"].float()
        (loss1 * 0.5).backward()
        loss1_val += 0.5 * float(loss1.detach().item())

    dead_backbone: list[str] = []
    nonfinite: list[str] = []
    dead_experts_total = 0
    for name, p in model.named_parameters():
        if not p.requires_grad or name.startswith(("probe_", "conf_head", "abstain_head")):
            continue
        if p.grad is None:
            dead_backbone.append(name)
        elif not torch.isfinite(p.grad).all():
            nonfinite.append(name)
        elif float(p.grad.abs().max().item()) == 0.0:
            dead_backbone.append(name)
        elif cfg.use_moe and (name.endswith(".exp_w12") or name.endswith(".exp_w3")):
            # Verify EVERY SINGLE ONE of the E experts got a non-zero gradient!
            per_exp_max = p.grad.abs().amax(dim=(1, 2))
            n_zero_exp = int((per_exp_max == 0.0).sum().item())
            if n_zero_exp > 0:
                dead_experts_total += n_zero_exp
                dead_backbone.append(f"{name}[{n_zero_exp}/{p.shape[0]}_dead_experts]")

    # Pass 2: Full LM + Wreath + MoE aux + probes + conf_head + abstain_head
    model.zero_grad(set_to_none=True)
    loss2_val = 0.0
    for x, y in zip(xs, ys):
        out2 = model(x, attention_mask=mask, return_probes=cfg.enable_probes, return_hidden=True)
        loss2 = F.cross_entropy(out2.logits.float().reshape(-1, V), y.reshape(-1))
        if cfg.use_wreath:
            loss2 = loss2 + 0.1 * out2.reg_loss.float()
        if cfg.use_moe:
            loss2 = loss2 + out2.reg_components["moe_aux"].float()
        if out2.probes is not None:
            loss2 = loss2 + 0.1 * sum(v.float().square().mean() for v in out2.probes.values())
        if out2.confidence_logit is not None:
            loss2 = loss2 + 0.1 * out2.confidence_logit.float().square().mean()
        if out2.aux_stats.get("abstain_logit") is not None:
            loss2 = loss2 + 0.1 * out2.aux_stats["abstain_logit"].float().square().mean()
        (loss2 * 0.5).backward()
        loss2_val += 0.5 * float(loss2.detach().item())

    dead_all: list[str] = []
    seen_ids: set[int] = set()
    checked_unique = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) not in seen_ids:
            seen_ids.add(id(p))
            checked_unique += 1
        if p.grad is None:
            dead_all.append(name)
        elif not torch.isfinite(p.grad).all():
            nonfinite.append(name)
        elif float(p.grad.abs().max().item()) == 0.0:
            dead_all.append(name)

    model.zero_grad(set_to_none=True)
    tied_ok = (not cfg.tie_embeddings) or (model.base_head.weight is model.base_emb.weight)
    finite_ok = math.isfinite(loss1_val) and math.isfinite(loss2_val) and len(nonfinite) == 0
    passed = (len(dead_backbone) == 0) and (len(dead_all) == 0) and (dead_experts_total == 0) and tied_ok and finite_ok

    return {
        "passed": bool(passed),
        "checked_unique_trainable_tensors": checked_unique,
        "total_unique_params": model.count_parameters(),
        "active_unique_params": model.count_active_parameters(),
        "weight_tying_ok": bool(tied_ok),
        "finite_ok": bool(finite_ok),
        "dead_backbone_params": dead_backbone,
        "dead_all_params": dead_all,
        "dead_experts_total": dead_experts_total,
        "nonfinite_grad_params": sorted(set(nonfinite)),
        "lm_loss": round(loss1_val, 4),
        "full_loss": round(loss2_val, 4),
    }


# =====================================================================
# 11. Disk-Safe Atomic BF16 Weight-Only Checkpoint Save / Load
# =====================================================================

def save_v3_checkpoint(
    path: str | Path,
    model: PhilosopherV3Model,
    metadata: dict[str, Any] | None = None,
    *,
    store_bf16_weights: bool = False,
) -> Path:
    """Saves weight-only ``weights_only=True`` native-BF16 checkpoint (`~0.95 GB` for 500M) atomically.

    Because >=98% of 500M parameters are natively ``torch.bfloat16``, preserving exact native dtypes
    (``store_bf16_weights=False``) keeps disk size at ``~0.95 GB`` while guaranteeing exact ``0.0000``
    bitwise reload parity (including FP32 embeddings, norms, routers, and Wreath algebraic gears!).
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cfg_clean = to_json_primitives(model.config)
    meta_clean = to_json_primitives(metadata if metadata is not None else {})
    assert_privacy_clean(cfg_clean)
    assert_privacy_clean(meta_clean)

    # Deduplicate tied base_head.weight to save disk space cleanly, and keep exact dtypes
    sd: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if model.config.tie_embeddings and k == "base_head.weight":
            continue
        t = v.detach().cpu()
        if store_bf16_weights and t.is_floating_point() and t.dtype == torch.float32 and t.ndim >= 2 and t.numel() >= 65536 and not k.startswith("base_emb"):
            t = t.to(torch.bfloat16)
        sd[k] = t.clone()

    payload = {
        "format_version": V3_CHECKPOINT_FORMAT_VERSION,
        "state_dict": sd,
        "config": cfg_clean,
        "metadata": meta_clean,
    }
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(out_path)

    sidecar = {
        "format_version": V3_CHECKPOINT_FORMAT_VERSION,
        "config": cfg_clean,
        "metadata": meta_clean,
        "param_count": int(model.count_parameters()),
        "active_param_count": int(model.count_active_parameters()),
        "file_size_mb": round(out_path.stat().st_size / (1024.0 * 1024.0), 2),
        "state_dict_keys_count": len(sd),
    }
    save_json_clean(out_path.with_suffix(".json"), sidecar)
    return out_path


def load_v3_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[PhilosopherV3Model, PhilosopherV3Config, dict[str, Any]]:
    """Loads ``PhilosopherV3Model`` safely with ``weights_only=True`` and restores weight tying."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    if payload.get("format_version") != V3_CHECKPOINT_FORMAT_VERSION:
        raise ValueError(f"Unsupported v3 checkpoint format: {payload.get('format_version')!r}")
    cfg = PhilosopherV3Config.from_dict(payload["config"])
    model = PhilosopherV3Model(cfg)
    sd = dict(payload["state_dict"])
    if cfg.tie_embeddings and "base_head.weight" not in sd and "base_emb.weight" in sd:
        sd["base_head.weight"] = sd["base_emb.weight"]
    # Cast loaded tensors cleanly to target parameter dtypes
    cur_sd = model.state_dict()
    aligned_sd = {k: v.to(dtype=cur_sd[k].dtype) for k, v in sd.items() if k in cur_sd}
    model.load_state_dict(aligned_sd, strict=True)
    if cfg.tie_embeddings:
        model.base_head.weight = model.base_emb.weight
    model.to(map_location)
    model.eval()
    return model, cfg, payload["metadata"]


def audit_500m_presets_cpu(*, run_full_500m_grad_check: bool = False) -> dict[str, Any]:
    """Audits exact param counts & BF16 memory math for all v3 presets (and optional full 500M grad check)."""
    report: dict[str, Any] = {}
    all_ok = True
    for name in V3_SCALE_PRESETS:
        cfg = build_v3_config(name, vocab_size=4096, smoke=False)
        model = PhilosopherV3Model(cfg)
        p_info = measure_v3_param_counts(model)
        mb = 4 if "moe" in name else (2 if "500m" in name else 8)
        m_info = estimate_v3_memory_gb(model, micro_batch_size=mb, seq_len=256)
        g_info = None
        if run_full_500m_grad_check:
            g_info = verify_zero_dead_parameters_v3(model, batch_size=2, seq_len=32, seed=42)
            if not g_info["passed"]:
                all_ok = False
        report[name] = {"params": p_info, "memory": m_info, "grad_audit": g_info}
        del model
        gc.collect()
    return {"all_passed": all_ok, "presets": report}
