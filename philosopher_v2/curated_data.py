"""Zero-Leakage Loader for External Local Curated Reasoning Corpora.

Reads external local curated traces (``ai_reasoning_think.jsonl`` and
``verifiable_frontier.jsonl``) STRICTLY from an explicit ``--curated-dir`` CLI
argument or the ``PHILOSOPHER_CURATED_DIR`` environment variable:
  - ZERO hardcoded home/user paths anywhere in code, errors, or metadata.
  - Read-only: NEVER copies or writes curated corpora into the git repository.
  - Strict zero-leakage filtering against ``vault/fixed_exam.json`` (L1/L2/L3 +
    ``ai_think``): removes BOTH exact/normalized matches AND near-duplicates with
    token-set Jaccard similarity ``>= jaccard_threshold`` (default ``0.70``).
  - Deterministic, leak-free ``train`` vs ``test`` split (also enforcing
    ``Jaccard < jaccard_threshold`` between ``train`` and ``test``!).
  - Includes a clean deduplicator for ``fixed_exam.json["ai_think"]`` (80 -> 38 unique)
    and a tokenizer-agnostic content-word concept overlap scorer for fair v1.0 vs v2.0
    ``<think>`` comparisons.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from philosopher_v2.ood_benchmarks import (
    OOD_PARTITION_SEED,
    is_induce_ops_ood,
    load_fixed_exam_v1,
)
from philosopher_v2.process_verifier import OP_ALIAS_TO_KEY

CURATED_ENV_VAR = "PHILOSOPHER_CURATED_DIR"
DEFAULT_CURATED_SPLIT_SEED = 20264
DEFAULT_JACCARD_THRESHOLD = 0.70

_WORD_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "be",
        "for", "on", "with", "that", "this", "by", "as", "at", "from", "it",
        "if", "then", "not", "no", "we", "you", "can", "will", "so", "into",
        "think", "ans", "reason",
    }
)


# ---------------------------------------------------------------------------
# Normalization, Tokenization & Jaccard Utilities
# ---------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def word_token_set(text: str) -> frozenset[str]:
    return frozenset(_WORD_RE.findall(text.lower()))


def jaccard_similarity(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a | b))


def content_word_set(text: str) -> frozenset[str]:
    """Tokenizer-agnostic content-word set for apples-to-apples v1.0 vs v2.0 ``<think>`` eval."""
    cleaned = text.replace("<think>", " ").replace("</think>", " ")
    toks = _WORD_RE.findall(cleaned.lower())
    content = {t for t in toks if len(t) >= 2 and t not in _STOPWORDS}
    return frozenset(content) if content else frozenset(toks)


def tokenizer_agnostic_concept_overlap(pred_think: str, gold_think: str) -> dict[str, float]:
    """Computes recall, precision, and F1 over content words (100% tokenizer-independent)."""
    p_set = content_word_set(pred_think)
    g_set = content_word_set(gold_think)
    if not g_set:
        return {"recall_pct": 0.0, "precision_pct": 0.0, "f1_pct": 0.0}
    inter = len(p_set & g_set)
    rec = inter / float(len(g_set))
    prec = (inter / float(len(p_set))) if p_set else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return {
        "recall_pct": round(100.0 * rec, 4),
        "precision_pct": round(100.0 * prec, 4),
        "f1_pct": round(100.0 * f1, 4),
    }


def deduplicate_ai_think_exam(items: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicates ``fixed_exam.json["ai_think"]`` (80 rows -> 38 unique prompts, stable order)."""
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for it in items:
        key = normalize_text(str(it.get("prompt", "")))
        if key and key not in seen:
            seen.add(key)
            unique.append(dict(it))
    return unique


# ---------------------------------------------------------------------------
# Path Resolution (Zero Hardcoded User Paths!)
# ---------------------------------------------------------------------------

def resolve_curated_dir(
    curated_dir: str | Path | None = None,
    *,
    required: bool = False,
) -> Path | None:
    """Resolves external curated directory from explicit arg or ``PHILOSOPHER_CURATED_DIR``."""
    raw = str(curated_dir).strip() if curated_dir is not None else ""
    if not raw:
        raw = os.environ.get(CURATED_ENV_VAR, "").strip()
    if not raw:
        if required:
            raise FileNotFoundError(
                f"Curated corpora directory not specified. Pass --curated-dir or set {CURATED_ENV_VAR}."
            )
        return None
    p = Path(raw)
    if not p.is_dir():
        if required:
            raise FileNotFoundError(
                f"Specified curated corpora directory does not exist (check --curated-dir / {CURATED_ENV_VAR})."
            )
        return None
    return p


def _file_sha256_prefix(path: Path, n_chars: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:n_chars]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _is_row_ood_induce(row: dict[str, Any], partition_seed: int) -> bool:
    p = str(row.get("prompt", "")).strip()
    if not p.startswith("induce:"):
        return False
    th = str(row.get("think", "")).strip()
    if th.startswith("rule "):
        raw_rule = th.split("->", 1)[0].replace("rule", "", 1).strip()
        parts = [x.strip() for x in raw_rule.split(" then ") if x.strip()]
        if parts and all(tok in OP_ALIAS_TO_KEY for tok in parts):
            return is_induce_ops_ood(parts, seed=partition_seed)
    return False


# ---------------------------------------------------------------------------
# Curated Dataset Bundle & Leakage-Free Filtering
# ---------------------------------------------------------------------------

@dataclass
class CuratedDatasetBundle:
    ai_think_train: list[dict[str, Any]]
    ai_think_test: list[dict[str, Any]]
    verifiable_train: list[dict[str, Any]]
    verifiable_test: list[dict[str, Any]]
    stats: dict[str, Any]

    @property
    def all_train(self) -> list[dict[str, Any]]:
        return self.ai_think_train + self.verifiable_train

    @property
    def all_test(self) -> list[dict[str, Any]]:
        return self.ai_think_test + self.verifiable_test


def _filter_rows_against_exam(
    rows: Sequence[dict[str, Any]],
    exam_norm: set[str],
    exam_toks: Sequence[frozenset[str]],
    seen_global: set[str],
    *,
    jaccard_threshold: float,
    partition_seed: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    kept: list[dict[str, Any]] = []
    counts = {
        "raw": len(rows),
        "filtered_exact_exam": 0,
        "filtered_near_exam": 0,
        "filtered_internal_dup": 0,
        "filtered_ood_induce": 0,
        "filtered_malformed": 0,
        "kept_clean": 0,
    }
    for row in rows:
        prompt = str(row.get("prompt", "")).strip()
        think = str(row.get("think", "")).strip()
        ans = str(row.get("ans", "")).strip()
        if not prompt or not think or not ans:
            counts["filtered_malformed"] += 1
            continue
        np_ = normalize_text(prompt)
        if np_ in exam_norm:
            counts["filtered_exact_exam"] += 1
            continue
        ts = word_token_set(prompt)
        if any(jaccard_similarity(ts, et) >= jaccard_threshold for et in exam_toks):
            counts["filtered_near_exam"] += 1
            continue
        if np_ in seen_global:
            counts["filtered_internal_dup"] += 1
            continue
        if _is_row_ood_induce(row, partition_seed):
            counts["filtered_ood_induce"] += 1
            continue
        seen_global.add(np_)
        kept.append(
            {
                "domain": str(row.get("domain", "ai_think")),
                "pillar": str(row.get("pillar", "general_reasoning")),
                "level": int(row.get("level", 2)),
                "prompt": prompt,
                "think": think,
                "ans": ans,
                "source": "external_curated",
            }
        )
    counts["kept_clean"] = len(kept)
    return kept, counts


def _split_clean_leakfree(
    rows: Sequence[dict[str, Any]],
    n_test: int,
    seed: int,
    jaccard_threshold: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Cluster-aware train/test split holding out WHOLE near-duplicate clusters.

    Preserves maximum clean training data (no wasted rows dropped around random
    singletons) while guaranteeing ``Jaccard < jaccard_threshold`` between EVERY
    train row and EVERY test row!
    """
    if not rows:
        return [], [], 0
    if len(rows) < 2 or n_test <= 0:
        return list(rows), [], 0

    toks_list = [word_token_set(r["prompt"]) for r in rows]
    # Deterministic greedy leader clustering (O(N * K_clusters), fast for ~2K rows)
    clusters: list[list[int]] = []
    reps: list[frozenset[str]] = []
    for idx, ts in enumerate(toks_list):
        assigned = False
        for c_idx, rep in enumerate(reps):
            if jaccard_similarity(ts, rep) >= jaccard_threshold:
                clusters[c_idx].append(idx)
                assigned = True
                break
        if not assigned:
            clusters.append([idx])
            reps.append(ts)

    rng = random.Random(seed)
    order = list(range(len(clusters)))
    rng.shuffle(order)

    # Hold out whole clusters (preferring small/medium clusters so test stays diverse)
    eff_target = min(int(n_test), max(1, len(rows) // 5))
    max_single_cluster = max(12, eff_target // 2)
    test_idxs: list[int] = []
    test_set: set[int] = set()
    for c_i in order:
        cl = clusters[c_i]
        if len(cl) > max_single_cluster and len(test_idxs) > 0:
            continue
        if len(test_idxs) + len(cl) <= eff_target + max(4, eff_target // 10) or not test_idxs:
            test_idxs.extend(cl)
            test_set.update(cl)
        if len(test_idxs) >= eff_target:
            break

    test_rows = [rows[i] for i in test_idxs]
    test_toks = [toks_list[i] for i in test_idxs]
    test_norm = {normalize_text(r["prompt"]) for r in test_rows}

    # Final exact pairwise safety guard against cross-cluster bridges >= jaccard_threshold
    train_rows: list[dict[str, Any]] = []
    dropped_near_test = 0
    for i, r in enumerate(rows):
        if i in test_set:
            continue
        np_ = normalize_text(r["prompt"])
        if np_ in test_norm:
            dropped_near_test += 1
            continue
        ts = toks_list[i]
        if any(jaccard_similarity(ts, tt) >= jaccard_threshold for tt in test_toks):
            dropped_near_test += 1
            continue
        train_rows.append(r)

    return train_rows, test_rows, dropped_near_test


def load_curated_splits(
    curated_dir: str | Path | None = None,
    *,
    repo_root: str = ".",
    extra_banned_prompts: Sequence[str] = (),
    jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
    n_test_ai: int = 120,
    n_test_verifiable: int = 120,
    split_seed: int = DEFAULT_CURATED_SPLIT_SEED,
    partition_seed: int = OOD_PARTITION_SEED,
    required: bool = True,
) -> CuratedDatasetBundle | None:
    """Loads external curated JSONLs, filters all ``fixed_exam.json`` leaks, and splits train/test.

    Privacy guarantee: ``bundle.stats`` NEVER records any filesystem path — only
    counts, Jaccard thresholds, and SHA-256 content prefixes.
    """
    cdir = resolve_curated_dir(curated_dir, required=required)
    if cdir is None:
        return None

    ai_path = cdir / "ai_reasoning_think.jsonl"
    ver_path = cdir / "verifiable_frontier.jsonl"
    if required and not (ai_path.exists() or ver_path.exists()):
        raise FileNotFoundError(
            "Curated corpora JSONL files (ai_reasoning_think.jsonl / verifiable_frontier.jsonl) not found."
        )

    fixed_exam = load_fixed_exam_v1(repo_root)
    banned_list: list[str] = list(extra_banned_prompts)
    for k in ("1", "2", "3", "ai_think"):
        for it in fixed_exam.get(k, []):
            if "prompt" in it:
                banned_list.append(str(it["prompt"]))

    exam_norm = {normalize_text(p) for p in banned_list if p.strip()}
    exam_toks = [word_token_set(p) for p in sorted(exam_norm)]

    seen_global: set[str] = set()
    ai_raw = _read_jsonl(ai_path)
    ver_raw = _read_jsonl(ver_path)

    ai_clean, ai_counts = _filter_rows_against_exam(
        ai_raw,
        exam_norm,
        exam_toks,
        seen_global,
        jaccard_threshold=jaccard_threshold,
        partition_seed=partition_seed,
    )
    ver_clean, ver_counts = _filter_rows_against_exam(
        ver_raw,
        exam_norm,
        exam_toks,
        seen_global,
        jaccard_threshold=jaccard_threshold,
        partition_seed=partition_seed,
    )

    ai_train, ai_test, ai_drop_nt = _split_clean_leakfree(
        ai_clean, n_test_ai, split_seed, jaccard_threshold
    )
    ver_train, ver_test, ver_drop_nt = _split_clean_leakfree(
        ver_clean, n_test_verifiable, split_seed + 1, jaccard_threshold
    )

    # Also enforce zero cross-domain near-dup between ai_train & ver_test and vice versa
    all_test_toks = [word_token_set(r["prompt"]) for r in (ai_test + ver_test)]
    cross_dropped = 0
    ai_train_final: list[dict[str, Any]] = []
    for r in ai_train:
        ts = word_token_set(r["prompt"])
        if any(jaccard_similarity(ts, tt) >= jaccard_threshold for tt in all_test_toks):
            cross_dropped += 1
        else:
            ai_train_final.append(r)
    ver_train_final: list[dict[str, Any]] = []
    for r in ver_train:
        ts = word_token_set(r["prompt"])
        if any(jaccard_similarity(ts, tt) >= jaccard_threshold for tt in all_test_toks):
            cross_dropped += 1
        else:
            ver_train_final.append(r)

    stats: dict[str, Any] = {
        "source_mode": "external_local_curated_readonly",
        "jaccard_threshold": float(jaccard_threshold),
        "split_seed": int(split_seed),
        "ai_reasoning_think_sha256_16": _file_sha256_prefix(ai_path) if ai_path.exists() else "",
        "verifiable_frontier_sha256_16": _file_sha256_prefix(ver_path) if ver_path.exists() else "",
        "ai_reasoning_think": {
            **ai_counts,
            "train_count": len(ai_train_final),
            "test_count": len(ai_test),
            "dropped_train_near_test": ai_drop_nt,
        },
        "verifiable_frontier": {
            **ver_counts,
            "train_count": len(ver_train_final),
            "test_count": len(ver_test),
            "dropped_train_near_test": ver_drop_nt,
        },
        "cross_domain_train_near_test_dropped": cross_dropped,
        "total_clean_train": len(ai_train_final) + len(ver_train_final),
        "total_clean_test": len(ai_test) + len(ver_test),
    }

    return CuratedDatasetBundle(
        ai_think_train=ai_train_final,
        ai_think_test=ai_test,
        verifiable_train=ver_train_final,
        verifiable_test=ver_test,
        stats=stats,
    )


def audit_curated_zero_leakage(
    bundle: CuratedDatasetBundle,
    *,
    repo_root: str = ".",
    jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
) -> dict[str, Any]:
    """Independently audits zero exact/near-dup leaks of curated train/test vs ``fixed_exam`` and train vs test."""
    fixed_exam = load_fixed_exam_v1(repo_root)
    exam_prompts = [
        str(it["prompt"])
        for k in ("1", "2", "3", "ai_think")
        for it in fixed_exam.get(k, [])
        if "prompt" in it
    ]
    exam_norm = {normalize_text(p) for p in exam_prompts}
    exam_toks = [word_token_set(p) for p in sorted(exam_norm)]

    all_train = bundle.all_train
    all_test = bundle.all_test
    test_norm = {normalize_text(r["prompt"]) for r in all_test}
    test_toks = [word_token_set(r["prompt"]) for r in all_test]

    train_vs_exam_exact = 0
    train_vs_exam_near = 0
    max_jacc_train_exam = 0.0
    train_vs_test_exact = 0
    train_vs_test_near = 0
    max_jacc_train_test = 0.0

    for r in all_train:
        np_ = normalize_text(r["prompt"])
        ts = word_token_set(r["prompt"])
        if np_ in exam_norm:
            train_vs_exam_exact += 1
        for et in exam_toks:
            j = jaccard_similarity(ts, et)
            if j > max_jacc_train_exam:
                max_jacc_train_exam = j
            if j >= jaccard_threshold:
                train_vs_exam_near += 1
                break
        if np_ in test_norm:
            train_vs_test_exact += 1
        for tt in test_toks:
            j = jaccard_similarity(ts, tt)
            if j > max_jacc_train_test:
                max_jacc_train_test = j
            if j >= jaccard_threshold:
                train_vs_test_near += 1
                break

    test_vs_exam_exact = 0
    test_vs_exam_near = 0
    for r in all_test:
        np_ = normalize_text(r["prompt"])
        ts = word_token_set(r["prompt"])
        if np_ in exam_norm:
            test_vs_exam_exact += 1
        if any(jaccard_similarity(ts, et) >= jaccard_threshold for et in exam_toks):
            test_vs_exam_near += 1

    clean = (
        train_vs_exam_exact == 0
        and train_vs_exam_near == 0
        and test_vs_exam_exact == 0
        and test_vs_exam_near == 0
        and train_vs_test_exact == 0
        and train_vs_test_near == 0
    )
    return {
        "clean": clean,
        "train_vs_exam_exact": train_vs_exam_exact,
        "train_vs_exam_near": train_vs_exam_near,
        "max_jaccard_train_vs_exam": round(max_jacc_train_exam, 4),
        "test_vs_exam_exact": test_vs_exam_exact,
        "test_vs_exam_near": test_vs_exam_near,
        "train_vs_test_exact": train_vs_test_exact,
        "train_vs_test_near": train_vs_test_near,
        "max_jaccard_train_vs_test": round(max_jacc_train_test, 4),
    }


def make_synthetic_curated_smoke_bundle(seed: int = 42) -> CuratedDatasetBundle:
    """Tiny deterministic synthetic curated bundle ONLY for ``--smoke`` when no external dir is passed."""
    rng = random.Random(seed)
    ai_train = [
        {
            "domain": "ai_think",
            "pillar": "rsi_smoke",
            "level": 2,
            "prompt": f"think: Explain smoke ablation step {i} for recursive depth stability ->",
            "think": f"step {i} recursive depth weight sharing preserves variance across layers",
            "ans": f"step {i} stable",
            "source": "synthetic_smoke",
        }
        for i in range(16)
    ]
    ai_test = [
        {
            "domain": "ai_think",
            "pillar": "rsi_smoke",
            "level": 2,
            "prompt": f"think: Evaluate heldout concept {i} for kl anchored policy optimization ->",
            "think": f"heldout {i} reverse kl prevents mode collapse under online rollouts",
            "ans": f"heldout {i} verified",
            "source": "synthetic_smoke",
        }
        for i in range(4)
    ]
    ver_train = [
        {
            "domain": "ai_verifiable",
            "pillar": "logic_smoke",
            "level": 2,
            "prompt": f"reason: Count satisfied clauses for trivial formula {i} with x={rng.randint(1,5)} ->",
            "think": f"evaluate clause {i} directly with deterministic substitution",
            "ans": json.dumps({"count": (i % 3) + 1}, separators=(",", ":")),
            "source": "synthetic_smoke",
        }
        for i in range(12)
    ]
    ver_test = [
        {
            "domain": "ai_verifiable",
            "pillar": "logic_smoke",
            "level": 2,
            "prompt": f"reason: Verify heldout parity formula {i} over boolean pair ->",
            "think": f"check boolean parity {i} deterministically",
            "ans": json.dumps({"count": (i % 2) + 1}, separators=(",", ":")),
            "source": "synthetic_smoke",
        }
        for i in range(4)
    ]
    return CuratedDatasetBundle(
        ai_think_train=ai_train,
        ai_think_test=ai_test,
        verifiable_train=ver_train,
        verifiable_test=ver_test,
        stats={
            "source_mode": "synthetic_smoke_only",
            "total_clean_train": len(ai_train) + len(ver_train),
            "total_clean_test": len(ai_test) + len(ver_test),
        },
    )
