"""Philosopher v5.0 Billion-Token H100 Streaming + Offline Dual-Mode Data Pipeline.

Implements the exact 6-stream Warmup-Stable-Decay (WSD) pretraining, mid-training,
and RLVR/SFT data curriculum specified in ``docs/v50_frontier_architecture_and_training_spec.md``:

  - ``S1_english_stem``             : FineWeb-Edu (``score >= 3``) + arXiv CS/ML/Math prose
  - ``S2_code_rust_python``         : The Stack v2 / StarCoderData permissive-only
                                      (MIT / Apache-2.0 / BSD / ISC / CC0 / Unlicense)
                                      Rust (60%) + Python (40%) code
  - ``S3_math_science``             : FineMath (``finemath-4plus``) / OpenWebMath / STEM derivations
  - ``S4_formal_wreath_abstain``    : Formal ``py:``/``story:``/``induce:`` (1-16 ops, zero OOD
                                      ``induce`` leakage), RPR belief revision, & verify-then-abstain
  - ``S5_ai_rsi_rust_domain``       : AI/RSI/WSP literature (``corpus_split == "train"`` + clean
                                      repo docs excluding v4/v5 spec holdouts) + Rust-for-RSI
  - ``S6_tool_research_trajectories``: Multi-turn ``<tool>``/``<obs>`` trajectories (``calc:``,
                                      ``json_check:``, ``verify_trace:``, ``inspect_metric:``,
                                      ``search_arxiv:``, ``search_openalex:``, ``propose_upgrade:``,
                                      ``rust_check:``) + optional runtime ``--curated-dir``

Key Guarantees:
  1. **100% Pure Python Security Invariant:** ZERO ``eval()``, ``exec()``, ``compile()``,
     ``__import__()``, ``subprocess``, or shell calls anywhere in this module.
  2. **Exact-Cursor Resumption (``StreamCursorState``):** Persists deterministic per-stream
     ``(epoch, doc_index, shard_idx, tokens_yielded, rng_state)`` plus exact packing-buffer
     carryover in privacy-audited RFC-8259 JSON (zero PII / home paths) so Colab H100
     disconnects resume at the exact next token with zero skipped or repeated documents.
  3. **Zero-Truncation Document Packing + Boundary-Safe Search-R1 ``<obs>`` Loss Masking:**
     Packs documents cleanly to ``L_train = 2048`` (or ``4096``/``8192`` Stage 2) with exact
     ``EOS`` boundaries, zero cross-document transition loss, and ``loss_mask = 0.0`` strictly
     on prompts, ``<obs>...</obs>`` (inclusive), and ``PAD``, while keeping ``1.0`` on all
     ``<think>``, ``</think>``, ``<tool>``, ``</tool>``, ``<ans>``, ``</ans>``, and ``EOS``.
  4. **Zero Train/Eval Leakage (``audit_v5_zero_leakage``):** Enforces live 8-gram + normalized
     prompt + entity + holdout paper + Rust eval-identifier decontamination across ALL v1-v4
     and Rust evaluation suites.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import math
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import torch

from philosopher_v2.abstention_trainer import (
    build_true_assert_specificity_probe,
    generate_abstention_training_pool,
)
from philosopher_v2.checkpoint import assert_privacy_clean, save_json_clean, to_json_primitives
from philosopher_v2.curated_data import (
    jaccard_similarity,
    load_curated_splits,
    normalize_text,
    word_token_set,
)
from philosopher_v2.ood_benchmarks import (
    OOD_PARTITION_SEED,
    build_adversarial_stress_v2,
    build_ood_induce_v2,
    build_val_exam_v2,
    collect_banned_exam_prompts,
    generate_id_training_item,
    make_py_item,
    make_story_item,
    normalize_prompt,
)
from philosopher_v2.research_tools import (
    DEFAULT_OFFLINE_INDEX_PATH,
    load_offline_research_index,
)
from philosopher_v2.rust_rsi_module import (
    EVAL_RUST_IDENTIFIERS,
    TRAIN_RUST_IDENTIFIERS,
    audit_rust_rsi_zero_leakage,
    build_rust_rsi_eval_suite,
    build_rust_rsi_training_corpus,
    check_rust_snippet,
)
from philosopher_v2.tokenizers import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    PAD_TOKEN_ID,
)
from philosopher_v2.tool_sandbox import ToolSandbox
from philosopher_v2.v4_corpus import (
    DEFAULT_EVAL_SUITE_SEED,
    DEFAULT_V4_CORPUS_SEED,
    EVAL_CALC_ENTITIES,
    EVAL_JSON_ENTITIES,
    TRAIN_CALC_ENTITIES,
    _build_rpr_belief_revision_items,
    _collect_eval_holdout_paper_tokens,
    _contains_holdout_concept,
    _contains_holdout_paper_id,
    _prompt_3grams,
    _sanitize_special_tags,
    _shingle_jaccard,
    audit_v4_zero_leakage,
    build_v4_eval_suites,
    build_v4_training_corpus,
    encode_v4_response_with_obs_mask,
    format_v4_response_text,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Canonical 6-Stream WSD Curriculum Definitions & Permissive License Policy
# ---------------------------------------------------------------------------

V5_STREAM_NAMES: tuple[str, ...] = (
    "S1_english_stem",
    "S2_code_rust_python",
    "S3_math_science",
    "S4_formal_wreath_abstain",
    "S5_ai_rsi_rust_domain",
    "S6_tool_research_trajectories",
)
V5_STREAM_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(V5_STREAM_NAMES)}

V5_STAGE_MIXTURES: dict[str, dict[str, float]] = {
    "stage1_pretrain": {
        "S1_english_stem": 0.38,
        "S2_code_rust_python": 0.24,
        "S3_math_science": 0.15,
        "S4_formal_wreath_abstain": 0.10,
        "S5_ai_rsi_rust_domain": 0.07,
        "S6_tool_research_trajectories": 0.06,
    },
    "stage2_midtrain": {
        "S1_english_stem": 0.20,
        "S2_code_rust_python": 0.22,
        "S3_math_science": 0.16,
        "S4_formal_wreath_abstain": 0.14,
        "S5_ai_rsi_rust_domain": 0.13,
        "S6_tool_research_trajectories": 0.15,
    },
    "stage3_rlvr_sft": {
        "S1_english_stem": 0.08,
        "S2_code_rust_python": 0.18,
        "S3_math_science": 0.14,
        "S4_formal_wreath_abstain": 0.20,
        "S5_ai_rsi_rust_domain": 0.18,
        "S6_tool_research_trajectories": 0.22,
    },
}

_STAGE_ALIASES: dict[str, str] = {
    "stage1": "stage1_pretrain",
    "pretrain": "stage1_pretrain",
    "stage1_pretrain": "stage1_pretrain",
    "stage2": "stage2_midtrain",
    "midtrain": "stage2_midtrain",
    "anneal": "stage2_midtrain",
    "stage2_midtrain": "stage2_midtrain",
    "stage3": "stage3_rlvr_sft",
    "posttrain": "stage3_rlvr_sft",
    "rlvr": "stage3_rlvr_sft",
    "sft": "stage3_rlvr_sft",
    "stage3_rlvr_sft": "stage3_rlvr_sft",
}

PERMISSIVE_LICENSES: frozenset[str] = frozenset(
    {
        "mit",
        "apache-2.0",
        "apache2",
        "apache 2.0",
        "bsd-2-clause",
        "bsd-3-clause",
        "bsd",
        "isc",
        "cc-by-4.0",
        "cc-by-3.0",
        "cc-by",
        "cc0-1.0",
        "cc0",
        "odc-by",
        "unlicense",
        "zlib",
        "mpl-2.0",
        "artistic-2.0",
        "public-domain",
        "wtfpl",
    }
)

_RESTRICTIVE_LICENSE_SUBSTRINGS: tuple[str, ...] = (
    "gpl",
    "agpl",
    "lgpl",
    "proprietary",
    "non-commercial",
    "nc-",
    "all-rights-reserved",
    "sspl",
    "bsl",
)

# Excluded repo spec paths so v4/v5 design specs & holdout eval descriptions never leak into S1/S5!
V5_EXCLUDED_DOC_REL_PATHS: frozenset[str] = frozenset(
    {
        "docs/v40_research_and_corpus_blueprint.md",
        "docs/v50_frontier_architecture_and_training_spec.md",
    }
)

# Live-verified ungated Hugging Face streaming mirror registry (ordered primary -> fallback)
# for Colab H100 runs. Every mirror below is 100% ungated Parquet (zero deprecated dataset
# scripts, zero SWHID-only blobs) and streams directly via ``load_dataset(..., streaming=True)``.
V5_CODE_LANGUAGE_WEIGHTS: dict[str, float] = {
    "rust": 0.60,
    "python": 0.40,
}

HF_STREAM_MIRRORS: dict[str, tuple[dict[str, Any], ...]] = {
    "S1_english_stem": (
        {
            "path": "HuggingFaceFW/fineweb-edu",
            "name": "sample-10BT",
            "split": "train",
            "text_field": "text",
            "min_score_field": "int_score",
            "min_score": 3.0,
            "default_license": "odc-by",
        },
        {
            "path": "HuggingFaceFW/fineweb-edu",
            "name": "CC-MAIN-2024-10",
            "split": "train",
            "text_field": "text",
            "min_score_field": "int_score",
            "min_score": 3.0,
            "default_license": "odc-by",
        },
        {
            "path": "HuggingFaceTB/smollm-corpus",
            "name": "cosmopedia-v2",
            "split": "train",
            "text_field": "text",
            "default_license": "odc-by",
        },
        {
            "path": "HuggingFaceTB/smollm-corpus",
            "name": "fineweb-edu-dedup",
            "split": "train",
            "text_field": "text",
            "default_license": "odc-by",
        },
    ),
    "S2_code_rust_python": (
        # Rust channel (60% of S2_code_rust_python) — live-verified ungated Parquet Rust repos
        {
            "path": "ammarnasr/the-stack-rust-clean",
            "split": "train",
            "text_field": "content",
            "default_license": "mit",
            "language": "rust",
            "min_chars": 64,
        },
        {
            "path": "Shuu12121/github-file-programs-dataset-rust",
            "split": "train",
            "text_field": "content",
            "license_field": "license",
            "language": "rust",
            "min_chars": 64,
        },
        {
            "path": "Wholesomeisland/rust-the-stack-v2",
            "split": "train",
            "text_field": "content",
            "strip_repo_headers": True,
            "default_license": "mit",
            "language": "rust",
            "min_chars": 64,
        },
        {
            "path": "Shuu12121/rust-treesitter-dedupe-filtered-datasetsV2",
            "split": "train",
            "text_field": "code",
            "license_field": "license",
            "language": "rust",
            "min_chars": 64,
        },
        # Python channel (40% of S2_code_rust_python) — live-verified ungated educational Python
        {
            "path": "jon-tow/starcoderdata-python-edu",
            "split": "train",
            "text_field": "content",
            "min_score_field": "int_score",
            "min_score": 3.0,
            "strip_repo_headers": True,
            "default_license": "cc-by-4.0",
            "language": "python",
            "min_chars": 64,
        },
        {
            "path": "Avelina/python-edu-cleaned",
            "split": "train",
            "text_field": "text",
            "min_score_field": "int_score",
            "min_score": 3.0,
            "default_license": "odc-by",
            "language": "python",
            "min_chars": 64,
        },
    ),
    "S3_math_science": (
        {
            "path": "HuggingFaceTB/finemath",
            "name": "finemath-4plus",
            "split": "train",
            "text_field": "text",
            "min_score_field": "int_score",
            "min_score": 4.0,
            "default_license": "odc-by",
        },
        {
            "path": "HuggingFaceTB/finemath",
            "name": "infiwebmath-4plus",
            "split": "train",
            "text_field": "text",
            "min_score_field": "int_score",
            "min_score": 4.0,
            "default_license": "odc-by",
        },
        {
            "path": "open-web-math/open-web-math",
            "split": "train",
            "text_field": "text",
            "default_license": "odc-by",
        },
        {
            "path": "AI-MO/NuminaMath-CoT",
            "split": "train",
            "text_field": "problem",
            "concat_fields": ("problem", "solution"),
            "concat_template": "Problem:\n{problem}\n\nSolution:\n{solution}",
            "default_license": "apache-2.0",
        },
    ),
}

_REPO_HEADER_LINE_RE = re.compile(
    r"^(?:<(?:reponame|filename|gh_stars|issue_start|pr_start)[^>]*>[^\n]*\n?)+"
)


def _strip_repo_header_tags(text: str) -> str:
    """Strips leading StarCoder metadata headers like ``<reponame>org/repo\\n`` cleanly."""
    return _REPO_HEADER_LINE_RE.sub("", text).lstrip("\n")

DEFAULT_V5_STREAM_SEED = 20268
DEFAULT_V5_SEQ_LEN = 2048
DEFAULT_DECONTAM_NGRAM = 8
_WORD_ALNUM_RE = re.compile(r"[a-z0-9_]+")
_OBS_SPAN_RE = re.compile(r"(<obs>.*?</obs>)", re.DOTALL)


def canonicalize_stage_name(stage: str) -> str:
    key = str(stage or "").strip().lower()
    if key not in _STAGE_ALIASES:
        raise ValueError(
            f"Unknown v5 stage {stage!r}; valid stages={sorted(V5_STAGE_MIXTURES.keys())}"
        )
    return _STAGE_ALIASES[key]


def is_permissive_license(license_value: Any, *, allow_missing: bool = False) -> bool:
    """Checks whether a dataset row's license metadata is strictly permissive (MIT/Apache/BSD/CC/etc.)."""
    if license_value is None:
        return bool(allow_missing)
    if isinstance(license_value, (list, tuple, set)):
        vals = [str(v).strip().lower() for v in license_value if str(v).strip()]
        if not vals:
            return bool(allow_missing)
        # Every listed license must be non-restrictive, and at least one recognized permissive!
        for v in vals:
            if any(bad in v for bad in _RESTRICTIVE_LICENSE_SUBSTRINGS):
                return False
        return any(
            v in PERMISSIVE_LICENSES
            or v.startswith(("mit", "apache", "bsd", "isc", "cc-by", "cc0", "odc-by", "unlicense"))
            for v in vals
        )
    s = str(license_value).strip().lower()
    if not s:
        return bool(allow_missing)
    if any(bad in s for bad in _RESTRICTIVE_LICENSE_SUBSTRINGS):
        return False
    return (
        s in PERMISSIVE_LICENSES
        or s.startswith(("mit", "apache", "bsd", "isc", "cc-by", "cc0", "odc-by", "unlicense"))
    )


# ---------------------------------------------------------------------------
# JSON-Safe Deterministic RNG Serialization
# ---------------------------------------------------------------------------

def serialize_rng_state(rng: random.Random) -> list[Any]:
    """Converts ``random.Random.getstate()`` into strictly RFC-8259 JSON primitives."""
    version, mt_state, gauss_next = rng.getstate()
    return [int(version), [int(x) for x in mt_state], None if gauss_next is None else float(gauss_next)]


def deserialize_rng_state(payload: Sequence[Any]) -> tuple[int, tuple[int, ...], float | None]:
    """Restores exact ``random.Random.setstate()`` tuple from JSON primitives."""
    if not isinstance(payload, (list, tuple)) or len(payload) != 3:
        raise ValueError("Malformed serialized RNG state (expected 3-element sequence).")
    version = int(payload[0])
    mt_state = tuple(int(x) for x in payload[1])
    gauss_next = None if payload[2] is None else float(payload[2])
    return (version, mt_state, gauss_next)


# ---------------------------------------------------------------------------
# Exact-Cursor Resumable State (`StreamCursorState`)
# ---------------------------------------------------------------------------

@dataclass
class SingleStreamCursor:
    """Exact resumable cursor for one of the 6 Philosopher v5.0 curriculum streams."""

    stream_name: str
    epoch: int = 0
    doc_index: int = 0
    shard_idx: int = 0
    tokens_yielded: int = 0
    docs_filtered: int = 0
    mirror_index: int = 0
    rng_state: list[Any] = field(default_factory=list)
    sub_cursors: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "stream_name": str(self.stream_name),
            "epoch": int(self.epoch),
            "doc_index": int(self.doc_index),
            "shard_idx": int(self.shard_idx),
            "tokens_yielded": int(self.tokens_yielded),
            "docs_filtered": int(self.docs_filtered),
            "mirror_index": int(self.mirror_index),
            "rng_state": list(self.rng_state),
        }
        if self.sub_cursors:
            out["sub_cursors"] = {
                str(k): dict(v) for k, v in sorted(self.sub_cursors.items())
            }
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SingleStreamCursor":
        raw_sub = data.get("sub_cursors", {})
        sub_c = (
            {str(k): dict(v) for k, v in raw_sub.items() if isinstance(v, Mapping)}
            if isinstance(raw_sub, Mapping)
            else {}
        )
        return cls(
            stream_name=str(data["stream_name"]),
            epoch=int(data.get("epoch", 0)),
            doc_index=int(data.get("doc_index", 0)),
            shard_idx=int(data.get("shard_idx", 0)),
            tokens_yielded=int(data.get("tokens_yielded", 0)),
            docs_filtered=int(data.get("docs_filtered", 0)),
            mirror_index=int(data.get("mirror_index", 0)),
            rng_state=list(data.get("rng_state", [])),
            sub_cursors=sub_c,
        )


@dataclass
class StreamCursorState:
    """Complete bit-exact resumption bundle for Colab H100 & M4 Pro streaming pipelines.

    Persists every stream's exact ``(epoch, doc_index, shard_idx, tokens_yielded, rng_state)``,
    the master mixer RNG state, and the exact packing-buffer carryover so restoring after a
    disconnect continues at the exact next token without repeating or skipping a single token.
    Never stores local filesystem paths or PII.
    """

    schema_version: str = "philosopher_v5_cursor_1"
    mode: str = "local_offline"
    stage: str = "stage1_pretrain"
    seed: int = DEFAULT_V5_STREAM_SEED
    seq_len: int = DEFAULT_V5_SEQ_LEN
    global_step: int = 0
    total_tokens_yielded: int = 0
    total_batches_yielded: int = 0
    next_doc_uid: int = 1
    master_rng_state: list[Any] = field(default_factory=list)
    streams: dict[str, SingleStreamCursor] = field(default_factory=dict)
    stream_weights: dict[str, float] = field(default_factory=dict)
    packing_buffer_ids: list[int] = field(default_factory=list)
    packing_buffer_mask: list[float] = field(default_factory=list)
    packing_buffer_doc_ids: list[int] = field(default_factory=list)
    packing_buffer_stream_ids: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema_version": str(self.schema_version),
            "mode": str(self.mode),
            "stage": str(self.stage),
            "seed": int(self.seed),
            "seq_len": int(self.seq_len),
            "global_step": int(self.global_step),
            "total_tokens_yielded": int(self.total_tokens_yielded),
            "total_batches_yielded": int(self.total_batches_yielded),
            "next_doc_uid": int(self.next_doc_uid),
            "master_rng_state": list(self.master_rng_state),
            "streams": {k: v.to_dict() for k, v in sorted(self.streams.items())},
            "stream_weights": {k: float(v) for k, v in sorted(self.stream_weights.items())},
            "packing_buffer_ids": [int(x) for x in self.packing_buffer_ids],
            "packing_buffer_mask": [float(x) for x in self.packing_buffer_mask],
            "packing_buffer_doc_ids": [int(x) for x in self.packing_buffer_doc_ids],
            "packing_buffer_stream_ids": [int(x) for x in self.packing_buffer_stream_ids],
        }
        assert_privacy_clean(payload)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StreamCursorState":
        if str(data.get("schema_version", "")) != "philosopher_v5_cursor_1":
            raise ValueError(f"Unsupported cursor schema_version: {data.get('schema_version')!r}")
        streams_raw = data.get("streams", {})
        streams = {
            str(k): SingleStreamCursor.from_dict(v)
            for k, v in streams_raw.items()
        }
        return cls(
            schema_version="philosopher_v5_cursor_1",
            mode=str(data.get("mode", "local_offline")),
            stage=str(data.get("stage", "stage1_pretrain")),
            seed=int(data.get("seed", DEFAULT_V5_STREAM_SEED)),
            seq_len=int(data.get("seq_len", DEFAULT_V5_SEQ_LEN)),
            global_step=int(data.get("global_step", 0)),
            total_tokens_yielded=int(data.get("total_tokens_yielded", 0)),
            total_batches_yielded=int(data.get("total_batches_yielded", 0)),
            next_doc_uid=int(data.get("next_doc_uid", 1)),
            master_rng_state=list(data.get("master_rng_state", [])),
            streams=streams,
            stream_weights={str(k): float(v) for k, v in data.get("stream_weights", {}).items()},
            packing_buffer_ids=[int(x) for x in data.get("packing_buffer_ids", [])],
            packing_buffer_mask=[float(x) for x in data.get("packing_buffer_mask", [])],
            packing_buffer_doc_ids=[int(x) for x in data.get("packing_buffer_doc_ids", [])],
            packing_buffer_stream_ids=[int(x) for x in data.get("packing_buffer_stream_ids", [])],
        )

    def save_json(self, path: str | Path) -> Path:
        """Atomically writes privacy-audited, strictly finite RFC-8259 cursor JSON."""
        return save_json_clean(path, self.to_dict())

    @classmethod
    def load_json(cls, path: str | Path) -> "StreamCursorState":
        """Loads and validates a strict RFC-8259 cursor JSON file."""
        def _reject_const(val: str) -> Any:
            raise ValueError(f"Non-standard JSON constant {val!r} in cursor state")

        with Path(path).open("r", encoding="utf-8") as fh:
            raw = json.load(fh, parse_constant=_reject_const)
        if not isinstance(raw, dict):
            raise ValueError("Cursor JSON top-level value must be an object.")
        return cls.from_dict(raw)


# ---------------------------------------------------------------------------
# Live Decontamination Filter & Comprehensive v5 Zero-Leakage Auditor
# ---------------------------------------------------------------------------

def _extract_token_ngrams(text: str, n: int = DEFAULT_DECONTAM_NGRAM) -> set[tuple[str, ...]]:
    toks = _WORD_ALNUM_RE.findall(text.lower())
    if len(toks) < n:
        return set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def build_all_v5_eval_suites(
    *,
    eval_seed: int = DEFAULT_EVAL_SUITE_SEED,
    rust_eval_seed: int = 42,
    repo_root: Path | str = _REPO_ROOT,
    offline_index_path: Path | str = DEFAULT_OFFLINE_INDEX_PATH,
) -> dict[str, list[dict[str, Any]]]:
    """Collects ALL held-out evaluation suites across v1-v4 + Rust-for-RSI."""
    root_s = str(Path(repo_root).resolve())
    suites: dict[str, list[dict[str, Any]]] = {}
    suites.update(
        build_v4_eval_suites(
            seed=eval_seed,
            repo_root=root_s,
            offline_index_path=offline_index_path,
        )
    )
    suites["rust_basics_and_rsi_test"] = build_rust_rsi_eval_suite(seed=rust_eval_seed)
    for k, v in build_val_exam_v2(repo_root=root_s).items():
        suites[f"val_exam_v2:{k}"] = list(v)
    for k, v in build_ood_induce_v2().items():
        suites[f"ood_induce_v2:{k}"] = list(v)
    for k, v in build_adversarial_stress_v2().items():
        suites[f"adversarial_stress_v2:{k}"] = list(v)
    suites["true_assert_specificity_probe"] = list(build_true_assert_specificity_probe())
    return suites


class V5DecontaminationFilter:
    """Fast O(1)-lookup decontamination filter covering ALL v1-v4 + Rust holdout exams."""

    def __init__(
        self,
        *,
        repo_root: Path | str = _REPO_ROOT,
        offline_index_path: Path | str = DEFAULT_OFFLINE_INDEX_PATH,
        eval_seed: int = DEFAULT_EVAL_SUITE_SEED,
        ngram_n: int = DEFAULT_DECONTAM_NGRAM,
    ) -> None:
        self.ngram_n = max(4, int(ngram_n))
        root_s = str(Path(repo_root).resolve())
        self.banned_prompts: set[str] = set(collect_banned_exam_prompts(root_s))
        self.eval_suites = build_all_v5_eval_suites(
            eval_seed=eval_seed,
            repo_root=root_s,
            offline_index_path=offline_index_path,
        )
        self.holdout_paper_tokens: set[str] = _collect_eval_holdout_paper_tokens(offline_index_path)
        self.eval_entities: frozenset[str] = frozenset(
            e.lower() for e in (EVAL_CALC_ENTITIES + EVAL_JSON_ENTITIES)
        )
        self.eval_rust_id_patterns: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
            (ident, re.compile(rf"\b{re.escape(ident)}\b"))
            for ident in EVAL_RUST_IDENTIFIERS
        )

        self.eval_norm_prompts: set[str] = set()
        self.eval_ngrams: set[tuple[str, ...]] = set()
        for p in self.banned_prompts:
            self.eval_norm_prompts.add(normalize_text(p))
            self.eval_norm_prompts.add(normalize_prompt(p))
            if not p.lower().startswith(("py:", "story:", "induce:", "revise:")):
                self.eval_ngrams.update(_extract_token_ngrams(p, self.ngram_n))

        for lst in self.eval_suites.values():
            for it in lst:
                p = str(it.get("prompt", "")).strip()
                if not p:
                    continue
                self.banned_prompts.add(normalize_prompt(p))
                self.eval_norm_prompts.add(normalize_text(p))
                self.eval_norm_prompts.add(normalize_prompt(p))
                # Only index 8-grams from natural-language/code prompts (avoid tiny formal DSL grammar)
                if not p.lower().startswith(("py:", "story:", "induce:", "revise:")):
                    self.eval_ngrams.update(_extract_token_ngrams(p, self.ngram_n))

    def is_clean_text(self, text: str, *, check_8grams: bool = True) -> tuple[bool, str]:
        """Checks an arbitrary raw or structured text blob for holdout leakage."""
        if not text or not text.strip():
            return False, "empty_text"
        if _contains_holdout_paper_id(text, self.holdout_paper_tokens):
            return False, "holdout_paper_id"
        low = text.lower()
        if any(ent in low for ent in self.eval_entities):
            return False, "eval_entity"
        for ident, pat in self.eval_rust_id_patterns:
            if pat.search(text):
                return False, f"eval_rust_ident:{ident}"
        if normalize_text(text) in self.eval_norm_prompts or normalize_prompt(text) in self.eval_norm_prompts:
            return False, "exact_or_norm_prompt"
        if check_8grams and self.eval_ngrams:
            doc_ng = _extract_token_ngrams(text, self.ngram_n)
            if doc_ng and (doc_ng & self.eval_ngrams):
                return False, "ngram_8_overlap"
        return True, "clean"

    def is_clean_record(self, rec: Mapping[str, Any], *, check_8grams: bool = True) -> tuple[bool, str]:
        p = str(rec.get("prompt", "")).strip()
        th = str(rec.get("think", "")).strip()
        an = str(rec.get("ans", "")).strip()
        raw_txt = str(rec.get("text", "")).strip()
        blob = " ".join(part for part in (p, th, an, raw_txt) if part)
        if not blob:
            return False, "empty_record"
        if p and (normalize_text(p) in self.eval_norm_prompts or normalize_prompt(p) in self.eval_norm_prompts):
            return False, "exact_or_norm_prompt"
        return self.is_clean_text(blob, check_8grams=check_8grams)


def audit_v5_zero_leakage(
    train_records: Sequence[dict[str, Any]],
    *,
    repo_root: Path | str = _REPO_ROOT,
    offline_index_path: Path | str = DEFAULT_OFFLINE_INDEX_PATH,
    eval_seed: int = DEFAULT_EVAL_SUITE_SEED,
    rust_eval_seed: int = 42,
    partition_seed: int = OOD_PARTITION_SEED,
    ngram_n: int = DEFAULT_DECONTAM_NGRAM,
) -> dict[str, Any]:
    """Full Philosopher v5.0 zero-leakage auditor covering ALL v1-v4, Rust, and 8-gram checks."""
    root_s = str(Path(repo_root).resolve())
    v4_evals = build_v4_eval_suites(
        seed=eval_seed, repo_root=root_s, offline_index_path=offline_index_path
    )
    val_exam = build_val_exam_v2(repo_root=root_s)
    ood_induce = build_ood_induce_v2()
    adv_stress = build_adversarial_stress_v2()
    rust_eval = build_rust_rsi_eval_suite(seed=rust_eval_seed)

    combined_v4_eval: dict[str, Sequence[dict[str, Any]]] = dict(v4_evals)
    for k, v in val_exam.items():
        combined_v4_eval[f"val_exam_v2:{k}"] = v
    for k, v in ood_induce.items():
        combined_v4_eval[f"ood_induce_v2:{k}"] = v
    for k, v in adv_stress.items():
        combined_v4_eval[f"adversarial_stress_v2:{k}"] = v

    # Normalize raw-text-only pretraining docs so v4/rust auditors inspect `text` as well!
    normalized_records: list[dict[str, Any]] = []
    for rec in train_records:
        if rec.get("prompt"):
            normalized_records.append(dict(rec))
        else:
            txt = str(rec.get("text", "")).strip()
            normalized_records.append(
                {
                    "domain": str(rec.get("domain", "pretrain_text")),
                    "stream": str(rec.get("stream", "S1_english_stem")),
                    "gene": str(rec.get("gene", "raw_doc")),
                    "prompt": txt[:240],
                    "think": txt[240:800],
                    "ans": txt[800:1400],
                    "numeric_signature": rec.get("numeric_signature", ()),
                }
            )

    v4_rep = audit_v4_zero_leakage(
        normalized_records,
        combined_v4_eval,
        offline_index_path=offline_index_path,
        partition_seed=partition_seed,
    )
    rust_rep = audit_rust_rsi_zero_leakage(normalized_records, rust_eval)

    # 8-gram decontamination check across all NL/code eval prompts
    decontam = V5DecontaminationFilter(
        repo_root=root_s,
        offline_index_path=offline_index_path,
        eval_seed=eval_seed,
        ngram_n=ngram_n,
    )
    ngram_8_hits = 0
    for rec in train_records:
        blob = " ".join(
            str(rec.get(k, "")).strip() for k in ("prompt", "think", "ans", "text") if rec.get(k)
        )
        if not blob:
            continue
        p = str(rec.get("prompt", "")).strip()
        if p.lower().startswith(("py:", "story:", "induce:", "revise:")):
            continue
        doc_ng = _extract_token_ngrams(blob, ngram_n)
        if doc_ng and (doc_ng & decontam.eval_ngrams):
            ngram_8_hits += 1

    clean = bool(v4_rep["clean"]) and bool(rust_rep["clean"]) and (ngram_8_hits == 0)
    return {
        "clean": clean,
        "n_train_audited": len(train_records),
        "ngram_8_hits": int(ngram_8_hits),
        "v4_audit": v4_rep,
        "rust_audit": rust_rep,
    }


# ---------------------------------------------------------------------------
# Boundary-Safe Search-R1 `<obs>` Encoding & Masking Verification
# ---------------------------------------------------------------------------

def encode_v5_record_with_loss_mask(
    record: Mapping[str, Any],
    tokenizer: Any,
    *,
    add_bos: bool = True,
    add_eos: bool = True,
) -> tuple[list[int], list[float]]:
    """Encodes a v5 record into ``(token_ids, token_loss_mask)`` with exact Search-R1 masking.

    Contract:
      - Structured records (``prompt`` present):
        - ``BOS`` and EVERY prompt token -> ``loss_mask = 0.0``
        - ``<obs>...</obs>`` tokens (inclusive of both tags, boundary-split before BPE so
          no superword can cross tag boundaries) -> ``loss_mask = 0.0``
        - ALL ``<think>``, ``</think>``, ``<tool>``, ``</tool>``, ``<ans>``, ``</ans>``,
          model-generated reasoning/tool-call/answer tokens, and ``EOS`` -> ``loss_mask = 1.0``
      - Raw pretraining prose/code/math records (``text`` only, no ``prompt``):
        - ``BOS`` / very first token of document -> ``loss_mask = 0.0`` (zero cross-document
          boundary loss when packed consecutively after an unrelated ``EOS``!)
        - All remaining content tokens and ``EOS`` -> ``loss_mask = 1.0``
        - Literal control tags inside raw prose are sanitized unless explicitly marked structured.
    """
    bos_id = int(getattr(tokenizer, "bos_token_id", BOS_TOKEN_ID))
    eos_id = int(getattr(tokenizer, "eos_token_id", EOS_TOKEN_ID))
    pad_id = int(getattr(tokenizer, "pad_token_id", PAD_TOKEN_ID))

    prompt = str(record.get("prompt", "")).strip()
    has_structured = bool(prompt) and (
        "response_text" in record or "think" in record or "ans" in record
    )

    ids: list[int] = []
    mask: list[float] = []

    if add_bos:
        ids.append(bos_id)
        mask.append(0.0)

    if has_structured:
        prompt_ids = [int(x) for x in tokenizer.encode(prompt, add_bos=False, add_eos=False)]
        ids.extend(prompt_ids)
        mask.extend([0.0] * len(prompt_ids))

        if "response_text" in record and str(record["response_text"]).strip():
            resp_text = str(record["response_text"])
        else:
            resp_text = format_v4_response_text(dict(record))

        # Handle any unclosed trailing `<obs>` safely before boundary-safe split
        last_open = resp_text.rfind("<obs>")
        last_close = resp_text.rfind("</obs>")
        if last_open != -1 and last_open > last_close:
            resp_text = resp_text + " </obs>"

        resp_ids, resp_mask = encode_v4_response_with_obs_mask(
            resp_text,
            tokenizer,
            add_bos=False,
            add_eos=add_eos,
        )
        ids.extend(resp_ids)
        mask.extend(resp_mask)
    else:
        raw_text = str(record.get("text", "") or prompt).strip()
        if not raw_text:
            raw_text = " "
        if bool(record.get("allow_obs_mask_in_text", False)) and "<obs>" in raw_text:
            body_ids, body_mask = encode_v4_response_with_obs_mask(
                raw_text,
                tokenizer,
                add_bos=False,
                add_eos=add_eos,
            )
            ids.extend(body_ids)
            mask.extend(body_mask)
        else:
            clean_text = _sanitize_special_tags(raw_text)
            body_ids = [int(x) for x in tokenizer.encode(clean_text, add_bos=False, add_eos=False)]
            ids.extend(body_ids)
            mask.extend([1.0] * len(body_ids))
            if add_eos:
                ids.append(eos_id)
                mask.append(1.0)
        # Ensure the very first token of any packed document has 0.0 mask so predicting it
        # across an unrelated preceding document's EOS NEVER incurs loss!
        if mask:
            mask[0] = 0.0

    # Pad tokens always have exact 0.0 mask
    for i, tid in enumerate(ids):
        if tid == pad_id:
            mask[i] = 0.0

    return ids, mask


def verify_obs_mask_no_leaks(
    token_ids: Sequence[int] | torch.Tensor,
    token_loss_mask: Sequence[float] | torch.Tensor,
    tokenizer: Any,
    *,
    obs_start_token: str = "<obs>",
    obs_end_token: str = "</obs>",
    pad_token_id: int | None = None,
) -> dict[str, Any]:
    """Audits an encoded sequence (unshifted ``ids`` & aligned ``mask``) for ``<obs>``/PAD leaks.

    Verifies BOTH:
      1. Zero tokens inside any ``<obs>...</obs>`` span (inclusive) have ``mask > 0``.
      2. Zero ``PAD`` tokens have ``mask > 0``.
      3. Every ``<think>``, ``</think>``, ``<tool>``, ``</tool>``, ``<ans>``, ``</ans>``
         occurring OUTSIDE ``<obs>`` spans (and after prompt) has ``mask == 1.0``.
    """
    ids = token_ids.tolist() if isinstance(token_ids, torch.Tensor) else [int(x) for x in token_ids]
    masks = (
        token_loss_mask.tolist()
        if isinstance(token_loss_mask, torch.Tensor)
        else [float(x) for x in token_loss_mask]
    )
    if len(ids) != len(masks):
        raise ValueError(f"Length mismatch: ids={len(ids)} vs mask={len(masks)}")

    pad_id = (
        int(pad_token_id)
        if pad_token_id is not None
        else int(getattr(tokenizer, "pad_token_id", PAD_TOKEN_ID))
    )

    pad_leaks = sum(1 for tid, m in zip(ids, masks) if tid == pad_id and m > 0.0)

    # Reconstruct character-to-token alignment directly via tokenizer.decode
    buf: list[str] = []
    char_to_tok: list[int] = []
    for ti, tid in enumerate(ids):
        if tid == pad_id:
            continue
        try:
            piece = str(tokenizer.decode([tid], skip_special_tokens=False))
        except TypeError:
            piece = str(tokenizer.decode([tid]))
        if piece:
            buf.append(piece)
            char_to_tok.extend([ti] * len(piece))

    full_str = "".join(buf)
    obs_tok_indices: set[int] = set()
    obs_spans_found = 0
    for m in _OBS_SPAN_RE.finditer(full_str):
        obs_spans_found += 1
        for ci in range(m.start(), m.end()):
            obs_tok_indices.add(char_to_tok[ci])

    obs_leaks = sum(1 for ti in obs_tok_indices if masks[ti] > 0.0)

    # Check that control tags outside <obs> spans are supervised (1.0) once response starts
    control_tags = ("<think>", "</think>", "<tool>", "</tool>", "<ans>", "</ans>")
    unmasked_control_tags = 0
    missed_control_tags = 0
    for tag in control_tags:
        start = 0
        while True:
            pos = full_str.find(tag, start)
            if pos == -1:
                break
            tok_idxs = {char_to_tok[ci] for ci in range(pos, pos + len(tag))}
            if not (tok_idxs & obs_tok_indices):
                if all(masks[ti] >= 0.999 for ti in tok_idxs):
                    unmasked_control_tags += 1
                else:
                    missed_control_tags += 1
            start = pos + len(tag)

    return {
        "clean": (obs_leaks == 0) and (pad_leaks == 0) and (missed_control_tags == 0),
        "obs_spans_found": obs_spans_found,
        "obs_token_count": len(obs_tok_indices),
        "obs_leaks": obs_leaks,
        "pad_leaks": pad_leaks,
        "supervised_control_tags": unmasked_control_tags,
        "missed_control_tags": missed_control_tags,
    }


# ---------------------------------------------------------------------------
# Local Offline Deterministic Generators for S1, S2, S3 (Zero Network, Zero Leak)
# ---------------------------------------------------------------------------

def _build_local_s1_english_stem_pool(
    *,
    repo_root: Path | str,
    decontam: V5DecontaminationFilter,
) -> list[dict[str, Any]]:
    """Builds rich technical English & STEM prose strictly locally with zero leakage."""
    root = Path(repo_root).resolve()
    docs: list[dict[str, Any]] = []

    # 1. Clean technical prose from learning/*.md (excluding v4/v5 spec holdouts)
    doc_candidates: list[Path] = []
    if (root / "learning").is_dir():
        doc_candidates.extend(sorted((root / "learning").glob("*.md")))
    if (root / "docs").is_dir():
        doc_candidates.extend(sorted((root / "docs").glob("*.md")))

    for idx, dpath in enumerate(doc_candidates):
        if dpath.is_symlink():
            continue
        rel = dpath.resolve().relative_to(root).as_posix()
        if rel in V5_EXCLUDED_DOC_REL_PATHS:
            continue
        raw = dpath.read_text(encoding="utf-8", errors="replace")
        # Split into coherent paragraphs (skipping fenced code blocks and tables)
        in_fence = False
        para_lines: list[str] = []
        p_idx = 0

        def _emit_para(lines: list[str]) -> None:
            nonlocal p_idx
            body = re.sub(r"\s+", " ", " ".join(lines)).strip()
            body = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", body)
            body = _sanitize_special_tags(body)
            if len(body) < 120:
                return
            if _contains_holdout_concept(body, decontam.holdout_paper_tokens):
                return
            ok, _ = decontam.is_clean_text(body)
            if not ok:
                return
            docs.append(
                {
                    "domain": "english_stem",
                    "stream": "S1_english_stem",
                    "gene": f"local_s1_doc:{rel}:{p_idx}",
                    "text": body[:1600],
                    "license": "mit",
                }
            )
            p_idx += 1

        for ln in raw.splitlines():
            st = ln.strip()
            if st.startswith("```") or st.startswith("~~~"):
                in_fence = not in_fence
                continue
            if in_fence or st.startswith("|"):
                continue
            if not st or st.startswith("#"):
                _emit_para(para_lines)
                para_lines = []
            else:
                para_lines.append(st)
        _emit_para(para_lines)

    # 2. Deterministic STEM & Systems Prose Expositions (guarantees rich English diversity even on minimal repos)
    stem_expositions: tuple[tuple[str, str], ...] = (
        (
            "linear_algebra_svd",
            "Singular value decomposition factors any real matrix into an orthogonal left basis, "
            "a non-negative diagonal spectrum, and an orthogonal right basis. Keeping the leading "
            "singular vectors captures dominant variance directions while the orthogonal complement "
            "forms a null-space projector that leaves preserved feature subspaces invariant.",
        ),
        (
            "information_theory_kl",
            "Cross-entropy equals Shannon entropy plus Kullback-Leibler divergence from the target "
            "distribution to the predictive model. Minimizing forward cross-entropy encourages "
            "mass-covering predictions, whereas reverse-KL regularization penalizes assigning "
            "probability mass to unsupported tail regions during policy optimization.",
        ),
        (
            "memory_bandwidth_roofline",
            "Roofline performance analysis divides kernels into compute-bound and memory-bandwidth-bound "
            "regimes by comparing arithmetic intensity in FLOPs per byte against hardware peak ratios. "
            "Single-token autoregressive decoding reads full weight matrices per generated token, making "
            "sparse activation and speculative verification decisive for low-latency local inference.",
        ),
        (
            "numeric_precision_bf16",
            "Brain floating-point format BF16 retains the eight-bit exponent range of IEEE-754 FP32 "
            "while truncating the significand to seven explicit bits. Keeping master weights, "
            "normalization statistics, and recurrent state transitions in FP32 prevents cumulative "
            "rounding stagnation across long sequences while matrix multiplications run at full speed.",
        ),
        (
            "modular_group_theory",
            "Finite cyclic groups under addition modulo twelve decompose by the Chinese Remainder "
            "Theorem into orthogonal factors modulo four and modulo three. Composing cyclic phase "
            "shifts with non-abelian permutations yields structured wreath products capable of "
            "representing conditional register exchanges exactly across arbitrarily long horizons.",
        ),
        (
            "compiler_ownership_model",
            "Affine type systems guarantee memory safety without runtime garbage collection by "
            "enforcing exclusive mutable aliasing or shared immutable borrowing at compile time. "
            "Exhaustive pattern matching over tagged algebraic enumerations further eliminates "
            "null-pointer dereferences and unhandled error states before execution begins.",
        ),
        (
            "optimization_spectral_norm",
            "Orthogonalizing momentum matrices via Newton-Schulz iterations equalizes singular "
            "values across directions so weight updates advance uniformly along steep and flat "
            "curvature axes. Combining spectral orthogonalization with per-neuron second-order "
            "variance tracking stabilizes heterogeneous expert subnetworks without heavy state cost.",
        ),
        (
            "statistical_generalization",
            "Strict train-evaluation separation requires eliminating exact prompt duplicates, "
            "paraphrase near-duplicates, shared entity templates, and higher-order n-gram overlaps. "
            "Paired multi-seed significance testing with confidence intervals distinguishes genuine "
            "algorithmic gains from random initialization variance.",
        ),
    )
    for tag, body in stem_expositions:
        ok, _ = decontam.is_clean_text(body)
        if ok:
            docs.append(
                {
                    "domain": "english_stem",
                    "stream": "S1_english_stem",
                    "gene": f"local_s1_stem:{tag}",
                    "text": body,
                    "license": "mit",
                }
            )
    return docs


def _build_local_s2_code_rust_python_pool(
    *,
    decontam: V5DecontaminationFilter,
) -> list[dict[str, Any]]:
    """Builds clean permissive Rust (60%) + Python (40%) code samples strictly locally."""
    rust_snippets: tuple[tuple[str, str], ...] = (
        (
            "rs_ring_slot",
            "pub struct RingSlot {\n"
            "    values: Vec<f32>,\n"
            "    cap: usize,\n"
            "}\n"
            "impl RingSlot {\n"
            "    pub fn new(cap: usize) -> Self {\n"
            "        Self { values: Vec::with_capacity(cap), cap: cap.max(1) }\n"
            "    }\n"
            "    pub fn push_episode(&mut self, score: f32) -> usize {\n"
            "        if self.values.len() >= self.cap { self.values.remove(0); }\n"
            "        self.values.push(score);\n"
            "        self.values.len()\n"
            "    }\n"
            "}",
        ),
        (
            "rs_clock_dial",
            "pub fn advance_dial(dial: u32, delta: i32) -> u32 {\n"
            "    let raw = (dial as i32 + delta).rem_euclid(12);\n"
            "    raw as u32\n"
            "}\n"
            "pub fn check_parity(dial: u32) -> bool {\n"
            "    dial % 2 == 0\n"
            "}",
        ),
        (
            "rs_fold_scores",
            "pub fn fold_scores(scores: &[f64]) -> Result<f64, &'static str> {\n"
            "    if scores.is_empty() {\n"
            "        return Err(\"empty_scores\");\n"
            "    }\n"
            "    let mut total: f64 = 0.0;\n"
            "    for &s in scores {\n"
            "        if !s.is_finite() { return Err(\"non_finite\"); }\n"
            "        total += s;\n"
            "    }\n"
            "    Ok(total / (scores.len() as f64))\n"
            "}",
        ),
        (
            "rs_gate_verdict",
            "#[derive(Debug, Clone, Copy, PartialEq, Eq)]\n"
            "pub enum GateVerdict { Accept, Reject, Abstain }\n"
            "pub fn validate_gate(pass_rate: f64, drift: f64) -> GateVerdict {\n"
            "    if !pass_rate.is_finite() || !drift.is_finite() {\n"
            "        return GateVerdict::Abstain;\n"
            "    }\n"
            "    if pass_rate >= 0.85 && drift <= 0.005 {\n"
            "        GateVerdict::Accept\n"
            "    } else {\n"
            "        GateVerdict::Reject\n"
            "    }\n"
            "}",
        ),
        (
            "rs_clip_prob",
            "pub fn clip_prob(p: f32, p_min: f32) -> f32 {\n"
            "    if !p.is_finite() { return p_min; }\n"
            "    p.clamp(p_min, 1.0)\n"
            "}\n"
            "pub fn select_top_slot(weights: &[f32]) -> Option<usize> {\n"
            "    let mut best_idx: Option<usize> = None;\n"
            "    let mut best_val: f32 = f32::NEG_INFINITY;\n"
            "    for (i, &w) in weights.iter().enumerate() {\n"
            "        if w.is_finite() && w > best_val {\n"
            "            best_val = w;\n"
            "            best_idx = Some(i);\n"
            "        }\n"
            "    }\n"
            "    best_idx\n"
            "}",
        ),
        (
            "rs_round_bf16",
            "pub fn round_bf16_bits(val: f32) -> f32 {\n"
            "    let bits: u32 = val.to_bits();\n"
            "    let lsb: u32 = (bits >> 16) & 1;\n"
            "    let rounded: u32 = bits.wrapping_add(0x7FFF + lsb) & 0xFFFF_0000;\n"
            "    f32::from_bits(rounded)\n"
            "}",
        ),
    )

    python_snippets: tuple[tuple[str, str], ...] = (
        (
            "py_cosine_schedule",
            "import math\n\n"
            "def wsd_learning_rate(step: int, warmup: int, stable_end: int, total: int, lr_max: float) -> float:\n"
            "    if step < warmup:\n"
            "        return lr_max * float(step + 1) / float(max(1, warmup))\n"
            "    if step <= stable_end:\n"
            "        return lr_max\n"
            "    decay_steps = max(1, total - stable_end)\n"
            "    prog = min(1.0, float(step - stable_end) / float(decay_steps))\n"
            "    return lr_max * (1.0 - math.sqrt(prog))\n",
        ),
        (
            "py_kahan_sum",
            "def kahan_sum(values: list[float]) -> float:\n"
            "    total = 0.0\n"
            "    comp = 0.0\n"
            "    for x in values:\n"
            "        y = x - comp\n"
            "        nxt = total + y\n"
            "        comp = (nxt - total) - y\n"
            "        total = nxt\n"
            "    return total\n",
        ),
        (
            "py_top_k_indices",
            "def top_k_sorted(scores: list[float], k: int) -> list[int]:\n"
            "    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))\n"
            "    return order[: max(0, k)]\n",
        ),
        (
            "py_binary_search",
            "def lower_bound(xs: list[int], target: int) -> int:\n"
            "    lo, hi = 0, len(xs)\n"
            "    while lo < hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if xs[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid\n"
            "    return lo\n",
        ),
    )

    docs: list[dict[str, Any]] = []
    for tag, code in rust_snippets:
        rep = check_rust_snippet(code)
        if not (rep["ok"] and rep["rsi_safe"]):
            continue
        ok, _ = decontam.is_clean_text(code)
        if ok:
            docs.append(
                {
                    "domain": "code_rust",
                    "stream": "S2_code_rust_python",
                    "gene": f"local_s2:{tag}",
                    "text": code,
                    "language": "rust",
                    "license": "mit",
                }
            )
    for tag, code in python_snippets:
        ok, _ = decontam.is_clean_text(code)
        if ok:
            docs.append(
                {
                    "domain": "code_python",
                    "stream": "S2_code_rust_python",
                    "gene": f"local_s2:{tag}",
                    "text": code,
                    "language": "python",
                    "license": "mit",
                }
            )
    return docs


def _generate_local_s3_math_doc(
    rng: random.Random,
    sandbox: ToolSandbox,
    idx: int,
) -> dict[str, Any]:
    """Deterministically synthesizes exact STEM/math derivations verified via AST ``safe_calc``."""
    # Strictly avoid eval's v % 7 == 3 signature class!
    def _safe_int(lo: int, hi: int) -> int:
        v = rng.randint(lo, hi)
        return v + 1 if (v % 7 == 3) else v

    ent = TRAIN_CALC_ENTITIES[idx % len(TRAIN_CALC_ENTITIES)]
    kind = idx % 4
    if kind == 0:
        n_terms = _safe_int(6, 28)
        step_d = _safe_int(2, 9)
        first_a = _safe_int(4, 25)
        expr = f"n = {n_terms}; a = {first_a}; d = {step_d}; n * (2 * a + (n - 1) * d) // 2"
        res = sandbox.execute("calc", expr)
        ans = str(res.data["formatted"])
        text = (
            f"Arithmetic series derivation for {ent}: "
            f"Given first term a = {first_a}, common difference d = {step_d}, and n = {n_terms} terms, "
            f"the exact sum is S = n * (2a + (n - 1)d) / 2 = {ans}."
        )
        sig = ("v5_s3_arith", first_a, step_d, n_terms)
    elif kind == 1:
        x = _safe_int(18, 220)
        y = _safe_int(14, 190)
        expr = f"g = gcd({x}, {y}); l = lcm({x}, {y}); (g, l)"
        res = sandbox.execute("calc", expr)
        g, l = res.data["result"]
        text = (
            f"Number theory identity for {ent}: "
            f"For positive integers {x} and {y}, gcd({x}, {y}) = {g} and lcm({x}, {y}) = {l}, "
            f"satisfying gcd * lcm = {x * y}."
        )
        sig = ("v5_s3_gcd", x, y)
    elif kind == 2:
        p_m = _safe_int(40, 480)
        seq_l = rng.choice([512, 1024, 2048])
        expr = f"round((6 * {p_m} * 1000000) / 1000000000, 4)"
        res = sandbox.execute("calc", expr)
        gflops = str(res.data["formatted"])
        text = (
            f"Compute scaling budget for {ent}: "
            f"An active subnetwork of {p_m}M parameters at context length {seq_l} requires "
            f"approximately 6 * N_active = {gflops} GFLOPs per token for forward and backward passes."
        )
        sig = ("v5_s3_flops", p_m, seq_l)
    else:
        num = _safe_int(15, 310)
        den = _safe_int(20, 410)
        expr = f"frac({num}, {den})"
        res = sandbox.execute("calc", expr)
        exact = str(res.data["result"]["exact"])
        text = (
            f"Exact rational reduction for {ent}: "
            f"Reducing {num}/{den} by dividing numerator and denominator by their greatest common divisor "
            f"gives the irreducible fraction {exact}."
        )
        sig = ("v5_s3_frac", num, den)

    return {
        "domain": "math_science",
        "stream": "S3_math_science",
        "gene": f"local_s3:kind{kind}_{idx}",
        "text": text,
        "numeric_signature": sig,
        "license": "mit",
    }


# ---------------------------------------------------------------------------
# 6-Stream Dual-Mode Resumable Data Pipeline (`V5StreamingDataPipeline`)
# ---------------------------------------------------------------------------

@dataclass
class V5DataStreamConfig:
    mode: str = "local_offline"  # "local_offline" | "streaming_hf"
    stage: str = "stage1_pretrain"
    seed: int = DEFAULT_V5_STREAM_SEED
    seq_len: int = DEFAULT_V5_SEQ_LEN
    batch_size: int = 4
    eval_seed: int = DEFAULT_EVAL_SUITE_SEED
    stream_weights: dict[str, float] | None = None
    curated_dir: str | Path | None = None
    repo_root: str | Path = _REPO_ROOT
    offline_index_path: str | Path = DEFAULT_OFFLINE_INDEX_PATH
    trace_tier: str = "tier1"
    max_retries: int = 3
    retry_backoff_s: float = 0.25
    decontaminate_live: bool = True
    strict_streaming: bool = True
    # Compact local pool sizes (fast for M4 Pro / pytest; scaled up for long offline epochs)
    n_formal_per_level: int = 24
    n_rpr_belief_rev: int = 12
    n_contradictory_per_domain: int = 12
    n_hard_consistent_per_domain: int = 10
    n_tool_calc: int = 28
    n_tool_json: int = 16
    n_tool_research: int = 16
    n_tool_abstain: int = 18
    max_doc_knowledge: int = 48

    def normalized_weights(self) -> dict[str, float]:
        stage_key = canonicalize_stage_name(self.stage)
        raw = dict(self.stream_weights) if self.stream_weights is not None else dict(V5_STAGE_MIXTURES[stage_key])
        cleaned: dict[str, float] = {}
        for name in V5_STREAM_NAMES:
            w = float(raw.get(name, 0.0))
            if w < 0.0 or not math.isfinite(w):
                raise ValueError(f"Invalid weight {w!r} for stream {name!r}")
            cleaned[name] = w
        total = sum(cleaned.values())
        if total <= 0.0:
            raise ValueError("Sum of v5 stream weights must be strictly positive.")
        return {k: v / total for k, v in cleaned.items()}


class _HFResumableStreamAdapter:
    """Lazy, fault-tolerant Hugging Face ``streaming=True`` adapter with mirror fallback & cursor fast-forward.

    When ``strict_streaming=True`` (the default for ``streaming_hf`` on H100), exhausting all
    external HF mirrors raises an explicit loud ``RuntimeError`` instead of silently falling
    back to tiny local synthetic data.
    """

    def __init__(
        self,
        stream_name: str,
        mirrors: Sequence[dict[str, Any]],
        cursor: SingleStreamCursor,
        decontam: V5DecontaminationFilter,
        *,
        hf_loader: Callable[..., Any] | None = None,
        fallback_docs: Sequence[dict[str, Any]] = (),
        max_retries: int = 3,
        retry_backoff_s: float = 0.25,
        decontaminate_live: bool = True,
        strict_streaming: bool = True,
    ) -> None:
        self.stream_name = stream_name
        self.mirrors = list(mirrors)
        self.cursor = cursor
        self.decontam = decontam
        self.hf_loader = hf_loader
        self.fallback_docs = list(fallback_docs)
        self.max_retries = max(1, int(max_retries))
        self.retry_backoff_s = max(0.0, float(retry_backoff_s))
        self.decontaminate_live = bool(decontaminate_live)
        self.strict_streaming = bool(strict_streaming)
        self._iter: Iterator[dict[str, Any]] | None = None
        self._active_spec: dict[str, Any] | None = None
        self._using_local_fallback = False
        self._mirror_errors: list[str] = []

    @property
    def active_mirror_label(self) -> str:
        if self._using_local_fallback:
            return "local_offline_fallback"
        if not self._active_spec:
            return "unopened"
        p = str(self._active_spec.get("path", ""))
        sub = self._active_spec.get("name") or self._active_spec.get("data_dir")
        return f"{p} ({sub})" if sub else p

    def _load_datasets_fn(self) -> Callable[..., Any]:
        if self.hf_loader is not None:
            return self.hf_loader
        ds_mod = importlib.import_module("datasets")
        return getattr(ds_mod, "load_dataset")

    def _open_stream(self, skip_docs: int) -> None:
        loader = self._load_datasets_fn()
        start_mirror = max(0, int(self.cursor.mirror_index))
        for m_idx in range(start_mirror, len(self.mirrors)):
            spec = self.mirrors[m_idx]
            kwargs: dict[str, Any] = {
                "split": spec.get("split", "train"),
                "streaming": True,
            }
            if spec.get("name"):
                kwargs["name"] = spec["name"]
            if spec.get("data_dir"):
                kwargs["data_dir"] = spec["data_dir"]

            last_exc: Exception | None = None
            for attempt in range(self.max_retries):
                try:
                    ds = loader(spec["path"], **kwargs)
                    if skip_docs > 0 and hasattr(ds, "skip"):
                        ds = ds.skip(skip_docs)
                        it = iter(ds)
                    else:
                        it = iter(ds)
                        for _ in range(skip_docs):
                            next(it)
                    self.cursor.mirror_index = m_idx
                    self._active_spec = spec
                    self._iter = it
                    self._using_local_fallback = False
                    return
                except Exception as exc:
                    last_exc = exc
                    if attempt + 1 < self.max_retries and self.retry_backoff_s > 0.0:
                        time.sleep(self.retry_backoff_s * (2**attempt))
                    continue

            label = str(spec.get("path", ""))
            if spec.get("name"):
                label += f"[{spec['name']}]"
            elif spec.get("data_dir"):
                label += f"[{spec['data_dir']}]"
            self._mirror_errors.append(
                f"{label}: {type(last_exc).__name__ if last_exc else 'Error'}: {str(last_exc)[:180]}"
            )

        # All external mirrors exhausted!
        self.cursor.mirror_index = len(self.mirrors)
        self._iter = None
        self._active_spec = None
        if self.strict_streaming:
            err_summary = "; ".join(self._mirror_errors[-4:]) or "no mirrors configured"
            raise RuntimeError(
                f"STRICT STREAMING GUARD: All Hugging Face mirrors failed for stream "
                f"'{self.stream_name}' ({len(self.mirrors)} mirrors tried). Refusing to silently "
                f"fall back to local synthetic data on GPU! Pass strict_streaming=False only for "
                f"offline tests. Errors: {err_summary}"
            )
        self._using_local_fallback = True

    @staticmethod
    def _extract_row_text(raw_row: Mapping[str, Any], spec: Mapping[str, Any]) -> str:
        concat_fields = spec.get("concat_fields")
        if concat_fields:
            vals = {str(k): str(raw_row.get(k, "") or "").strip() for k in concat_fields}
            if all(vals.values()):
                tmpl = str(spec.get("concat_template", "") or "")
                text = tmpl.format(**vals) if tmpl else "\n\n".join(vals.values())
            else:
                text = ""
        else:
            text_field = str(spec.get("text_field", "text"))
            text = str(raw_row.get(text_field, "") or "").strip()
        if text and bool(spec.get("strip_repo_headers", False)):
            text = _strip_repo_header_tags(text).strip()
        return text

    def next_record(self, rng: random.Random) -> dict[str, Any]:
        if self._iter is None and not self._using_local_fallback:
            self._open_stream(skip_docs=self.cursor.doc_index)

        while not self._using_local_fallback and self._iter is not None:
            try:
                raw_row = next(self._iter)
            except StopIteration:
                # If mirror was completely empty (0 docs seen), advance to next mirror instead of looping!
                if self.cursor.doc_index == 0:
                    self._mirror_errors.append(f"{self.active_mirror_label}: empty stream (0 rows)")
                    self.cursor.mirror_index += 1
                    self._open_stream(skip_docs=0)
                    continue
                # Reached end of mirror stream -> advance epoch & reopen from doc 0
                self.cursor.epoch += 1
                self.cursor.doc_index = 0
                self.cursor.shard_idx += 1
                self._open_stream(skip_docs=0)
                continue
            except Exception as exc:
                # Transient mid-stream failure -> advance to next mirror preserving doc_index=0
                self._mirror_errors.append(
                    f"{self.active_mirror_label}: {type(exc).__name__}: {str(exc)[:180]}"
                )
                self.cursor.mirror_index += 1
                self.cursor.doc_index = 0
                self._open_stream(skip_docs=0)
                continue

            self.cursor.doc_index += 1
            spec = self._active_spec or {}
            text = self._extract_row_text(raw_row, spec)
            min_chars = int(spec.get("min_chars", 32))
            if len(text) < min_chars:
                self.cursor.docs_filtered += 1
                continue

            # Permissive license check
            lic_field = spec.get("license_field")
            if lic_field is not None:
                lic_val = raw_row.get(lic_field)
                if not is_permissive_license(lic_val, allow_missing=False):
                    self.cursor.docs_filtered += 1
                    continue
            elif "license" in raw_row and not is_permissive_license(raw_row.get("license"), allow_missing=True):
                self.cursor.docs_filtered += 1
                continue

            # Quality score threshold (e.g., FineWeb-Edu int_score >= 3, FineMath >= 4)
            score_field = spec.get("min_score_field")
            if score_field and score_field in raw_row and raw_row[score_field] is not None:
                try:
                    if float(raw_row[score_field]) < float(spec.get("min_score", 0.0)):
                        self.cursor.docs_filtered += 1
                        continue
                except (TypeError, ValueError):
                    pass

            # Live decontamination guard (8-gram + holdout IDs + eval entities)
            if self.decontaminate_live:
                ok, _ = self.decontam.is_clean_text(text)
                if not ok:
                    self.cursor.docs_filtered += 1
                    continue

            rec: dict[str, Any] = {
                "domain": self.stream_name,
                "stream": self.stream_name,
                "gene": f"hf:{spec.get('path', 'stream')}:e{self.cursor.epoch}:d{self.cursor.doc_index}",
                "text": text,
                "mirror": self.active_mirror_label,
                "license": str(raw_row.get(lic_field, spec.get("default_license", "permissive")))
                if lic_field
                else str(spec.get("default_license", "permissive")),
            }
            if spec.get("language"):
                rec["language"] = str(spec["language"])
            return rec

        # Deterministic local fallback (ONLY reachable when strict_streaming=False!)
        if self.strict_streaming:
            raise RuntimeError(
                f"STRICT STREAMING GUARD: Stream '{self.stream_name}' unexpectedly reached local fallback."
            )
        if not self.fallback_docs:
            return {
                "domain": self.stream_name,
                "stream": self.stream_name,
                "gene": f"fallback_empty:{self.cursor.doc_index}",
                "text": "Deterministic reasoning requires strict separation of training and evaluation splits.",
            }
        idx = self.cursor.doc_index % len(self.fallback_docs)
        if self.cursor.doc_index > 0 and idx == 0:
            self.cursor.epoch += 1
        self.cursor.doc_index += 1
        rec = dict(self.fallback_docs[idx])
        # Consume one deterministic rng draw so fallback stays cursor-synchronized
        _ = rng.random()
        return rec


class _HFLanguageMixStreamAdapter:
    """Deterministic multi-language HF streaming mixer (e.g., 60% Rust + 40% Python for S2).

    Maintains an independent ``_HFResumableStreamAdapter`` per language channel backed by exact
    sub-cursors persisted inside the parent ``SingleStreamCursor.sub_cursors``, so BOTH Rust and
    Python stream concurrently from Step 0 with bit-exact cursor resumption and strict fallback guard.
    """

    def __init__(
        self,
        stream_name: str,
        mirrors: Sequence[dict[str, Any]],
        cursor: SingleStreamCursor,
        decontam: V5DecontaminationFilter,
        *,
        language_weights: Mapping[str, float] | None = None,
        hf_loader: Callable[..., Any] | None = None,
        fallback_docs: Sequence[dict[str, Any]] = (),
        max_retries: int = 3,
        retry_backoff_s: float = 0.25,
        decontaminate_live: bool = True,
        strict_streaming: bool = True,
    ) -> None:
        self.stream_name = stream_name
        self.cursor = cursor
        self.strict_streaming = bool(strict_streaming)

        grouped: dict[str, list[dict[str, Any]]] = {}
        for spec in mirrors:
            lang = str(spec.get("language", "default")).strip().lower()
            grouped.setdefault(lang, []).append(spec)
        self._langs: tuple[str, ...] = tuple(grouped.keys())

        raw_w = dict(language_weights or V5_CODE_LANGUAGE_WEIGHTS)
        weights = [max(0.0, float(raw_w.get(lang, 1.0 / max(1, len(self._langs))))) for lang in self._langs]
        w_sum = sum(weights) or 1.0
        self._weights: tuple[float, ...] = tuple(w / w_sum for w in weights)

        self._sub_cursors: dict[str, SingleStreamCursor] = {}
        self._adapters: dict[str, _HFResumableStreamAdapter] = {}
        for lang in self._langs:
            saved_sub = cursor.sub_cursors.get(lang)
            if isinstance(saved_sub, Mapping) and saved_sub.get("stream_name"):
                sub_cur = SingleStreamCursor.from_dict(saved_sub)
            else:
                sub_cur = SingleStreamCursor(stream_name=f"{stream_name}:{lang}")
            self._sub_cursors[lang] = sub_cur
            lang_fb = [d for d in fallback_docs if str(d.get("language", "")).lower() == lang] or list(fallback_docs)
            self._adapters[lang] = _HFResumableStreamAdapter(
                stream_name=f"{stream_name}:{lang}",
                mirrors=grouped[lang],
                cursor=sub_cur,
                decontam=decontam,
                hf_loader=hf_loader,
                fallback_docs=lang_fb,
                max_retries=max_retries,
                retry_backoff_s=retry_backoff_s,
                decontaminate_live=decontaminate_live,
                strict_streaming=strict_streaming,
            )
        self._sync_parent_cursor()

    def _sync_parent_cursor(self) -> None:
        self.cursor.sub_cursors = {
            lang: self._sub_cursors[lang].to_dict() for lang in self._langs
        }
        self.cursor.doc_index = sum(c.doc_index for c in self._sub_cursors.values())
        self.cursor.docs_filtered = sum(c.docs_filtered for c in self._sub_cursors.values())
        self.cursor.epoch = sum(c.epoch for c in self._sub_cursors.values())
        self.cursor.mirror_index = self._sub_cursors[self._langs[0]].mirror_index if self._langs else 0

    def next_record_for_language(self, lang: str, rng: random.Random) -> dict[str, Any]:
        rec = self._adapters[lang].next_record(rng)
        rec["domain"] = self.stream_name
        rec["stream"] = self.stream_name
        rec["language"] = lang
        self._sync_parent_cursor()
        return rec

    def next_record(self, rng: random.Random) -> dict[str, Any]:
        r = rng.random()
        acc = 0.0
        chosen = self._langs[-1]
        for lang, w in zip(self._langs, self._weights):
            acc += w
            if r <= acc:
                chosen = lang
                break
        return self.next_record_for_language(chosen, rng)


class V5StreamingDataPipeline:
    """Dual-mode (``streaming_hf`` + ``local_offline``) 6-stream WSD resumable dataset pipeline."""

    def __init__(
        self,
        tokenizer: Any,
        config: V5DataStreamConfig | None = None,
        *,
        hf_loader: Callable[..., Any] | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.config = config if config is not None else V5DataStreamConfig()
        if self.config.mode not in ("local_offline", "streaming_hf"):
            raise ValueError(
                f"Invalid mode {self.config.mode!r}; expected 'local_offline' or 'streaming_hf'"
            )
        self.stage = canonicalize_stage_name(self.config.stage)
        self.seq_len = max(8, int(self.config.seq_len))
        self.batch_size = max(1, int(self.config.batch_size))
        self.stream_weights = self.config.normalized_weights()
        self._hf_loader = hf_loader

        self.decontam = V5DecontaminationFilter(
            repo_root=self.config.repo_root,
            offline_index_path=self.config.offline_index_path,
            eval_seed=self.config.eval_seed,
        )
        self._sandbox = ToolSandbox(repo_root=self.config.repo_root)

        # Build strictly zero-leakage local pools for all 6 streams (also serves as fallback for HF!)
        self._local_pools: dict[str, list[dict[str, Any]]] = self._build_local_pools()

        # Initialize deterministic master RNG & per-stream RNGs + cursors
        self._master_rng = random.Random(int(self.config.seed))
        self._stream_rngs: dict[str, random.Random] = {}
        self._cursors: dict[str, SingleStreamCursor] = {}
        for idx, sname in enumerate(V5_STREAM_NAMES):
            srng = random.Random(int(self.config.seed) + 1009 * (idx + 1))
            self._stream_rngs[sname] = srng
            self._cursors[sname] = SingleStreamCursor(
                stream_name=sname,
                epoch=0,
                doc_index=0,
                shard_idx=0,
                tokens_yielded=0,
                docs_filtered=0,
                mirror_index=0,
                rng_state=serialize_rng_state(srng),
            )

        self._hf_adapters: dict[str, _HFResumableStreamAdapter | _HFLanguageMixStreamAdapter] = {}
        if self.config.mode == "streaming_hf":
            self._init_hf_adapters()

        # Zero-truncation sequence packing buffers (persisted verbatim in StreamCursorState!)
        self._buf_ids: list[int] = []
        self._buf_mask: list[float] = []
        self._buf_doc_ids: list[int] = []
        self._buf_stream_ids: list[int] = []

        self._global_step: int = 0
        self._total_tokens_yielded: int = 0
        self._total_batches_yielded: int = 0
        self._next_doc_uid: int = 1

    def _init_hf_adapters(self) -> None:
        self._hf_adapters = {}
        for sname, mirrors in HF_STREAM_MIRRORS.items():
            langs = {str(m.get("language", "")).strip().lower() for m in mirrors if m.get("language")}
            if len(langs) >= 2:
                self._hf_adapters[sname] = _HFLanguageMixStreamAdapter(
                    stream_name=sname,
                    mirrors=mirrors,
                    cursor=self._cursors[sname],
                    decontam=self.decontam,
                    language_weights=V5_CODE_LANGUAGE_WEIGHTS,
                    hf_loader=self._hf_loader,
                    fallback_docs=self._local_pools.get(sname, ()),
                    max_retries=self.config.max_retries,
                    retry_backoff_s=self.config.retry_backoff_s,
                    decontaminate_live=self.config.decontaminate_live,
                    strict_streaming=self.config.strict_streaming,
                )
            else:
                self._hf_adapters[sname] = _HFResumableStreamAdapter(
                    stream_name=sname,
                    mirrors=mirrors,
                    cursor=self._cursors[sname],
                    decontam=self.decontam,
                    hf_loader=self._hf_loader,
                    fallback_docs=self._local_pools.get(sname, ()),
                    max_retries=self.config.max_retries,
                    retry_backoff_s=self.config.retry_backoff_s,
                    decontaminate_live=self.config.decontaminate_live,
                    strict_streaming=self.config.strict_streaming,
                )

    def preview_live_streams(
        self,
        n_per_stream: int = 2,
        *,
        max_excerpt_chars: int = 220,
        verbose: bool = True,
    ) -> dict[str, Any]:
        """Samples real English, Rust, Python, and Math excerpts WITHOUT mutating training cursors!"""
        return preview_live_streams(
            n_per_stream=n_per_stream,
            tokenizer=self.tokenizer,
            hf_loader=self._hf_loader,
            strict_streaming=self.config.strict_streaming if self.config.mode == "streaming_hf" else False,
            decontam=self.decontam,
            max_excerpt_chars=max_excerpt_chars,
            verbose=verbose,
        )

    def _build_local_pools(self) -> dict[str, list[dict[str, Any]]]:
        cfg = self.config
        v4_bundle = build_v4_training_corpus(
            seed=int(cfg.seed) + 11,
            eval_seed=int(cfg.eval_seed),
            n_formal_per_level=cfg.n_formal_per_level,
            n_rpr_belief_rev=cfg.n_rpr_belief_rev,
            n_contradictory_per_domain=cfg.n_contradictory_per_domain,
            n_hard_consistent_per_domain=cfg.n_hard_consistent_per_domain,
            n_tool_calc=cfg.n_tool_calc,
            n_tool_json=cfg.n_tool_json,
            n_tool_research=cfg.n_tool_research,
            n_tool_abstain=cfg.n_tool_abstain,
            max_doc_knowledge=cfg.max_doc_knowledge,
            curated_dir=cfg.curated_dir,
            repo_root=cfg.repo_root,
            offline_index_path=cfg.offline_index_path,
            trace_tier=cfg.trace_tier,
        )
        rust_train = build_rust_rsi_training_corpus(seed=int(cfg.seed) + 23)

        s1_pool = _build_local_s1_english_stem_pool(
            repo_root=cfg.repo_root, decontam=self.decontam
        )
        s2_pool = _build_local_s2_code_rust_python_pool(decontam=self.decontam)

        s3_rng = random.Random(int(cfg.seed) + 37)
        s3_pool: list[dict[str, Any]] = []
        for idx in range(48):
            rec = _generate_local_s3_math_doc(s3_rng, self._sandbox, idx)
            ok, _ = self.decontam.is_clean_record(rec)
            if ok:
                s3_pool.append(rec)

        s4_raw = list(v4_bundle.formal_train) + list(v4_bundle.abstention_train)
        s4_pool: list[dict[str, Any]] = []
        for rec in s4_raw:
            rc = dict(rec)
            rc["stream"] = "S4_formal_wreath_abstain"
            # Formal py:/story:/induce: skip 8-gram check (checked by exact/norm/OOD-class)
            is_formal = str(rc.get("prompt", "")).lower().startswith(("py:", "story:", "induce:", "revise:"))
            ok, _ = self.decontam.is_clean_record(rc, check_8grams=(not is_formal))
            if ok:
                s4_pool.append(rc)

        s5_raw = list(v4_bundle.ai_knowledge_train) + [
            r for r in rust_train if r.get("domain") in ("rust_basics", "rust_for_rsi")
        ]
        s5_pool: list[dict[str, Any]] = []
        for rec in s5_raw:
            rc = dict(rec)
            rc["stream"] = "S5_ai_rsi_rust_domain"
            ok, _ = self.decontam.is_clean_record(rc)
            if ok:
                s5_pool.append(rc)

        s6_raw = (
            list(v4_bundle.tool_calc_json_train)
            + list(v4_bundle.tool_research_train)
            + list(v4_bundle.tool_abstain_train)
            + list(v4_bundle.curated_train)
            + [r for r in rust_train if r.get("domain") in ("rust_tool_repair", "rust_tool_abstain")]
        )
        s6_pool: list[dict[str, Any]] = []
        for rec in s6_raw:
            rc = dict(rec)
            rc["stream"] = "S6_tool_research_trajectories"
            ok, _ = self.decontam.is_clean_record(rc)
            if ok:
                s6_pool.append(rc)

        return {
            "S1_english_stem": s1_pool,
            "S2_code_rust_python": s2_pool,
            "S3_math_science": s3_pool,
            "S4_formal_wreath_abstain": s4_pool,
            "S5_ai_rsi_rust_domain": s5_pool,
            "S6_tool_research_trajectories": s6_pool,
        }

    def all_local_pool_records(self) -> list[dict[str, Any]]:
        """Returns all records currently in the 6 local offline pools for zero-leakage auditing."""
        out: list[dict[str, Any]] = []
        for sname in V5_STREAM_NAMES:
            out.extend(self._local_pools.get(sname, []))
        return out

    def _select_next_stream(self) -> str:
        r = self._master_rng.random()
        acc = 0.0
        chosen = V5_STREAM_NAMES[-1]
        for sname in V5_STREAM_NAMES:
            acc += self.stream_weights[sname]
            if r <= acc:
                chosen = sname
                break
        return chosen

    def _next_record_from_stream(self, stream_name: str) -> dict[str, Any]:
        cur = self._cursors[stream_name]
        srng = self._stream_rngs[stream_name]

        if self.config.mode == "streaming_hf" and stream_name in self._hf_adapters:
            rec = self._hf_adapters[stream_name].next_record(srng)
            cur.rng_state = serialize_rng_state(srng)
            return rec

        pool = self._local_pools[stream_name]
        if not pool:
            # Generate deterministic fallback on-the-fly for S4 if pool ever empty
            rec = generate_id_training_item(
                srng,
                level=1,
                trace_tier=self.config.trace_tier,
                banned_prompts=self.decontam.banned_prompts,
                seed=OOD_PARTITION_SEED,
            )
            cur.doc_index += 1
            cur.rng_state = serialize_rng_state(srng)
            return rec

        n = len(pool)
        # Deterministic per-epoch permutation keyed by (seed, stream_id, epoch)
        idx_in_epoch = cur.doc_index % n
        if cur.doc_index > 0 and idx_in_epoch == 0:
            cur.epoch += 1
        perm_rng = random.Random(
            int(self.config.seed)
            + 7919 * (V5_STREAM_TO_ID[stream_name] + 1)
            + 104729 * cur.epoch
        )
        order = list(range(n))
        perm_rng.shuffle(order)

        # For S3/S4 we can synthesize fresh deterministic variations on higher epochs (epoch >= 1)
        if stream_name == "S3_math_science" and cur.epoch >= 1:
            rec = _generate_local_s3_math_doc(srng, self._sandbox, cur.doc_index)
            ok, _ = self.decontam.is_clean_record(rec)
            if not ok:
                rec = dict(pool[order[idx_in_epoch]])
        elif stream_name == "S4_formal_wreath_abstain" and cur.epoch >= 1 and (cur.doc_index % 2 == 0):
            lv = (cur.doc_index % 3) + 1
            rec = generate_id_training_item(
                srng,
                level=lv,
                trace_tier=self.config.trace_tier,
                banned_prompts=self.decontam.banned_prompts,
                seed=OOD_PARTITION_SEED,
            )
            rec["stream"] = stream_name
        else:
            rec = dict(pool[order[idx_in_epoch]])
            # Keep srng deterministically synchronized
            _ = srng.random()

        cur.doc_index += 1
        cur.rng_state = serialize_rng_state(srng)
        return rec

    def _fill_packing_buffer(self, min_tokens: int) -> None:
        while len(self._buf_ids) < min_tokens:
            sname = self._select_next_stream()
            sid = V5_STREAM_TO_ID[sname]
            rec = self._next_record_from_stream(sname)
            doc_ids_toks, doc_mask = encode_v5_record_with_loss_mask(
                rec,
                self.tokenizer,
                add_bos=True,
                add_eos=True,
            )
            if len(doc_ids_toks) < 2:
                continue
            doc_uid = self._next_doc_uid
            self._next_doc_uid += 1
            self._buf_ids.extend(doc_ids_toks)
            self._buf_mask.extend(doc_mask)
            self._buf_doc_ids.extend([doc_uid] * len(doc_ids_toks))
            self._buf_stream_ids.extend([sid] * len(doc_ids_toks))
            self._cursors[sname].tokens_yielded += len(doc_ids_toks)

    def next_batch(self, batch_size: int | None = None) -> dict[str, Any]:
        """Yields one packed, zero-truncation batch with Search-R1 ``<obs>`` loss masking.

        Returns a dict containing:
          - ``input_ids``      : ``LongTensor [B, L]``
          - ``target_ids``     : ``LongTensor [B, L]`` (exact next-token targets; also aliased as ``labels``)
          - ``labels``         : ``LongTensor [B, L]`` (alias for ``target_ids``)
          - ``loss_mask``      : ``FloatTensor [B, L]`` aligned with ``target_ids`` (``0.0`` on
                                 prompts / ``<obs>...</obs>`` / ``PAD`` / cross-doc starts; ``1.0``
                                 on all ``<think>``/``</think>``/``<tool>``/``</tool>``/``<ans>``/``</ans>``/``EOS``)
          - ``attention_mask`` : ``LongTensor [B, L]`` (``1`` on non-PAD, ``0`` on PAD)
          - ``doc_ids``        : ``LongTensor [B, L]`` (per-token document UIDs for boundary tracking)
          - ``stream_ids``     : ``LongTensor [B, L]`` (per-target-token stream ID in ``0..5``)
          - ``stream_token_counts`` : ``dict[str, int]``
          - ``global_step``    : ``int``
        """
        bsz = self.batch_size if batch_size is None else max(1, int(batch_size))
        L = self.seq_len
        pad_id = int(getattr(self.tokenizer, "pad_token_id", PAD_TOKEN_ID))

        in_rows: list[list[int]] = []
        tgt_rows: list[list[int]] = []
        mask_rows: list[list[float]] = []
        doc_rows: list[list[int]] = []
        stream_rows: list[list[int]] = []
        stream_counts: dict[str, int] = {name: 0 for name in V5_STREAM_NAMES}

        for _ in range(bsz):
            # Need L + 1 tokens to form length-L (input, target) with zero dropped transitions!
            self._fill_packing_buffer(L + 1)
            win_ids = self._buf_ids[: L + 1]
            win_mask = self._buf_mask[: L + 1]
            win_doc = self._buf_doc_ids[: L + 1]
            win_stream = self._buf_stream_ids[: L + 1]

            # Pop exactly L tokens so win_ids[L] becomes the exact starting context of the next window
            # (zero skipped tokens, zero duplicated target tokens!).
            del self._buf_ids[:L]
            del self._buf_mask[:L]
            del self._buf_doc_ids[:L]
            del self._buf_stream_ids[:L]

            inp = win_ids[:-1]
            tgt = win_ids[1:]
            lmask = list(win_mask[1:])
            # Double-enforce zero cross-document boundary prediction loss when a new doc starts
            for pos in range(L):
                if win_doc[pos + 1] != win_doc[pos] or tgt[pos] == pad_id or inp[pos] == pad_id:
                    lmask[pos] = 0.0

            in_rows.append(inp)
            tgt_rows.append(tgt)
            mask_rows.append(lmask)
            doc_rows.append(win_doc[:-1])
            s_row = win_stream[1:]
            stream_rows.append(s_row)
            for sid in s_row:
                stream_counts[V5_STREAM_NAMES[sid]] += 1

        self._global_step += 1
        self._total_batches_yielded += 1
        self._total_tokens_yielded += bsz * L

        input_t = torch.tensor(in_rows, dtype=torch.long)
        target_t = torch.tensor(tgt_rows, dtype=torch.long)
        loss_mask_t = torch.tensor(mask_rows, dtype=torch.float32)
        attn_mask_t = (input_t != pad_id).long()
        doc_ids_t = torch.tensor(doc_rows, dtype=torch.long)
        stream_ids_t = torch.tensor(stream_rows, dtype=torch.long)

        return {
            "input_ids": input_t,
            "target_ids": target_t,
            "labels": target_t,
            "loss_mask": loss_mask_t,
            "attention_mask": attn_mask_t,
            "doc_ids": doc_ids_t,
            "stream_ids": stream_ids_t,
            "stream_token_counts": stream_counts,
            "global_step": int(self._global_step),
            "total_tokens_yielded": int(self._total_tokens_yielded),
        }

    def get_cursor_state(self) -> StreamCursorState:
        """Captures an exact, privacy-clean snapshot of all cursors, RNGs, and packing buffers."""
        streams_snap: dict[str, SingleStreamCursor] = {}
        for sname in V5_STREAM_NAMES:
            c = self._cursors[sname]
            c.rng_state = serialize_rng_state(self._stream_rngs[sname])
            streams_snap[sname] = SingleStreamCursor.from_dict(c.to_dict())
        return StreamCursorState(
            schema_version="philosopher_v5_cursor_1",
            mode=self.config.mode,
            stage=self.stage,
            seed=int(self.config.seed),
            seq_len=int(self.seq_len),
            global_step=int(self._global_step),
            total_tokens_yielded=int(self._total_tokens_yielded),
            total_batches_yielded=int(self._total_batches_yielded),
            next_doc_uid=int(self._next_doc_uid),
            master_rng_state=serialize_rng_state(self._master_rng),
            streams=streams_snap,
            stream_weights=dict(self.stream_weights),
            packing_buffer_ids=list(self._buf_ids),
            packing_buffer_mask=list(self._buf_mask),
            packing_buffer_doc_ids=list(self._buf_doc_ids),
            packing_buffer_stream_ids=list(self._buf_stream_ids),
        )

    def save_cursor(self, path: str | Path) -> Path:
        """Saves exact cursor state atomically as privacy-audited JSON."""
        return self.get_cursor_state().save_json(path)

    def restore_cursor_state(self, state: StreamCursorState) -> None:
        """Restores exact per-stream cursors, RNG states, and packing buffers for bit-exact resumption."""
        if state.seq_len != self.seq_len:
            raise ValueError(
                f"Cursor seq_len={state.seq_len} does not match pipeline seq_len={self.seq_len}"
            )
        if state.master_rng_state:
            self._master_rng.setstate(deserialize_rng_state(state.master_rng_state))

        self._global_step = int(state.global_step)
        self._total_tokens_yielded = int(state.total_tokens_yielded)
        self._total_batches_yielded = int(state.total_batches_yielded)
        self._next_doc_uid = int(state.next_doc_uid)
        if state.stream_weights:
            self.stream_weights = {
                k: float(state.stream_weights.get(k, self.stream_weights[k]))
                for k in V5_STREAM_NAMES
            }

        for sname in V5_STREAM_NAMES:
            if sname in state.streams:
                restored = SingleStreamCursor.from_dict(state.streams[sname].to_dict())
                self._cursors[sname] = restored
                if restored.rng_state:
                    self._stream_rngs[sname].setstate(deserialize_rng_state(restored.rng_state))

        self._buf_ids = [int(x) for x in state.packing_buffer_ids]
        self._buf_mask = [float(x) for x in state.packing_buffer_mask]
        self._buf_doc_ids = [int(x) for x in state.packing_buffer_doc_ids]
        self._buf_stream_ids = [int(x) for x in state.packing_buffer_stream_ids]

        # Re-bind HF adapters to restored cursors so they skip directly to exact doc_index on next read
        if self.config.mode == "streaming_hf":
            self._init_hf_adapters()

    def load_cursor(self, path: str | Path) -> StreamCursorState:
        """Loads cursor JSON from ``path`` and restores pipeline state bit-identically."""
        state = StreamCursorState.load_json(path)
        self.restore_cursor_state(state)
        return state

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return self

    def __next__(self) -> dict[str, Any]:
        return self.next_batch()


def pack_documents_zero_truncation(
    records: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    seq_len: int = DEFAULT_V5_SEQ_LEN,
    pad_final: bool = True,
) -> list[dict[str, Any]]:
    """Utility packing an explicit list of records into zero-truncation fixed-length windows.

    Every single token of every document (even documents longer than ``seq_len``) is
    preserved across consecutive windows with exact ``EOS`` boundaries and exact Search-R1
    ``<obs>...</obs>`` masking.
    """
    L = max(4, int(seq_len))
    pad_id = int(getattr(tokenizer, "pad_token_id", PAD_TOKEN_ID))
    buf_ids: list[int] = []
    buf_mask: list[float] = []
    buf_doc: list[int] = []

    for doc_uid, rec in enumerate(records, start=1):
        d_ids, d_mask = encode_v5_record_with_loss_mask(rec, tokenizer, add_bos=True, add_eos=True)
        buf_ids.extend(d_ids)
        buf_mask.extend(d_mask)
        buf_doc.extend([doc_uid] * len(d_ids))

    windows: list[dict[str, Any]] = []
    pos = 0
    total = len(buf_ids)
    while pos + L + 1 <= total:
        win_ids = buf_ids[pos : pos + L + 1]
        win_mask = buf_mask[pos : pos + L + 1]
        win_doc = buf_doc[pos : pos + L + 1]
        inp = win_ids[:-1]
        tgt = win_ids[1:]
        lmask = list(win_mask[1:])
        for i in range(L):
            if win_doc[i + 1] != win_doc[i] or tgt[i] == pad_id or inp[i] == pad_id:
                lmask[i] = 0.0
        windows.append(
            {
                "input_ids": inp,
                "target_ids": tgt,
                "loss_mask": lmask,
                "doc_ids": win_doc[:-1],
                "unshifted_ids": win_ids,
                "unshifted_mask": win_mask,
            }
        )
        pos += L

    # Flush remainder without dropping any tokens when pad_final=True
    if pad_final and pos + 1 < total:
        rem_ids = buf_ids[pos:]
        rem_mask = buf_mask[pos:]
        rem_doc = buf_doc[pos:]
        n_valid = len(rem_ids) - 1
        pad_n = (L + 1) - len(rem_ids)
        win_ids = rem_ids + [pad_id] * pad_n
        win_mask = rem_mask + [0.0] * pad_n
        win_doc = rem_doc + [0] * pad_n
        inp = win_ids[:-1]
        tgt = win_ids[1:]
        lmask = list(win_mask[1:])
        for i in range(L):
            if i >= n_valid or win_doc[i + 1] != win_doc[i] or tgt[i] == pad_id or inp[i] == pad_id:
                lmask[i] = 0.0
        windows.append(
            {
                "input_ids": inp,
                "target_ids": tgt,
                "loss_mask": lmask,
                "doc_ids": win_doc[:-1],
                "unshifted_ids": win_ids,
                "unshifted_mask": win_mask,
            }
        )

    return windows


def preview_live_streams(
    n_per_stream: int = 2,
    *,
    tokenizer: Any | None = None,
    hf_loader: Callable[..., Any] | None = None,
    strict_streaming: bool = True,
    decontam: V5DecontaminationFilter | None = None,
    max_excerpt_chars: int = 220,
    verbose: bool = True,
) -> dict[str, Any]:
    """Fetches & prints real sampled English, Rust, Python, and Math documents before Step 0!

    Verifies live Hugging Face mirrors for ``S1_english_stem``, ``S2_code_rust_python`` (BOTH
    Rust and Python channels explicitly!), and ``S3_math_science`` WITHOUT advancing any
    training pipeline cursor, reporting per-channel active mirror ID, char/token statistics,
    and sanitized excerpts.
    """
    n_docs = max(1, int(n_per_stream))
    filt = decontam if decontam is not None else V5DecontaminationFilter(repo_root=_REPO_ROOT)
    rng = random.Random(DEFAULT_V5_STREAM_SEED)

    channel_specs: list[tuple[str, Sequence[dict[str, Any]]]] = [
        ("S1_english_stem", HF_STREAM_MIRRORS["S1_english_stem"]),
        (
            "S2_code_rust",
            tuple(m for m in HF_STREAM_MIRRORS["S2_code_rust_python"] if m.get("language") == "rust"),
        ),
        (
            "S2_code_python",
            tuple(m for m in HF_STREAM_MIRRORS["S2_code_rust_python"] if m.get("language") == "python"),
        ),
        ("S3_math_science", HF_STREAM_MIRRORS["S3_math_science"]),
    ]

    report_channels: dict[str, dict[str, Any]] = {}
    all_live_ok = True

    if verbose:
        print("=" * 78)
        print("PHILOSOPHER v5.0 — LIVE HUGGING FACE STREAM DATA-QUALITY PREVIEW")
        print("=" * 78)

    for cname, mirrors in channel_specs:
        cur = SingleStreamCursor(stream_name=cname)
        adapter = _HFResumableStreamAdapter(
            stream_name=cname,
            mirrors=mirrors,
            cursor=cur,
            decontam=filt,
            hf_loader=hf_loader,
            fallback_docs=(),
            max_retries=2,
            retry_backoff_s=0.1,
            decontaminate_live=True,
            strict_streaming=strict_streaming,
        )
        samples: list[dict[str, Any]] = []
        char_lens: list[int] = []
        tok_lens: list[int] = []
        for _ in range(n_docs):
            rec = adapter.next_record(rng)
            txt = str(rec.get("text", "") or "")
            n_ch = len(txt)
            if tokenizer is not None:
                n_tok = len(tokenizer.encode(_sanitize_special_tags(txt), add_bos=False, add_eos=False))
            else:
                n_tok = max(1, int(round(n_ch / 4.0)))
            char_lens.append(n_ch)
            tok_lens.append(n_tok)
            one_line = re.sub(r"\s+", " ", txt).strip()[: max(40, int(max_excerpt_chars))]
            samples.append(
                {
                    "chars": int(n_ch),
                    "tokens": int(n_tok),
                    "license": str(rec.get("license", "permissive")),
                    "mirror": str(rec.get("mirror", adapter.active_mirror_label)),
                    "excerpt": one_line,
                }
            )

        using_fb = bool(adapter._using_local_fallback)
        if using_fb:
            all_live_ok = False
        avg_chars = float(sum(char_lens)) / float(max(1, len(char_lens)))
        avg_tokens = float(sum(tok_lens)) / float(max(1, len(tok_lens)))
        ch_per_tok = avg_chars / max(1.0, avg_tokens)
        ch_info = {
            "channel": cname,
            "active_mirror": adapter.active_mirror_label,
            "live_hf": not using_fb,
            "n_sampled": len(samples),
            "docs_filtered": int(cur.docs_filtered),
            "avg_chars": round(avg_chars, 1),
            "avg_tokens": round(avg_tokens, 1),
            "chars_per_token": round(ch_per_tok, 2),
            "samples": samples,
        }
        report_channels[cname] = ch_info

        if verbose:
            status_tag = "LIVE OK" if not using_fb else "LOCAL FALLBACK"
            print(
                f"[{status_tag}] {cname:16s} | mirror={adapter.active_mirror_label} | "
                f"avg_chars={avg_chars:.0f} | avg_toks={avg_tokens:.0f} ({ch_per_tok:.2f} ch/tok) | "
                f"filtered={cur.docs_filtered}"
            )
            for s_idx, smp in enumerate(samples, start=1):
                print(f"    sample #{s_idx} ({smp['chars']} ch, {smp['tokens']} tok): {smp['excerpt']!r}")

    if verbose:
        print("=" * 78, flush=True)

    return {
        "all_live_ok": all_live_ok,
        "strict_streaming": bool(strict_streaming),
        "n_per_stream": n_docs,
        "channels": report_channels,
    }
