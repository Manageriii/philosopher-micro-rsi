"""Philosopher v4.0 500M Sparse-MoE + Wreath + Huginn + DeltaProduct + MTP Architecture.

Built strictly as a brand-new module alongside existing ``philosopher_v2/*`` files
(importing existing primitives read-only, ZERO modifications to prior modules), providing:

  1. **``superbpe_op_atomic_v4`` Tokenizer (``V = 8192`` default):**
     - Preserves special token IDs ``0..7`` bit-identically (``PAD..``</ans>``).
     - Preserves 100% single-token atomicity of all ``23/23`` formal operators and
       ``MULTI_CHAR_ATOMICS``, PLUS atomic ``<tool>``, ``</tool>``, ``<obs>``, ``</obs>``,
       canonical tool names (``calc:``, ``json_check:``, ``verify_trace:``,
       ``inspect_metric:``, ``search_arxiv:``, ``search_openalex:``, ``fetch_url:``,
       ``search_local_kb:``, ``propose_upgrade:``), and compact RPR markers
       (``[AUDIT]``, ``[PRESERVE]``, ``[REBUILD]``, ``[KEEP]``).

  2. **``v4_500m_moe_wreath`` Architecture (``~501.6M`` unique, ``~67.1M`` 1-pass / ``~88.3M`` ``R=2`` active):**
     - **12 Unique -> 16 Effective (``R = 2``) Huginn Prelude / Recurrent-Core / Coda Topology:**
       Strictly unlooped **Prelude ``L0-L5``** firewall protecting all three FP32 Wreath v1.2
       gears (``L1`` CRT Clock, ``L2/L5`` Unsigned Swap-Boxes -> ZERO ``G^2`` loop interference!)
       -> **Recurrent Core ``C0-C3``** (``[DeltaProduct, Attn, DeltaProduct, DeltaProduct]``
       iterated ``R = 2`` during train, test-time scalable ``R in {1, 2, 3, 4}`` via
       ``HuginnInject``) -> **Coda ``D0-D1``** with zero-gated ``CrossLayerAttnRes``
       (``Step-0 max logit diff == 0.0`` and 100% live Step-0 gradients).
     - **``DeltaProductBlock`` (``n_h = 2``, ``beta <= 1.98``):**
       Generalized rank-2 Householder linear RNN with strictly FP32 L2-normalized keys/queries,
       FP32 ``C = 32`` Chunkwise WY triangular solve, FP32 recurrent state ``S_dp``, PAD-safe
       causal Conv1d strictly on real tokens ``T`` before ``2T`` interleaving, and O(1) cached
       decode with compact state snapshot/rollback.
     - **``AuxLossFreeSparseMoE`` (``E = 24, K = 2, d_exp = 1056, d_shared = 384``):**
       DeepSeek-V3 auxiliary-loss-free sigmoid routing with FP32 zero-WD router, non-differentiable
       bias update ``gamma = 1e-3 -> 0.0`` strictly over non-PAD tokens, complementary sequence
       balance loss (``1e-4``), zero PAD capacity theft during training, native static zero-drop
       micro-chunking (``M = 8``) at eval/decode (exact ``0.0000`` drop & parity across
       ``bs = 1, 8, 16, 32``), and zero-shock expert expansion hooks (``Step-0 diff == 0.0``).
     - **``V4CausalAttentionBlock``:** Per-head FP32 ``QK-Norm`` before RoPE + **Dynamic YaRN RoPE**
       with exact ``s = 1.0, m_scale = 1.0`` identity when ``T <= L_train`` and exact ``d_head // 2``
       frequency ramp for ``T > L_train``.
     - **``MoonlightBF16MuonAdamW``:** RMS-matched Muon update ``0.2 * sqrt(max(r, c)) * NS5(B_t)``
       for 2D + 3D MoE weights with IEEE-754 stochastic rounding + FP32 zero-WD router/norm/Wreath group.
     - **Multi-Token Prediction (``MTP D = 2``) & Lossless Self-Speculative Decode (+ optional
       PromptLookup hybrid):** Shared tied FP32 ``out_norm`` + ``base_head``, synced causal MTP KV
       caches, ReplaySSM-style recurrent ``(S, KV)`` snapshot/rollback guaranteeing exact
       ``0.0000 pp`` parity vs 1-token greedy decode AND ``rollback_leakage_max_diff == 0.0``.
     - **Supervision & Hooks:** Search-R1 ``<obs>...</obs>`` loss masking, Bounded DFT
       ``sg(clip(p_t, 0.06, 1.0))``, ``ThinkingBudgetValve``, ``editable_modules()`` for WSP v2/v3
       & Path A continual memory, and zero-shock expert/adapter expansion hooks.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import random
import re
from collections import Counter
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
from philosopher_v2.curated_data import CuratedDatasetBundle
from philosopher_v2.eval_bridge import load_python_stdlib_texts
from philosopher_v2.models import ForwardOutput, GenerationOutput, LogProbOutput
from philosopher_v2.ood_benchmarks import collect_banned_exam_prompts, generate_id_training_item
from philosopher_v2.quantization import cast_precision, fp8_matmul, quantize_fp8_e4m3
from philosopher_v2.scale_500m import (
    BF16FastWeightLinear,
    BF16Linear,
    BF16SwiGLU,
    V3_CORE_ATOMIC_OPS,
    _delta_single_step,
    _delta_wy_prefill_with_state,
    _group_prefill_with_seg_state,
    _group_single_step,
    bf16_stochastic_round,
    zeropower_via_newtonschulz5_batched,
)
from philosopher_v2.tokenizers import (
    ANS_END_ID,
    ANS_START_ID,
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    MASK_TOKEN_ID,
    MULTI_CHAR_ATOMICS,
    PAD_TOKEN_ID,
    SINGLE_CHAR_ATOMICS,
    SPECIAL_TOKENS,
    THINK_END_ID,
    THINK_START_ID,
    PhilosopherV2Tokenizer,
    _SPECIAL_MAP,
    _assert_privacy_clean as _tok_assert_privacy_clean,
    _build_base_vocab,
    _build_byte_level_tokenizer,
    _build_id2tok,
    _run_stage2_merges,
    _train_stage1_bpe,
)
from philosopher_v2.wreath_gears import (
    LayerRole,
    WreathV2Layer,
    _cast_scan_tensor,
    apply_address_deadzone,
    apply_alpha_gate,
    apply_deadzone_gate,
    chunk_parallel_scalar_affine_scan,
    rot2d,
    snap_rot2d_m,
    snap_to_exact_unsigned_perm,
)

V4_CHECKPOINT_FORMAT_VERSION = "philosopher_v4_ckpt_1"
V4_TOKENIZER_FORMAT_VERSION = "philosopher_v4_tokenizer_1"

# =====================================================================
# 1. V=8192 `superbpe_op_atomic_v4` Tokenizer (Specials 0..7 + Ops + Tools + RPR)
# =====================================================================

V4_TOOL_TAGS: tuple[str, ...] = (
    "<tool>",
    "</tool>",
    "<obs>",
    "</obs>",
)

V4_TOOL_NAME_ATOMICS: tuple[str, ...] = (
    "calc:",
    "json_check:",
    "verify_trace:",
    "inspect_metric:",
    "search_arxiv:",
    "search_openalex:",
    "fetch_url:",
    "search_local_kb:",
    "propose_upgrade:",
)

V4_RPR_MARKERS: tuple[str, ...] = (
    "[AUDIT]",
    "[PRESERVE]",
    "[REBUILD]",
    "[KEEP]",
)

V4_EXTRA_ATOMICS: tuple[str, ...] = V4_TOOL_TAGS + V4_TOOL_NAME_ATOMICS + V4_RPR_MARKERS
V4_MULTI_CHAR_ATOMICS: tuple[str, ...] = tuple(
    dict.fromkeys(MULTI_CHAR_ATOMICS + V4_EXTRA_ATOMICS)
)

_V4_ATOMIC_PATTERN = "|".join(
    [re.escape(t) for t in SPECIAL_TOKENS]
    + [re.escape(t) for t in sorted(V4_MULTI_CHAR_ATOMICS, key=len, reverse=True)]
    + [re.escape(t) for t in SINGLE_CHAR_ATOMICS]
)
V4_ATOMIC_RE = re.compile(_V4_ATOMIC_PATTERN)


class PhilosopherV4Tokenizer(PhilosopherV2Tokenizer):
    """Lossless ``superbpe_op_atomic_v4`` tokenizer (`V=8192` default) preserving IDs 0..7,
    23/23 formal operators, `<tool>`/`<obs>` tags, tool-name prefixes, and RPR markers.

    Subclasses ``PhilosopherV2Tokenizer`` so all downstream v2/v3/v4 APIs work seamlessly.
    """

    def __init__(
        self,
        vocab_size: int = 8192,
        *,
        stage1_ratio: float = 0.72,
        min_frequency: int = 2,
        max_superword_len: int = 32,
    ) -> None:
        base_v = 256 + len(SPECIAL_TOKENS)
        min_req = base_v + len(V4_MULTI_CHAR_ATOMICS)
        req_v = int(vocab_size)
        if req_v < min_req:
            raise ValueError(
                f"vocab_size must be >= {min_req} for superbpe_op_atomic_v4, got {req_v}"
            )
        super().__init__(
            mode="superbpe_op_atomic",
            vocab_size=req_v,
            stage1_ratio=stage1_ratio,
            min_frequency=min_frequency,
            max_superword_len=max_superword_len,
        )
        # Re-insert full v4 atomic set cleanly
        self._vocab = _build_base_vocab()
        self._id2tok = _build_id2tok(self._vocab)
        self._tok_s1 = _build_byte_level_tokenizer(self._vocab, use_regex=False)
        self._s1_json = json.loads(self._tok_s1.to_str())
        self._insert_v4_atomic_tokens()

    def _insert_v4_atomic_tokens(self) -> None:
        for atom in V4_MULTI_CHAR_ATOMICS:
            bl_atom = self._byte_pre.pre_tokenize_str(atom)[0][0]
            if bl_atom not in self._vocab:
                idx = len(self._vocab)
                self._vocab[bl_atom] = idx
                self._id2tok.append(bl_atom)
        atomic_map: dict[str, int] = dict(_SPECIAL_MAP)
        for atom in V4_MULTI_CHAR_ATOMICS + SINGLE_CHAR_ATOMICS:
            bl_atom = self._byte_pre.pre_tokenize_str(atom)[0][0]
            atomic_map[atom] = int(self._vocab[bl_atom])
        self.atomic_token_ids = atomic_map

    @property
    def tool_start_id(self) -> int:
        return int(self.atomic_token_ids["<tool>"])

    @property
    def tool_end_id(self) -> int:
        return int(self.atomic_token_ids["</tool>"])

    @property
    def obs_start_id(self) -> int:
        return int(self.atomic_token_ids["<obs>"])

    @property
    def obs_end_id(self) -> int:
        return int(self.atomic_token_ids["</obs>"])

    def train(
        self, corpus: Iterable[str], vocab_size: int | None = None
    ) -> "PhilosopherV4Tokenizer":
        texts = [str(t) for t in corpus if t]
        target_v = self._requested_vocab_size if vocab_size is None else int(vocab_size)
        base_v = 256 + len(SPECIAL_TOKENS)
        bpe_budget = max(base_v, target_v - len(V4_MULTI_CHAR_ATOMICS))
        s1_target = max(base_v, min(bpe_budget, int(round(bpe_budget * self.stage1_ratio))))

        span_counts: Counter[str] = Counter()
        s1_spans: list[str] = []
        for t in texts:
            for sp in V4_ATOMIC_RE.split(t):
                if sp:
                    span_counts[sp] += 1
                    s1_spans.append(sp)
        if not s1_spans:
            s1_spans = [" "]
            span_counts[" "] = 1

        tok_s1, s1_data = _train_stage1_bpe(
            s1_spans, vocab_size=s1_target, min_frequency=self.min_frequency
        )
        vocab = {str(k): int(v) for k, v in s1_data["model"]["vocab"].items()}
        vocab, id2tok, s2_merges = _run_stage2_merges(
            tok_s1=tok_s1,
            text_counts=span_counts,
            vocab=vocab,
            target_vocab_size=bpe_budget,
            min_frequency=self.min_frequency,
            max_superword_len=self.max_superword_len,
        )
        self._tok_s1 = tok_s1
        self._s1_json = s1_data
        self._vocab = vocab
        self._id2tok = id2tok
        self._stage2_merges = s2_merges
        self._insert_v4_atomic_tokens()
        self._rebuild_stage2_lookup()
        self._trained = True
        return self

    def _encode_single_stream(
        self, text: str, *, add_bos: bool = False, add_eos: bool = False
    ) -> list[int]:
        if not text:
            out: list[int] = []
            if add_bos:
                out.append(self.bos_token_id)
            if add_eos:
                out.append(self.eos_token_id)
            return out

        segments: list[tuple[bool, Any]] = []
        gaps: list[str] = []
        pos = 0
        for m in V4_ATOMIC_RE.finditer(text):
            start, end = m.span()
            if start > pos:
                gaps.append(text[pos:start])
                segments.append((False, len(gaps) - 1))
            segments.append((True, self.atomic_token_ids[m.group(0)]))
            pos = end
        if pos < len(text):
            gaps.append(text[pos:])
            segments.append((False, len(gaps) - 1))

        enc_gaps: list[list[int]] = []
        if gaps:
            batch_out = self._tok_s1.encode_batch(gaps, add_special_tokens=False)
            enc_gaps = [self._apply_stage2_merges(list(enc.ids)) for enc in batch_out]

        ids: list[int] = []
        for is_atom, val in segments:
            if is_atom:
                ids.append(int(val))
            else:
                ids.extend(enc_gaps[val])

        if add_bos:
            ids = [self.bos_token_id] + ids
        if add_eos:
            ids = ids + [self.eos_token_id]
        return ids

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        json_path = out_path if out_path.suffix.lower() == ".json" else out_path / "tokenizer.json"
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": V4_TOKENIZER_FORMAT_VERSION,
            "mode": "superbpe_op_atomic_v4",
            "vocab_size": self.vocab_size,
            "requested_vocab_size": self._requested_vocab_size,
            "stage1_ratio": self.stage1_ratio,
            "min_frequency": self.min_frequency,
            "max_superword_len": self.max_superword_len,
            "vocab": self._vocab,
            "stage2_merges": [list(m) for m in self._stage2_merges],
            "stage1_tokenizer": self._s1_json,
            "atomic_token_ids": self.atomic_token_ids,
        }
        _tok_assert_privacy_clean(payload)
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
        return json_path

    @classmethod
    def load(cls, path: str | Path) -> "PhilosopherV4Tokenizer":
        from tokenizers import Tokenizer

        in_path = Path(path)
        json_path = in_path / "tokenizer.json" if in_path.is_dir() else in_path
        with open(json_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if payload.get("format_version") != V4_TOKENIZER_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported v4 tokenizer format: {payload.get('format_version')!r}"
            )
        tok = cls(
            vocab_size=int(payload.get("requested_vocab_size", payload.get("vocab_size", 8192))),
            stage1_ratio=float(payload.get("stage1_ratio", 0.72)),
            min_frequency=int(payload.get("min_frequency", 2)),
            max_superword_len=int(payload.get("max_superword_len", 32)),
        )
        tok._vocab = {str(k): int(v) for k, v in payload["vocab"].items()}
        tok._id2tok = _build_id2tok(tok._vocab)
        tok._s1_json = payload["stage1_tokenizer"]
        tok._tok_s1 = Tokenizer.from_str(json.dumps(tok._s1_json))
        tok._stage2_merges = [(str(a), str(b)) for a, b in payload.get("stage2_merges", [])]
        tok.atomic_token_ids = {str(k): int(v) for k, v in payload.get("atomic_token_ids", {}).items()}
        tok._rebuild_stage2_lookup()
        tok._trained = True
        return tok


def build_superbpe_op_atomic_v4(
    *,
    curated: CuratedDatasetBundle | None = None,
    extra_texts: Sequence[str] = (),
    repo_root: str | Path = ".",
    vocab_size: int = 8192,
    stage1_ratio: float = 0.72,
    min_frequency: int = 2,
    n_proc_per_level: int = 250,
    curated_repeat: int = 3,
    include_repo_docs: bool = True,
    seed: int = 202612,
) -> PhilosopherV4Tokenizer:
    """Builds lossless ``V = 8192`` ``superbpe_op_atomic_v4`` strictly from train/doc/stdlib corpora.

    Zero leakage guarantee: NEVER reads ``fixed_exam.json``, ``verifiable_test``,
    ``ai_think_test``, ``ood_induce_v2``, or any held-out v4 test split!
    """
    rng = random.Random(int(seed))
    root_p = Path(repo_root)
    banned = collect_banned_exam_prompts(str(root_p))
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

    if include_repo_docs:
        for doc_rel in ("docs", "learning"):
            dpath = root_p / doc_rel
            if dpath.is_dir():
                for md in sorted(dpath.glob("*.md")):
                    if md.name == "v40_research_and_corpus_blueprint.md":
                        continue
                    try:
                        txt = md.read_text(encoding="utf-8", errors="ignore")
                        if txt:
                            corpus.append(txt[:28000])
                    except Exception:
                        pass

    for txt in extra_texts:
        if txt:
            corpus.append(str(txt))

    stdlib_texts = load_python_stdlib_texts()
    for st in stdlib_texts:
        corpus.append(st[:24000])

    tok = PhilosopherV4Tokenizer(
        vocab_size=int(vocab_size),
        stage1_ratio=float(stage1_ratio),
        min_frequency=int(min_frequency),
    )
    tok.train(corpus, vocab_size=int(vocab_size))
    return tok


def verify_v4_tokenizer_atomics(
    tokenizer: PhilosopherV4Tokenizer,
    sample_texts: Sequence[str] = (),
) -> dict[str, Any]:
    """Verifies special IDs 0..7, 23/23 formal ops, v4 tool/obs/RPR atomics & 100% roundtrip."""
    specials_ok = all(
        tokenizer.encode(sp, add_bos=False, add_eos=False) == [idx]
        for idx, sp in enumerate(SPECIAL_TOKENS)
    )
    broken_core = [
        op
        for op in V3_CORE_ATOMIC_OPS
        if len(tokenizer.encode(op, add_bos=False, add_eos=False)) != 1
    ]
    broken_v4 = [
        op
        for op in V4_EXTRA_ATOMICS
        if len(tokenizer.encode(op, add_bos=False, add_eos=False)) != 1
    ]
    all_multi_ok = all(
        len(tokenizer.encode(op, add_bos=False, add_eos=False)) == 1
        for op in V4_MULTI_CHAR_ATOMICS
    )
    test_strings = list(sample_texts) or [
        "py: set a=3; set b=1; set c=5; set clk=4; tick clk +2; if clk even then swap a,b -> <think> clk=6 even a=1 b=3 c=5 </think> <ans> 1,3,5,6 </ans>",
        "<think> [AUDIT] check premise [PRESERVE] keep a=3 [REBUILD] recompute [KEEP] verified </think> <tool> calc: 14*17 + 23 </tool> <obs> {\"ok\": true, \"value\": 261} </obs> <think> verified 261 </think> <ans> 261 </ans>",
        "<tool> search_arxiv: DeltaProduct Householder </tool> <tool> search_openalex: Huginn recurrent </tool> <tool> fetch_url: https://arxiv.org/abs/2502.10297 </tool> <tool> search_local_kb: Wreath CRT </tool> <tool> inspect_metric: exp9 </tool> <tool> verify_trace: py: set a=1 </tool> <tool> json_check: {\"a\":1} </tool> <tool> propose_upgrade: {\"target\":\"core\"} </tool>",
    ]
    rt_pct = tokenizer.verify_roundtrip(test_strings)
    return {
        "vocab_size": int(tokenizer.vocab_size),
        "specials_0_to_7_exact": bool(specials_ok),
        "core_ops_checked": len(V3_CORE_ATOMIC_OPS),
        "core_ops_100pct_atomic": len(broken_core) == 0,
        "v4_atomics_checked": len(V4_EXTRA_ATOMICS),
        "v4_atomics_100pct_atomic": len(broken_v4) == 0,
        "all_multi_char_atomics_ok": bool(all_multi_ok),
        "broken_core_ops": broken_core,
        "broken_v4_atomics": broken_v4,
        "roundtrip_pct": round(float(rt_pct), 4),
        "tool_start_id": tokenizer.tool_start_id,
        "tool_end_id": tokenizer.tool_end_id,
        "obs_start_id": tokenizer.obs_start_id,
        "obs_end_id": tokenizer.obs_end_id,
        "boundary_token_ids": list(tokenizer.boundary_token_ids),
    }


# =====================================================================
# 2. Dynamic YaRN RoPE (`s=1.0, m_scale=1.0` when `T <= L_train`, exact `d_head//2`)
# =====================================================================

def apply_dynamic_yarn_rope(
    x: torch.Tensor,
    *,
    base: float = 10000.0,
    offset: int = 0,
    train_len: int = 512,
    beta_fast: float = 16.0,
    beta_slow: float = 1.0,
    seq_len_total: int | torch.Tensor | None = None,
    enabled: bool = True,
) -> torch.Tensor:
    """Applies Dynamic YaRN RoPE to ``[B, H, T, d_head]``.

    Guaranteed short-context identity:
      When ``not enabled`` or ``eff_len <= train_len`` -> ``s = 1.0, m_scale = 1.0``,
      producing BIT-FOR-BIT identical output to ``apply_rope(x, base=base, offset=offset)``.
    Supports per-row ``seq_len_total: Tensor[B]`` so variable-length batches stay 100%
    batch-size invariant (``bs=1 == bs=16 == bs=32``) even during ``T > train_len`` extrapolation!
    """
    B, _, T, D = x.shape
    if not enabled:
        return apply_rope(x, base=base, offset=offset)

    if isinstance(seq_len_total, torch.Tensor):
        tot_t = seq_len_total.to(device=x.device, dtype=torch.float32).reshape(-1)
        if tot_t.numel() == 1:
            seq_len_total = int(tot_t.item())
        else:
            if float(tot_t.max().item()) <= float(train_len):
                return apply_rope(x, base=base, offset=offset)
            half = D // 2
            s_b = (tot_t / float(max(1, int(train_len)))).clamp(min=1.0).view(B, 1, 1, 1)
            dims = torch.arange(0, half, device=x.device, dtype=torch.float32)
            inv_freq = 1.0 / (float(base) ** (dims / float(half)))
            wavelengths = (2.0 * math.pi) / inv_freq
            r_ratios = float(train_len) / wavelengths
            denom = max(1e-6, float(beta_fast) - float(beta_slow))
            ramp = torch.clamp((r_ratios - float(beta_slow)) / denom, 0.0, 1.0).view(1, 1, 1, half)
            inv_f_b = inv_freq.view(1, 1, 1, half)
            inv_freq_yarn = (1.0 - ramp) * (inv_f_b / s_b) + ramp * inv_f_b
            pos = torch.arange(offset, offset + T, device=x.device, dtype=torch.float32).view(1, 1, T, 1)
            angles = pos * inv_freq_yarn
            m_scale = torch.where(s_b > 1.0, 0.1 * torch.log(s_b) + 1.0, torch.ones_like(s_b))
            c = (torch.cos(angles) * m_scale).to(x.dtype)
            sn = (torch.sin(angles) * m_scale).to(x.dtype)
            x0, x1 = x[..., 0::2], x[..., 1::2]
            return torch.stack([x0 * c - x1 * sn, x0 * sn + x1 * c], dim=-1).reshape_as(x)

    eff_len = int(seq_len_total) if seq_len_total is not None else int(offset + T)
    if eff_len <= int(train_len):
        return apply_rope(x, base=base, offset=offset)

    half = D // 2
    s = float(eff_len) / float(max(1, int(train_len)))
    dims = torch.arange(0, half, device=x.device, dtype=torch.float32)
    inv_freq = 1.0 / (float(base) ** (dims / float(half)))

    # NTK-by-parts wavelength ramp strictly over the `half = d_head // 2` frequency pairs
    wavelengths = (2.0 * math.pi) / inv_freq
    r_ratios = float(train_len) / wavelengths
    denom = max(1e-6, float(beta_fast) - float(beta_slow))
    ramp = torch.clamp((r_ratios - float(beta_slow)) / denom, 0.0, 1.0)
    inv_freq_yarn = (1.0 - ramp) * (inv_freq / s) + ramp * inv_freq

    pos = torch.arange(offset, offset + T, device=x.device, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq_yarn).view(1, 1, T, half)
    m_scale = 0.1 * math.log(s) + 1.0
    c = (torch.cos(angles) * m_scale).to(x.dtype)
    sn = (torch.sin(angles) * m_scale).to(x.dtype)
    x0, x1 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x0 * c - x1 * sn, x0 * sn + x1 * c], dim=-1).reshape_as(x)


# =====================================================================
# 3. DeltaProduct (`n_h = 2`, `beta <= 1.98`) FP32-WY Scan & Block
# =====================================================================

def _invert_unit_lower_triangular(L: torch.Tensor) -> torch.Tensor:
    """Exact vectorized Schur-complement inverse of ``(I + L)`` in FP32 (ZERO ``L^16`` overflow!).

    For power-of-2 ``C`` (e.g. ``C = 32``), computes exact ``(I + L)^{-1}`` in only 4 batched
    pure-functional ``torch.matmul`` levels with ``O(1)`` intermediate norms even at ``beta = 1.98``
    and worst-case aligned keys (100% MPS & ``use_reentrant=False`` checkpointing safe!).
    """
    C = L.shape[-1]
    if C <= 1:
        return torch.ones_like(L)
    if C == 2:
        return torch.eye(2, device=L.device, dtype=L.dtype) - L
    if (C & (C - 1)) == 0:
        prefix = L.shape[:-2]
        Lf = L.reshape(-1, C, C)
        N_b = Lf.shape[0]
        nb = C // 2
        L2 = Lf.view(N_b, nb, 2, nb, 2).diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2)  # [N_b, nb, 2, 2]
        eye2 = torch.eye(2, device=L.device, dtype=L.dtype)
        M_cur = eye2 - L2
        b = 2
        while b < C:
            nb2 = C // (2 * b)
            A21 = (
                Lf.view(N_b, nb2, 2, b, nb2, 2, b)[:, :, 1, :, :, 0, :]
                .diagonal(dim1=1, dim2=3)
                .permute(0, 3, 1, 2)
            )  # [N_b, nb2, b, b]
            M_pair = M_cur.view(N_b, nb2, 2, b, b)
            M11 = M_pair[:, :, 0]
            M22 = M_pair[:, :, 1]
            M21 = -torch.matmul(torch.matmul(M22, A21), M11)
            Z12 = torch.zeros_like(M21)
            top = torch.cat([M11, Z12], dim=-1)
            bot = torch.cat([M21, M22], dim=-1)
            M_cur = torch.cat([top, bot], dim=-2)
            b *= 2
        return M_cur.reshape(*prefix, C, C)
    half = C // 2
    M11 = _invert_unit_lower_triangular(L[..., :half, :half])
    M22 = _invert_unit_lower_triangular(L[..., half:, half:])
    M21 = -torch.matmul(torch.matmul(M22, L[..., half:, :half]), M11)
    Z12 = torch.zeros_like(L[..., :half, half:])
    return torch.cat([torch.cat([M11, Z12], dim=-1), torch.cat([M21, M22], dim=-1)], dim=-2)


def chunk_parallel_delta_product_scan(
    k: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    *,
    chunk_size: int = 32,
    precision: str = "fp32",
    training: bool = False,
    return_final_state: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exact Chunkwise WY DeltaProduct scan supporting ``chunk_size <= 32`` in FP32.

    Always computes the small ``[B, H, C, C]`` WY inverse ``(I + L)^{-1}`` and recurrent
    state ``S_dp [B, H, d_v, d_k]`` in FP32 for strict contractive stability with
    ``beta <= 1.98`` across 64-256+ op horizons!
    """
    B, T, H, d_k = k.shape
    d_v = v.shape[-1]
    device = k.device
    if T == 0:
        empty_y = v.new_zeros((B, 0, H, d_v))
        if return_final_state:
            return empty_y, torch.zeros((B, H, d_v, d_k), device=device, dtype=torch.float32)
        return empty_y

    if precision == "fp8_sim":
        # Quantized reference path for FP8 stress checks
        S = torch.zeros((B, H, d_v, d_k), device=device, dtype=torch.float32)
        outs = []
        kc = quantize_fp8_e4m3(k.float(), use_ste=training)
        vc = quantize_fp8_e4m3(v.float(), use_ste=training)
        qc = quantize_fp8_e4m3(q.float(), use_ste=training)
        ac = alpha.float()
        bc = beta.float()
        for t in range(T):
            kt, vt, qt = kc[:, t], vc[:, t], qc[:, t]
            S = quantize_fp8_e4m3(ac[:, t].view(B, H, 1, 1) * S, use_ste=training)
            pred_v = fp8_matmul(S, kt.unsqueeze(-1), use_ste=training).squeeze(-1)
            delta = quantize_fp8_e4m3((vt - pred_v) * bc[:, t].view(B, H, 1), use_ste=training)
            S = quantize_fp8_e4m3(
                S + quantize_fp8_e4m3(delta.unsqueeze(-1) * kt.unsqueeze(-2), use_ste=training),
                use_ste=training,
            )
            outs.append(fp8_matmul(S, qt.unsqueeze(-1), use_ste=training).squeeze(-1))
        y = torch.stack(outs, dim=1).to(v.dtype)
        return (y, S) if return_final_state else y

    C = min(max(1, int(chunk_size)), 32)
    pad = (C - (T % C)) % C
    if pad > 0:
        k_p = F.pad(k.float(), (0, 0, 0, 0, 0, pad))
        v_p = F.pad(v.float(), (0, 0, 0, 0, 0, pad))
        q_p = F.pad(q.float(), (0, 0, 0, 0, 0, pad))
        a_p = F.pad(alpha.float(), (0, 0, 0, pad), value=1.0)
        b_p = F.pad(beta.float(), (0, 0, 0, pad), value=0.0)
    else:
        k_p, v_p, q_p, a_p, b_p = k.float(), v.float(), q.float(), alpha.float(), beta.float()

    Tp = k_p.shape[1]
    nc = Tp // C
    K = k_p.permute(0, 2, 1, 3).reshape(B, H, nc, C, d_k)
    V = v_p.permute(0, 2, 1, 3).reshape(B, H, nc, C, d_v)
    Q = q_p.permute(0, 2, 1, 3).reshape(B, H, nc, C, d_k)
    A = a_p.permute(0, 2, 1).reshape(B, H, nc, C)
    Be = b_p.permute(0, 2, 1).reshape(B, H, nc, C)

    idx = torch.arange(C, device=device)
    tril_mask = idx.unsqueeze(1) >= idx.unsqueeze(0)
    strict_tril = (idx.unsqueeze(1) > idx.unsqueeze(0)).to(torch.float32)

    pos_mask = A > 1e-12
    zc = torch.cumsum((~pos_mask).to(torch.int32), dim=-1)
    no_zero = (zc.unsqueeze(-1) - zc.unsqueeze(-2)) == 0
    slog = torch.where(pos_mask, torch.log(A.clamp(min=1e-12)), torch.zeros_like(A))
    cs = torch.cumsum(slog, dim=-1)
    diff = (cs.unsqueeze(-1) - cs.unsqueeze(-2)).clamp(max=0.0)
    D_mat = torch.where(tril_mask & no_zero, torch.exp(diff), torch.zeros_like(diff))
    gamma = torch.cumprod(A, dim=-1)

    KK = torch.matmul(K, K.transpose(-1, -2))
    L = (Be.unsqueeze(-1) * D_mat * KK) * strict_tril

    # Exact Schur-complement inverse `(I + L)^{-1}` in FP32 (O(1) norms even at C=32, beta=1.98!)
    M = _invert_unit_lower_triangular(L)

    U0 = torch.matmul(M, V * Be.unsqueeze(-1))
    W = torch.matmul(M, K * (Be * gamma).unsqueeze(-1))
    QK_dec = torch.matmul(Q, K.transpose(-1, -2)) * D_mat
    Q_g = Q * gamma.unsqueeze(-1)
    K_end = K * D_mat[..., -1, :].unsqueeze(-1)
    g_end = gamma[..., -1:].unsqueeze(-1)

    S = torch.zeros((B, H, d_v, d_k), device=device, dtype=torch.float32)
    outs = []
    for c_idx in range(nc):
        St = S.transpose(-1, -2)
        Uc = U0[:, :, c_idx] - torch.matmul(W[:, :, c_idx], St)
        outs.append(torch.matmul(Q_g[:, :, c_idx], St) + torch.matmul(QK_dec[:, :, c_idx], Uc))
        S = g_end[:, :, c_idx] * S + torch.matmul(Uc.transpose(-1, -2), K_end[:, :, c_idx])

    out = torch.cat(outs, dim=2)[:, :, :T].permute(0, 2, 1, 3).to(v.dtype)
    if return_final_state:
        return out, S
    return out


def sequential_delta_product_scan(
    k: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    *,
    init_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference exact sequential FP32 DeltaProduct recurrence over interleaved ``[B, T_v, H, d]``."""
    B, Tv, H, d_k = k.shape
    d_v = v.shape[-1]
    kf, vf, qf, af, bf = k.float(), v.float(), q.float(), alpha.float(), beta.float()
    S = (
        init_state.float().clone()
        if init_state is not None
        else torch.zeros((B, H, d_v, d_k), device=k.device, dtype=torch.float32)
    )
    outs = []
    for t in range(Tv):
        kt, vt, qt = kf[:, t], vf[:, t], qf[:, t]
        S = af[:, t].view(B, H, 1, 1) * S
        pred_v = torch.matmul(S, kt.unsqueeze(-1)).squeeze(-1)
        delta = (vt - pred_v) * bf[:, t].view(B, H, 1)
        S = S + delta.unsqueeze(-1) * kt.unsqueeze(-2)
        outs.append(torch.matmul(S, qt.unsqueeze(-1)).squeeze(-1))
    return torch.stack(outs, dim=1).to(v.dtype), S


class DeltaProductBlock(nn.Module):
    """Generalized Rank-``n_h`` Householder DeltaProduct Mixer + MoE/SwiGLU FFN.

    BF16/MPS stability invariants:
      - Depthwise Conv1d runs strictly in FP32 on real tokens ``T`` (with PAD inputs zeroed)
        BEFORE ``n_h * T`` virtual Householder interleaving.
      - Keys and queries are L2-normalized strictly in FP32 (``eps = 1e-6``).
      - ``beta_{t,j} = beta_max * sigmoid(z)`` with ``beta_max = 1.98`` (strict contraction
        ``||I - beta k k^T||_2 <= 1.0`` with negative eigenvalues for 2D rotations & reflections).
      - Decay ``alpha_t`` applies ONLY on sub-step ``j = 0`` (``alpha_{t,j>=1} == 1.0``).
      - Chunkwise WY solve & recurrent state ``S_dp`` stay strictly FP32.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        mlp: nn.Module,
        n_h: int = 2,
        beta_max: float = 1.98,
        scan_chunk_size: int = 32,
        alpha_init_bias: float = -0.2,
        beta_init_bias: float = -2.0,
        std_alpha_max: float | None = 0.995,
        weight_dtype: torch.dtype = torch.bfloat16,
        out_init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.n_h = max(1, int(n_h))
        self.beta_max = float(beta_max)
        self.scan_chunk_size = int(scan_chunk_size)
        self.std_alpha_max = std_alpha_max

        self.norm1 = nn.RMSNorm(self.d_model)
        self.conv = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=4, padding=3, groups=self.d_model
        )
        # Shared query `q` (1*D) + n_h keys (n_h*D) + n_h values (n_h*D)
        self.qkv = BF16Linear(
            self.d_model, (1 + 2 * self.n_h) * self.d_model, bias=False, weight_dtype=weight_dtype
        )
        self.alpha_proj = nn.Linear(self.d_model, self.n_heads)
        nn.init.constant_(self.alpha_proj.bias, float(alpha_init_bias))
        self.beta_proj = nn.Linear(self.d_model, self.n_h * self.n_heads)
        nn.init.constant_(self.beta_proj.bias, float(beta_init_bias))
        self.out_proj = BF16FastWeightLinear(
            self.d_model, self.d_model, bias=False, weight_dtype=weight_dtype, init_std=out_init_std
        )
        self.norm2 = nn.RMSNorm(self.d_model)
        self.mlp = mlp

    def _project_qkv_gates(
        self,
        h_f32: torch.Tensor,
        h_conv_f32: torch.Tensor,
        x_dtype: torch.dtype,
        pad_mask: torch.Tensor | None,
        precision_override: str | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, D = h_f32.shape
        H, dh, nh = self.n_heads, self.d_head, self.n_h
        qkv = self.qkv(h_conv_f32.to(x_dtype), precision_override=precision_override)
        q_raw = qkv[..., :D]
        k_raw = qkv[..., D : D + nh * D]
        v_raw = qkv[..., D + nh * D :]

        # Strictly FP32 L2-normalization (MANDATORY for BF16/MPS contraction!)
        q = F.normalize(q_raw.view(B, T, H, dh).float(), dim=-1, eps=1e-6)
        k = F.normalize(k_raw.view(B, T, nh, H, dh).float(), dim=-1, eps=1e-6)
        v = v_raw.view(B, T, nh, H, dh).float()

        alpha_0 = apply_alpha_gate(self.alpha_proj(h_f32), zone=0.0, mode="none")
        if self.std_alpha_max is not None:
            alpha_0 = alpha_0.clamp(max=float(self.std_alpha_max))
        beta = self.beta_max * torch.sigmoid(self.beta_proj(h_f32)).view(B, T, nh, H)

        if pad_mask is not None:
            pm = pad_mask.to(torch.float32).unsqueeze(-1)  # [B, T, 1]
            alpha_0 = alpha_0 * pm + (1.0 - pm)
            beta = beta * pm.unsqueeze(-1)
        return q, k, v, alpha_0, beta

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
        H, dh, nh = self.n_heads, self.d_head, self.n_h
        h_f32 = self.norm1(x.float())
        if pad_mask is not None:
            h_f32 = h_f32 * pad_mask.to(torch.float32).unsqueeze(-1)
        h_conv = F.silu(self.conv(h_f32.transpose(1, 2))[:, :, :T].transpose(1, 2))
        if pad_mask is not None:
            h_conv = h_conv * pad_mask.to(torch.float32).unsqueeze(-1)

        q, k, v, alpha_0, beta = self._project_qkv_gates(
            h_f32, h_conv, x.dtype, pad_mask, precision_override
        )

        # Interleave into length `nh * T` virtual steps
        if nh == 1:
            k_virt = k[:, :, 0]
            v_virt = v[:, :, 0]
            q_virt = q
            a_virt = alpha_0
            b_virt = beta[:, :, 0]
        else:
            k_virt = k.reshape(B, T * nh, H, dh)
            v_virt = v.reshape(B, T * nh, H, dh)
            q_virt = q.unsqueeze(2).expand(B, T, nh, H, dh).reshape(B, T * nh, H, dh)
            a_full = torch.ones((B, T, nh, H), device=x.device, dtype=torch.float32)
            a_full[:, :, 0, :] = alpha_0
            a_virt = a_full.reshape(B, T * nh, H)
            b_virt = beta.reshape(B, T * nh, H)

        scan_prec = "fp8_sim" if precision_override == "fp8_sim" else "fp32"
        y_virt = chunk_parallel_delta_product_scan(
            k_virt,
            v_virt,
            q_virt,
            a_virt,
            b_virt,
            chunk_size=self.scan_chunk_size,
            precision=scan_prec,
            training=self.training,
            return_final_state=False,
        )
        assert isinstance(y_virt, torch.Tensor)
        y_real = y_virt[:, nh - 1 :: nh] if nh > 1 else y_virt
        y_flat = y_real.to(x.dtype).reshape(B, T, D)
        x = x + self.out_proj(y_flat, delta=wreath_out_delta, precision_override=precision_override)

        h2 = self.norm2(x.float()).to(x.dtype)
        if isinstance(self.mlp, AuxLossFreeSparseMoE):
            m_out, lb_l, z_l = self.mlp.forward_with_aux(
                h2,
                pad_mask=pad_mask,
                mlp_down_delta=mlp_down_delta,
                precision_override=precision_override,
            )
            x = x + m_out
        else:
            x = x + self.mlp(h2, mlp_down_delta=mlp_down_delta, precision_override=precision_override)
            lb_l = x.new_zeros(())
            z_l = x.new_zeros(())
        return x, lb_l, z_l

    @torch.no_grad()
    def prefill_with_state(
        self,
        x: torch.Tensor,
        *,
        precision_override: str | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Prefills ``[B, T, D]`` and returns ``(x_out, (cbuf [B, D, 3], S_dp_fp32 [B, H, dh, dh]))``."""
        B, T, D = x.shape
        H, dh, nh = self.n_heads, self.d_head, self.n_h
        h_f32 = self.norm1(x.float())
        ks = self.conv.kernel_size[0]
        ht = h_f32.transpose(1, 2)
        h_conv = F.silu(self.conv(ht)[:, :, :T].transpose(1, 2))
        cbuf = ht[:, :, -(ks - 1) :].contiguous() if T >= ks - 1 else F.pad(ht, (ks - 1 - T, 0))

        q, k, v, alpha_0, beta = self._project_qkv_gates(
            h_f32, h_conv, x.dtype, None, precision_override
        )
        if nh == 1:
            k_virt, v_virt, q_virt, a_virt, b_virt = k[:, :, 0], v[:, :, 0], q, alpha_0, beta[:, :, 0]
        else:
            k_virt = k.reshape(B, T * nh, H, dh)
            v_virt = v.reshape(B, T * nh, H, dh)
            q_virt = q.unsqueeze(2).expand(B, T, nh, H, dh).reshape(B, T * nh, H, dh)
            a_full = torch.ones((B, T, nh, H), device=x.device, dtype=torch.float32)
            a_full[:, :, 0, :] = alpha_0
            a_virt = a_full.reshape(B, T * nh, H)
            b_virt = beta.reshape(B, T * nh, H)

        scan_prec = "fp8_sim" if precision_override == "fp8_sim" else "fp32"
        y_virt, S_end = chunk_parallel_delta_product_scan(
            k_virt,
            v_virt,
            q_virt,
            a_virt,
            b_virt,
            chunk_size=self.scan_chunk_size,
            precision=scan_prec,
            training=False,
            return_final_state=True,
        )
        y_real = y_virt[:, nh - 1 :: nh] if nh > 1 else y_virt
        y_flat = y_real.to(x.dtype).reshape(B, T, D)
        x = x + self.out_proj(y_flat, precision_override=precision_override)
        h2 = self.norm2(x.float()).to(x.dtype)
        m_out = (
            self.mlp.forward_with_aux(h2, precision_override=precision_override)[0]
            if isinstance(self.mlp, AuxLossFreeSparseMoE)
            else self.mlp(h2, precision_override=precision_override)
        )
        return x + m_out, (cbuf, S_end.contiguous())

    @torch.no_grad()
    def step_multi(
        self,
        x_step: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor] | None,
        *,
        precision_override: str | None = None,
        record_per_step_states: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], list[tuple[torch.Tensor, torch.Tensor]]]:
        """Advances ``L >= 1`` tokens in parallel (used for BOTH 1-token decode AND speculative verify!).

        When ``record_per_step_states=True``, returns exact ``(cbuf_p, S_p)`` snapshots after every
        position ``p in 0..L-1`` so speculative rejection rolls back with ``rollback_leakage == 0.0``.
        """
        B, L, D = x_step.shape
        H, dh, nh = self.n_heads, self.d_head, self.n_h
        device = x_step.device
        ks = self.conv.kernel_size[0]

        if state is None:
            cbuf = torch.zeros((B, D, ks - 1), device=device, dtype=torch.float32)
            S = torch.zeros((B, H, dh, dh), device=device, dtype=torch.float32)
        else:
            cbuf, S = state

        h_f32 = self.norm1(x_step.float())
        ht = h_f32.transpose(1, 2)  # [B, D, L]
        cin = torch.cat([cbuf, ht], dim=2)  # [B, D, ks - 1 + L]
        w_c = self.conv.weight.squeeze(1)  # [D, ks]
        b_c = self.conv.bias

        h_conv_list = []
        cbufs_per_step: list[torch.Tensor] = []
        for p in range(L):
            win = cin[:, :, p : p + ks]  # [B, D, ks]
            hc = (win * w_c.unsqueeze(0)).sum(dim=2)
            if b_c is not None:
                hc = hc + b_c.unsqueeze(0)
            h_conv_list.append(F.silu(hc))
            if record_per_step_states:
                cbufs_per_step.append(win[:, :, 1:].contiguous() if ks > 1 else cbuf.clone())
        h_conv = torch.stack(h_conv_list, dim=1)  # [B, L, D]
        cbuf_end = cin[:, :, -(ks - 1) :].contiguous() if ks > 1 else cbuf

        q, k, v, alpha_0, beta = self._project_qkv_gates(
            h_f32, h_conv, x_step.dtype, None, precision_override
        )

        # Sequential FP32 rank-n_h Householder updates over L steps (L = 1 or 3 -> microseconds!)
        S_cur = S.float()
        y_list = []
        step_states: list[tuple[torch.Tensor, torch.Tensor]] = []
        for p in range(L):
            for j in range(nh):
                kj = k[:, p, j]  # [B, H, dh]
                vj = v[:, p, j]
                bj = beta[:, p, j].view(B, H, 1)
                if j == 0:
                    S_cur = alpha_0[:, p].view(B, H, 1, 1) * S_cur
                if precision_override == "fp8_sim":
                    S_cur = quantize_fp8_e4m3(S_cur, use_ste=False)
                    pred_v = fp8_matmul(S_cur, kj.unsqueeze(-1), use_ste=False).squeeze(-1)
                    delta = quantize_fp8_e4m3((vj - pred_v) * bj, use_ste=False)
                    S_cur = quantize_fp8_e4m3(
                        S_cur + quantize_fp8_e4m3(delta.unsqueeze(-1) * kj.unsqueeze(-2), use_ste=False),
                        use_ste=False,
                    )
                else:
                    pred_v = torch.matmul(S_cur, kj.unsqueeze(-1)).squeeze(-1)
                    delta = (vj - pred_v) * bj
                    S_cur = S_cur + delta.unsqueeze(-1) * kj.unsqueeze(-2)
            qp = q[:, p]
            if precision_override == "fp8_sim":
                yp = fp8_matmul(S_cur, qp.unsqueeze(-1), use_ste=False).squeeze(-1)
            else:
                yp = torch.matmul(S_cur, qp.unsqueeze(-1)).squeeze(-1)
            y_list.append(yp)
            if record_per_step_states:
                step_states.append((cbufs_per_step[p], S_cur.clone()))

        y_all = torch.stack(y_list, dim=1).to(x_step.dtype).reshape(B, L, D)
        x_out = x_step + self.out_proj(y_all, precision_override=precision_override)
        h2 = self.norm2(x_out.float()).to(x_out.dtype)
        m_out = (
            self.mlp.forward_with_aux(h2, precision_override=precision_override)[0]
            if isinstance(self.mlp, AuxLossFreeSparseMoE)
            else self.mlp(h2, precision_override=precision_override)
        )
        return x_out + m_out, (cbuf_end, S_cur), step_states


# =====================================================================
# 4. DeepSeek-V3 Aux-Loss-Free Sparse SwiGLU MoE + Native Zero-Drop Eval
# =====================================================================

class AuxLossFreeSparseMoE(nn.Module):
    """DeepSeek-V3 Auxiliary-Loss-Free Sparse SwiGLU MoE (`E=24, K=2, d_exp=1056, d_shared=384`).

    Key properties:
      - FP32 zero-WD router (``self.router``) with non-differentiable per-expert bias buffer
        ``expert_bias`` updated via ``update_expert_bias_(gamma)`` strictly over real non-PAD tokens.
      - Zero PAD capacity theft: PAD tokens are zeroed before capacity ``topk``.
      - Native static zero-drop micro-chunking (``M = 8`` for ``N <= 64``, 16-aligned max-load
        bucket for ``N > 64``) during eval/decode -> exact ``0.0000`` drop & parity across
        ``bs = 1, 8, 16, 32``.
      - Supports ``aux_loss_free=False`` (Switch LB + Z-loss) cleanly for v3 ablation controls.
      - Exposes ``expand_experts_zero_shock_(n_new)`` with exact ``Step-0 max logit diff == 0.0``.
    """

    def __init__(
        self,
        d_model: int,
        n_experts: int = 24,
        top_k: int = 2,
        d_exp: int = 1056,
        d_shared: int = 384,
        *,
        aux_loss_free: bool = True,
        capacity_factor: float = 2.0,
        router_noise_std: float = 0.015,
        bias_clamp: float = 0.25,
        eval_micro_chunk_size: int = 8,
        weight_dtype: torch.dtype = torch.bfloat16,
        down_init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_experts = int(n_experts)
        self.top_k = min(int(top_k), self.n_experts)
        self.d_exp = int(d_exp)
        self.d_shared = int(d_shared)
        self.aux_loss_free = bool(aux_loss_free)
        self.capacity_factor = float(capacity_factor)
        self.router_noise_std = float(router_noise_std)
        self.bias_clamp = float(bias_clamp)
        self.eval_micro_chunk_size = int(eval_micro_chunk_size)

        # Router strictly in FP32 with weight_decay == 0.0 and orthogonal rows
        self.router = nn.Linear(self.d_model, self.n_experts, bias=False)
        nn.init.orthogonal_(self.router.weight, gain=0.02)
        self.register_buffer("expert_bias", torch.zeros(self.n_experts, dtype=torch.float32))

        self.exp_w12 = nn.Parameter(
            torch.empty((self.n_experts, self.d_model, 2 * self.d_exp), dtype=weight_dtype)
        )
        self.exp_w3 = nn.Parameter(
            torch.empty((self.n_experts, self.d_exp, self.d_model), dtype=weight_dtype)
        )
        nn.init.normal_(self.exp_w12, mean=0.0, std=0.02)
        nn.init.normal_(self.exp_w3, mean=0.0, std=float(down_init_std))

        if self.d_shared > 0:
            self.shared_w12 = BF16Linear(
                self.d_model, 2 * self.d_shared, bias=False, weight_dtype=weight_dtype
            )
            self.shared_down = BF16FastWeightLinear(
                self.d_shared,
                self.d_model,
                bias=False,
                weight_dtype=weight_dtype,
                init_std=down_init_std,
            )
        else:
            self.shared_w12 = None
            self.shared_down = None

        # Transient per-forward aux states (consumed immediately inside checkpointed block)
        self._cur_lb_loss: torch.Tensor | None = None
        self._cur_z_loss: torch.Tensor | None = None
        self._active_pad_mask: torch.Tensor | None = None
        self._explicit_precision_override: str | None = None
        self._has_explicit_precision: bool = False
        self._last_f_e_tensor: torch.Tensor | None = None

        # Detached telemetry
        self.last_expert_loads: list[float] = [1.0 / max(1, self.n_experts)] * self.n_experts
        self.last_load_cv: float = 0.0
        self.last_drop_rate: float = 0.0
        self.last_routing_entropy_norm: float = 1.0
        self.last_pad_theft_count: int = 0

    def pop_aux_losses(self, ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lb = self._cur_lb_loss if self._cur_lb_loss is not None else ref.new_zeros(())
        zl = self._cur_z_loss if self._cur_z_loss is not None else ref.new_zeros(())
        self._cur_lb_loss = None
        self._cur_z_loss = None
        self._active_pad_mask = None
        self._explicit_precision_override = None
        self._has_explicit_precision = False
        return lb, zl

    @torch.no_grad()
    def update_expert_bias_(self, gamma: float) -> None:
        """DeepSeek-V3 non-differentiable bias update: ``b_e += gamma * sign(1/E - f_e)``."""
        if (not self.aux_loss_free) or float(gamma) <= 0.0 or self._last_f_e_tensor is None:
            return
        target = 1.0 / float(max(1, self.n_experts))
        err = target - self._last_f_e_tensor.to(self.expert_bias.device, dtype=torch.float32)
        self.expert_bias.add_(float(gamma) * torch.sign(err))
        self.expert_bias.clamp_(-self.bias_clamp, self.bias_clamp)

    @torch.no_grad()
    def expand_experts_zero_shock_(
        self,
        n_new_experts: int,
        *,
        copy_top_loaded: bool = True,
        init_bias_suppress: float = -1.5,
    ) -> int:
        """Adds ``n_new_experts`` with exact ``Step-0 max logit diff == 0.000000``!

        New router rows start at ``0.0`` with ``expert_bias[E:] = init_bias_suppress`` so
        step-0 top-k routing selects the exact original experts with identical gate weights,
        and ``exp_w3[E:] = 0.0`` guarantees zero shock even on the first routed token!
        """
        n_add = int(n_new_experts)
        if n_add <= 0:
            return self.n_experts
        old_e = self.n_experts
        new_e = old_e + n_add
        dev = self.exp_w12.device
        w_dt = self.exp_w12.dtype

        # 1. Expand exp_w12 (clone top-loaded or normal init) & exp_w3 (EXACT zero init!)
        new_w12 = torch.empty((n_add, self.d_model, 2 * self.d_exp), device=dev, dtype=w_dt)
        if copy_top_loaded and len(self.last_expert_loads) == old_e:
            order = sorted(range(old_e), key=lambda i: -self.last_expert_loads[i])
            for j in range(n_add):
                src = order[j % old_e]
                new_w12[j].copy_(self.exp_w12.data[src])
        else:
            nn.init.normal_(new_w12, mean=0.0, std=0.02)
        new_w3 = torch.zeros((n_add, self.d_exp, self.d_model), device=dev, dtype=w_dt)

        self.exp_w12 = nn.Parameter(torch.cat([self.exp_w12.data, new_w12], dim=0))
        self.exp_w3 = nn.Parameter(torch.cat([self.exp_w3.data, new_w3], dim=0))

        # 2. Expand FP32 router & expert_bias (suppressed below old bias floor at Step 0)
        new_router = nn.Linear(self.d_model, new_e, bias=False, device=dev, dtype=torch.float32)
        new_router.weight.data[:old_e].copy_(self.router.weight.data)
        new_router.weight.data[old_e:].zero_()
        self.router = new_router

        old_min = float(self.expert_bias.min().item()) if old_e > 0 else 0.0
        sup_val = min(float(init_bias_suppress), old_min - 1.25)
        new_bias = torch.cat(
            [
                self.expert_bias.data,
                torch.full((n_add,), sup_val, device=dev, dtype=torch.float32),
            ],
            dim=0,
        )
        self.register_buffer("expert_bias", new_bias)
        self.n_experts = new_e
        self.last_expert_loads = self.last_expert_loads + [0.0] * n_add
        self._last_f_e_tensor = None
        return new_e

    def _run_gathered_chunk(
        self,
        xc: torch.Tensor,
        idx_c: torch.Tensor,
        wc: torch.Tensor,
        mc: torch.Tensor,
        comp_dtype: torch.dtype,
        precision_override: str | None,
    ) -> torch.Tensor:
        nc, D = xc.shape
        K = self.top_k
        flat_exp = idx_c.reshape(-1)
        flat_w = wc.reshape(-1) * mc.unsqueeze(1).expand(nc, K).reshape(-1)
        x_rep = xc.unsqueeze(1).expand(nc, K, D).reshape(nc * K, 1, D)
        w12_sel = self.exp_w12.index_select(0, flat_exp)
        w3_sel = self.exp_w3.index_select(0, flat_exp)
        if precision_override == "fp8_sim":
            h12 = fp8_matmul(x_rep, w12_sel.to(x_rep.dtype), use_ste=False)
            a, b = h12.chunk(2, dim=-1)
            y_sel = fp8_matmul(F.silu(a) * b, w3_sel.to(x_rep.dtype), use_ste=False).squeeze(1)
        else:
            h12 = torch.bmm(x_rep.to(comp_dtype), w12_sel.to(comp_dtype))
            a, b = h12.chunk(2, dim=-1)
            y_sel = torch.bmm(F.silu(a) * b, w3_sel.to(comp_dtype)).squeeze(1)
        return (y_sel.float() * flat_w.unsqueeze(-1)).view(nc, K, D).sum(dim=1).to(xc.dtype)

    def forward_with_aux(
        self,
        x: torch.Tensor,
        *,
        pad_mask: torch.Tensor | None = None,
        mlp_down_delta: tuple[torch.Tensor, torch.Tensor] | None = None,
        precision_override: str | None = None,
        force_zero_drop: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        N = B * T
        E = self.n_experts
        K = self.top_k
        dev = x.device
        x_flat = x.reshape(N, D)

        if pad_mask is not None:
            v_mask = pad_mask.reshape(N).float()
            v_mask_bt = pad_mask.float()
        else:
            v_mask = torch.ones((N,), device=dev, dtype=torch.float32)
            v_mask_bt = torch.ones((B, T), device=dev, dtype=torch.float32)
        v_denom = v_mask.sum().clamp(min=1.0)

        # 1. FP32 Router
        r_logits = self.router(x_flat.float())  # [N, E]
        if self.training and self.router_noise_std > 0.0:
            r_logits = r_logits + torch.randn_like(r_logits) * self.router_noise_std

        if self.aux_loss_free:
            # DeepSeek-V3 sigmoid affinity + non-differentiable selection bias
            scores = torch.sigmoid(r_logits)  # [N, E]
            sel_scores = scores + self.expert_bias.unsqueeze(0)
            _, top_idx = torch.topk(sel_scores, k=K, dim=-1)  # [N, K]
            top_w = scores.gather(1, top_idx)
            top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)

            dispatch_oh = F.one_hot(top_idx, num_classes=E).float().sum(dim=1)  # [N, E]
            f_e = (dispatch_oh * v_mask.unsqueeze(-1)).sum(dim=0) / (v_denom * float(K))

            # Complementary sequence-wise balance loss (alpha_seq = 1e-4 applied by caller)
            oh_bt = dispatch_oh.view(B, T, E)
            s_norm = scores / scores.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            p_bt = s_norm.view(B, T, E)
            seq_den = v_mask_bt.sum(dim=1, keepdim=True).clamp(min=1.0)  # [B, 1]
            f_seq = (oh_bt * v_mask_bt.unsqueeze(-1)).sum(dim=1) / (seq_den * float(K))
            p_seq = (p_bt * v_mask_bt.unsqueeze(-1)).sum(dim=1) / seq_den
            lb_loss = (float(E) * (f_seq * p_seq).sum(dim=-1)).mean()
            z_loss = x.new_zeros((), dtype=torch.float32)
        else:
            # v3 Switch LB + ST-MoE Z-loss mode (for 12M A0 baseline ablation!)
            r_probs = F.softmax(r_logits, dim=-1)
            top_w, top_idx = torch.topk(r_probs, k=K, dim=-1)
            top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            dispatch_oh = F.one_hot(top_idx, num_classes=E).float().sum(dim=1)
            f_e = (dispatch_oh * v_mask.unsqueeze(-1)).sum(dim=0) / (v_denom * float(K))
            p_e = (r_probs * v_mask.unsqueeze(-1)).sum(dim=0) / v_denom
            lb_loss = float(E) * (f_e * p_e).sum()
            lse = torch.logsumexp(r_logits, dim=-1)
            z_loss = ((lse * lse) * v_mask).sum() / v_denom

        if precision_override == "fp32":
            comp_dtype = torch.float32
        elif precision_override == "bf16":
            comp_dtype = torch.bfloat16
        else:
            comp_dtype = self.exp_w12.dtype

        use_zero_drop = (not self.training) or force_zero_drop
        pad_theft_count = 0

        if use_zero_drop:
            # Native static zero-drop eval/decode dispatch (M=8 micro-chunks for N<=64!)
            c_sz = max(1, self.eval_micro_chunk_size)
            if N <= c_sz:
                out_flat = self._run_gathered_chunk(
                    x_flat, top_idx, top_w, v_mask, comp_dtype, precision_override
                )
                drop_rate = 0.0
            elif N <= 64:
                n_pad = ((N + c_sz - 1) // c_sz) * c_sz
                pad_n = n_pad - N
                if pad_n > 0:
                    x_p = torch.cat([x_flat, x_flat.new_zeros((pad_n, D))], dim=0)
                    idx_p = torch.cat([top_idx, top_idx.new_zeros((pad_n, K))], dim=0)
                    w_p = torch.cat([top_w, top_w.new_zeros((pad_n, K))], dim=0)
                    m_p = torch.cat([v_mask, v_mask.new_zeros((pad_n,))], dim=0)
                else:
                    x_p, idx_p, w_p, m_p = x_flat, top_idx, top_w, v_mask
                chunks_out = [
                    self._run_gathered_chunk(
                        x_p[s : s + c_sz],
                        idx_p[s : s + c_sz],
                        w_p[s : s + c_sz],
                        m_p[s : s + c_sz],
                        comp_dtype,
                        precision_override,
                    )
                    for s in range(0, n_pad, c_sz)
                ]
                out_flat = torch.cat(chunks_out, dim=0)[:N]
                drop_rate = 0.0
            else:
                w_route = torch.zeros((N, E), device=dev, dtype=torch.float32)
                w_route.scatter_add_(1, top_idx, top_w)
                w_route = w_route * v_mask.unsqueeze(-1)
                w_en = w_route.transpose(0, 1)  # [E, N]
                max_assigned = int((w_en > 0.0).sum(dim=1).max().item())
                cap = min(N, max(16, ((max_assigned + 15) // 16) * 16))
                cap_w, cap_tok = torch.topk(w_en, k=cap, dim=-1)
                x_e = x_flat[cap_tok]
                if precision_override == "fp8_sim":
                    h12 = fp8_matmul(x_e, self.exp_w12.to(x_e.dtype), use_ste=False)
                    a, b = h12.chunk(2, dim=-1)
                    y_e = fp8_matmul(F.silu(a) * b, self.exp_w3.to(x_e.dtype), use_ste=False)
                else:
                    h12 = torch.bmm(x_e.to(comp_dtype), self.exp_w12.to(comp_dtype))
                    a, b = h12.chunk(2, dim=-1)
                    y_e = torch.bmm(F.silu(a) * b, self.exp_w3.to(comp_dtype))
                y_e_f32 = y_e.float() * cap_w.unsqueeze(-1)
                out_f32 = torch.zeros((N, D), device=dev, dtype=torch.float32)
                out_f32.index_add_(0, cap_tok.reshape(-1), y_e_f32.reshape(E * cap, D))
                out_flat = out_f32.to(x.dtype)
                with torch.no_grad():
                    n_ass = float((w_en > 0.0).float().sum().item())
                    n_kept = float((cap_w > 0.0).float().sum().item())
                    drop_rate = max(0.0, 1.0 - n_kept / max(1.0, n_ass))
        else:
            # Static-shape fixed-capacity training dispatch (0% PAD capacity theft!)
            w_route = torch.zeros((N, E), device=dev, dtype=torch.float32)
            w_route.scatter_add_(1, top_idx, top_w)
            w_route = w_route * v_mask.unsqueeze(-1)
            w_en = w_route.transpose(0, 1)  # [E, N]

            raw_cap = int(math.ceil(self.capacity_factor * float(K * N) / float(E)))
            align = 16 if N >= 32 else 4
            cap = min(N, max(align, ((raw_cap + align - 1) // align) * align))

            cap_w, cap_tok = torch.topk(w_en, k=cap, dim=-1)  # [E, cap]
            x_e = x_flat[cap_tok]

            if precision_override == "fp8_sim":
                h12 = fp8_matmul(x_e, self.exp_w12.to(x_e.dtype), use_ste=self.training)
                a, b = h12.chunk(2, dim=-1)
                y_e = fp8_matmul(F.silu(a) * b, self.exp_w3.to(x_e.dtype), use_ste=self.training)
            else:
                h12 = torch.bmm(x_e.to(comp_dtype), self.exp_w12.to(comp_dtype))
                a, b = h12.chunk(2, dim=-1)
                y_e = torch.bmm(F.silu(a) * b, self.exp_w3.to(comp_dtype))

            y_e_f32 = y_e.float() * cap_w.unsqueeze(-1)
            out_f32 = torch.zeros((N, D), device=dev, dtype=torch.float32)
            out_f32.index_add_(0, cap_tok.reshape(-1), y_e_f32.reshape(E * cap, D))
            out_flat = out_f32.to(x.dtype)

            with torch.no_grad():
                n_ass = float((w_en > 0.0).float().sum().item())
                n_kept = float((cap_w > 0.0).float().sum().item())
                drop_rate = max(0.0, 1.0 - n_kept / max(1.0, n_ass))
                # Count any PAD token that received nonzero routed weight (MUST BE 0!)
                if pad_mask is not None:
                    pad_sel = (v_mask[cap_tok] == 0.0) & (cap_w > 0.0)
                    pad_theft_count = int(pad_sel.sum().item())

        routed_out = out_flat.view(B, T, D)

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
            self._last_f_e_tensor = f_e.detach()
            loads = f_e.detach().cpu()
            self.last_expert_loads = [round(float(v), 5) for v in loads.tolist()]
            mean_l = float(loads.mean().clamp(min=1e-6).item())
            self.last_load_cv = round(float(loads.std(unbiased=False).item()) / mean_l, 4)
            self.last_drop_rate = round(float(drop_rate), 5)
            p_clip = loads.clamp(min=1e-9)
            ent = float(-(p_clip * p_clip.log()).sum().item())
            self.last_routing_entropy_norm = round(ent / max(1e-6, math.log(float(E))), 4)
            self.last_pad_theft_count = pad_theft_count

        return y_out, lb_loss, z_loss

    def forward(
        self,
        x: torch.Tensor,
        mlp_down_delta: tuple[torch.Tensor, torch.Tensor] | None = None,
        precision_override: str | None = None,
    ) -> torch.Tensor:
        eff_prec = (
            self._explicit_precision_override
            if self._has_explicit_precision
            else precision_override
        )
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
# 5. V4 Attention (QK-Norm + Dynamic YaRN), HuginnInject, CrossLayerAttnRes, MTP
# =====================================================================

class V4CausalAttentionBlock(nn.Module):
    """BF16 Causal Attention with per-head FP32 QK-Norm, Dynamic YaRN RoPE & MoE/SwiGLU."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        mlp: nn.Module,
        use_qk_norm: bool = True,
        use_dynamic_yarn: bool = True,
        yarn_train_len: int = 512,
        yarn_beta_fast: float = 16.0,
        yarn_beta_slow: float = 1.0,
        rope_base: float = 10000.0,
        attn_window: int | None = None,
        weight_dtype: torch.dtype = torch.bfloat16,
        out_init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.use_qk_norm = bool(use_qk_norm)
        self.use_dynamic_yarn = bool(use_dynamic_yarn)
        self.yarn_train_len = int(yarn_train_len)
        self.yarn_beta_fast = float(yarn_beta_fast)
        self.yarn_beta_slow = float(yarn_beta_slow)
        self.rope_base = float(rope_base)
        self.attn_window = attn_window

        self.norm1 = nn.RMSNorm(self.d_model)
        self.qkv = BF16Linear(self.d_model, 3 * self.d_model, bias=False, weight_dtype=weight_dtype)
        self.q_norm = nn.RMSNorm(self.d_head) if self.use_qk_norm else None
        self.k_norm = nn.RMSNorm(self.d_head) if self.use_qk_norm else None
        self.out_proj = BF16FastWeightLinear(
            self.d_model, self.d_model, bias=False, weight_dtype=weight_dtype, init_std=out_init_std
        )
        self.norm2 = nn.RMSNorm(self.d_model)
        self.mlp = mlp

    def _apply_qkn_and_rope(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        *,
        offset: int = 0,
        seq_len_total: int | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q.float()).to(q.dtype)
            k = self.k_norm(k.float()).to(k.dtype)
        q = apply_dynamic_yarn_rope(
            q,
            base=self.rope_base,
            offset=offset,
            train_len=self.yarn_train_len,
            beta_fast=self.yarn_beta_fast,
            beta_slow=self.yarn_beta_slow,
            seq_len_total=seq_len_total,
            enabled=self.use_dynamic_yarn,
        )
        k = apply_dynamic_yarn_rope(
            k,
            base=self.rope_base,
            offset=offset,
            train_len=self.yarn_train_len,
            beta_fast=self.yarn_beta_fast,
            beta_slow=self.yarn_beta_slow,
            seq_len_total=seq_len_total,
            enabled=self.use_dynamic_yarn,
        )
        return q, k

    def forward(
        self,
        x: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        precision_override: str | None = None,
        attn_o_delta: tuple[torch.Tensor, torch.Tensor] | None = None,
        mlp_down_delta: tuple[torch.Tensor, torch.Tensor] | None = None,
        seq_len_total: int | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        h = self.norm1(x.float()).to(x.dtype)
        q, k, v = self.qkv(h, precision_override=precision_override).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        q, k = self._apply_qkn_and_rope(q, k, offset=0, seq_len_total=seq_len_total)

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
        if isinstance(self.mlp, AuxLossFreeSparseMoE):
            m_out, lb_l, z_l = self.mlp.forward_with_aux(
                h2,
                pad_mask=attention_mask,
                mlp_down_delta=mlp_down_delta,
                precision_override=precision_override,
            )
            x = x + m_out
        else:
            x = x + self.mlp(h2, mlp_down_delta=mlp_down_delta, precision_override=precision_override)
            lb_l = x.new_zeros(())
            z_l = x.new_zeros(())
        return x, lb_l, z_l

    @torch.no_grad()
    def step_cached(
        self,
        x_step: torch.Tensor,
        kv_state: tuple[torch.Tensor, torch.Tensor] | None,
        *,
        offset: int,
        seq_len_total: int | torch.Tensor | None = None,
        precision_override: str | None = None,
        mutate_cache: bool = True,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Cached causal attention supporting BOTH ``L = 1`` AND parallel ``L > 1`` verify!"""
        B, L, D = x_step.shape
        h = self.norm1(x_step.float()).to(x_step.dtype)
        q, k, v = self.qkv(h, precision_override=precision_override).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.d_head).transpose(1, 2)

        q, k = self._apply_qkn_and_rope(q, k, offset=offset, seq_len_total=seq_len_total)

        if kv_state is None:
            k_buf, v_buf = k, v
            prev_len = 0
        else:
            prev_len = kv_state[0].shape[2]
            k_buf = torch.cat([kv_state[0], k], dim=2)
            v_buf = torch.cat([kv_state[1], v], dim=2)

        if self.attn_window is not None and k_buf.shape[2] > self.attn_window:
            k_use = k_buf[:, :, -self.attn_window :]
            v_use = v_buf[:, :, -self.attn_window :]
        else:
            k_use, v_use = k_buf, v_buf

        if L == 1:
            y = F.scaled_dot_product_attention(q, k_use, v_use, is_causal=False)
        else:
            # Causal mask for L query tokens against `prev_len + L` keys
            total_k = k_use.shape[2]
            q_pos = torch.arange(total_k - L, total_k, device=x_step.device).unsqueeze(1)
            k_pos = torch.arange(total_k, device=x_step.device).unsqueeze(0)
            allowed = k_pos <= q_pos
            if self.attn_window is not None:
                allowed = allowed & ((q_pos - k_pos) < int(self.attn_window))
            y = F.scaled_dot_product_attention(
                q, k_use, v_use, attn_mask=allowed.view(1, 1, L, total_k), is_causal=False
            )

        y = y.to(x_step.dtype).transpose(1, 2).reshape(B, L, D)
        x_out = x_step + self.out_proj(y, precision_override=precision_override)
        h2 = self.norm2(x_out.float()).to(x_out.dtype)
        m_out = (
            self.mlp.forward_with_aux(h2, precision_override=precision_override)[0]
            if isinstance(self.mlp, AuxLossFreeSparseMoE)
            else self.mlp(h2, precision_override=precision_override)
        )
        new_kv = (k_buf, v_buf) if mutate_cache else (kv_state if kv_state is not None else (k, v))
        return x_out + m_out, new_kv


class HuginnInject(nn.Module):
    """Huginn Prelude-to-Core state adapter: ``W_inj [RMSNorm(s); RMSNorm(h_pre)] + e_loop[r]``.

    Initialized with ``W_inj = [0.5 I_D, 0.5 I_D]`` and ``loop_step_proj = 0.0`` so Step 0
    preserves ``RMSNorm(h_prelude)`` smoothly while providing nonzero Step-0 gradients on
    every parameter for ANY recurrence depth ``R in {1, 2, 3, 4}`` (zero dead rows!).
    """

    def __init__(self, d_model: int, *, weight_dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.norm_state = nn.RMSNorm(self.d_model)
        self.norm_pre = nn.RMSNorm(self.d_model)
        self.proj = BF16Linear(2 * self.d_model, self.d_model, bias=False, weight_dtype=weight_dtype)
        with torch.no_grad():
            eye = torch.eye(self.d_model, dtype=torch.float32) * 0.5
            self.proj.weight.copy_(torch.cat([eye, eye], dim=1).to(self.proj.weight.dtype))
        # Continuous sinusoidal loop-step embedding (FP32, 0.0 init, nonzero features for all r>=1!)
        self.loop_step_proj = nn.Linear(2, self.d_model, bias=False)
        nn.init.zeros_(self.loop_step_proj.weight)

    def forward(
        self,
        s_prev: torch.Tensor,
        h_prelude: torch.Tensor,
        loop_idx: int,
        *,
        precision_override: str | None = None,
    ) -> torch.Tensor:
        ns = self.norm_state(s_prev.float()).to(s_prev.dtype)
        np_ = self.norm_pre(h_prelude.float()).to(s_prev.dtype)
        cat = torch.cat([ns, np_], dim=-1)
        z = self.proj(cat, precision_override=precision_override)
        # r_num >= 1 -> both sin and cos are strictly nonzero even when R == 1!
        r_num = float(loop_idx + 1)
        feat = torch.tensor(
            [math.sin(0.5 * r_num), math.cos(0.5 * r_num)],
            device=s_prev.device,
            dtype=torch.float32,
        )
        e_loop = self.loop_step_proj(feat).to(z.dtype).view(1, 1, self.d_model)
        return z + e_loop


class CrossLayerAttnRes(nn.Module):
    """Zero-gated depth-axis softmax readout over dynamic layer taps ``[h_L3, h_pre, *h_core_r]``.

    Mathematical guarantees:
      1. **Exact ``Step-0 max diff == 0.000000``:** All depth logits start at ``0.0``, so
         ``centered_w = softmax(scores, dim=depth) - (1 / M) == 0.0`` identically at Step 0!
      2. **100% Live Step-0 Gradients:** Because ``d(softmax)/d(scores) != 0`` at ``scores == 0``,
         EVERY parameter (``w_key``, ``w_dot``, ``gate_proj``) receives a strictly non-zero
         gradient on the VERY FIRST backward pass without needing an optimizer warm-up step!
      3. **Variable-``R`` Safe:** Accepts ANY dynamic tap list ``M >= 2`` (``R in {1, 2, 3, 4}``)
         and is strictly token-local across depth (zero extra KV cache during AR/speculative decode!).
    """

    def __init__(self, d_model: int, n_heads: int = 16) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"CrossLayerAttnRes d_model={d_model} must divide by n_heads={n_heads}")
        self.d_head = self.d_model // self.n_heads
        # Strictly FP32 (~9.2K params at D=512, H=16)
        self.w_key = nn.Parameter(torch.zeros((self.n_heads, self.d_head), dtype=torch.float32))
        self.w_dot = nn.Parameter(torch.zeros((self.n_heads, self.d_head), dtype=torch.float32))
        self.gate_proj = nn.Linear(self.d_model, self.n_heads, bias=False)
        nn.init.zeros_(self.gate_proj.weight)

    def forward(self, h_cur: torch.Tensor, taps: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(taps) < 2:
            return h_cur
        B, T, D = h_cur.shape
        M = len(taps)
        H, dh = self.n_heads, self.d_head

        H_stack = torch.stack([t.float() for t in taps], dim=2)  # [B, T, M, D]
        H_norm = F.rms_norm(H_stack, (D,), eps=1e-6)
        h_cur_norm = F.rms_norm(h_cur.float(), (D,), eps=1e-6).unsqueeze(2)  # [B, T, 1, D]

        H_nh = H_norm.view(B, T, M, H, dh)
        hc_nh = h_cur_norm.view(B, T, 1, H, dh)

        scores = (
            (H_nh * self.w_key.view(1, 1, 1, H, dh)).sum(dim=-1)
            + (H_nh * hc_nh * self.w_dot.view(1, 1, 1, H, dh)).sum(dim=-1)
            + self.gate_proj(H_norm)
        ) / math.sqrt(float(dh))  # [B, T, M, H]

        weights = F.softmax(scores, dim=2) - (1.0 / float(M))  # Exact 0.0 at Step 0!
        H_heads = H_stack.view(B, T, M, H, dh)
        delta = (weights.unsqueeze(-1) * H_heads).sum(dim=2).reshape(B, T, D)
        return h_cur + delta.to(h_cur.dtype)


class MTPModule(nn.Module):
    """Sequential Multi-Token Prediction (MTP) lookahead module sharing the tied LM head.

    ``u_t^{(k)} = W_eh [RMSNorm(h_t^{(k-1)}); RMSNorm(E(x_{t+k}))]``

    Supports two modes:
      - ``block_type="swiglu"`` (v4.0 default per signed-off blueprint): stateless residual
        ``h_t^{(k)} = u_t^{(k)} + BF16SwiGLU_k(RMSNorm(u_t^{(k)}))`` — 100% exact train/decode
        equivalence with ZERO extra MTP KV caches to sync or rewind!
      - ``block_type="attn"`` (optional ablation): causal ``V4CausalAttentionBlock`` with
        synced/rewound MTP KV cache inside ``V4CachedRunner``.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_hid: int,
        *,
        block_type: Literal["swiglu", "attn"] = "swiglu",
        use_qk_norm: bool = True,
        use_dynamic_yarn: bool = True,
        yarn_train_len: int = 512,
        rope_base: float = 10000.0,
        weight_dtype: torch.dtype = torch.bfloat16,
        down_init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.block_type = str(block_type)
        self.norm_h = nn.RMSNorm(self.d_model)
        self.norm_e = nn.RMSNorm(self.d_model)
        self.eh_proj = BF16Linear(2 * self.d_model, self.d_model, bias=False, weight_dtype=weight_dtype)
        if self.block_type == "swiglu":
            self.norm_ffn = nn.RMSNorm(self.d_model)
            self.ffn = BF16SwiGLU(
                self.d_model, int(ffn_hid), weight_dtype=weight_dtype, down_init_std=down_init_std
            )
            self.block = None
        elif self.block_type == "attn":
            self.norm_ffn = None
            self.ffn = None
            self.block = V4CausalAttentionBlock(
                d_model=self.d_model,
                n_heads=n_heads,
                mlp=BF16SwiGLU(
                    self.d_model, int(ffn_hid), weight_dtype=weight_dtype, down_init_std=down_init_std
                ),
                use_qk_norm=use_qk_norm,
                use_dynamic_yarn=use_dynamic_yarn,
                yarn_train_len=yarn_train_len,
                rope_base=rope_base,
                weight_dtype=weight_dtype,
                out_init_std=down_init_std,
            )
        else:
            raise ValueError(f"Unknown MTP block_type: {block_type!r}")

    def fuse(
        self,
        h_prev: torch.Tensor,
        tok_emb: torch.Tensor,
        *,
        precision_override: str | None = None,
    ) -> torch.Tensor:
        nh = self.norm_h(h_prev.float()).to(tok_emb.dtype)
        ne = self.norm_e(tok_emb.float()).to(tok_emb.dtype)
        return self.eh_proj(torch.cat([nh, ne], dim=-1), precision_override=precision_override)

    def forward(
        self,
        h_prev: torch.Tensor,
        tok_emb: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        precision_override: str | None = None,
        seq_len_total: int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        u = self.fuse(h_prev, tok_emb, precision_override=precision_override)
        if self.block_type == "swiglu":
            assert self.norm_ffn is not None and self.ffn is not None
            return u + self.ffn(
                self.norm_ffn(u.float()).to(u.dtype), precision_override=precision_override
            )
        assert self.block is not None
        h_out, _, _ = self.block(
            u,
            attention_mask=attention_mask,
            precision_override=precision_override,
            seq_len_total=seq_len_total,
        )
        return h_out

    @torch.no_grad()
    def step_cached(
        self,
        h_prev: torch.Tensor,
        tok_emb: torch.Tensor,
        kv_state: tuple[torch.Tensor, torch.Tensor] | None,
        *,
        offset: int,
        seq_len_total: int | torch.Tensor | None = None,
        precision_override: str | None = None,
        mutate_cache: bool = True,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        u = self.fuse(h_prev, tok_emb, precision_override=precision_override)
        if self.block_type == "swiglu":
            assert self.norm_ffn is not None and self.ffn is not None
            h_out = u + self.ffn(
                self.norm_ffn(u.float()).to(u.dtype), precision_override=precision_override
            )
            return h_out, None
        assert self.block is not None
        return self.block.step_cached(
            u,
            kv_state,
            offset=offset,
            seq_len_total=seq_len_total,
            precision_override=precision_override,
            mutate_cache=mutate_cache,
        )


# =====================================================================
# 6. Moonlight RMS-Matched BF16 Muon + FP32 Zero-WD Router/Wreath AdamW
# =====================================================================

def partition_v4_muon_params(
    model: nn.Module,
    min_matrix_dim: int = 8,
) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
    """Partitions unique trainable params into:
      1. ``muon_params``: 2D hidden weights + 3D MoE experts (WD=0.01, Moonlight RMS scale).
      2. ``adamw_decay_params``: non-Muon 2D weights requiring WD (usually empty).
      3. ``adamw_zero_wd_params``: FP32 routers, embeddings, norms, biases, Wreath gears,
         AttnRes, conv/gates, probes, conf/abstain heads (STRICT ``weight_decay = 0.0``!).
    """
    muon_params: list[nn.Parameter] = []
    adamw_decay_params: list[nn.Parameter] = []
    adamw_zero_wd_params: list[nn.Parameter] = []
    seen: set[int] = set()

    zero_wd_substrings = (
        "emb",
        "head",
        "norm",
        "router",
        "probe",
        "c_probes",
        "alpha_proj",
        "beta_proj",
        "conv",
        "c_beta",
        "w_clk",
        "w_hh",
        "c_hh",
        "c_k",
        "c_v",
        "c_out",
        "clk_out_proj",
        "conf_head",
        "abstain_head",
        "loop_step_proj",
        "attn_res",
    )

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen:
            continue
        seen.add(pid)
        lname = name.lower()
        is_zero_wd = (param.ndim < 2) or any(sub in lname for sub in zero_wd_substrings)
        if is_zero_wd:
            adamw_zero_wd_params.append(param)
        elif param.ndim == 2 and min(param.shape[0], param.shape[1]) >= min_matrix_dim:
            muon_params.append(param)
        elif param.ndim == 3 and min(param.shape[1], param.shape[2]) >= min_matrix_dim:
            muon_params.append(param)
        else:
            adamw_decay_params.append(param)
    return muon_params, adamw_decay_params, adamw_zero_wd_params


class MoonlightBF16MuonAdamW(torch.optim.Optimizer):
    """Moonlight RMS-Matched BF16 Single-Buffer Muon + FP32 Zero-WD Router/Wreath AdamW.

    Uses Moonlight's AdamW-RMS-matched matrix update (Liu et al., 2025, arXiv:2502.16982):
        ``Delta W = -lr * 0.2 * sqrt(max(r, c)) * NS5(B_t) - lr * wd * W``
    with unbiased IEEE-754 bitwise stochastic rounding in BF16 and optional ``uP`` width scaling.
    Supports ``scale_mode="v3"`` (``sqrt(max(1, r/c))``) cleanly for 12M v3-baseline ablations.
    """

    def __init__(
        self,
        param_groups: list[dict[str, Any]],
        lr: float = 1.0e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        bf16_momentum: bool = True,
        stochastic_rounding: bool = True,
        scale_mode: Literal["moonlight", "v3"] = "moonlight",
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            use_muon=False,
            bf16_momentum=bf16_momentum,
            stochastic_rounding=stochastic_rounding,
            scale_mode=scale_mode,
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
            scale_mode = str(group.get("scale_mode", "moonlight"))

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
                        buf_dtype = (
                            torch.bfloat16
                            if (bf16_mom and p.dtype == torch.bfloat16)
                            else torch.float32
                        )
                        state["momentum_buffer"] = torch.zeros_like(p, dtype=buf_dtype)
                    buf = state["momentum_buffer"]

                    g_f32 = g.float()
                    buf_f32 = buf.float().mul_(mom).add_(g_f32)
                    if buf.dtype == torch.bfloat16:
                        buf.copy_(
                            bf16_stochastic_round(buf_f32) if use_sr else buf_f32.to(torch.bfloat16)
                        )
                    else:
                        buf.copy_(buf_f32)

                    upd_in = g_f32.add(buf_f32, alpha=mom) if nesterov else buf_f32
                    ortho = zeropower_via_newtonschulz5_batched(upd_in, steps=ns_steps)
                    rows, cols = float(p.shape[-2]), float(p.shape[-1])
                    if scale_mode == "moonlight":
                        scale = 0.2 * math.sqrt(max(rows, cols))
                    else:
                        scale = math.sqrt(max(1.0, rows / max(1.0, cols)))

                    p_f32 = p.float()
                    if wd != 0.0:
                        p_f32.mul_(1.0 - lr * wd)
                    p_f32.add_(ortho, alpha=-lr * scale)

                    if p.dtype == torch.bfloat16:
                        p.copy_(
                            bf16_stochastic_round(p_f32) if use_sr else p_f32.to(torch.bfloat16)
                        )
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
                        p.copy_(
                            bf16_stochastic_round(p_f32) if use_sr else p_f32.to(torch.bfloat16)
                        )
                    else:
                        p.copy_(p_f32.to(p.dtype))
        return loss


def build_v4_optimizer(
    model: nn.Module,
    *,
    lr: float = 1.0e-3,
    muon_lr: float | None = None,
    weight_decay: float = 0.01,
    bf16_momentum: bool = True,
    stochastic_rounding: bool = True,
    scale_mode: Literal["moonlight", "v3"] = "moonlight",
    mup_base_width: int | None = None,
) -> MoonlightBF16MuonAdamW:
    """Constructs Moonlight RMS-matched ``MoonlightBF16MuonAdamW`` with FP32 zero-WD router group."""
    m_params, a_decay, a_zero = partition_v4_muon_params(model)
    # Moonlight RMS matching enables unified `muon_lr == lr`; v3 mode uses `lr * 5.0`
    if muon_lr is not None:
        eff_muon_lr = float(muon_lr)
    else:
        eff_muon_lr = float(lr) if scale_mode == "moonlight" else float(lr * 5.0)

    width_scale = 1.0
    if mup_base_width is not None and hasattr(model, "config"):
        d_m = float(getattr(model.config, "d_model", mup_base_width))
        width_scale = min(1.0, float(mup_base_width) / max(1.0, d_m))

    groups: list[dict[str, Any]] = []
    if m_params:
        groups.append(
            {
                "name": "muon_hidden_and_experts",
                "params": m_params,
                "use_muon": True,
                "lr": eff_muon_lr,
                "momentum": 0.95,
                "nesterov": True,
                "ns_steps": 5,
                "weight_decay": float(weight_decay),
                "bf16_momentum": bf16_momentum,
                "stochastic_rounding": stochastic_rounding,
                "scale_mode": scale_mode,
            }
        )
    if a_decay:
        groups.append(
            {
                "name": "adamw_decay",
                "params": a_decay,
                "use_muon": False,
                "lr": float(lr) * width_scale,
                "betas": (0.9, 0.95),
                "weight_decay": float(weight_decay),
                "stochastic_rounding": stochastic_rounding,
            }
        )
    if a_zero:
        groups.append(
            {
                "name": "adamw_zero_wd_routers_wreath_norms",
                "params": a_zero,
                "use_muon": False,
                "lr": float(lr) * width_scale,
                "betas": (0.9, 0.95),
                "weight_decay": 0.0,
                "stochastic_rounding": stochastic_rounding,
            }
        )
    return MoonlightBF16MuonAdamW(
        groups,
        lr=float(lr),
        weight_decay=float(weight_decay),
        bf16_momentum=bf16_momentum,
        stochastic_rounding=stochastic_rounding,
        scale_mode=scale_mode,
    )


# =====================================================================
# 7. PhilosopherV4Config & Presets (500M Flagship, 12M Ablations, Smoke)
# =====================================================================

@dataclass
class PhilosopherV4Config:
    """Configuration for Philosopher v4.0 Huginn + DeltaProduct + AuxFree-MoE + Wreath + MTP."""

    preset_name: str = "v4_500m_moe_wreath"
    arch_type: str = "ar"
    precision: Literal["fp32", "bf16", "fp8_sim"] = "bf16"
    use_bf16_weights: bool = True
    gradient_checkpointing: bool = True

    # Vocabulary & special IDs (0..7 + atomic <tool>/<obs> IDs)
    vocab_size: int = 8192
    mod_vocab_size: int = 0
    pad_token_id: int = PAD_TOKEN_ID
    mask_token_id: int = MASK_TOKEN_ID
    bos_token_id: int = BOS_TOKEN_ID
    eos_token_id: int = EOS_TOKEN_ID
    think_start_id: int = THINK_START_ID
    think_end_id: int = THINK_END_ID
    ans_start_id: int = ANS_START_ID
    ans_end_id: int = ANS_END_ID
    tool_start_id: int = -1
    tool_end_id: int = -1
    obs_start_id: int = -1
    obs_end_id: int = -1
    max_seq_len: int = 2048
    think_len: int = 48
    ans_len: int = 16

    # Huginn Prelude / Recurrent Core / Coda Topology (`12U -> 16Eff` at R=2)
    d_model: int = 512
    n_heads: int = 16
    n_prelude: int = 6
    n_core: int = 4
    n_coda: int = 2
    core_repeats: int = 2  # Default R=2 during train/eval; configurable R in {1..4} at test time
    use_huginn_core: bool = True
    tie_embeddings: bool = True
    emb_init_std: float = 0.02

    # Per-unique-layer mixer roles (`len == n_prelude + n_core + n_coda`)
    # Exact flagship: Prelude [DP, CRT, Swap, Attn, DP, Swap] + Core [DP, Attn, DP, DP] + Coda [DP, Attn]
    attn_layers: tuple[int, ...] = (3, 7, 11)
    wreath_clk_layers: tuple[int, ...] = (1,)
    wreath_swap_layers: tuple[int, ...] = (2, 5)
    allow_unsafe_wreath_loop: bool = False  # Strictly False except for `A3_bad_loop_wreath` negative control!

    # QK-Norm & Dynamic YaRN RoPE
    use_qk_norm: bool = True
    use_dynamic_yarn: bool = True
    yarn_train_len: int = 512
    yarn_beta_fast: float = 16.0
    yarn_beta_slow: float = 1.0
    rope_base: float = 10000.0
    attn_window: int | None = None

    # DeltaProduct (`n_h = 2`, `beta <= 1.98`)
    delta_n_h: int = 2
    delta_beta_max: float = 1.98
    prelude_std_alpha_max: float | None = 0.45
    core_std_alpha_max: float | None = 0.995
    scan_chunk_size: int = 32

    # Cross-Layer AttnRes at final Coda block
    use_attn_res: bool = True
    prelude_tap_layer: int = 3

    # DeepSeek-V3 Aux-Loss-Free Sparse SwiGLU MoE
    use_moe: bool = True
    moe_aux_loss_free: bool = True
    moe_n_experts: int = 24
    moe_top_k: int = 2
    moe_d_exp: int = 1056
    moe_d_shared: int = 384
    moe_capacity_factor: float = 2.0
    moe_seq_aux_weight: float = 1e-4
    moe_aux_lb_weight: float = 0.0  # 0.0 when aux_loss_free=True; 0.02 for v3 ablation!
    moe_z_loss_weight: float = 0.0  # 0.0 when aux_loss_free=True; 0.001 for v3 ablation!
    moe_bias_gamma: float = 1e-3
    moe_eval_micro_chunk_size: int = 8
    mlp_hid: int = 1024  # Used only if use_moe=False

    # Wreath v1.2 settings (strictly unlooped Prelude!)
    use_wreath: bool = True
    wreath_clk_mode: Literal["crt_dials", "householder_torus", "none"] = "crt_dials"
    wreath_swap_mode: Literal["unsigned_householder", "signed_householder", "none"] = "unsigned_householder"
    clk_wreath_heads: int = 8
    swap_wreath_heads: int = 8
    clock_moduli: tuple[int, ...] = (4, 3)
    d_swap: int = 4
    n_swap_reflections: int = 2
    wreath_alpha_one: bool = True
    snap_mode: Literal["op_boundary", "fixed_chunk", "token", "none"] = "op_boundary"
    snap_chunk_size: int | None = 8
    snap_boundary_token_ids: tuple[int, ...] = ()

    # Multi-Token Prediction (MTP D = 2, Stateless Residual SwiGLU default per blueprint)
    mtp_depth: int = 2
    mtp_block_type: Literal["swiglu", "attn"] = "swiglu"
    mtp_ffn_hid: int = 1728
    mtp_loss_weight: float = 0.30

    # Auxiliary heads (compatible with v2/v3 probes, U2 conf, native abstention)
    enable_probes: bool = True
    probe_n_vals: int = 12
    enable_confidence_head: bool = True
    conf_detach_backbone: bool = True
    enable_abstention_head: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must divide by n_heads ({self.n_heads})")
        self.attn_layers = tuple(int(i) for i in self.attn_layers)
        self.wreath_clk_layers = tuple(int(i) for i in self.wreath_clk_layers)
        self.wreath_swap_layers = tuple(int(i) for i in self.wreath_swap_layers)
        self.clock_moduli = tuple(int(m) for m in self.clock_moduli)
        self.snap_boundary_token_ids = tuple(int(t) for t in self.snap_boundary_token_ids)

        if self.n_prelude < 0 or self.n_core < 0 or self.n_coda < 0:
            raise ValueError("n_prelude, n_core, n_coda must be non-negative")
        if self.n_unique_blocks <= 0:
            raise ValueError("Total unique blocks must be >= 1")
        if self.core_repeats < 1:
            raise ValueError("core_repeats must be >= 1")

        # Hard Architectural Firewall: Wreath gears MUST reside strictly in unlooped Prelude!
        if self.use_wreath and self.use_huginn_core and self.core_repeats > 1 and not self.allow_unsafe_wreath_loop:
            core_lo = self.n_prelude
            core_hi = self.n_prelude + self.n_core
            for w_idx in self.wreath_clk_layers + self.wreath_swap_layers:
                if core_lo <= w_idx < core_hi:
                    raise ValueError(
                        f"Wreath unlooped invariant violated: Wreath layer U{w_idx} sits inside "
                        f"Recurrent Core [{core_lo}, {core_hi}) with core_repeats={self.core_repeats}! "
                        "Looping Wreath applies G^2 interference (exp3 M2b -9.34 pp). Keep Wreath in Prelude L0..L(n_prelude-1)."
                    )

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    @property
    def n_unique_blocks(self) -> int:
        return int(self.n_prelude + self.n_core + self.n_coda)

    @property
    def n_layers(self) -> int:
        """Effective depth at configured ``core_repeats`` (e.g. 6 + 4*2 + 2 = 16)."""
        reps = int(self.core_repeats) if (self.use_huginn_core and self.n_core > 0) else 1
        return int(self.n_prelude + self.n_core * reps + self.n_coda)

    @property
    def is_dual_stream(self) -> bool:
        return False

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PhilosopherV4Config":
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
        return PhilosopherV2Config(
            arch_type="ar",
            precision="fp32",
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_layers=self.n_unique_blocks,
            n_unique_blocks=self.n_unique_blocks,
            loop_repeats=1,
            mlp_mult=0.25,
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
            std_alpha_max=self.prelude_std_alpha_max,
            wreath_alpha_one=self.wreath_alpha_one,
            snap_mode=self.snap_mode,
            snap_chunk_size=self.snap_chunk_size,
            snap_boundary_token_ids=self.snap_boundary_token_ids,
            scan_chunk_size=16,
        )


def _sync_v4_tokenizer_kwargs(tokenizer: Any | None, vocab_size: int) -> dict[str, Any]:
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
            "tool_start_id",
            "tool_end_id",
            "obs_start_id",
            "obs_end_id",
        ):
            val = getattr(tokenizer, attr, None)
            if val is not None:
                kw[attr] = int(val)
        b_ids = getattr(tokenizer, "boundary_token_ids", None)
        if b_ids is not None:
            kw["snap_boundary_token_ids"] = tuple(int(x) for x in b_ids)
    return kw


def preset_v4_500m_moe_wreath(
    *,
    tokenizer: Any | None = None,
    vocab_size: int = 8192,
    **overrides: Any,
) -> PhilosopherV4Config:
    """Flagship ``~501.6M`` unique (``~67.1M`` 1-pass / ``~88.3M`` ``R=2`` active) v4.0 MoE+Wreath."""
    kw = _sync_v4_tokenizer_kwargs(tokenizer, vocab_size)
    kw.update(
        preset_name="v4_500m_moe_wreath",
        d_model=512,
        n_heads=16,
        n_prelude=6,
        n_core=4,
        n_coda=2,
        core_repeats=2,
        use_huginn_core=True,
        attn_layers=(3, 7, 11),
        wreath_clk_layers=(1,),
        wreath_swap_layers=(2, 5),
        prelude_tap_layer=3,
        use_qk_norm=True,
        use_dynamic_yarn=True,
        yarn_train_len=512,
        delta_n_h=2,
        delta_beta_max=1.98,
        prelude_std_alpha_max=0.45,
        core_std_alpha_max=0.995,
        scan_chunk_size=32,
        use_attn_res=True,
        use_moe=True,
        moe_aux_loss_free=True,
        moe_n_experts=24,
        moe_top_k=2,
        moe_d_exp=1056,
        moe_d_shared=384,
        moe_capacity_factor=2.0,
        moe_seq_aux_weight=1e-4,
        moe_aux_lb_weight=0.0,
        moe_z_loss_weight=0.0,
        moe_bias_gamma=1e-3,
        use_wreath=True,
        clk_wreath_heads=8,
        swap_wreath_heads=8,
        mtp_depth=2,
        mtp_block_type="swiglu",
        mtp_ffn_hid=1728,
        mtp_loss_weight=0.30,
        precision="bf16",
        use_bf16_weights=True,
        gradient_checkpointing=True,
    )
    kw.update(overrides)
    return PhilosopherV4Config(**kw)


def preset_v4_12m_moe_wreath_proxy(
    *,
    tokenizer: Any | None = None,
    vocab_size: int = 8192,
    ablation_arm: str = "A3_full_v4_huginn_mtp_yarn",
    **overrides: Any,
) -> PhilosopherV4Config:
    """``~12.2M`` 3-seed micro-ablation presets matching the exact ``12U -> 16Eff`` flagship topology.

    Supported ``ablation_arm`` values for Part 12A:
      - ``A0_v3_baseline``: v3-style Switch-LB MoE, no QK-Norm, no YaRN, DeltaNet ``n_h=1``, no Huginn, no AttnRes, no MTP.
      - ``A1_auxfree_qk_moonlight``: + Aux-Loss-Free MoE + QK-Norm (pair with Moonlight Muon).
      - ``A2_plus_deltaproduct_nh2``: + DeltaProduct ``n_h=2, beta<=1.98``.
      - ``A3_full_v4_huginn_mtp_yarn``: Full v4.0 (+ Huginn ``R=2`` + CrossLayerAttnRes + MTP ``D=2`` + Dynamic YaRN).
      - ``A3_bad_loop_wreath``: Negative control placing Wreath gears inside the looped core (verifies Prelude firewall!).
    """
    kw = _sync_v4_tokenizer_kwargs(tokenizer, vocab_size)
    # Base 12M geometry (`~12.2M` unique at V=8192)
    kw.update(
        preset_name=f"v4_12m_{ablation_arm}",
        d_model=160,
        n_heads=8,  # d_head = 20
        n_prelude=6,
        n_core=4,
        n_coda=2,
        core_repeats=2,
        use_huginn_core=True,
        attn_layers=(3, 7, 11),
        wreath_clk_layers=(1,),
        wreath_swap_layers=(2, 5),
        prelude_tap_layer=3,
        use_qk_norm=True,
        use_dynamic_yarn=True,
        yarn_train_len=256,
        delta_n_h=2,
        delta_beta_max=1.98,
        prelude_std_alpha_max=0.45,
        core_std_alpha_max=0.995,
        scan_chunk_size=32,
        use_attn_res=True,
        use_moe=True,
        moe_aux_loss_free=True,
        moe_n_experts=8,
        moe_top_k=2,
        moe_d_exp=176,
        moe_d_shared=64,
        moe_capacity_factor=2.0,
        moe_seq_aux_weight=1e-4,
        moe_aux_lb_weight=0.0,
        moe_z_loss_weight=0.0,
        moe_bias_gamma=1e-3,
        use_wreath=True,
        clk_wreath_heads=4,
        swap_wreath_heads=4,
        mtp_depth=2,
        mtp_block_type="swiglu",
        mtp_ffn_hid=544,
        mtp_loss_weight=0.30,
        precision="bf16",
        use_bf16_weights=True,
        gradient_checkpointing=False,
    )
    if ablation_arm == "A0_v3_baseline":
        kw.update(
            use_huginn_core=False,
            core_repeats=1,
            use_qk_norm=False,
            use_dynamic_yarn=False,
            delta_n_h=1,
            delta_beta_max=1.0,
            core_std_alpha_max=0.45,
            use_attn_res=False,
            moe_aux_loss_free=False,
            moe_seq_aux_weight=0.0,
            moe_aux_lb_weight=0.02,
            moe_z_loss_weight=0.001,
            mtp_depth=0,
            moe_d_exp=192,
        )
    elif ablation_arm == "A1_auxfree_qk_moonlight":
        kw.update(
            use_huginn_core=False,
            core_repeats=1,
            use_qk_norm=True,
            use_dynamic_yarn=False,
            delta_n_h=1,
            delta_beta_max=1.0,
            use_attn_res=False,
            moe_aux_loss_free=True,
            mtp_depth=0,
            moe_d_exp=192,
        )
    elif ablation_arm == "A2_plus_deltaproduct_nh2":
        kw.update(
            use_huginn_core=False,
            core_repeats=1,
            use_qk_norm=True,
            use_dynamic_yarn=False,
            delta_n_h=2,
            delta_beta_max=1.98,
            use_attn_res=False,
            moe_aux_loss_free=True,
            mtp_depth=0,
            moe_d_exp=188,
        )
    elif ablation_arm == "A3_bad_loop_wreath":
        # Negative control: puts Wreath CRT/Swap inside the looped Core [2..6) so R=2 applies G^2!
        kw.update(
            n_prelude=2,
            n_core=6,
            n_coda=4,
            core_repeats=2,
            use_huginn_core=True,
            attn_layers=(1, 5, 11),
            wreath_clk_layers=(2,),
            wreath_swap_layers=(3, 6),
            prelude_tap_layer=1,
            allow_unsafe_wreath_loop=True,
        )
    elif ablation_arm != "A3_full_v4_huginn_mtp_yarn":
        raise ValueError(f"Unknown 12M ablation_arm: {ablation_arm!r}")

    kw.update(overrides)
    return PhilosopherV4Config(**kw)


def preset_v4_smoke(
    *,
    tokenizer: Any | None = None,
    vocab_size: int = 512,
    **overrides: Any,
) -> PhilosopherV4Config:
    """Tiny ``~0.48M`` CPU/CI preset exercising EVERY v4.0 component in ``< 2s``."""
    kw = _sync_v4_tokenizer_kwargs(tokenizer, vocab_size)
    kw.update(
        preset_name="v4_smoke",
        d_model=64,
        n_heads=4,  # d_head = 16
        n_prelude=3,  # U0=CRT, U1=Swap, U2=Attn (strictly unlooped!)
        n_core=2,     # U3(C0)=DeltaProduct, U4(C1)=Attn (looped R=2!)
        n_coda=1,     # U5(D0)=Attn + CrossLayerAttnRes
        core_repeats=2,
        use_huginn_core=True,
        attn_layers=(2, 4, 5),
        wreath_clk_layers=(0,),
        wreath_swap_layers=(1,),
        prelude_tap_layer=2,
        use_qk_norm=True,
        use_dynamic_yarn=True,
        yarn_train_len=32,
        delta_n_h=2,
        delta_beta_max=1.98,
        prelude_std_alpha_max=0.45,
        core_std_alpha_max=0.995,
        scan_chunk_size=16,
        use_attn_res=True,
        use_moe=True,
        moe_aux_loss_free=True,
        moe_n_experts=4,
        moe_top_k=2,
        moe_d_exp=48,
        moe_d_shared=32,
        moe_capacity_factor=2.0,
        use_wreath=True,
        clk_wreath_heads=2,
        swap_wreath_heads=2,
        mtp_depth=2,
        mtp_block_type="swiglu",
        mtp_ffn_hid=128,
        mtp_loss_weight=0.30,
        precision="fp32",
        use_bf16_weights=False,
        gradient_checkpointing=False,
    )
    kw.update(overrides)
    return PhilosopherV4Config(**kw)


# =====================================================================
# 8. Supervision Helpers: Search-R1 <obs> Loss Mask, Bounded DFT, Budget Valve
# =====================================================================

def build_v4_loss_mask(
    token_ids: Sequence[int] | torch.Tensor,
    *,
    prompt_len: int,
    obs_start_id: int,
    obs_end_id: int,
    pad_token_id: int = PAD_TOKEN_ID,
    shifted_targets: bool = True,
) -> torch.Tensor:
    """Search-R1 loss mask for a 1D full token sequence ``seq = [x_0, ..., x_L]``.

    - Sets ``0.0`` strictly on prompt tokens, ``<obs>...</obs>`` tokens (inclusive of both
      ``<obs>`` and ``</obs>``), and ``<PAD>`` tokens.
    - Sets ``1.0`` strictly on ALL model-emitted tokens, including 100% supervision on
      ``<think>``, ``</think>``, ``<tool>``, ``</tool>``, ``<ans>``, ``</ans>``, and ``<EOS>``.
    - If ``shifted_targets=True`` (default), returns length ``len(seq) - 1`` aligned with
      ``target_ids = seq[1:]``; otherwise returns length ``len(seq)`` aligned with ``seq``.
    """
    seq = token_ids.tolist() if isinstance(token_ids, torch.Tensor) else [int(t) for t in token_ids]
    n = len(seq)
    if n == 0:
        return torch.zeros((0,), dtype=torch.float32)

    tok_mask = [0.0] * n
    in_obs = False
    p_len = max(0, int(prompt_len))
    for i, tid in enumerate(seq):
        if tid == int(pad_token_id):
            tok_mask[i] = 0.0
            continue
        if i < p_len:
            tok_mask[i] = 0.0
            continue
        if obs_start_id >= 0 and tid == int(obs_start_id):
            in_obs = True
            tok_mask[i] = 0.0
            continue
        if in_obs:
            tok_mask[i] = 0.0
            if obs_end_id >= 0 and tid == int(obs_end_id):
                in_obs = False
            continue
        tok_mask[i] = 1.0

    if shifted_targets:
        return torch.tensor(tok_mask[1:], dtype=torch.float32)
    return torch.tensor(tok_mask, dtype=torch.float32)


def compute_v4_lm_loss(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    loss_weights: torch.Tensor,
    *,
    use_bounded_dft: bool = False,
    dft_p_min: float = 0.06,
) -> torch.Tensor:
    """Computes masked LM cross-entropy, with optional Bounded DFT ``sg(clip(p_t, 0.06, 1.0))``."""
    V = logits.shape[-1]
    flat_logits = logits.float().reshape(-1, V)
    flat_tgt = target_ids.reshape(-1)
    flat_w = loss_weights.float().reshape(-1)
    ce = F.cross_entropy(flat_logits, flat_tgt, reduction="none")
    if use_bounded_dft:
        with torch.no_grad():
            log_p = F.log_softmax(flat_logits, dim=-1)
            p_t = log_p.gather(-1, flat_tgt.unsqueeze(-1)).squeeze(-1).exp()
            dft_scale = p_t.clamp(min=float(dft_p_min), max=1.0)
        ce = ce * dft_scale
    return (ce * flat_w).sum() / flat_w.sum().clamp(min=1.0)


@dataclass
class ThinkingBudgetValve:
    """Deterministic thinking-budget controller preventing runaway ``<think>`` loops."""

    max_think_tokens: int = 128
    think_start_id: int = THINK_START_ID
    think_end_id: int = THINK_END_ID
    ans_start_id: int = ANS_START_ID
    tool_start_id: int = -1
    enabled: bool = True

    def init_state(self, batch_size: int) -> dict[str, list[Any]]:
        return {
            "in_think": [False] * batch_size,
            "think_count": [0] * batch_size,
            "force_ans_next": [False] * batch_size,
        }

    def step_token(self, state: dict[str, list[Any]], row: int, proposed_tok: int) -> int:
        if not self.enabled or self.max_think_tokens <= 0:
            return proposed_tok
        t = int(proposed_tok)
        if state["force_ans_next"][row]:
            state["force_ans_next"][row] = False
            if t not in (self.ans_start_id, self.tool_start_id):
                return self.ans_start_id
            return t

        if t == self.think_start_id:
            state["in_think"][row] = True
            state["think_count"][row] = 0
            return t

        if state["in_think"][row]:
            if t == self.think_end_id:
                state["in_think"][row] = False
                return t
            state["think_count"][row] += 1
            if state["think_count"][row] >= int(self.max_think_tokens):
                state["in_think"][row] = False
                state["force_ans_next"][row] = True
                return self.think_end_id
        return t


# =====================================================================
# 9. Unified PhilosopherV4Model (Huginn + DeltaProduct + AuxFreeMoE + Wreath + MTP)
# =====================================================================

class PhilosopherV4Model(nn.Module):
    """Philosopher v4.0 500M Sparse-MoE + Wreath + Huginn + DeltaProduct + MTP Model."""

    def __init__(self, config: PhilosopherV4Config) -> None:
        super().__init__()
        self.config = config
        D = config.d_model
        w_dtype = torch.bfloat16 if config.use_bf16_weights else torch.float32
        down_std = 0.02 / math.sqrt(float(max(1, 2 * config.n_layers)))

        self.base_emb = nn.Embedding(config.vocab_size, D)
        nn.init.normal_(self.base_emb.weight, mean=0.0, std=float(config.emb_init_std))
        self.mod_emb = None
        self.engram = None
        self.specialist_bank = None
        self.mod_head = None

        w2_subcfg = config.to_wreath_v2_subconfig() if config.use_wreath else None

        self.enc_blocks = nn.ModuleList()
        self.enc_block_types: list[str] = []

        for idx in range(config.n_unique_blocks):
            is_prelude = idx < config.n_prelude
            mlp: nn.Module
            if config.use_moe:
                mlp = AuxLossFreeSparseMoE(
                    d_model=D,
                    n_experts=config.moe_n_experts,
                    top_k=config.moe_top_k,
                    d_exp=config.moe_d_exp,
                    d_shared=config.moe_d_shared,
                    aux_loss_free=config.moe_aux_loss_free,
                    capacity_factor=config.moe_capacity_factor,
                    eval_micro_chunk_size=config.moe_eval_micro_chunk_size,
                    weight_dtype=w_dtype,
                    down_init_std=down_std,
                )
            else:
                mlp = BF16SwiGLU(D, config.mlp_hid, weight_dtype=w_dtype, down_init_std=down_std)

            if idx in config.attn_layers:
                blk: nn.Module = V4CausalAttentionBlock(
                    d_model=D,
                    n_heads=config.n_heads,
                    mlp=mlp,
                    use_qk_norm=config.use_qk_norm,
                    use_dynamic_yarn=config.use_dynamic_yarn,
                    yarn_train_len=config.yarn_train_len,
                    yarn_beta_fast=config.yarn_beta_fast,
                    yarn_beta_slow=config.yarn_beta_slow,
                    rope_base=config.rope_base,
                    attn_window=config.attn_window,
                    weight_dtype=w_dtype,
                    out_init_std=down_std,
                )
                self.enc_blocks.append(blk)
                self.enc_block_types.append("attn")
            elif config.use_wreath and idx in config.wreath_clk_layers and config.wreath_clk_mode != "none":
                assert w2_subcfg is not None
                role: LayerRole = (
                    "clock_torus" if config.wreath_clk_mode == "householder_torus" else "clock_crt"
                )
                wblk = WreathV2Layer(w2_subcfg, role=role, layer_idx=idx)
                wblk.mlp = mlp
                self.enc_blocks.append(wblk)
                self.enc_block_types.append(role)
            elif config.use_wreath and idx in config.wreath_swap_layers and config.wreath_swap_mode != "none":
                assert w2_subcfg is not None
                role = (
                    "swap_unsigned"
                    if config.wreath_swap_mode == "unsigned_householder"
                    else "swap_signed"
                )
                wblk = WreathV2Layer(w2_subcfg, role=role, layer_idx=idx)
                wblk.mlp = mlp
                self.enc_blocks.append(wblk)
                self.enc_block_types.append(role)
            else:
                dp_alpha_max = (
                    config.prelude_std_alpha_max if is_prelude else config.core_std_alpha_max
                )
                dpblk = DeltaProductBlock(
                    d_model=D,
                    n_heads=config.n_heads,
                    mlp=mlp,
                    n_h=config.delta_n_h,
                    beta_max=config.delta_beta_max,
                    scan_chunk_size=config.scan_chunk_size,
                    std_alpha_max=dp_alpha_max,
                    weight_dtype=w_dtype,
                    out_init_std=down_std,
                )
                self.enc_blocks.append(dpblk)
                self.enc_block_types.append("deltaproduct")

        self.huginn_inject = (
            HuginnInject(D, weight_dtype=w_dtype)
            if (config.use_huginn_core and config.n_core > 0)
            else None
        )
        self.attn_res = (
            CrossLayerAttnRes(D, n_heads=config.n_heads) if config.use_attn_res else None
        )

        # Final FP32 norms + tied FP32 LM head (ULP-safe exact verification logits!)
        self.enc_norm_f = nn.RMSNorm(D)
        self.out_norm = nn.RMSNorm(D)
        self.base_head = nn.Linear(D, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.base_head.weight = self.base_emb.weight

        # Sequential Multi-Token Prediction heads (`D = 2`) sharing tied FP32 out_norm + base_head
        self.mtp_modules = nn.ModuleList(
            [
                MTPModule(
                    d_model=D,
                    n_heads=config.n_heads,
                    ffn_hid=config.mtp_ffn_hid,
                    block_type=config.mtp_block_type,
                    use_qk_norm=config.use_qk_norm,
                    use_dynamic_yarn=config.use_dynamic_yarn,
                    yarn_train_len=config.yarn_train_len,
                    rope_base=config.rope_base,
                    weight_dtype=w_dtype,
                    down_init_std=down_std,
                )
                for _ in range(max(0, int(config.mtp_depth)))
            ]
        )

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
            ConfidenceHead(D, detach_backbone=False) if config.enable_abstention_head else None
        )

    # ---- Topology & Parameter Accounting ----
    @property
    def prelude_indices(self) -> tuple[int, ...]:
        return tuple(range(0, self.config.n_prelude))

    @property
    def core_indices(self) -> tuple[int, ...]:
        return tuple(range(self.config.n_prelude, self.config.n_prelude + self.config.n_core))

    @property
    def coda_indices(self) -> tuple[int, ...]:
        return tuple(
            range(
                self.config.n_prelude + self.config.n_core,
                self.config.n_unique_blocks,
            )
        )

    def effective_schedule(self, core_repeats: int | None = None) -> list[tuple[int, int]]:
        """Returns ordered ``[(unique_idx, pass_id), ...]`` across Prelude, Core (xR), and Coda."""
        cfg = self.config
        R = (
            int(core_repeats)
            if core_repeats is not None
            else (int(cfg.core_repeats) if (cfg.use_huginn_core and cfg.n_core > 0) else 1)
        )
        R = max(1, R)
        sched: list[tuple[int, int]] = [(i, 0) for i in self.prelude_indices]
        for r in range(R):
            for i in self.core_indices:
                sched.append((i, r))
        for i in self.coda_indices:
            sched.append((i, 0))
        return sched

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

    def count_active_parameters(
        self,
        *,
        core_repeats: int = 1,
        include_mtp: bool = False,
    ) -> int:
        """Exact active parameters per token for 1-pass Flash (``R=1``) or ``R=2`` effective passes."""
        cfg = self.config
        R = max(1, int(core_repeats))

        def _module_active(mod: nn.Module) -> int:
            seen: set[int] = set()
            act = 0
            for name, p in mod.named_parameters():
                if id(p) in seen:
                    continue
                seen.add(id(p))
                n = int(p.numel())
                if cfg.use_moe and (name.endswith("exp_w12") or name.endswith("exp_w3")):
                    act += int(round(n * (float(cfg.moe_top_k) / float(max(1, cfg.moe_n_experts)))))
                else:
                    act += n
            return act

        # Non-block backbone active params
        seen_top: set[int] = set()
        active = 0
        for name, p in self.named_parameters():
            if name.startswith("enc_blocks."):
                continue
            if (not include_mtp) and name.startswith("mtp_modules."):
                continue
            if id(p) in seen_top:
                continue
            seen_top.add(id(p))
            active += int(p.numel())

        # Add Prelude + R * Core + Coda active params
        for i in self.prelude_indices:
            active += _module_active(self.enc_blocks[i])
        for i in self.core_indices:
            active += R * _module_active(self.enc_blocks[i])
        for i in self.coda_indices:
            active += _module_active(self.enc_blocks[i])
        return active

    # ---- MoE Aux-Loss-Free Bias Update ----
    @torch.no_grad()
    def update_moe_biases(self, gamma: float | None = None) -> None:
        g = float(self.config.moe_bias_gamma) if gamma is None else float(gamma)
        for blk in self.enc_blocks:
            if isinstance(blk.mlp, AuxLossFreeSparseMoE):
                blk.mlp.update_expert_bias_(g)

    # ---- WSP v2/v3, Path A Continual Memory & Zero-Shock Growth Hooks ----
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

    def coda_editable_modules(self) -> dict[str, Any]:
        """Exposes strictly Wreath-disjoint Coda (``D0-D1``) targets for Path A / WSP v3.0."""
        coda_prefixes = tuple(f"enc.L{i}." for i in self.coda_indices)
        return {k: v for k, v in self.editable_modules().items() if k.startswith(coda_prefixes)}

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
    def expand_moe_experts_zero_shock_(
        self,
        n_new_experts: int,
        *,
        target_layers: Sequence[int] | None = None,
        copy_top_loaded: bool = True,
    ) -> dict[int, int]:
        """Function-preserving zero-shock expert expansion (exact ``Step-0 logit diff == 0.0``)."""
        if not self.config.use_moe:
            raise ValueError("Cannot expand MoE experts on non-MoE model.")
        layer_ids = (
            list(target_layers)
            if target_layers is not None
            else list(range(self.config.n_unique_blocks))
        )
        updated: dict[int, int] = {}
        for idx in layer_ids:
            blk = self.enc_blocks[idx]
            if isinstance(blk.mlp, AuxLossFreeSparseMoE):
                updated[idx] = blk.mlp.expand_experts_zero_shock_(
                    n_new_experts, copy_top_loaded=copy_top_loaded
                )
        if target_layers is None and updated:
            self.config.moe_n_experts = next(iter(updated.values()))
        return updated

    @torch.no_grad()
    def snapshot_weights(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}

    @torch.no_grad()
    def restore_weights(self, snapshot: dict[str, torch.Tensor]) -> None:
        device = self.base_emb.weight.device
        self.load_state_dict({k: v.to(device) for k, v in snapshot.items()}, strict=True)
        if self.config.tie_embeddings:
            self.base_head.weight = self.base_emb.weight

    # ---- Backbone Forward ----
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
        seq_len_total: int | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        blk = self.enc_blocks[idx]
        btype = self.enc_block_types[idx]
        zero = x.new_zeros((), dtype=torch.float32)

        if btype == "attn":
            assert isinstance(blk, V4CausalAttentionBlock)
            x_out, lb_l, z_l = blk(
                x,
                attention_mask=pad_mask,
                precision_override=precision_override,
                attn_o_delta=deltas.get(f"enc.L{idx}.attn_o"),
                mlp_down_delta=deltas.get(f"enc.L{idx}.mlp_down"),
                seq_len_total=seq_len_total,
            )
            return x_out, zero, lb_l.float(), z_l.float()

        if btype == "deltaproduct":
            assert isinstance(blk, DeltaProductBlock)
            x_out, lb_l, z_l = blk(
                x,
                pad_mask=pad_mask,
                precision_override=precision_override,
                wreath_out_delta=deltas.get(f"enc.L{idx}.wreath_out"),
                mlp_down_delta=deltas.get(f"enc.L{idx}.mlp_down"),
            )
            return x_out, zero, lb_l.float(), z_l.float()

        # Wreath v1.2 Gear Layer (FP32 algebraic gear + BF16 AuxLossFreeSparseMoE!)
        assert isinstance(blk, WreathV2Layer)
        if isinstance(blk.mlp, AuxLossFreeSparseMoE):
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
        if isinstance(blk.mlp, AuxLossFreeSparseMoE):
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
        core_repeats: int | None = None,
        tracker_enabled: bool = True,
        snap_mode_override: str = "config",
        snap_chunk: int | None = None,
        precision_override: str | None = None,
        fast_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        lora_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        train_overrides: dict[str, Any] | None = None,
        return_probes: bool = False,
        return_hidden: bool = True,
        return_enc_hidden: bool = False,
        seq_len_total: int | torch.Tensor | None = None,
        **unused_kwargs: Any,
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
        n_moe_passes = 0

        use_ckpt = bool(
            cfg.gradient_checkpointing and self.training and torch.is_grad_enabled() and not deltas
        )

        def _exec_block(idx: int, x_in: torch.Tensor) -> torch.Tensor:
            nonlocal total_wreath_reg, total_moe_lb, total_moe_z, n_moe_passes
            if use_ckpt:
                def _ckpt_fn(t_in: torch.Tensor, _i: int = idx):
                    return self._run_single_block(
                        _i,
                        t_in,
                        pad_mask,
                        boundary_mask,
                        tracker_enabled=tracker_enabled,
                        snap_mode_override=snap_mode_override,
                        snap_chunk=snap_chunk,
                        precision_override=precision_override,
                        train_overrides=train_overrides,
                        deltas=deltas,
                        seq_len_total=seq_len_total,
                    )

                x_o, r_l, lb_l, z_l = _torch_checkpoint(_ckpt_fn, x_in, use_reentrant=False)
            else:
                x_o, r_l, lb_l, z_l = self._run_single_block(
                    idx,
                    x_in,
                    pad_mask,
                    boundary_mask,
                    tracker_enabled=tracker_enabled,
                    snap_mode_override=snap_mode_override,
                    snap_chunk=snap_chunk,
                    precision_override=precision_override,
                    train_overrides=train_overrides,
                    deltas=deltas,
                    seq_len_total=seq_len_total,
                )
            total_wreath_reg = total_wreath_reg + r_l
            if cfg.use_moe:
                total_moe_lb = total_moe_lb + lb_l
                total_moe_z = total_moe_z + z_l
                n_moe_passes += 1
            return x_o

        attn_res_taps: list[torch.Tensor] = []

        # 1. Strictly Unlooped Prelude (`L0..L(n_prelude-1)`) protecting ALL Wreath gears!
        for idx in self.prelude_indices:
            x = _exec_block(idx, x)
            if idx == cfg.prelude_tap_layer:
                attn_res_taps.append(x)
        h_prelude = x
        attn_res_taps.append(h_prelude)

        # 2. Huginn Recurrent Semantic Core (`C0..C(n_core-1)` looped `R` times!)
        R = (
            int(core_repeats)
            if core_repeats is not None
            else (int(cfg.core_repeats) if (cfg.use_huginn_core and cfg.n_core > 0) else 1)
        )
        R = max(1, R)
        if cfg.n_core > 0:
            s_cur = h_prelude
            for r in range(R):
                if self.huginn_inject is not None:
                    z_in = self.huginn_inject(
                        s_cur, h_prelude, loop_idx=r, precision_override=precision_override
                    )
                else:
                    z_in = s_cur
                for idx in self.core_indices:
                    z_in = _exec_block(idx, z_in)
                s_cur = z_in
                attn_res_taps.append(s_cur)
            x = s_cur

        # 3. Unlooped Coda (`D0..D(n_coda-1)`) + Cross-Layer AttnRes on final Coda block!
        coda_list = self.coda_indices
        for c_pos, idx in enumerate(coda_list):
            if self.attn_res is not None and c_pos == len(coda_list) - 1:
                x = self.attn_res(x, attn_res_taps)
            x = _exec_block(idx, x)

        # 4. FP32 Final Norms + Tied FP32 LM Head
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

        moe_lb_mean = total_moe_lb / float(max(1, n_moe_passes))
        moe_z_mean = total_moe_z / float(max(1, n_moe_passes))
        if cfg.use_moe:
            if cfg.moe_aux_loss_free:
                moe_aux_loss = float(cfg.moe_seq_aux_weight) * moe_lb_mean
            else:
                moe_aux_loss = (
                    float(cfg.moe_aux_lb_weight) * moe_lb_mean
                    + float(cfg.moe_z_loss_weight) * moe_z_mean
                )
        else:
            moe_aux_loss = zero_f

        layer_metrics: dict[str, Any] = {}
        moe_cvs: list[float] = []
        moe_drops: list[float] = []
        moe_ents: list[float] = []
        min_expert_load = 1.0
        pad_theft_total = 0
        for idx, (blk, btype) in enumerate(zip(self.enc_blocks, self.enc_block_types)):
            if isinstance(blk, WreathV2Layer) and blk.last_metrics:
                layer_metrics[f"L{idx}_{btype}"] = dict(blk.last_metrics)
            if isinstance(blk.mlp, AuxLossFreeSparseMoE):
                moe_cvs.append(blk.mlp.last_load_cv)
                moe_drops.append(blk.mlp.last_drop_rate)
                moe_ents.append(blk.mlp.last_routing_entropy_norm)
                pad_theft_total += int(blk.mlp.last_pad_theft_count)
                if blk.mlp.last_expert_loads:
                    min_expert_load = min(min_expert_load, min(blk.mlp.last_expert_loads))

        aux_stats: dict[str, Any] = {
            "layer_metrics": layer_metrics,
            "abstain_logit": abstain_logit,
            "effective_core_repeats": R,
            "effective_depth": cfg.n_prelude + cfg.n_core * R + cfg.n_coda,
        }
        if return_enc_hidden:
            aux_stats["h_enc"] = h_enc
        if cfg.use_moe:
            aux_stats["moe_mean_load_cv"] = round(sum(moe_cvs) / max(1, len(moe_cvs)), 4)
            aux_stats["moe_mean_drop_rate"] = round(sum(moe_drops) / max(1, len(moe_drops)), 5)
            aux_stats["moe_mean_routing_entropy_norm"] = round(
                sum(moe_ents) / max(1, len(moe_ents)), 4
            )
            aux_stats["moe_min_expert_load"] = round(float(min_expert_load), 5)
            aux_stats["moe_pad_theft_total"] = pad_theft_total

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

    def compute_mtp_loss(
        self,
        h_enc: torch.Tensor,
        target_ids: torch.Tensor,
        loss_weights: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        use_bounded_dft: bool = False,
        dft_p_min: float = 0.06,
        precision_override: str | None = None,
    ) -> torch.Tensor:
        """Sequential memory-lean MTP loss (``D = 2``): only ONE ``[B, T, V]`` FP32 tensor in VRAM!"""
        if not self.mtp_modules:
            return h_enc.new_zeros((), dtype=torch.float32)
        T = target_ids.shape[1]
        D_mtp = len(self.mtp_modules)
        if T <= D_mtp:
            return h_enc.new_zeros((), dtype=torch.float32)

        w_dt = torch.bfloat16 if (self.config.use_bf16_weights and precision_override != "fp32") else torch.float32
        h_prev = h_enc.to(w_dt)
        total_mtp = h_enc.new_zeros((), dtype=torch.float32)
        n_valid_k = 0
        pad_id = self.config.pad_token_id

        for k_idx, mtp_mod in enumerate(self.mtp_modules):
            # Step k = k_idx + 1 predicts target_ids[:, k:] conditioned on h^{(k-1)}[:, :-1] and E(target_ids[:, k-1:-1])
            k = k_idx + 1
            L_k = T - k
            if L_k <= 0:
                break
            h_in = h_prev[:, :L_k]
            next_toks = target_ids[:, k_idx : k_idx + L_k]
            tok_e = self.base_emb(next_toks).to(w_dt)
            m_k = (
                attention_mask[:, :L_k] & (next_toks != pad_id)
                if attention_mask is not None
                else (next_toks != pad_id)
            )
            h_cur = mtp_mod(
                h_in,
                tok_e,
                attention_mask=m_k,
                precision_override=precision_override,
            )
            mtp_logits = self.base_head(self.out_norm(h_cur.float()))
            mtp_tgt = target_ids[:, k : k + L_k]
            mtp_lw = loss_weights[:, k : k + L_k] * (next_toks != pad_id).to(loss_weights.dtype)
            if float(mtp_lw.sum().item()) > 0.0:
                loss_k = compute_v4_lm_loss(
                    mtp_logits,
                    mtp_tgt,
                    mtp_lw,
                    use_bounded_dft=use_bounded_dft,
                    dft_p_min=dft_p_min,
                )
                total_mtp = total_mtp + loss_k
                n_valid_k += 1
            h_prev = h_cur

        if n_valid_k == 0:
            return h_enc.new_zeros((), dtype=torch.float32)
        return total_mtp / float(n_valid_k)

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
        core_repeats: int | None = None,
        tracker_enabled: bool = True,
        snap_mode_override: str = "config",
        fast_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        lora_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        return_hidden: bool = False,
        **unused_kwargs: Any,
    ) -> LogProbOutput:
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
            core_repeats=core_repeats,
            tracker_enabled=tracker_enabled,
            snap_mode_override=snap_mode_override,
            fast_deltas=deltas,
            return_hidden=True,
        )
        T_in = out.logits.shape[1]
        p_lens_t = torch.tensor(p_lens_list, dtype=torch.long, device=device)
        pos = ((p_lens_t - 1).unsqueeze(1) + torch.arange(Lr, device=device).unsqueeze(0)).clamp(
            0, T_in - 1
        )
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
            next_tok = logits.float().argmax(dim=-1)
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
        return th_flat.view_as(resp_mask).to(token_ids.device), an_flat.view_as(resp_mask).to(
            token_ids.device
        )

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor | list[list[int]],
        *,
        tokenizer: Any | None = None,
        num_samples: int = 1,
        k: int | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_new_tokens: int | None = None,
        max_think_tokens: int = 48,
        max_ans_tokens: int = 16,
        seed: int | None = None,
        core_repeats: int | None = None,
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
        thinking_budget_valve: bool = False,
        stop_on_tool_end: bool = False,
        bucket: int = 64,
        **unused_kwargs: Any,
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
        tool_end_id = int(getattr(tokenizer, "tool_end_id", cfg.tool_end_id)) if tokenizer is not None else cfg.tool_end_id
        tool_start_id = int(getattr(tokenizer, "tool_start_id", cfg.tool_start_id)) if tokenizer is not None else cfg.tool_start_id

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

        valve = ThinkingBudgetValve(
            max_think_tokens=max_think_tokens,
            think_start_id=cfg.think_start_id,
            think_end_id=cfg.think_end_id,
            ans_start_id=cfg.ans_start_id,
            tool_start_id=tool_start_id,
            enabled=bool(thinking_budget_valve),
        )
        v_state = valve.init_state(BK)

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

        row_totals_bk = torch.tensor(
            [min(int(cfg.max_seq_len), pl + max_new) for pl in prompt_lens_bk],
            dtype=torch.long,
            device=device,
        )
        gen_yarn_tot: torch.Tensor | None = (
            row_totals_bk if (cfg.use_dynamic_yarn and int(row_totals_bk.max().item()) > cfg.yarn_train_len) else None
        )

        for step in range(max_new):
            if all(done):
                break
            cur_max = max(cur_lens)
            step_T = min(buf_cap, max(bucket, ((cur_max + bucket - 1) // bucket) * bucket))
            out = self.forward(
                buf[:, :step_T],
                attention_mask=buf_mask[:, :step_T],
                core_repeats=core_repeats,
                tracker_enabled=tracker_enabled,
                snap_mode_override=eff_snap_mode,
                snap_chunk=snap_chunk,
                precision_override=precision_override,
                fast_deltas=exp_deltas,
                return_hidden=True,
                seq_len_total=gen_yarn_tot,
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
                t_val = valve.step_token(v_state, row, int(nxt_list[row]))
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
                    or (stop_on_tool_end and tool_end_id >= 0 and t_val == tool_end_id)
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
                            hits = torch.nonzero(
                                prefix_slice == cfg.think_start_id, as_tuple=False
                            ).squeeze(-1)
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
# 10. Exact O(T) Cached AR & Lossless MTP (D=2) Self-Speculative Decode
# =====================================================================

def _clone_v4_state(st: Any) -> Any:
    """Deep-clones compact recurrent state tuple (skipping KV cache tensors which slice O(1)!)."""
    if st is None:
        return None
    if isinstance(st, torch.Tensor):
        return st.clone()
    if isinstance(st, list):
        return [_clone_v4_state(v) for v in st]
    if isinstance(st, tuple):
        return tuple(_clone_v4_state(v) for v in st)
    return st


def compute_v4_state_max_diff(state_a: dict[Any, Any], state_b: dict[Any, Any]) -> float:
    """Computes exact max abs diff across all recurrent & KV tensors between two V4 cache dicts."""
    max_d = 0.0

    def _diff(a: Any, b: Any) -> float:
        if a is None and b is None:
            return 0.0
        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
            if a.shape != b.shape:
                return float("inf")
            if a.numel() == 0:
                return 0.0
            return float((a.float() - b.float()).abs().max().item())
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            if len(a) != len(b):
                return float("inf")
            return max((_diff(x, y) for x, y in zip(a, b)), default=0.0)
        if a != b:
            return float("inf")
        return 0.0

    keys = set(state_a.keys()) | set(state_b.keys())
    for k in keys:
        if k not in state_a or k not in state_b:
            return float("inf")
        max_d = max(max_d, _diff(state_a[k], state_b[k]))
    return max_d


def measure_v4_recurrent_state_bytes(states: dict[Any, Any], attn_slots: set[Any]) -> int:
    """Measures exact byte footprint of ONLY non-KV recurrent states (DeltaProduct + Wreath)."""
    total = 0

    def _walk(obj: Any) -> None:
        nonlocal total
        if isinstance(obj, torch.Tensor):
            total += int(obj.numel() * obj.element_size())
        elif isinstance(obj, (list, tuple)):
            for it in obj:
                _walk(it)

    for slot, val in states.items():
        if slot in attn_slots:
            continue
        _walk(val)
    return total


class V4CachedRunner:
    """Exact O(T) cached runner for ``PhilosopherV4Model`` supporting BOTH 1-token step AND
    batched ``L``-token speculative verification with exact zero-leakage state rollback!

    Each effective pass slot ``(unique_idx, pass_id)`` has its own isolated state so Huginn
    recurrent core passes ``r = 0..R-1`` NEVER overwrite each other's DeltaProduct or KV cache!
    Also tracks synced causal KV caches for ``MTP_1`` and ``MTP_2`` so training and speculative
    drafting match 100%!
    """

    def __init__(
        self,
        model: PhilosopherV4Model,
        batch_size: int,
        device: str | torch.device,
        *,
        core_repeats: int | None = None,
        snap_mode_override: str = "config",
        snap_chunk: int | None = None,
        precision_override: str | None = None,
        yarn_total_len: int | torch.Tensor | None = None,
    ) -> None:
        self.model = model
        self.cfg = model.config
        self.B = int(batch_size)
        self.device = torch.device(device)
        self.R = (
            int(core_repeats)
            if core_repeats is not None
            else (int(self.cfg.core_repeats) if (self.cfg.use_huginn_core and self.cfg.n_core > 0) else 1)
        )
        self.R = max(1, self.R)
        self.snap_mode_override = snap_mode_override
        self.snap_chunk = snap_chunk
        self.precision_override = precision_override
        # Keep per-row or scalar yarn_total_len constant across L=1 and L=3 steps!
        if isinstance(yarn_total_len, torch.Tensor):
            self.yarn_total_len: int | torch.Tensor = yarn_total_len.to(device=self.device)
        elif yarn_total_len is not None:
            self.yarn_total_len = int(yarn_total_len)
        else:
            self.yarn_total_len = int(self.cfg.yarn_train_len)
        self.x_dt = (
            torch.bfloat16
            if (self.cfg.use_bf16_weights and precision_override != "fp32")
            else torch.float32
        )
        self.boundary_set = {int(tid) for tid in self.cfg.snap_boundary_token_ids}

        self.states: dict[tuple[int, int], Any] = {}
        self.attn_slots: set[tuple[int, int]] = set()
        for slot in self.model.effective_schedule(self.R):
            self.states[slot] = None
            if self.model.enc_block_types[slot[0]] == "attn":
                self.attn_slots.add(slot)
        self.cur_pos: int = 0

        # Synced causal KV caches for sequential MTP modules (0..D_mtp-1)
        self.mtp_kv: list[tuple[torch.Tensor, torch.Tensor] | None] = [
            None for _ in range(len(self.model.mtp_modules))
        ]
        # Cached last h^{(k)} for advancing MTP_{k+1} once next committed token arrives
        self.mtp_pending_h: list[torch.Tensor | None] = [
            None for _ in range(len(self.model.mtp_modules))
        ]
        self.mtp_pos: list[int] = [0 for _ in range(len(self.model.mtp_modules))]

    def _run_wreath_mlp_v4(self, blk: WreathV2Layer, x_w: torch.Tensor) -> torch.Tensor:
        h2 = blk.norm2(x_w.float()).to(self.x_dt)
        if isinstance(blk.mlp, AuxLossFreeSparseMoE):
            return blk.mlp.forward_with_aux(h2, precision_override=self.precision_override)[0].float()
        return blk.mlp(h2, precision_override=self.precision_override).float()

    @torch.no_grad()
    def _wreath_step_multi(
        self,
        blk: WreathV2Layer,
        btype: str,
        slot: tuple[int, int],
        x_step: torch.Tensor,
        tok_ids_2d: list[list[int]],
        start_t: int,
        *,
        record_per_step: bool = False,
    ) -> tuple[torch.Tensor, list[Any]]:
        """Advances a FP32 Wreath v1.2 gear (``clock_crt`` or ``swap_unsigned``) by ``L`` steps."""
        B, L, _ = x_step.shape
        device = self.device
        wcfg = blk.config
        smode, sc = blk._resolve_snap(self.snap_mode_override, self.snap_chunk)
        st = self.states[slot]
        per_step_states: list[Any] = []
        outs = []

        if btype == "clock_crt":
            C_w = blk.n_wreath_heads
            D_d = blk.n_dials
            if st is None:
                sc_init = int(sc) if (sc is not None and sc > 0) else 0
                eye2 = (
                    torch.eye(2, device=device, dtype=torch.float32)
                    .view(1, 1, 2, 2)
                    .expand(B, C_w, 2, 2)
                    .clone()
                )
                dial_states = [(eye2.clone(), eye2.clone(), [-sc_init] * B) for _ in range(D_d)]
                S_clk_st = torch.zeros((B, C_w, D_d, 2), device=device, dtype=torch.float32)
                S_clk_st[..., 0] = 1.0
                std_state = (
                    (
                        torch.zeros(
                            (B, blk.d_model, blk.conv.kernel_size[0] - 1),
                            device=device,
                            dtype=torch.float32,
                        ),
                        torch.zeros(
                            (B, blk.n_std_heads, blk.d_head, blk.d_head),
                            device=device,
                            dtype=torch.float32,
                        ),
                    )
                    if blk.n_std_heads > 0
                    else None
                )
            else:
                dial_states, S_clk_st, std_state = st
                # Copy last_snap lists before mutating in loop
                dial_states = [(ub, ps, list(ls)) for ub, ps, ls in dial_states]

            for p in range(L):
                t = start_t + p
                tok_ids_p = [tok_ids_2d[b][p] for b in range(B)]
                x_w = x_step[:, p : p + 1].float()
                h = blk.norm1(x_w)
                th = wcfg.max_clk_angle * torch.tanh(
                    blk.w_clk_th(h * float(wcfg.wreath_gate_scale))
                ).view(B, C_w, D_d)
                R_clk = rot2d(th)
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
                        tok_ids_p,
                        snap_mode=smode,
                        snap_c=sc,
                        boundary_set=self.boundary_set,
                        snap_fn=snap_m,
                    )
                    u_d_list.append(U_m)
                    new_dial_states.append((ub_m, ps_m, ls_m))
                dial_states = new_dial_states
                U_clk_t = torch.stack(u_d_list, dim=2)
                phi = wcfg.max_clk_angle * torch.tanh(blk.w_clk_phi(h)).view(B, C_w, D_d)
                c_beta = apply_deadzone_gate(
                    blk.w_clk_beta(h).view(B, C_w, D_d),
                    zone=wcfg.clk_beta_deadzone,
                    active=(wcfg.clk_beta_deadzone > 0.0),
                )
                reset_hand = torch.stack([torch.cos(phi), torch.sin(phi)], dim=-1)
                w_hand = torch.einsum("bwdji,bwdj->bwdi", U_clk_t, reset_hand)
                S_clk_st = (1.0 - c_beta.unsqueeze(-1)) * S_clk_st + c_beta.unsqueeze(-1) * w_hand
                cur_hand = F.normalize(
                    torch.einsum("bwdij,bwdj->bwdi", U_clk_t, S_clk_st), dim=-1, eps=1e-6
                )
                y_clk = blk.clk_out_proj(cur_hand.reshape(B, 1, C_w, 2 * D_d)).reshape(
                    B, 1, C_w * blk.d_head
                )
                if blk.n_std_heads > 0:
                    assert std_state is not None
                    cbuf, S_std = std_state
                    ks = blk.conv.kernel_size[0]
                    cin = torch.cat([cbuf, h.transpose(1, 2)], dim=2)
                    hc_raw = (cin * blk.conv.weight.squeeze(1).unsqueeze(0)).sum(dim=2)
                    if blk.conv.bias is not None:
                        hc_raw = hc_raw + blk.conv.bias.unsqueeze(0)
                    h_c = F.silu(hc_raw).unsqueeze(1)
                    cbuf_new = cin[:, :, 1:].contiguous() if ks > 1 else cbuf
                    h_g = h_c if wcfg.use_conv_in_gates else h
                    q_s, k_s, v_s = blk.qkv(h_c).chunk(3, dim=-1)
                    q_s = F.normalize(q_s.view(B, blk.n_std_heads, blk.d_head), dim=-1)
                    k_s = F.normalize(k_s.view(B, blk.n_std_heads, blk.d_head), dim=-1)
                    v_s = v_s.view(B, blk.n_std_heads, blk.d_head)
                    alpha_s = apply_alpha_gate(
                        blk.alpha_proj(h_g).squeeze(1),
                        zone=wcfg.alpha_deadzone,
                        mode=wcfg.alpha_deadzone_mode,
                    )
                    if wcfg.std_alpha_max is not None:
                        alpha_s = alpha_s.clamp(max=float(wcfg.std_alpha_max))
                    beta_s = torch.sigmoid(blk.beta_proj(h_g).squeeze(1))
                    y_std, S_std = _delta_single_step(S_std, k_s, v_s, q_s, alpha_s, beta_s, "fp32")
                    y = torch.cat(
                        [y_clk, y_std.reshape(B, 1, blk.n_std_heads * blk.d_head)], dim=-1
                    )
                    std_state = (cbuf_new, S_std)
                else:
                    y = y_clk
                x_w = x_w + blk.out_proj(y, precision_override="fp32")
                x_w = x_w + self._run_wreath_mlp_v4(blk, x_w)
                outs.append(x_w.to(self.x_dt))
                cur_st = (dial_states, S_clk_st, std_state)
                if record_per_step:
                    per_step_states.append(_clone_v4_state(cur_st))
            self.states[slot] = (dial_states, S_clk_st, std_state)
            return torch.cat(outs, dim=1), per_step_states

        # swap_unsigned
        S_w = blk.n_wreath_heads
        d_s = blk.d_swap
        R_n = blk.n_reflections
        if st is None:
            sc_init = int(sc) if (sc is not None and sc > 0) else 0
            eye_sw = (
                torch.eye(d_s, device=device, dtype=torch.float32)
                .view(1, 1, d_s, d_s)
                .expand(B, S_w, d_s, d_s)
                .clone()
            )
            sw_grp = (eye_sw.clone(), eye_sw.clone(), [-sc_init] * B)
            S_swap = torch.zeros((B, S_w, blk.d_head, d_s), device=device, dtype=torch.float32)
            cbuf = (
                torch.zeros(
                    (B, blk.d_model, blk.conv.kernel_size[0] - 1),
                    device=device,
                    dtype=torch.float32,
                )
                if blk._need_conv
                else None
            )
            S_std = (
                torch.zeros(
                    (B, blk.n_std_heads, blk.d_head, blk.d_head),
                    device=device,
                    dtype=torch.float32,
                )
                if blk.n_std_heads > 0
                else None
            )
        else:
            sw_grp, S_swap, cbuf, S_std = st
            sw_grp = (sw_grp[0], sw_grp[1], list(sw_grp[2]))

        for p in range(L):
            t = start_t + p
            tok_ids_p = [tok_ids_2d[b][p] for b in range(B)]
            x_w = x_step[:, p : p + 1].float()
            h = blk.norm1(x_w)
            if blk._need_conv:
                assert cbuf is not None
                ks = blk.conv.kernel_size[0]
                cin = torch.cat([cbuf, h.transpose(1, 2)], dim=2)
                hc_raw = (cin * blk.conv.weight.squeeze(1).unsqueeze(0)).sum(dim=2)
                if blk.conv.bias is not None:
                    hc_raw = hc_raw + blk.conv.bias.unsqueeze(0)
                h_c = F.silu(hc_raw).unsqueeze(1)
                cbuf = cin[:, :, 1:].contiguous() if ks > 1 else cbuf
            else:
                h_c = h
            h_w = h_c if wcfg.use_conv_in_wreath else h
            h_g = h_c if wcfg.use_conv_in_gates else h
            q_u, k_u, v_u = blk.qkv(h_w).chunk(3, dim=-1)
            q_all = q_u.view(B, blk.n_heads, blk.d_head)
            k_all = k_u.view(B, blk.n_heads, blk.d_head)
            v_all = v_u.view(B, blk.n_heads, blk.d_head)
            if wcfg.wreath_alpha_one:
                alpha_w = h.new_ones((B, S_w))
                alpha_s_raw = (
                    apply_alpha_gate(
                        blk.alpha_proj(h_g).squeeze(1),
                        zone=wcfg.alpha_deadzone,
                        mode=wcfg.alpha_deadzone_mode,
                    )
                    if blk.n_std_heads > 0
                    else None
                )
            else:
                alpha_all = apply_alpha_gate(
                    blk.alpha_proj(h_g).squeeze(1),
                    zone=wcfg.alpha_deadzone,
                    mode=wcfg.alpha_deadzone_mode,
                )
                alpha_w = alpha_all[:, :S_w]
                alpha_s_raw = alpha_all[:, S_w:] if blk.n_std_heads > 0 else None
            beta_all = apply_deadzone_gate(
                blk.beta_proj(h_g).squeeze(1),
                zone=wcfg.beta_deadzone,
                active=(wcfg.beta_deadzone > 0.0),
            )
            k_swap = F.normalize(k_all[:, :S_w, :d_s], dim=-1)
            q_swap = F.normalize(q_all[:, :S_w, :d_s], dim=-1)
            if wcfg.addr_deadzone > 0.0:
                k_swap = apply_address_deadzone(
                    k_swap, active=True, hard_snap=wcfg.addr_hard_snap, thresh=wcfg.addr_deadzone
                )
                q_swap = apply_address_deadzone(
                    q_swap, active=True, hard_snap=wcfg.addr_hard_snap, thresh=wcfg.addr_deadzone
                )
            hk = F.normalize(blk.w_hh_k(h_w).view(B, S_w, R_n, d_s), dim=-1)
            hb = 2.0 * apply_deadzone_gate(
                blk.w_hh_b(h_w).view(B, S_w, R_n),
                zone=wcfg.hb_deadzone,
                active=(wcfg.hb_deadzone > 0.0),
            )
            eye_s = torch.eye(d_s, device=device, dtype=torch.float32).view(1, 1, d_s, d_s)
            G_t = eye_s.expand(B, S_w, d_s, d_s)
            for r_i in range(R_n):
                hk_r = hk[..., r_i, :]
                hb_r = hb[..., r_i].unsqueeze(-1).unsqueeze(-1)
                H_r = eye_s - hb_r * (hk_r.unsqueeze(-1) * hk_r.unsqueeze(-2))
                G_t = H_r if r_i == 0 else torch.matmul(H_r, G_t)
            ub_sw, ps_sw, ls_sw = sw_grp
            U_sw_t, ub_sw, ps_sw = _group_single_step(
                G_t,
                ub_sw,
                ps_sw,
                ls_sw,
                t,
                tok_ids_p,
                snap_mode=smode,
                snap_c=sc,
                boundary_set=self.boundary_set,
                snap_fn=snap_to_exact_unsigned_perm,
            )
            sw_grp = (ub_sw, ps_sw, ls_sw)
            bk_eff = torch.einsum("bwij,bwi->bwj", U_sw_t, k_swap)
            bq_eff = torch.einsum("bwij,bwi->bwj", U_sw_t, q_swap)
            y_swap, S_swap = _delta_single_step(
                S_swap, bk_eff, v_all[:, :S_w], bq_eff, alpha_w, beta_all[:, :S_w], "fp32"
            )
            if blk.n_std_heads > 0:
                assert S_std is not None and alpha_s_raw is not None
                q_c, k_c, v_c = blk.qkv(h_c).chunk(3, dim=-1)
                q_s = F.normalize(q_c.view(B, blk.n_heads, blk.d_head)[:, S_w:], dim=-1)
                k_s = F.normalize(k_c.view(B, blk.n_heads, blk.d_head)[:, S_w:], dim=-1)
                v_s = v_c.view(B, blk.n_heads, blk.d_head)[:, S_w:]
                alpha_s = (
                    alpha_s_raw.clamp(max=float(wcfg.std_alpha_max))
                    if wcfg.std_alpha_max is not None
                    else alpha_s_raw
                )
                y_std, S_std = _delta_single_step(
                    S_std, k_s, v_s, q_s, alpha_s, beta_all[:, S_w:], "fp32"
                )
                y = torch.cat([y_swap, y_std], dim=1).reshape(B, 1, blk.d_model)
            else:
                y = y_swap.reshape(B, 1, blk.d_model)
            x_w = x_w + blk.out_proj(y, precision_override="fp32")
            x_w = x_w + self._run_wreath_mlp_v4(blk, x_w)
            outs.append(x_w.to(self.x_dt))
            cur_st = (sw_grp, S_swap, cbuf, S_std)
            if record_per_step:
                per_step_states.append(_clone_v4_state(cur_st))
        self.states[slot] = (sw_grp, S_swap, cbuf, S_std)
        return torch.cat(outs, dim=1), per_step_states

    @torch.no_grad()
    def step_tokens(
        self,
        tok_ids: torch.Tensor,
        *,
        record_per_step: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, list[dict[tuple[int, int], Any]]]:
        """Advances the full V4 backbone by ``L >= 1`` tokens (``tok_ids: [B, L]``).

        Returns ``(logits_fp32 [B, L, V], h_enc_fp32 [B, L, D], per_step_recurrent_snapshots)``.
        """
        B, L = tok_ids.shape
        start_t = self.cur_pos
        tok_ids_2d = tok_ids.detach().cpu().tolist()
        x = self.model.base_emb(tok_ids).to(self.x_dt)

        per_step_rec: list[dict[tuple[int, int], Any]] = [{} for _ in range(L)] if record_per_step else []

        def _exec_slot(idx: int, pass_id: int, x_in: torch.Tensor) -> torch.Tensor:
            slot = (idx, pass_id)
            blk = self.model.enc_blocks[idx]
            btype = self.model.enc_block_types[idx]
            if btype == "attn":
                assert isinstance(blk, V4CausalAttentionBlock)
                x_o, new_kv = blk.step_cached(
                    x_in,
                    self.states[slot],
                    offset=start_t,
                    seq_len_total=self.yarn_total_len,
                    precision_override=self.precision_override,
                    mutate_cache=True,
                )
                self.states[slot] = new_kv
                return x_o
            if btype == "deltaproduct":
                assert isinstance(blk, DeltaProductBlock)
                if (
                    self.states[slot] is None
                    and L >= 16
                    and (not record_per_step)
                    and self.precision_override != "fp8_sim"
                ):
                    x_o, end_st = blk.prefill_with_state(
                        x_in, precision_override=self.precision_override
                    )
                    self.states[slot] = end_st
                    return x_o
                x_o, end_st, step_sts = blk.step_multi(
                    x_in,
                    self.states[slot],
                    precision_override=self.precision_override,
                    record_per_step_states=record_per_step,
                )
                self.states[slot] = end_st
                if record_per_step:
                    for p in range(L):
                        per_step_rec[p][slot] = step_sts[p]
                return x_o
            assert isinstance(blk, WreathV2Layer)
            x_o, step_sts = self._wreath_step_multi(
                blk, btype, slot, x_in, tok_ids_2d, start_t, record_per_step=record_per_step
            )
            if record_per_step:
                for p in range(L):
                    per_step_rec[p][slot] = step_sts[p]
            return x_o

        taps: list[torch.Tensor] = []
        for idx in self.model.prelude_indices:
            x = _exec_slot(idx, 0, x)
            if idx == self.cfg.prelude_tap_layer:
                taps.append(x)
        h_prelude = x
        taps.append(h_prelude)

        if self.cfg.n_core > 0:
            s_cur = h_prelude
            for r in range(self.R):
                z_in = (
                    self.model.huginn_inject(
                        s_cur, h_prelude, loop_idx=r, precision_override=self.precision_override
                    )
                    if self.model.huginn_inject is not None
                    else s_cur
                )
                for idx in self.model.core_indices:
                    z_in = _exec_slot(idx, r, z_in)
                s_cur = z_in
                taps.append(s_cur)
            x = s_cur

        coda_list = self.model.coda_indices
        for c_pos, idx in enumerate(coda_list):
            if self.model.attn_res is not None and c_pos == len(coda_list) - 1:
                x = self.model.attn_res(x, taps)
            x = _exec_slot(idx, 0, x)

        self.cur_pos += L
        h_enc = self.model.enc_norm_f(x.float())
        logits = self.model.base_head(self.model.out_norm(h_enc))
        return logits, h_enc, per_step_rec

    @torch.no_grad()
    def rollback_to(
        self,
        new_pos: int,
        recurrent_snapshot: dict[tuple[int, int], Any],
    ) -> None:
        """Exact ReplaySSM-style zero-leakage state rewind to ``new_pos``."""
        for slot in self.attn_slots:
            kv = self.states[slot]
            if kv is not None:
                self.states[slot] = (
                    kv[0][:, :, :new_pos].contiguous(),
                    kv[1][:, :, :new_pos].contiguous(),
                )
        for slot, snap_val in recurrent_snapshot.items():
            self.states[slot] = snap_val
        self.cur_pos = int(new_pos)

    @torch.no_grad()
    def advance_mtp_committed(
        self,
        h_enc_seq: torch.Tensor,
        next_tok_ids: torch.Tensor,
    ) -> None:
        """Advances synced MTP causal KV caches strictly on committed ``(h^{(k-1)}_s, x_{s+k})``.

        No-op for stateless SwiGLU MTP (``block_type == 'swiglu'``) -> zero KV overhead!
        """
        if not self.model.mtp_modules or self.model.mtp_modules[0].block_type == "swiglu":
            return
        B, L, _ = h_enc_seq.shape
        if L == 0:
            return
        # Feed (h^{(0)}_s, x_{s+1}) into MTP_1 -> produces h^{(1)}_s for s = t..t+L-1
        h_prev = h_enc_seq.to(self.x_dt)
        emb_next = self.model.base_emb(next_tok_ids).to(self.x_dt)
        h1, kv1 = self.model.mtp_modules[0].step_cached(
            h_prev,
            emb_next,
            self.mtp_kv[0],
            offset=self.mtp_pos[0],
            seq_len_total=self.yarn_total_len,
            precision_override=self.precision_override,
            mutate_cache=True,
        )
        self.mtp_kv[0] = kv1
        self.mtp_pos[0] += L

        if len(self.model.mtp_modules) >= 2:
            # For MTP_2 at position s, we need (h^{(1)}_s, x_{s+2}):
            # - If a previous h^{(1)}_{t-1} was pending, pair it with next_tok_ids[:, 0] (= x_{t+1})!
            # - For s = 0..L-2 inside this chunk, pair h1[:, s] with next_tok_ids[:, s+1]!
            # - Save h1[:, -1:] as pending for the next committed token!
            h1_chunks: list[torch.Tensor] = []
            tok_chunks: list[torch.Tensor] = []
            if self.mtp_pending_h[0] is not None:
                h1_chunks.append(self.mtp_pending_h[0])
                tok_chunks.append(next_tok_ids[:, :1])
            if L > 1:
                h1_chunks.append(h1[:, :-1])
                tok_chunks.append(next_tok_ids[:, 1:])
            self.mtp_pending_h[0] = h1[:, -1:].detach()
            if h1_chunks:
                h1_cat = torch.cat(h1_chunks, dim=1)
                tok_cat = torch.cat(tok_chunks, dim=1)
                emb2 = self.model.base_emb(tok_cat).to(self.x_dt)
                _, kv2 = self.model.mtp_modules[1].step_cached(
                    h1_cat,
                    emb2,
                    self.mtp_kv[1],
                    offset=self.mtp_pos[1],
                    seq_len_total=self.yarn_total_len,
                    precision_override=self.precision_override,
                    mutate_cache=True,
                )
                self.mtp_kv[1] = kv2
                self.mtp_pos[1] += int(h1_cat.shape[1])

    @torch.no_grad()
    def draft_mtp_tokens(
        self,
        h_last_enc: torch.Tensor,
        first_tok: int,
    ) -> list[int]:
        """Drafts up to ``D_mtp`` lookahead tokens WITHOUT mutating committed MTP KV caches!"""
        if not self.model.mtp_modules:
            return []
        drafts: list[int] = []
        # Step 1: MTP_1(h^{(0)}_t, E(x_{t+1})) -> draft x_{t+2}
        t1_t = torch.tensor([[first_tok]], dtype=torch.long, device=self.device)
        e1 = self.model.base_emb(t1_t).to(self.x_dt)
        h1_t, _ = self.model.mtp_modules[0].step_cached(
            h_last_enc.to(self.x_dt),
            e1,
            self.mtp_kv[0],
            offset=self.mtp_pos[0],
            seq_len_total=self.yarn_total_len,
            precision_override=self.precision_override,
            mutate_cache=False,
        )
        z1 = self.model.base_head(self.model.out_norm(h1_t.float()))
        d1 = int(z1[0, 0].argmax(dim=-1).item())
        drafts.append(d1)

        if len(self.model.mtp_modules) >= 2:
            # For stateless SwiGLU MTP, no KV cache is needed; for causal-attn MTP, peek pending KV view!
            kv2_view = self.mtp_kv[1]
            pos2 = self.mtp_pos[1]
            if self.model.mtp_modules[1].block_type == "attn" and self.mtp_pending_h[0] is not None:
                _, kv2_view = self.model.mtp_modules[1].step_cached(
                    self.mtp_pending_h[0],
                    e1,
                    kv2_view,
                    offset=pos2,
                    seq_len_total=self.yarn_total_len,
                    precision_override=self.precision_override,
                    mutate_cache=True,
                )
                pos2 += 1
            t2_t = torch.tensor([[d1]], dtype=torch.long, device=self.device)
            e2 = self.model.base_emb(t2_t).to(self.x_dt)
            h2_t, _ = self.model.mtp_modules[1].step_cached(
                h1_t,
                e2,
                kv2_view,
                offset=pos2,
                seq_len_total=self.yarn_total_len,
                precision_override=self.precision_override,
                mutate_cache=False,
            )
            z2 = self.model.base_head(self.model.out_norm(h2_t.float()))
            d2 = int(z2[0, 0].argmax(dim=-1).item())
            drafts.append(d2)
        return drafts


def _prompt_lookup_draft(history: list[int], n_draft: int = 2, max_ngram: int = 3) -> list[int] | None:
    """Optional zero-cost suffix n-gram PromptLookup hybrid drafter."""
    n = len(history)
    for ng in range(min(max_ngram, n - 1), 1, -1):
        pat = history[-ng:]
        # Search most recent match before current suffix
        for i in range(n - ng - 1, -1, -1):
            if history[i : i + ng] == pat and i + ng + n_draft <= n:
                return history[i + ng : i + ng + n_draft]
    return None


@torch.no_grad()
def greedy_decode_v4_cached(
    model: PhilosopherV4Model,
    tokenizer: PhilosopherV2Tokenizer,
    prompts: Sequence[str],
    device: str | torch.device,
    *,
    max_think_tokens: int = 48,
    max_ans_tokens: int = 16,
    max_new_tokens: int | None = None,
    core_repeats: int | None = None,
    snap_mode_override: str = "config",
    snap_chunk: int | None = None,
    precision_override: str | None = None,
    thinking_budget_valve: bool = False,
    stop_on_tool_end: bool = False,
    return_token_ids: bool = False,
) -> list[tuple[str, str]] | tuple[list[tuple[str, str]], list[list[int]]]:
    """Exact O(T) cached greedy AR decode with native zero-drop MoE (exact parity at bs=1,8,16,32!)."""
    if not prompts:
        return ([], []) if return_token_ids else []

    was_train = model.training
    model.eval()
    cfg = model.config
    pad_id = cfg.pad_token_id
    max_seq = int(cfg.max_seq_len)
    tool_end_id = int(getattr(tokenizer, "tool_end_id", cfg.tool_end_id))
    tool_start_id = int(getattr(tokenizer, "tool_start_id", cfg.tool_start_id))

    p_seqs = []
    for p in prompts:
        pb = tokenizer.encode(p, add_bos=True, add_eos=False)
        if len(pb) > max_seq - 1:
            pb = pb[-(max_seq - 1) :]
        p_seqs.append(pb)

    B = len(p_seqs)
    max_new = (
        int(max_new_tokens)
        if max_new_tokens is not None
        else int(max_think_tokens + max_ans_tokens + 6)
    )
    p_lens = [len(s) for s in p_seqs]
    min_p = min(p_lens)
    max_p = max(p_lens)
    row_totals = torch.tensor(
        [min(max_seq, pl + max_new) for pl in p_lens], dtype=torch.long, device=device
    )
    yarn_tot: torch.Tensor | None = (
        row_totals
        if (cfg.use_dynamic_yarn and int(row_totals.max().item()) > cfg.yarn_train_len)
        else None
    )

    runner = V4CachedRunner(
        model,
        B,
        device,
        core_repeats=core_repeats,
        snap_mode_override=snap_mode_override,
        snap_chunk=snap_chunk,
        precision_override=precision_override,
        yarn_total_len=yarn_tot,
    )
    valve = ThinkingBudgetValve(
        max_think_tokens=max_think_tokens,
        think_start_id=cfg.think_start_id,
        think_end_id=cfg.think_end_id,
        ans_start_id=cfg.ans_start_id,
        tool_start_id=tool_start_id,
        enabled=bool(thinking_budget_valve),
    )
    v_state = valve.init_state(B)

    # 1. Exact shared prefix step (if min_p > 1, feed shared prefix [0..min_p-2] cleanly!)
    # Note: for B == 1 or identical prompt lengths, prefill feeds all prompt tokens [0..min_p-1] at once!
    same_len = (min_p == max_p)
    out_toks: list[list[int]] = [[] for _ in range(B)]
    done = [False] * B
    seen_ans = [False] * B

    if same_len:
        pre_ids = torch.tensor(p_seqs, dtype=torch.long, device=device)
        logits_pre, _, _ = runner.step_tokens(pre_ids, record_per_step=False)
        nxt = logits_pre[:, -1].float().argmax(dim=-1).tolist()
        cur_tok = [pad_id] * B
        for b in range(B):
            tv = valve.step_token(v_state, b, int(nxt[b]))
            out_toks[b].append(tv)
            if tv == cfg.ans_start_id:
                seen_ans[b] = True
            if (
                tv == cfg.eos_token_id
                or (seen_ans[b] and tv == cfg.ans_end_id)
                or (stop_on_tool_end and tool_end_id >= 0 and tv == tool_end_id)
                or len(out_toks[b]) >= max_new
                or runner.cur_pos >= max_seq
            ):
                done[b] = True
            else:
                cur_tok[b] = tv
        for _ in range(max_new - 1):
            if all(done):
                break
            t_in = torch.tensor(cur_tok, dtype=torch.long, device=device).unsqueeze(1)
            logits_s, _, _ = runner.step_tokens(t_in, record_per_step=False)
            nxt = logits_s[:, 0].float().argmax(dim=-1).tolist()
            for b in range(B):
                if done[b]:
                    cur_tok[b] = pad_id
                    continue
                tv = valve.step_token(v_state, b, int(nxt[b]))
                out_toks[b].append(tv)
                if tv == cfg.ans_start_id:
                    seen_ans[b] = True
                if (
                    tv == cfg.eos_token_id
                    or (seen_ans[b] and tv == cfg.ans_end_id)
                    or (stop_on_tool_end and tool_end_id >= 0 and tv == tool_end_id)
                    or len(out_toks[b]) >= max_new
                    or runner.cur_pos >= max_seq
                ):
                    done[b] = True
                    cur_tok[b] = pad_id
                else:
                    cur_tok[b] = tv
    else:
        pre_len = max(0, min_p - 1)
        if pre_len > 0:
            pre_ids = torch.tensor([s[:pre_len] for s in p_seqs], dtype=torch.long, device=device)
            runner.step_tokens(pre_ids, record_per_step=False)
        cur_tok = [p_seqs[b][pre_len] for b in range(B)]
        max_steps = (max_p - pre_len) + max_new
        for offset in range(max_steps):
            if all(done):
                break
            t = pre_len + offset
            t_in = torch.tensor(cur_tok, dtype=torch.long, device=device).unsqueeze(1)
            logits_s, _, _ = runner.step_tokens(t_in, record_per_step=False)
            nxt = logits_s[:, 0].float().argmax(dim=-1).tolist()
            for b in range(B):
                if done[b]:
                    cur_tok[b] = pad_id
                elif t + 1 < p_lens[b]:
                    cur_tok[b] = p_seqs[b][t + 1]
                else:
                    tv = valve.step_token(v_state, b, int(nxt[b]))
                    out_toks[b].append(tv)
                    if tv == cfg.ans_start_id:
                        seen_ans[b] = True
                    if (
                        tv == cfg.eos_token_id
                        or (seen_ans[b] and tv == cfg.ans_end_id)
                        or (stop_on_tool_end and tool_end_id >= 0 and tv == tool_end_id)
                        or len(out_toks[b]) >= max_new
                        or (t + 1) >= max_seq
                    ):
                        done[b] = True
                        cur_tok[b] = pad_id
                    else:
                        cur_tok[b] = tv

    pairs = [tokenizer.decode_think_and_ans(row, None, zone_split=None) for row in out_toks]
    if was_train:
        model.train()
    if return_token_ids:
        return pairs, out_toks
    return pairs


@torch.no_grad()
def greedy_decode_v4_speculative(
    model: PhilosopherV4Model,
    tokenizer: PhilosopherV2Tokenizer,
    prompts: Sequence[str],
    device: str | torch.device,
    *,
    max_think_tokens: int = 48,
    max_ans_tokens: int = 16,
    max_new_tokens: int | None = None,
    core_repeats: int | None = None,
    snap_mode_override: str = "config",
    snap_chunk: int | None = None,
    precision_override: str | None = None,
    use_prompt_lookup: bool = False,
    stop_on_tool_end: bool = False,
    return_stats: bool = False,
) -> (
    list[tuple[str, str]]
    | tuple[list[tuple[str, str]], list[list[int]], dict[str, Any]]
):
    """Exact Lossless ``MTP (D = 2)`` (+ optional PromptLookup hybrid) Self-Speculative Decode!

    Guarantees:
      - Exact ReplaySSM-style recurrent ``(S_dp, cbuf, Wreath)`` snapshot & rewind + O(1) KV slice.
      - Synced causal MTP KV caches (zero train/decode mismatch, zero rejected-token leakage!).
      - Exact ``0.0000 pp`` accuracy delta & ``rollback_leakage_max_diff == 0.0``.
    """
    if not prompts:
        empty_stats = {
            "total_tokens": 0,
            "verify_passes": 0,
            "draft_proposed": 0,
            "draft_accepted": 0,
            "acceptance_rate": 0.0,
            "tokens_per_verify_pass": 0.0,
            "recurrent_state_bytes": 0,
        }
        return ([], [], empty_stats) if return_stats else []

    if not model.mtp_modules and not use_prompt_lookup:
        pairs, toks = greedy_decode_v4_cached(
            model,
            tokenizer,
            prompts,
            device,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
            max_new_tokens=max_new_tokens,
            core_repeats=core_repeats,
            snap_mode_override=snap_mode_override,
            snap_chunk=snap_chunk,
            precision_override=precision_override,
            stop_on_tool_end=stop_on_tool_end,
            return_token_ids=True,
        )
        n_tok = sum(len(r) for r in toks)
        st = {
            "total_tokens": n_tok,
            "verify_passes": n_tok,
            "draft_proposed": 0,
            "draft_accepted": 0,
            "acceptance_rate": 0.0,
            "tokens_per_verify_pass": 1.0,
            "recurrent_state_bytes": 0,
        }
        return (pairs, toks, st) if return_stats else pairs

    was_train = model.training
    model.eval()
    cfg = model.config
    max_seq = int(cfg.max_seq_len)
    tool_end_id = int(getattr(tokenizer, "tool_end_id", cfg.tool_end_id))
    max_new = (
        int(max_new_tokens)
        if max_new_tokens is not None
        else int(max_think_tokens + max_ans_tokens + 6)
    )

    all_pairs: list[tuple[str, str]] = []
    all_toks: list[list[int]] = []
    total_tokens = 0
    total_verify_passes = 0
    total_draft_proposed = 0
    total_draft_accepted = 0
    max_rec_bytes = 0

    for prompt_str in prompts:
        pb = tokenizer.encode(prompt_str, add_bos=True, add_eos=False)
        if len(pb) > max_seq - 1:
            pb = pb[-(max_seq - 1) :]
        max_total = min(max_seq, len(pb) + max_new)
        yarn_tot = max_total if (cfg.use_dynamic_yarn and max_total > cfg.yarn_train_len) else None

        runner = V4CachedRunner(
            model,
            batch_size=1,
            device=device,
            core_repeats=core_repeats,
            snap_mode_override=snap_mode_override,
            snap_chunk=snap_chunk,
            precision_override=precision_override,
            yarn_total_len=yarn_tot,
        )

        # 1. Exact prompt prefill -> committed tokens [0 .. len(pb)-1]
        pre_t = torch.tensor([pb], dtype=torch.long, device=device)
        logits_pre, h_enc_pre, _ = runner.step_tokens(pre_t, record_per_step=False)
        if len(pb) > 1 and model.mtp_modules:
            runner.advance_mtp_committed(h_enc_pre[:, :-1], pre_t[:, 1:])

        rec_bytes = measure_v4_recurrent_state_bytes(runner.states, runner.attn_slots)
        if rec_bytes > max_rec_bytes:
            max_rec_bytes = rec_bytes

        h_last = h_enc_pre[:, -1:]  # [1, 1, D]
        next_tok = int(logits_pre[0, -1].float().argmax(dim=-1).item())
        history = list(pb)
        gen_toks: list[int] = []
        seen_ans = False

        def _is_stop(tv: int) -> bool:
            nonlocal seen_ans
            if tv == cfg.ans_start_id:
                seen_ans = True
            return (
                tv == cfg.eos_token_id
                or (seen_ans and tv == cfg.ans_end_id)
                or (stop_on_tool_end and tool_end_id >= 0 and tv == tool_end_id)
            )

        while len(gen_toks) < max_new and runner.cur_pos < max_seq:
            # First committed token from previous exact target logit
            gen_toks.append(next_tok)
            history.append(next_tok)
            if _is_stop(next_tok) or len(gen_toks) >= max_new or runner.cur_pos + 1 >= max_seq:
                break

            rem = min(max_new - len(gen_toks), max_seq - (runner.cur_pos + 1))
            n_draft_want = min(len(model.mtp_modules) if model.mtp_modules else 2, rem)
            if n_draft_want <= 0:
                break

            # 2. Draft up to D_mtp tokens (PromptLookup hybrid -> MTP fallback)
            drafts: list[int] = []
            if use_prompt_lookup:
                pl = _prompt_lookup_draft(history, n_draft=n_draft_want)
                if pl is not None:
                    drafts = pl[:n_draft_want]
            if not drafts and model.mtp_modules:
                drafts = runner.draft_mtp_tokens(h_last, next_tok)[:n_draft_want]

            cand_tokens = [next_tok] + drafts  # Length L = 1 + len(drafts) (typically 3)
            base_pos = runner.cur_pos

            # 3. Single batched parallel target verify pass over [x_{t+1}, d_1, d_2]
            cand_t = torch.tensor([cand_tokens], dtype=torch.long, device=device)
            z_ver, h_ver, step_snaps = runner.step_tokens(cand_t, record_per_step=True)
            total_verify_passes += 1
            total_draft_proposed += len(drafts)

            # 4. Exact greedy prefix acceptance
            preds = z_ver[0].float().argmax(dim=-1).tolist()  # [pred_after_0, pred_after_1, pred_after_2]
            n_acc_drafts = 0
            stopped_mid = False
            for j, d_tok in enumerate(drafts):
                if int(preds[j]) == int(d_tok):
                    n_acc_drafts += 1
                    gen_toks.append(int(d_tok))
                    history.append(int(d_tok))
                    if _is_stop(int(d_tok)) or len(gen_toks) >= max_new:
                        stopped_mid = True
                        break
                else:
                    break

            total_draft_accepted += n_acc_drafts
            n_committed = 1 + n_acc_drafts  # Total verified tokens committed into backbone state (1..3)

            # 5. Exact Zero-Leakage Rollback if ANY draft was rejected (or stopped early!)
            if n_committed < len(cand_tokens):
                runner.rollback_to(base_pos + n_committed, step_snaps[n_committed - 1])

            # 6. Sync committed MTP KV caches ONLY on truly committed tokens (zero draft leakage!)
            if model.mtp_modules:
                # Pair [h_last, h_ver[:, 0], ..., h_ver[:, n_committed-2]] with cand_tokens[:n_committed]
                h_src_parts = [h_last]
                if n_committed > 1:
                    h_src_parts.append(h_ver[:, : n_committed - 1])
                h_src_cat = torch.cat(h_src_parts, dim=1)
                tok_comm = cand_t[:, :n_committed]
                runner.advance_mtp_committed(h_src_cat, tok_comm)

            if stopped_mid or len(gen_toks) >= max_new:
                break

            # Prepare next loop iteration's exact (h_last, next_tok) from the verified bonus/corrected logit!
            h_last = h_ver[:, n_committed - 1 : n_committed]
            next_tok = int(preds[n_committed - 1])

        total_tokens += len(gen_toks)
        all_toks.append(gen_toks)
        all_pairs.append(tokenizer.decode_think_and_ans(gen_toks, None, zone_split=None))

    if was_train:
        model.train()

    stats = {
        "total_tokens": total_tokens,
        "verify_passes": total_verify_passes,
        "draft_proposed": total_draft_proposed,
        "draft_accepted": total_draft_accepted,
        "acceptance_rate": round(total_draft_accepted / max(1, total_draft_proposed), 4),
        "tokens_per_verify_pass": round(total_tokens / max(1, total_verify_passes), 4),
        "recurrent_state_bytes": max_rec_bytes,
    }
    if return_stats:
        return all_pairs, all_toks, stats
    return all_pairs


@torch.no_grad()
def audit_v4_speculative_parity_and_rollback(
    model: PhilosopherV4Model,
    tokenizer: PhilosopherV2Tokenizer,
    prompts: Sequence[str],
    device: str | torch.device,
    *,
    max_think_tokens: int = 32,
    max_ans_tokens: int = 16,
    core_repeats: int | None = None,
    use_prompt_lookup: bool = False,
) -> dict[str, Any]:
    """Rigorous verification of MTP (D=2) lossless parity, forced-rejection rollback leakage == 0.0,
    BF16 L=3 GEMM vs L=1 GEMV ULP gap, and wall-clock B=1 speedup!
    """
    import time

    was_train = model.training
    model.eval()
    dev = torch.device(device)

    # 1. Forced-rejection rollback leakage test & GEMM-vs-GEMV ULP parity test on first prompt
    p0 = tokenizer.encode(prompts[0], add_bos=True, add_eos=False)[
        : max(4, min(64, model.config.max_seq_len - 4))
    ]
    pre_t = torch.tensor([p0], dtype=torch.long, device=dev)
    yt = max(int(model.config.yarn_train_len), len(p0) + 4)

    r_clean = V4CachedRunner(model, 1, dev, core_repeats=core_repeats, yarn_total_len=yt)
    r_spec_a = V4CachedRunner(model, 1, dev, core_repeats=core_repeats, yarn_total_len=yt)
    r_spec_b = V4CachedRunner(model, 1, dev, core_repeats=core_repeats, yarn_total_len=yt)
    z_c0, _, _ = r_clean.step_tokens(pre_t, record_per_step=False)
    r_spec_a.step_tokens(pre_t, record_per_step=False)
    r_spec_b.step_tokens(pre_t, record_per_step=False)
    base_pos = r_clean.cur_pos
    tok_true = int(z_c0[0, -1].float().argmax(dim=-1).item())

    V = model.config.vocab_size
    wrong_a1, wrong_a2 = (tok_true + 17) % V, (tok_true + 31) % V
    wrong_b1, wrong_b2 = (tok_true + 73) % V, (tok_true + 109) % V

    # Clean runner steps ONLY tok_true (L=1)
    t_acc = torch.tensor([[tok_true]], dtype=torch.long, device=dev)
    z_c1, _, _ = r_clean.step_tokens(t_acc, record_per_step=False)

    # Two independent forced-rejection verify passes with DIFFERENT wrong drafts -> rollback to base_pos+1
    t_cand_a = torch.tensor([[tok_true, wrong_a1, wrong_a2]], dtype=torch.long, device=dev)
    t_cand_b = torch.tensor([[tok_true, wrong_b1, wrong_b2]], dtype=torch.long, device=dev)
    z_sa, _, snaps_a = r_spec_a.step_tokens(t_cand_a, record_per_step=True)
    _, _, snaps_b = r_spec_b.step_tokens(t_cand_b, record_per_step=True)
    max_bf16_ulp_gap = float((z_sa[:, 0].float() - z_c1[:, 0].float()).abs().max().item())

    r_spec_a.rollback_to(base_pos + 1, snaps_a[0])
    r_spec_b.rollback_to(base_pos + 1, snaps_b[0])

    # Exact rejected-draft leakage: ANY nonzero diff proves rejected draft tokens leaked into committed state!
    rollback_leakage_max_diff = compute_v4_state_max_diff(r_spec_a.states, r_spec_b.states)
    gemm_vs_gemv_state_diff = compute_v4_state_max_diff(r_clean.states, r_spec_a.states)

    # Verify next token logits after rollback match clean runner and across independent rejected drafts
    tok_after = int(z_c1[0, 0].float().argmax(dim=-1).item())
    t_after = torch.tensor([[tok_after]], dtype=torch.long, device=dev)
    z_c2, _, _ = r_clean.step_tokens(t_after, record_per_step=False)
    z_sa2, _, _ = r_spec_a.step_tokens(t_after, record_per_step=False)
    z_sb2, _, _ = r_spec_b.step_tokens(t_after, record_per_step=False)
    post_rollback_leakage_logit_diff = float((z_sa2.float() - z_sb2.float()).abs().max().item())
    post_rollback_vs_clean_logit_diff = float((z_c2.float() - z_sa2.float()).abs().max().item())

    # 2. Full decode parity & wall-clock B=1 timing benchmark
    def _sync() -> None:
        if dev.type == "mps" and torch.backends.mps.is_available():
            torch.mps.synchronize()
        elif dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()

    _sync()
    t0 = time.perf_counter()
    std_pairs: list[tuple[str, str]] = []
    std_toks: list[list[int]] = []
    for pr in prompts:
        p_i, t_i = greedy_decode_v4_cached(
            model,
            tokenizer,
            [pr],
            dev,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
            core_repeats=core_repeats,
            return_token_ids=True,
        )
        std_pairs.extend(p_i)
        std_toks.extend(t_i)
    _sync()
    std_ms = (time.perf_counter() - t0) * 1000.0

    _sync()
    t1 = time.perf_counter()
    spec_pairs, spec_toks, spec_stats = greedy_decode_v4_speculative(
        model,
        tokenizer,
        prompts,
        dev,
        max_think_tokens=max_think_tokens,
        max_ans_tokens=max_ans_tokens,
        core_repeats=core_repeats,
        use_prompt_lookup=use_prompt_lookup,
        return_stats=True,
    )
    _sync()
    spec_ms = (time.perf_counter() - t1) * 1000.0

    exact_seq = sum(1 for a, b in zip(std_toks, spec_toks) if a == b)
    exact_ans = sum(1 for a, b in zip(std_pairs, spec_pairs) if a[1] == b[1])
    n_p = max(1, len(prompts))
    if was_train:
        model.train()

    return {
        "n_prompts": len(prompts),
        "exact_token_seq_match_pct": round(100.0 * exact_seq / n_p, 4),
        "exact_ans_match_pct": round(100.0 * exact_ans / n_p, 4),
        "rollback_leakage_max_diff": float(rollback_leakage_max_diff),
        "post_rollback_leakage_logit_diff": float(post_rollback_leakage_logit_diff),
        "gemm_vs_gemv_state_diff": float(gemm_vs_gemv_state_diff),
        "post_rollback_vs_clean_logit_diff": float(post_rollback_vs_clean_logit_diff),
        "max_bf16_ulp_gap": round(float(max_bf16_ulp_gap), 6),
        "std_ms": round(std_ms, 2),
        "spec_ms": round(spec_ms, 2),
        "wall_clock_speedup_x": round(std_ms / max(1e-6, spec_ms), 4),
        **spec_stats,
    }


# =====================================================================
# 11. Parameter Accounting, Memory Estimator, Zero-Dead Audit & Checkpoints
# =====================================================================

def measure_v4_param_counts(
    model_or_cfg: PhilosopherV4Model | PhilosopherV4Config,
) -> dict[str, Any]:
    """Computes exact unique total, 1-pass Flash active, R=2 effective active & component breakdown."""
    model = model_or_cfg if isinstance(model_or_cfg, PhilosopherV4Model) else PhilosopherV4Model(model_or_cfg)
    cfg = model.config

    seen: set[int] = set()
    total_unique = 0
    bf16_params = 0
    fp32_params = 0
    emb_params = 0
    expert_params = 0
    router_params = 0
    shared_ffn_params = 0
    mixer_params = 0
    huginn_params = 0
    attn_res_params = 0
    mtp_params = 0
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
        elif name.startswith("mtp_modules."):
            mtp_params += n
        elif name.startswith("huginn_inject."):
            huginn_params += n
        elif name.startswith("attn_res."):
            attn_res_params += n
        elif ".exp_w12" in name or ".exp_w3" in name:
            expert_params += n
        elif ".router." in name:
            router_params += n
        elif ".mlp." in name:
            shared_ffn_params += n
        elif name.startswith(("probe_", "conf_head", "abstain_head", "enc_norm_f", "out_norm")):
            aux_head_params += n
        else:
            mixer_params += n

    active_r1 = model.count_active_parameters(core_repeats=1, include_mtp=False)
    active_r2 = model.count_active_parameters(core_repeats=cfg.core_repeats, include_mtp=False)
    m_ps, a_dec, a_zero = partition_v4_muon_params(model)
    muon_params = sum(int(p.numel()) for p in m_ps)
    adamw_params = sum(int(p.numel()) for p in a_dec) + sum(int(p.numel()) for p in a_zero)
    tied_ok = (not cfg.tie_embeddings) or (model.base_head.weight is model.base_emb.weight)

    return {
        "preset_name": cfg.preset_name,
        "total_unique_params": total_unique,
        "total_millions": round(total_unique / 1e6, 4),
        "active_1pass_params": active_r1,
        "active_1pass_millions": round(active_r1 / 1e6, 4),
        "active_effective_params": active_r2,
        "active_effective_millions": round(active_r2 / 1e6, 4),
        "active_unique_params": active_r2,
        "active_millions": round(active_r2 / 1e6, 4),
        "bf16_weight_params": bf16_params,
        "fp32_weight_params": fp32_params,
        "embedding_params": emb_params,
        "mixer_params": mixer_params,
        "huginn_inject_params": huginn_params,
        "attn_res_params": attn_res_params,
        "moe_expert_params": expert_params,
        "moe_router_params": router_params,
        "shared_or_dense_ffn_params": shared_ffn_params,
        "mtp_params": mtp_params,
        "aux_head_params": aux_head_params,
        "muon_params": muon_params,
        "adamw_params": adamw_params,
        "weight_tying_verified": bool(tied_ok),
        "architecture": {
            "d_model": cfg.d_model,
            "n_heads": cfg.n_heads,
            "d_head": cfg.d_head,
            "n_unique_blocks": cfg.n_unique_blocks,
            "n_effective_layers": cfg.n_layers,
            "n_prelude": cfg.n_prelude,
            "n_core": cfg.n_core,
            "n_coda": cfg.n_coda,
            "core_repeats": cfg.core_repeats,
            "vocab_size": cfg.vocab_size,
            "use_moe": cfg.use_moe,
            "moe_aux_loss_free": cfg.moe_aux_loss_free,
            "moe_n_experts": cfg.moe_n_experts if cfg.use_moe else 0,
            "moe_top_k": cfg.moe_top_k if cfg.use_moe else 0,
            "moe_d_exp": cfg.moe_d_exp if cfg.use_moe else 0,
            "moe_d_shared": cfg.moe_d_shared if cfg.use_moe else 0,
            "delta_n_h": cfg.delta_n_h,
            "delta_beta_max": cfg.delta_beta_max,
            "use_qk_norm": cfg.use_qk_norm,
            "use_dynamic_yarn": cfg.use_dynamic_yarn,
            "yarn_train_len": cfg.yarn_train_len,
            "use_attn_res": cfg.use_attn_res,
            "mtp_depth": cfg.mtp_depth,
            "use_wreath": cfg.use_wreath,
            "block_types": list(model.enc_block_types),
        },
    }


def estimate_v4_memory_gb(
    model_or_cfg: PhilosopherV4Model | PhilosopherV4Config,
    *,
    micro_batch_size: int = 4,
    seq_len: int = 256,
    device_memory_gb: float = 24.0,
) -> dict[str, Any]:
    """Static + checkpointed-activation MPS training memory & BF16 disk footprint estimator."""
    counts = measure_v4_param_counts(model_or_cfg)
    arch = counts["architecture"]
    n_bf16 = int(counts["bf16_weight_params"])
    n_fp32 = int(counts["fp32_weight_params"])
    n_muon = int(counts["muon_params"])
    n_adam = int(counts["adamw_params"])

    gib = float(1024**3)
    w_gb = (n_bf16 * 2.0 + n_fp32 * 4.0) / gib
    g_gb = w_gb
    opt_gb = (n_muon * 2.0 + n_adam * 8.0) / gib
    static_gb = w_gb + g_gb + opt_gb

    B = int(micro_batch_size)
    T = int(seq_len)
    L_eff = int(arch["n_effective_layers"])
    D = int(arch["d_model"])
    H = int(arch["n_heads"])
    dh = int(arch["d_head"])
    V = int(arch["vocab_size"])

    ckpt_residuals_gb = (L_eff * B * T * D * 2.0) / gib
    ffn_width = 2 * int(arch["moe_d_exp"]) * int(arch["moe_top_k"]) + 3 * int(arch["moe_d_shared"]) if arch["use_moe"] else 3 * 1024
    one_block_gb = (B * T * (12 * D + ffn_width) * 2.0 + B * H * max(1, (2 * T) // 32) * (32 * 32 + 32 * dh) * 4.0) / gib
    # Sequential MTP computes ONE `[B, T, V]` FP32 logit tensor at a time!
    logits_gb = (B * T * V * 8.0) / gib
    act_ckpt_gb = ckpt_residuals_gb + one_block_gb + logits_gb
    peak_mps_gb = static_gb * 1.15 + act_ckpt_gb * 1.40 + 1.40
    ckpt_disk_gb = (n_bf16 * 2.0 + n_fp32 * 4.0) / gib
    usable_gb = max(1.0, float(device_memory_gb) - 4.0)

    return {
        "weights_gb": round(w_gb, 4),
        "grads_gb": round(g_gb, 4),
        "optimizer_bf16_muon_gb": round(opt_gb, 4),
        "static_train_gb": round(static_gb, 4),
        "activations_ckpt_gb": round(act_ckpt_gb, 4),
        "est_peak_mps_train_gb": round(peak_mps_gb, 3),
        "checkpoint_disk_gb": round(ckpt_disk_gb, 4),
        "checkpoint_disk_mb": round(ckpt_disk_gb * 1024.0, 2),
        "fits_6_5gb_target": bool(peak_mps_gb <= 6.5),
        "fits_m4_pro_24gb": bool(peak_mps_gb <= usable_gb),
    }


def verify_zero_dead_parameters_v4(
    model_or_cfg: PhilosopherV4Model | PhilosopherV4Config,
    *,
    batch_size: int = 4,
    seq_len: int = 32,
    seed: int = 0,
) -> dict[str, Any]:
    """CPU forward/backward audit verifying ZERO dead parameters (including ALL 24/24 experts/layer,
    HuginnInject, CrossLayerAttnRes, DeltaProduct, Wreath gears, QK-Norm, and MTP D=2!)."""
    torch.manual_seed(int(seed))
    model = model_or_cfg if isinstance(model_or_cfg, PhilosopherV4Model) else PhilosopherV4Model(model_or_cfg)
    model = model.to("cpu")
    model.train()
    cfg = model.config
    V = cfg.vocab_size

    n_batches = 3 if (cfg.use_moe and cfg.moe_n_experts >= 16) else 2
    xs = [torch.randint(8, max(9, min(V, 256)), (batch_size, seq_len), dtype=torch.long) for _ in range(n_batches)]
    ys = [torch.randint(8, max(9, min(V, 256)), (batch_size, seq_len), dtype=torch.long) for _ in range(n_batches)]
    mask = torch.ones((batch_size, seq_len), dtype=torch.bool)
    lw = torch.ones((batch_size, seq_len), dtype=torch.float32)

    model.zero_grad(set_to_none=True)
    loss_val = 0.0
    for x, y in zip(xs, ys):
        out = model(
            x,
            attention_mask=mask,
            return_probes=cfg.enable_probes,
            return_hidden=True,
            return_enc_hidden=True,
        )
        loss = compute_v4_lm_loss(out.logits, y, lw)
        if cfg.use_wreath:
            loss = loss + 0.1 * out.reg_loss.float()
        if cfg.use_moe:
            loss = loss + out.reg_components["moe_aux"].float()
        if cfg.mtp_depth > 0:
            loss = loss + cfg.mtp_loss_weight * model.compute_mtp_loss(
                out.aux_stats["h_enc"], y, lw, attention_mask=mask
            )
        if out.probes is not None:
            loss = loss + 0.1 * sum(v.float().square().mean() for v in out.probes.values())
        if out.confidence_logit is not None:
            loss = loss + 0.1 * out.confidence_logit.float().square().mean()
        if out.aux_stats.get("abstain_logit") is not None:
            loss = loss + 0.1 * out.aux_stats["abstain_logit"].float().square().mean()
        (loss / float(n_batches)).backward()
        loss_val += float(loss.detach().item()) / float(n_batches)

    dead_params: list[str] = []
    nonfinite: list[str] = []
    dead_experts_total = 0
    seen_ids: set[int] = set()
    checked_unique = 0

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) not in seen_ids:
            seen_ids.add(id(p))
            checked_unique += 1
        if p.grad is None:
            dead_params.append(name)
        elif not torch.isfinite(p.grad).all():
            nonfinite.append(name)
        elif float(p.grad.abs().max().item()) == 0.0:
            dead_params.append(name)
        elif cfg.use_moe and (name.endswith(".exp_w12") or name.endswith(".exp_w3")):
            per_exp_max = p.grad.abs().amax(dim=(1, 2))
            n_zero_exp = int((per_exp_max == 0.0).sum().item())
            if n_zero_exp > 0:
                dead_experts_total += n_zero_exp
                dead_params.append(f"{name}[{n_zero_exp}/{p.shape[0]}_dead_experts]")

    model.zero_grad(set_to_none=True)
    tied_ok = (not cfg.tie_embeddings) or (model.base_head.weight is model.base_emb.weight)
    finite_ok = math.isfinite(loss_val) and len(nonfinite) == 0
    passed = (len(dead_params) == 0) and (dead_experts_total == 0) and tied_ok and finite_ok

    return {
        "passed": bool(passed),
        "checked_unique_trainable_tensors": checked_unique,
        "total_unique_params": model.count_parameters(),
        "active_1pass_params": model.count_active_parameters(core_repeats=1),
        "active_effective_params": model.count_active_parameters(core_repeats=cfg.core_repeats),
        "weight_tying_ok": bool(tied_ok),
        "finite_ok": bool(finite_ok),
        "dead_params": dead_params,
        "dead_experts_total": dead_experts_total,
        "nonfinite_grad_params": sorted(set(nonfinite)),
        "full_loss": round(loss_val, 4),
    }


def save_v4_checkpoint(
    path: str | Path,
    model: PhilosopherV4Model,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Atomic weight-only native-BF16 ``weights_only=True`` checkpoint (`~975 MB` for 500M)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cfg_clean = to_json_primitives(model.config)
    meta_clean = to_json_primitives(metadata if metadata is not None else {})
    assert_privacy_clean(cfg_clean)
    assert_privacy_clean(meta_clean)

    sd: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if model.config.tie_embeddings and k == "base_head.weight":
            continue
        sd[k] = v.detach().cpu().clone()

    payload = {
        "format_version": V4_CHECKPOINT_FORMAT_VERSION,
        "state_dict": sd,
        "config": cfg_clean,
        "metadata": meta_clean,
    }
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(out_path)

    sidecar = {
        "format_version": V4_CHECKPOINT_FORMAT_VERSION,
        "config": cfg_clean,
        "metadata": meta_clean,
        "param_count": int(model.count_parameters()),
        "active_1pass_params": int(model.count_active_parameters(core_repeats=1)),
        "active_effective_params": int(model.count_active_parameters(core_repeats=model.config.core_repeats)),
        "file_size_mb": round(out_path.stat().st_size / (1024.0 * 1024.0), 2),
        "state_dict_keys_count": len(sd),
    }
    save_json_clean(out_path.with_suffix(".json"), sidecar)
    return out_path


def load_v4_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[PhilosopherV4Model, PhilosopherV4Config, dict[str, Any]]:
    """Loads ``PhilosopherV4Model`` safely with ``weights_only=True`` and restores weight tying."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    if payload.get("format_version") != V4_CHECKPOINT_FORMAT_VERSION:
        raise ValueError(f"Unsupported v4 checkpoint format: {payload.get('format_version')!r}")
    cfg = PhilosopherV4Config.from_dict(payload["config"])
    model = PhilosopherV4Model(cfg)
    sd = dict(payload["state_dict"])
    if cfg.tie_embeddings and "base_head.weight" not in sd and "base_emb.weight" in sd:
        sd["base_head.weight"] = sd["base_emb.weight"]
    cur_sd = model.state_dict()
    aligned_sd = {k: v.to(dtype=cur_sd[k].dtype) for k, v in sd.items() if k in cur_sd}
    model.load_state_dict(aligned_sd, strict=True)
    if cfg.tie_embeddings:
        model.base_head.weight = model.base_emb.weight
    model.to(map_location)
    return model, cfg, dict(payload.get("metadata", {}))
