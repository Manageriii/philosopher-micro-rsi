"""Philosopher v5.0 950.60M Core Architecture: Wreath v1.2 Prelude + Huginn KDA Core +
Gated Attention + Fine-Grained Aux-Free MoE + Native 4-Level Continuum Memory (Engram,
MIRAS-Yaad LaCT LMM, Expandable Plastic MoE-LoRA) + Block AttnRes + NorMuon + MTP D=2.

Built strictly as a brand-new module alongside existing ``philosopher_v2/*`` files
(importing existing primitives read-only, ZERO modifications to prior modules).

Exact Flagship Geometry (``v5_950m_moe_wreath``, ``docs/v50_frontier_architecture_and_training_spec.md``):
  - ``950,602,194`` (``950.60M``) unique parameters (``179.55M`` active at ``R = 2``,
    ``154.38M`` non-embedding active; ``1.918 GB`` BF16+FP32 deployable checkpoint).
  - ``D = 768, H = 12, d_head = 64, V = 32,768`` (``superbpe_op_atomic_v5``), ``L_train = 2048``
    with per-row Dynamic YaRN RoPE extending cleanly to ``16K``.
  - ``16U -> 20Eff`` (``R = 2``, test-time ``R in {1..4}`` with step-level adaptive halting +
    ``ThinkingBudgetValve``):
      * Strictly Unlooped Prelude ``L0-L5``: ``[GatedDeltaProduct, Wreath CRT, Wreath Swap (+Engram),
        GatedFullAttn, GatedDeltaProduct, Wreath Swap (+Block AttnRes #1)]``.
      * Huginn Recurrent Core ``C0-C3``: ``[KDA, GatedFullAttn, KDA, KDA]`` looped ``R`` times.
      * Unlooped Coda ``D0-D5``: ``[KDA (+Engram +MIRAS-Yaad LMM #1), GatedFullAttn (+Block AttnRes #2),
        KDA (+Plastic), KDA (+Plastic), KDA (+Plastic), GatedFullAttn (+Block AttnRes #3 +LMM #2 +Plastic)]``.
      * Exact ``3:1`` Linear-to-Gated-Full-Attention cadence at EVERY ``R in {1, 2, 3, 4}``.
  - ``V5AuxFreeFineGrainedMoE`` (``E = 64, K = 4, d_exp = 320, d_shared = 512``): FP32 zero-WD
    router, non-differentiable bias ``[-1, +1]``, ``0%`` PAD capacity theft, auto ``torch._grouped_mm``
    on CUDA H100, static zero-drop eval/decode parity across ``bs = 1, 8, 16, 32``, and exact
    ``Step-0 == 0.000000`` zero-shock expert & Net2Net shared-MLP expansion.
  - ``NorMuonAdamW``: Neuron-wise EMA normalized Newton-Schulz5 + Moonlight ``0.2 * sqrt(max(r, c))``
    RMS scaling + FP32 zero-WD routers/Wreath/Engram/LMM/norms + optional BF16 IEEE-754 stochastic
    rounding (M4 Pro) OR FP32 master weights mode (H100).
  - ``MTP D = 2`` stateless SwiGLU + optional ``PromptLookup`` hybrid with ReplaySSM-style FP32
    state snapshot/rollback guaranteeing ``100.0%`` lossless parity and ``rollback_leakage == 0.0``.

Zero ``eval()``, zero ``exec()``, zero ``subprocess``, zero PII/home paths.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import random
import re
import time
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
from philosopher_v2.quantization import cast_precision, fp8_linear, fp8_matmul, quantize_fp8_e4m3
from philosopher_v2.scale_500m import (
    BF16Linear,
    BF16SwiGLU,
    V3_CORE_ATOMIC_OPS,
    _delta_single_step,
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
from philosopher_v2.v4_model import (
    MTPModule,
    ThinkingBudgetValve,
    V4_EXTRA_ATOMICS,
    V4_MULTI_CHAR_ATOMICS,
    _invert_unit_lower_triangular,
    apply_dynamic_yarn_rope,
    build_v4_loss_mask,
    chunk_parallel_delta_product_scan,
    compute_v4_lm_loss,
    sequential_delta_product_scan,
)
from philosopher_v2.wreath_gears import (
    LayerRole,
    WreathV2Layer,
    apply_address_deadzone,
    apply_alpha_gate,
    apply_deadzone_gate,
    rot2d,
    snap_rot2d_m,
    snap_to_exact_unsigned_perm,
)

# Optional CUDA Flash Linear Attention (`fla`) Triton KDA kernel (clean PyTorch fallback on MPS/CPU)
try:
    from fla.ops.kda import chunk_kda as _fla_chunk_kda  # type: ignore[import-not-found]
except Exception:
    _fla_chunk_kda = None

V5_CHECKPOINT_FORMAT_VERSION = "philosopher_v5_ckpt_1"
V5_TOKENIZER_FORMAT_VERSION = "philosopher_v5_tokenizer_1"

# Re-export v4 loss/mask helpers under v5 names for uniform downstream imports
build_v5_loss_mask = build_v4_loss_mask
compute_v5_lm_loss = compute_v4_lm_loss


def compute_v5_file_sha256(path: str | Path) -> str:
    """Streaming SHA-256 of a checkpoint file on disk (constant RAM)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# =====================================================================
# 1. V=32,768 `superbpe_op_atomic_v5` Tokenizer (Specials 0..7 + Ops + v4 + Rust/v5)
# =====================================================================

V5_TOOL_AND_CTRL_ATOMICS: tuple[str, ...] = (
    "rust_check:",
    "rustc_test:",
    "rustc:",
    "rust_test:",
    "wsp_hyper:",
    "azr_propose:",
)

V5_RUST_SYNTAX_ATOMICS: tuple[str, ...] = (
    "pub fn ",
    "Option<",
    "Result<",
    "'static",
    "match ",
    "impl ",
    "&mut ",
    "Vec<",
    "fn ",
    "::<",
    "..=",
    "::",
    "=>",
    "#[",
)

V5_EXTRA_ATOMICS: tuple[str, ...] = V5_TOOL_AND_CTRL_ATOMICS + V5_RUST_SYNTAX_ATOMICS
V5_MULTI_CHAR_ATOMICS: tuple[str, ...] = tuple(
    dict.fromkeys(V4_MULTI_CHAR_ATOMICS + V5_EXTRA_ATOMICS)
)

_V5_ATOMIC_PATTERN = "|".join(
    [re.escape(t) for t in SPECIAL_TOKENS]
    + [re.escape(t) for t in sorted(V5_MULTI_CHAR_ATOMICS, key=len, reverse=True)]
    + [re.escape(t) for t in SINGLE_CHAR_ATOMICS]
)
V5_ATOMIC_RE = re.compile(_V5_ATOMIC_PATTERN)


class PhilosopherV5Tokenizer(PhilosopherV2Tokenizer):
    """Lossless ``superbpe_op_atomic_v5`` tokenizer (``V = 32,768`` default; configurable for smoke).

    Preserves:
      - Special token IDs ``0..7`` bit-identically (``<PAD>..``</ans>``).
      - ``23/23`` formal operators + ``17/17`` v4 tool/obs/RPR atomics.
      - v5 Rust & WSP/AZR atomics (``rust_check:``, ``rustc_test:``, ``rustc:``, ``rust_test:``,
        ``wsp_hyper:``, ``azr_propose:``, plus Rust syntax idioms ``::``, ``->``, ``=>``, ``..=``,
        ``::<``, ``#[``, ``fn ``, ``impl ``, ``match ``, ``Result<``, ``Option<``, ``Vec<``,
        ``&mut ``, ``'static``, ``pub fn ``).
      - ``100.0%`` lossless byte-level roundtrip.
    """

    def __init__(
        self,
        vocab_size: int = 32768,
        *,
        stage1_ratio: float = 0.78,
        min_frequency: int = 2,
        max_superword_len: int = 32,
    ) -> None:
        base_v = 256 + len(SPECIAL_TOKENS)
        min_req = base_v + len(V5_MULTI_CHAR_ATOMICS)
        req_v = int(vocab_size)
        if req_v < min_req:
            raise ValueError(
                f"vocab_size must be >= {min_req} for superbpe_op_atomic_v5, got {req_v}"
            )
        super().__init__(
            mode="superbpe_op_atomic",
            vocab_size=req_v,
            stage1_ratio=stage1_ratio,
            min_frequency=min_frequency,
            max_superword_len=max_superword_len,
        )
        self._vocab = _build_base_vocab()
        self._id2tok = _build_id2tok(self._vocab)
        self._tok_s1 = _build_byte_level_tokenizer(self._vocab, use_regex=False)
        self._s1_json = json.loads(self._tok_s1.to_str())
        self._insert_v5_atomic_tokens()

    def _insert_v5_atomic_tokens(self) -> None:
        for atom in V5_MULTI_CHAR_ATOMICS:
            bl_atom = self._byte_pre.pre_tokenize_str(atom)[0][0]
            if bl_atom not in self._vocab:
                idx = len(self._vocab)
                self._vocab[bl_atom] = idx
                self._id2tok.append(bl_atom)
        atomic_map: dict[str, int] = dict(_SPECIAL_MAP)
        for atom in V5_MULTI_CHAR_ATOMICS + SINGLE_CHAR_ATOMICS:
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
    ) -> "PhilosopherV5Tokenizer":
        texts = [str(t) for t in corpus if t]
        target_v = self._requested_vocab_size if vocab_size is None else int(vocab_size)
        base_v = 256 + len(SPECIAL_TOKENS)
        bpe_budget = max(base_v, target_v - len(V5_MULTI_CHAR_ATOMICS))
        s1_target = max(base_v, min(bpe_budget, int(round(bpe_budget * self.stage1_ratio))))

        span_counts: Counter[str] = Counter()
        s1_spans: list[str] = []
        for t in texts:
            for sp in V5_ATOMIC_RE.split(t):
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
        self._insert_v5_atomic_tokens()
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
        for m in V5_ATOMIC_RE.finditer(text):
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
            "format_version": V5_TOKENIZER_FORMAT_VERSION,
            "mode": "superbpe_op_atomic_v5",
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
        tmp_path = json_path.with_suffix(json_path.suffix + ".tmp")
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True, allow_nan=False)
        tmp_path.replace(json_path)
        return json_path

    @classmethod
    def load(cls, path: str | Path) -> "PhilosopherV5Tokenizer":
        from tokenizers import Tokenizer

        in_path = Path(path)
        json_path = in_path / "tokenizer.json" if in_path.is_dir() else in_path
        with open(json_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if payload.get("format_version") != V5_TOKENIZER_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported v5 tokenizer format: {payload.get('format_version')!r}"
            )
        tok = cls(
            vocab_size=int(payload.get("requested_vocab_size", payload.get("vocab_size", 32768))),
            stage1_ratio=float(payload.get("stage1_ratio", 0.78)),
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


def build_superbpe_op_atomic_v5(
    *,
    curated: CuratedDatasetBundle | None = None,
    extra_texts: Sequence[str] = (),
    repo_root: str | Path = ".",
    vocab_size: int = 32768,
    stage1_ratio: float = 0.78,
    min_frequency: int = 2,
    n_proc_per_level: int = 250,
    curated_repeat: int = 3,
    include_repo_docs: bool = True,
    seed: int = 202615,
) -> PhilosopherV5Tokenizer:
    """Builds lossless ``superbpe_op_atomic_v5`` strictly from train/doc/stdlib corpora.

    Strict holdout exclusion: NEVER reads ``fixed_exam.json``, ``verifiable_test``,
    ``ai_think_test``, ``ood_induce_v2``, or any ``v40_*`` / ``v50_*`` spec markdown files!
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
                    if md.name.startswith(("v40_", "v50_")):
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

    tok = PhilosopherV5Tokenizer(
        vocab_size=int(vocab_size),
        stage1_ratio=float(stage1_ratio),
        min_frequency=int(min_frequency),
    )
    tok.train(corpus, vocab_size=int(vocab_size))
    return tok


def verify_v5_tokenizer_atomics(
    tokenizer: PhilosopherV5Tokenizer,
    sample_texts: Sequence[str] = (),
) -> dict[str, Any]:
    """Verifies special IDs 0..7, 23/23 formal ops, 17/17 v4 atomics, v5 Rust/WSP/AZR atomics & 100% roundtrip."""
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
    broken_v5 = [
        op
        for op in V5_EXTRA_ATOMICS
        if len(tokenizer.encode(op, add_bos=False, add_eos=False)) != 1
    ]
    all_multi_ok = all(
        len(tokenizer.encode(op, add_bos=False, add_eos=False)) == 1
        for op in V5_MULTI_CHAR_ATOMICS
    )
    test_strings = list(sample_texts) or [
        "py: set a=3; set b=1; set c=5; set clk=4; tick clk +2; if clk even then swap a,b -> <think> clk=6 even a=1 b=3 c=5 </think> <ans> 1,3,5,6 </ans>",
        "<think> [AUDIT] [PRESERVE] [REBUILD] [KEEP] </think> <tool> rust_check: pub fn add(x: &mut Vec<i32>) -> Result<Option<i32>, &'static str> { match x.pop() { Some(v) => Ok(Some(v)), None => Ok(None) } } </tool> <obs> {\"ok\": true} </obs> <ans> ok </ans>",
        "<tool> rustc_test: #[test] fn t() { let _ = (0..=4).collect::<Vec<_>>(); } </tool> <tool> wsp_hyper: alphaedit_fp32 </tool> <tool> azr_propose: deduction </tool> <tool> rustc: impl Foo { fn bar(&mut self) -> i32 { 1 } } </tool> <tool> rust_test: ok </tool>",
    ]
    rt_pct = tokenizer.verify_roundtrip(test_strings)
    return {
        "vocab_size": int(tokenizer.vocab_size),
        "specials_0_to_7_exact": bool(specials_ok),
        "core_ops_checked": len(V3_CORE_ATOMIC_OPS),
        "core_ops_100pct_atomic": len(broken_core) == 0,
        "v4_atomics_checked": len(V4_EXTRA_ATOMICS),
        "v4_atomics_100pct_atomic": len(broken_v4) == 0,
        "v5_atomics_checked": len(V5_EXTRA_ATOMICS),
        "v5_atomics_100pct_atomic": len(broken_v5) == 0,
        "all_multi_char_atomics_ok": bool(all_multi_ok),
        "broken_core_ops": broken_core,
        "broken_v4_atomics": broken_v4,
        "broken_v5_atomics": broken_v5,
        "roundtrip_pct": round(float(rt_pct), 4),
        "tool_start_id": tokenizer.tool_start_id,
        "tool_end_id": tokenizer.tool_end_id,
        "obs_start_id": tokenizer.obs_start_id,
        "obs_end_id": tokenizer.obs_end_id,
        "boundary_token_ids": list(tokenizer.boundary_token_ids),
    }


# =====================================================================
# 2. V5FastWeightLinear (Strictly FP32 Residual Execution for WSP v4.0!)
# =====================================================================

class V5FastWeightLinear(nn.Module):
    """BF16/FP32 Linear supporting strictly-FP32 factor-space WSP v4.0 residual execution.

    CRITICAL NUMERICAL CONTRACT (``#424``):
      - Base weight ``W_m`` stays read-only in its native dtype (BF16 on 950M, FP32 on smoke).
      - Low-rank AlphaEdit patches ``(A_m^perp, B_m)`` (either passed functionally via ``delta``
        for differentiable Context Distillation training OR attached via ``attach_wsp_patch_``)
        are ALWAYS stored and executed strictly in **FP32**:
          ``y_m(x) = (W_m x).float() + scale * ((x.float() @ A_m^perp.T) @ B_m.T)``
        so live keep-subspace leak remains ``< 1e-6`` and base weight drift stays exact ``0.0``!
      - Calling ``detach_wsp_patch_()`` removes attached patches with instant exact ``0.0`` rollback.
    """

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
        # Attached stack of strictly-FP32 WSP v4.0 residual factors: [(A_perp_f32, B_f32, scale)]
        self._wsp_patches: list[tuple[torch.Tensor, torch.Tensor, float]] = []

    @property
    def weight(self) -> nn.Parameter:
        return self.linear.weight

    @property
    def bias(self) -> nn.Parameter | None:
        return self.linear.bias

    @property
    def has_wsp_patch(self) -> bool:
        return len(self._wsp_patches) > 0

    @torch.no_grad()
    def attach_wsp_patch_(
        self,
        A_perp: torch.Tensor,
        B_mat: torch.Tensor,
        *,
        scale: float = 1.0,
        replace: bool = False,
    ) -> int:
        """Attaches a strictly-FP32 residual WSP v4.0 patch WITHOUT touching base weights (``0.0`` drift!)."""
        dev = self.linear.weight.device
        a_f32 = A_perp.detach().to(device=dev, dtype=torch.float32).contiguous()
        b_f32 = B_mat.detach().to(device=dev, dtype=torch.float32).contiguous()
        if replace:
            self._wsp_patches = [(a_f32, b_f32, float(scale))]
        else:
            self._wsp_patches.append((a_f32, b_f32, float(scale)))
        return len(self._wsp_patches)

    @torch.no_grad()
    def detach_wsp_patch_(self) -> int:
        """Removes all attached WSP residual patches (instant exact ``0.0`` rollback!)."""
        n = len(self._wsp_patches)
        self._wsp_patches = []
        return n

    @staticmethod
    def _eval_lowrank_fp32(
        x: torch.Tensor, A: torch.Tensor, B_mat: torch.Tensor, in_features: int, out_features: int
    ) -> torch.Tensor:
        if A.ndim == 2 and B_mat.ndim == 2:
            low = F.linear(x.float(), A.float())
            return F.linear(low, B_mat.float())
        if A.ndim == 3 and B_mat.ndim == 3:
            bsz = x.shape[0]
            orig_shape = x.shape
            x_2d = x.reshape(bsz, -1, in_features).float()
            low = torch.bmm(x_2d, A.float().transpose(1, 2))
            upd = torch.bmm(low, B_mat.float().transpose(1, 2))
            return upd.reshape(*orig_shape[:-1], out_features)
        raise ValueError(
            f"WSP delta (A, B) must both be 2D or both be 3D; got A={tuple(A.shape)}, B={tuple(B_mat.shape)}"
        )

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

        if delta is None and not self._wsp_patches:
            return y

        acc_f32 = y.float()
        if self._wsp_patches:
            for a_p, b_p, sc in self._wsp_patches:
                acc_f32 = acc_f32 + sc * self._eval_lowrank_fp32(
                    x, a_p, b_p, self.in_features, self.out_features
                )
        if delta is not None:
            A, B_mat = delta
            acc_f32 = acc_f32 + self._eval_lowrank_fp32(
                x, A, B_mat, self.in_features, self.out_features
            )
        return acc_f32.to(y.dtype)

    @torch.no_grad()
    def apply_delta_(self, A: torch.Tensor, B_mat: torch.Tensor, alpha: float = 1.0) -> None:
        """Legacy in-place merge helper (prefer ``attach_wsp_patch_`` for zero BF16 leak!)."""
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


# =====================================================================
# 3. Sequence Mixers: GatedFullAttn, GatedDeltaProduct (n_h=2), and KDA
# =====================================================================

class GatedFullAttnBlock(nn.Module):
    """Gated Full Causal Attention (NeurIPS 2025 Best Paper, ``arXiv:2505.06708``) + MoE/SwiGLU.

    Exact mixer params (excluding block-level ``norm2`` & ``mlp``):
      ``norm1(D) + qkv(3 D^2) + g_proj(D^2 + D) + q_norm(d_h) + k_norm(d_h) + out_proj(D^2)``
      ``= 5 D^2 + 2 D + 2 d_head`` (``2,950,784`` at ``D=768, H=12, d_head=64``).
    Uses PyTorch SDPA (auto FlashAttention-2/3 on H100 CUDA, Metal SDPA on MPS) with
    per-head FP32 QK-Norm, per-row Dynamic YaRN RoPE, and SDPA output sigmoid gating.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        mlp: nn.Module,
        use_qk_norm: bool = True,
        use_dynamic_yarn: bool = True,
        yarn_train_len: int = 2048,
        yarn_beta_fast: float = 32.0,
        yarn_beta_slow: float = 1.0,
        rope_base: float = 50000.0,
        attn_window: int | None = None,
        gate_init_bias: float = 2.0,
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
        self.g_proj = BF16Linear(self.d_model, self.d_model, bias=True, weight_dtype=weight_dtype)
        with torch.no_grad():
            if self.g_proj.bias is not None:
                self.g_proj.bias.fill_(float(gate_init_bias))
        self.q_norm = nn.RMSNorm(self.d_head) if self.use_qk_norm else None
        self.k_norm = nn.RMSNorm(self.d_head) if self.use_qk_norm else None
        self.out_proj = V5FastWeightLinear(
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
        gate = torch.sigmoid(self.g_proj(h, precision_override=precision_override).float())
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        eff_seq_len = seq_len_total
        if (
            eff_seq_len is None
            and attention_mask is not None
            and self.use_dynamic_yarn
            and T > self.yarn_train_len
        ):
            pos_idx = torch.arange(T, device=x.device).unsqueeze(0)
            eff_seq_len = (
                torch.where(attention_mask.bool(), pos_idx, torch.zeros_like(pos_idx)).amax(dim=-1)
                + 1
            ).clamp(min=1)

        q, k = self._apply_qkn_and_rope(q, k, offset=0, seq_len_total=eff_seq_len)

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

        y_flat = y.transpose(1, 2).reshape(B, T, D).float()
        y_gated = (y_flat * gate).to(x.dtype)
        x = x + self.out_proj(y_gated, delta=attn_o_delta, precision_override=precision_override)

        h2 = self.norm2(x.float()).to(x.dtype)
        if isinstance(self.mlp, V5AuxFreeFineGrainedMoE):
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
        B, L, D = x_step.shape
        h = self.norm1(x_step.float()).to(x_step.dtype)
        q, k, v = self.qkv(h, precision_override=precision_override).chunk(3, dim=-1)
        gate = torch.sigmoid(self.g_proj(h, precision_override=precision_override).float())
        q = q.view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.d_head).transpose(1, 2)

        q, k = self._apply_qkn_and_rope(q, k, offset=offset, seq_len_total=seq_len_total)

        if kv_state is None:
            k_buf, v_buf = k, v
        else:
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
            total_k = k_use.shape[2]
            q_pos = torch.arange(total_k - L, total_k, device=x_step.device).unsqueeze(1)
            k_pos = torch.arange(total_k, device=x_step.device).unsqueeze(0)
            allowed = k_pos <= q_pos
            if self.attn_window is not None:
                allowed = allowed & ((q_pos - k_pos) < int(self.attn_window))
            y = F.scaled_dot_product_attention(
                q, k_use, v_use, attn_mask=allowed.view(1, 1, L, total_k), is_causal=False
            )

        y_flat = y.transpose(1, 2).reshape(B, L, D).float()
        y_gated = (y_flat * gate).to(x_step.dtype)
        x_out = x_step + self.out_proj(y_gated, precision_override=precision_override)
        h2 = self.norm2(x_out.float()).to(x_out.dtype)
        m_out = (
            self.mlp.forward_with_aux(h2, precision_override=precision_override)[0]
            if isinstance(self.mlp, V5AuxFreeFineGrainedMoE)
            else self.mlp(h2, precision_override=precision_override)
        )
        new_kv = (k_buf, v_buf) if mutate_cache else (kv_state if kv_state is not None else (k, v))
        return x_out + m_out, new_kv


class GatedDeltaProductBlock(nn.Module):
    """Gated Rank-``n_h`` Householder DeltaProduct (``n_h=2, beta<=1.98``) + SiLU ``g_proj`` + MoE.

    Exact mixer params (excluding block-level ``norm2`` & ``mlp``):
      ``norm1(D) + conv(5D) + qkv(5D^2) + alpha(DH+H) + beta(2DH+2H) + g_proj(D^2) + out_norm(D) + out_proj(D^2)``
      ``= 7 D^2 + 3 D H + 3 H + 7 D`` (``4,161,828`` at ``D=768, H=12, n_h=2``).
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
        self.qkv = BF16Linear(
            self.d_model, (1 + 2 * self.n_h) * self.d_model, bias=False, weight_dtype=weight_dtype
        )
        self.alpha_proj = nn.Linear(self.d_model, self.n_heads)
        nn.init.constant_(self.alpha_proj.bias, float(alpha_init_bias))
        self.beta_proj = nn.Linear(self.d_model, self.n_h * self.n_heads)
        nn.init.constant_(self.beta_proj.bias, float(beta_init_bias))
        self.g_proj = BF16Linear(self.d_model, self.d_model, bias=False, weight_dtype=weight_dtype)
        self.out_norm = nn.RMSNorm(self.d_model)
        self.out_proj = V5FastWeightLinear(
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

        q = F.normalize(q_raw.view(B, T, H, dh).float(), dim=-1, eps=1e-6)
        k = F.normalize(k_raw.view(B, T, nh, H, dh).float(), dim=-1, eps=1e-6)
        v = v_raw.view(B, T, nh, H, dh).float()

        alpha_0 = apply_alpha_gate(self.alpha_proj(h_f32), zone=0.0, mode="none")
        if self.std_alpha_max is not None:
            alpha_0 = alpha_0.clamp(max=float(self.std_alpha_max))
        beta = self.beta_max * torch.sigmoid(self.beta_proj(h_f32)).view(B, T, nh, H)

        if pad_mask is not None:
            pm = pad_mask.to(torch.float32).unsqueeze(-1)
            alpha_0 = alpha_0 * pm + (1.0 - pm)
            beta = beta * pm.unsqueeze(-1)
        return q, k, v, alpha_0, beta

    def _apply_out_gate(
        self,
        y_real: torch.Tensor,
        h_f32: torch.Tensor,
        x_dtype: torch.dtype,
        precision_override: str | None,
    ) -> torch.Tensor:
        B, T, _, _ = y_real.shape
        y_flat = self.out_norm(y_real.float().reshape(B, T, self.d_model))
        g = F.silu(self.g_proj(h_f32.to(x_dtype), precision_override=precision_override).float())
        return (y_flat * g).to(x_dtype)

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
        y_gated = self._apply_out_gate(y_real, h_f32, x.dtype, precision_override)
        x = x + self.out_proj(y_gated, delta=wreath_out_delta, precision_override=precision_override)

        h2 = self.norm2(x.float()).to(x.dtype)
        if isinstance(self.mlp, V5AuxFreeFineGrainedMoE):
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
        y_gated = self._apply_out_gate(y_real, h_f32, x.dtype, precision_override)
        x = x + self.out_proj(y_gated, precision_override=precision_override)
        h2 = self.norm2(x.float()).to(x.dtype)
        m_out = (
            self.mlp.forward_with_aux(h2, precision_override=precision_override)[0]
            if isinstance(self.mlp, V5AuxFreeFineGrainedMoE)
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
        ht = h_f32.transpose(1, 2)
        cin = torch.cat([cbuf, ht], dim=2)
        w_c = self.conv.weight.squeeze(1)
        b_c = self.conv.bias

        h_conv_list = []
        cbufs_per_step: list[torch.Tensor] = []
        for p in range(L):
            win = cin[:, :, p : p + ks]
            hc = (win * w_c.unsqueeze(0)).sum(dim=2)
            if b_c is not None:
                hc = hc + b_c.unsqueeze(0)
            h_conv_list.append(F.silu(hc))
            if record_per_step_states:
                cbufs_per_step.append(win[:, :, 1:].contiguous() if ks > 1 else cbuf.clone())
        h_conv = torch.stack(h_conv_list, dim=1)
        cbuf_end = cin[:, :, -(ks - 1) :].contiguous() if ks > 1 else cbuf

        q, k, v, alpha_0, beta = self._project_qkv_gates(
            h_f32, h_conv, x_step.dtype, None, precision_override
        )
        S_cur = S.float()
        y_list = []
        step_states: list[tuple[torch.Tensor, torch.Tensor]] = []
        for p in range(L):
            for j in range(nh):
                kj = k[:, p, j]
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
            yp = (
                fp8_matmul(S_cur, qp.unsqueeze(-1), use_ste=False).squeeze(-1)
                if precision_override == "fp8_sim"
                else torch.matmul(S_cur, qp.unsqueeze(-1)).squeeze(-1)
            )
            y_list.append(yp)
            if record_per_step_states:
                step_states.append((cbufs_per_step[p], S_cur.clone()))

        y_real = torch.stack(y_list, dim=1)  # [B, L, H, dh]
        y_gated = self._apply_out_gate(y_real, h_f32, x_step.dtype, precision_override)
        x_out = x_step + self.out_proj(y_gated, precision_override=precision_override)
        h2 = self.norm2(x_out.float()).to(x_out.dtype)
        m_out = (
            self.mlp.forward_with_aux(h2, precision_override=precision_override)[0]
            if isinstance(self.mlp, V5AuxFreeFineGrainedMoE)
            else self.mlp(h2, precision_override=precision_override)
        )
        return x_out + m_out, (cbuf_end, S_cur), step_states


# ---- Kimi Delta Attention (KDA, arXiv:2510.26692) ----

def sequential_kda_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    *,
    init_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference exact sequential FP32 KDA recurrence over ``[B, T, H, d]``.

    Recurrence per step ``t`` (``S_t: [B, H, d_k, d_v]``):
      ``S_dec = Diag(exp(log_alpha_t)) @ S_{t-1}``
      ``S_t = (I - beta_t k_t k_t^T) S_dec + beta_t k_t v_t^T``
      ``y_t = q_t^T S_t``
    """
    B, T, H, dk = k.shape
    dv = v.shape[-1]
    qf, kf, vf = q.float(), k.float(), v.float()
    af = torch.exp(log_alpha.float().clamp(max=0.0))  # [B, T, H, dk]
    bf = beta.float()  # [B, T, H]
    S = (
        init_state.float().clone()
        if init_state is not None
        else torch.zeros((B, H, dk, dv), device=k.device, dtype=torch.float32)
    )
    outs = []
    for t in range(T):
        qt, kt, vt = qf[:, t], kf[:, t], vf[:, t]
        at = af[:, t].unsqueeze(-1)  # [B, H, dk, 1]
        bt = bf[:, t].unsqueeze(-1)  # [B, H, 1]
        S_dec = at * S
        pred_v = torch.matmul(kt.unsqueeze(-2), S_dec).squeeze(-2)  # [B, H, dv]
        u_t = bt * (vt - pred_v)  # [B, H, dv]
        S = S_dec + kt.unsqueeze(-1) * u_t.unsqueeze(-2)
        outs.append(torch.matmul(qt.unsqueeze(-2), S).squeeze(-2))
    return torch.stack(outs, dim=1).to(v.dtype), S


def _call_fla_chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    *,
    return_final_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Calls ``fla.ops.kda.chunk_kda`` with explicit ``scale=1.0`` matching PyTorch KDA & ``step_multi``."""
    assert _fla_chunk_kda is not None
    return _fla_chunk_kda(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        log_alpha.contiguous(),
        beta.contiguous(),
        scale=1.0,
        output_final_state=return_final_state,
        use_qk_l2norm_in_kernel=False,
    )


def chunk_parallel_kda_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    *,
    chunk_size: int = 16,
    precision: str = "fp32",
    return_final_state: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exact Chunkwise WY Kimi Delta Attention (KDA) scan in FP32 with CUDA ``fla`` auto-dispatch.

    - On CUDA when ``fla.ops.kda.chunk_kda`` is installed and ``precision != 'fp8_sim'``,
      dispatches directly to the fused Triton ``chunk_kda`` kernel with explicit ``scale=1.0``
      and ``use_qk_l2norm_in_kernel=False`` so H100 CUDA matches M4 Pro MPS/CPU bit-accurately.
    - On Apple Silicon MPS, CPU, or CUDA without ``fla``, executes the exact division-free
      FP32 Chunkwise WY KDA solver matching ``sequential_kda_scan`` to ``< 1e-5`` with zero
      overflow even for tiny ``alpha``!
    """
    B, T, H, dk = k.shape
    dv = v.shape[-1]
    device = k.device
    if T == 0:
        empty_y = v.new_zeros((B, 0, H, dv))
        if return_final_state:
            return empty_y, torch.zeros((B, H, dk, dv), device=device, dtype=torch.float32)
        return empty_y

    if (
        _fla_chunk_kda is not None
        and q.is_cuda
        and precision != "fp8_sim"
    ):
        try:
            o_fla, s_fla = _call_fla_chunk_kda(
                q, k, v, log_alpha, beta, return_final_state=return_final_state
            )
            if return_final_state:
                assert s_fla is not None
                return o_fla.to(v.dtype), s_fla.float()
            return o_fla.to(v.dtype)
        except Exception:
            pass

    if precision == "fp8_sim":
        y_seq, s_seq = sequential_kda_scan(
            quantize_fp8_e4m3(q.float(), use_ste=False),
            quantize_fp8_e4m3(k.float(), use_ste=False),
            quantize_fp8_e4m3(v.float(), use_ste=False),
            log_alpha.float(),
            beta.float(),
        )
        return (y_seq.to(v.dtype), s_seq) if return_final_state else y_seq.to(v.dtype)

    C = min(max(1, int(chunk_size)), 16)
    pad = (C - (T % C)) % C
    if pad > 0:
        q_p = F.pad(q.float(), (0, 0, 0, 0, 0, pad))
        k_p = F.pad(k.float(), (0, 0, 0, 0, 0, pad))
        v_p = F.pad(v.float(), (0, 0, 0, 0, 0, pad))
        g_p = F.pad(log_alpha.float().clamp(max=0.0), (0, 0, 0, 0, 0, pad), value=0.0)
        b_p = F.pad(beta.float(), (0, 0, 0, pad), value=0.0)
    else:
        q_p = q.float()
        k_p = k.float()
        v_p = v.float()
        g_p = log_alpha.float().clamp(max=0.0)
        b_p = beta.float()

    Tp = k_p.shape[1]
    nc = Tp // C
    Q = q_p.permute(0, 2, 1, 3).reshape(B, H, nc, C, dk)
    K = k_p.permute(0, 2, 1, 3).reshape(B, H, nc, C, dk)
    V = v_p.permute(0, 2, 1, 3).reshape(B, H, nc, C, dv)
    G_step = g_p.permute(0, 2, 1, 3).reshape(B, H, nc, C, dk)
    Be = b_p.permute(0, 2, 1).reshape(B, H, nc, C)

    # Cumulative log-decay within each chunk: G[t] = sum_{s=0..t} log_alpha[s] <= 0
    G_cum = torch.cumsum(G_step, dim=-2)  # [B, H, nc, C, dk]
    gamma = torch.exp(G_cum)  # [B, H, nc, C, dk]

    idx = torch.arange(C, device=device)
    tril_mask = idx.unsqueeze(1) >= idx.unsqueeze(0)
    strict_tril = idx.unsqueeze(1) > idx.unsqueeze(0)

    # Bounded pairwise channel decay D_{i, j} = exp(G_i - G_j) in (0, 1] for i >= j (ZERO overflow!)
    diff_g = (G_cum.unsqueeze(-2) - G_cum.unsqueeze(-3)).clamp(max=0.0)  # [B, H, nc, C, C, dk]
    D_chan = torch.where(
        tril_mask.view(1, 1, 1, C, C, 1),
        torch.exp(diff_g),
        torch.zeros_like(diff_g),
    )

    # Strictly lower-triangular [C, C] matrix: L_{t, j} = beta_t * <k_t, D_{t, j} * k_j>
    kk_dec = (K.unsqueeze(-2) * D_chan * K.unsqueeze(-3)).sum(dim=-1)  # [B, H, nc, C, C]
    L = (Be.unsqueeze(-1) * kk_dec) * strict_tril.to(torch.float32)

    # Exact FP32 Schur-complement inverse M = (I + L)^{-1}
    M = _invert_unit_lower_triangular(L)

    U0 = torch.matmul(M, V * Be.unsqueeze(-1))  # [B, H, nc, C, dv]
    W = torch.matmul(M, K * gamma * Be.unsqueeze(-1))  # [B, H, nc, C, dk]

    # Intra-chunk QK causal attention matrix: A_qk_{t, j} = <q_t, D_{t, j} * k_j> for t >= j
    A_qk = (Q.unsqueeze(-2) * D_chan * K.unsqueeze(-3)).sum(dim=-1)  # [B, H, nc, C, C]
    Q_g = Q * gamma  # [B, H, nc, C, dk]
    K_end = K * D_chan[..., -1, :, :]  # [B, H, nc, C, dk]
    g_end = gamma[..., -1, :].unsqueeze(-1)  # [B, H, nc, dk, 1]

    S = torch.zeros((B, H, dk, dv), device=device, dtype=torch.float32)
    outs = []
    for c_idx in range(nc):
        Uc = U0[:, :, c_idx] - torch.matmul(W[:, :, c_idx], S)  # [B, H, C, dv]
        outs.append(torch.matmul(Q_g[:, :, c_idx], S) + torch.matmul(A_qk[:, :, c_idx], Uc))
        S = g_end[:, :, c_idx] * S + torch.matmul(K_end[:, :, c_idx].transpose(-1, -2), Uc)

    out = torch.cat(outs, dim=2)[:, :, :T].permute(0, 2, 1, 3).to(v.dtype)
    if return_final_state:
        return out, S
    return out


class KimiDeltaAttentionBlock(nn.Module):
    """Kimi Delta Attention (``KDA``, ``arXiv:2510.26692``) + MoE/SwiGLU block.

    Exact mixer params (excluding block-level ``norm2`` & ``mlp``):
      ``norm1(D) + qkv(3 D^2) + q/k/v_conv(15 D) + decay_down(D*(D/4)) + decay_up((D/4)*D + D)``
      ``+ beta_proj(D*H + H) + g_out(D^2) + out_norm(D) + out_proj(D^2)``
      ``= 5 D^2 + 2 D (D/4) + D H + H + 18 D`` (``3,267,084`` at ``D=768, H=12``).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        mlp: nn.Module,
        scan_chunk_size: int = 16,
        decay_init_bias: float = 2.0,
        beta_init_bias: float = -2.0,
        weight_dtype: torch.dtype = torch.bfloat16,
        out_init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.d_decay_rank = max(4, self.d_model // 4)
        self.scan_chunk_size = int(scan_chunk_size)

        self.norm1 = nn.RMSNorm(self.d_model)
        self.qkv = BF16Linear(self.d_model, 3 * self.d_model, bias=False, weight_dtype=weight_dtype)
        self.q_conv = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=4, padding=3, groups=self.d_model
        )
        self.k_conv = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=4, padding=3, groups=self.d_model
        )
        self.v_conv = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=4, padding=3, groups=self.d_model
        )
        self.decay_down = BF16Linear(
            self.d_model, self.d_decay_rank, bias=False, weight_dtype=weight_dtype
        )
        self.decay_up = BF16Linear(
            self.d_decay_rank, self.d_model, bias=True, weight_dtype=weight_dtype
        )
        with torch.no_grad():
            if self.decay_up.bias is not None:
                self.decay_up.bias.fill_(float(decay_init_bias))
        self.beta_proj = nn.Linear(self.d_model, self.n_heads)
        nn.init.constant_(self.beta_proj.bias, float(beta_init_bias))
        self.g_out = BF16Linear(self.d_model, self.d_model, bias=False, weight_dtype=weight_dtype)
        self.out_norm = nn.RMSNorm(self.d_model)
        self.out_proj = V5FastWeightLinear(
            self.d_model, self.d_model, bias=False, weight_dtype=weight_dtype, init_std=out_init_std
        )
        self.norm2 = nn.RMSNorm(self.d_model)
        self.mlp = mlp

    def _compute_gates(
        self,
        h_f32: torch.Tensor,
        x_dtype: torch.dtype,
        pad_mask: torch.Tensor | None,
        precision_override: str | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = h_f32.shape
        d_mid = F.silu(self.decay_down(h_f32.to(x_dtype), precision_override=precision_override))
        g_raw = self.decay_up(d_mid, precision_override=precision_override).float()
        log_alpha = F.logsigmoid(g_raw).view(B, T, self.n_heads, self.d_head)
        beta = torch.sigmoid(self.beta_proj(h_f32))  # [B, T, H]
        if pad_mask is not None:
            pm = pad_mask.to(torch.float32)
            log_alpha = log_alpha * pm.view(B, T, 1, 1)
            beta = beta * pm.view(B, T, 1)
        return log_alpha, beta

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
        H, dh = self.n_heads, self.d_head
        h_f32 = self.norm1(x.float())
        if pad_mask is not None:
            h_f32 = h_f32 * pad_mask.to(torch.float32).unsqueeze(-1)
        q_raw, k_raw, v_raw = self.qkv(
            h_f32.to(x.dtype), precision_override=precision_override
        ).chunk(3, dim=-1)

        qf = q_raw.float()
        kf = k_raw.float()
        vf = v_raw.float()
        if pad_mask is not None:
            pm = pad_mask.to(torch.float32).unsqueeze(-1)
            qf, kf, vf = qf * pm, kf * pm, vf * pm

        qc = F.silu(self.q_conv(qf.transpose(1, 2))[:, :, :T].transpose(1, 2))
        kc = F.silu(self.k_conv(kf.transpose(1, 2))[:, :, :T].transpose(1, 2))
        vc = F.silu(self.v_conv(vf.transpose(1, 2))[:, :, :T].transpose(1, 2))
        if pad_mask is not None:
            pm = pad_mask.to(torch.float32).unsqueeze(-1)
            qc, kc, vc = qc * pm, kc * pm, vc * pm

        q = F.normalize(qc.view(B, T, H, dh), dim=-1, eps=1e-6)
        k = F.normalize(kc.view(B, T, H, dh), dim=-1, eps=1e-6)
        v = vc.view(B, T, H, dh)
        log_alpha, beta = self._compute_gates(h_f32, x.dtype, pad_mask, precision_override)

        scan_prec = "fp8_sim" if precision_override == "fp8_sim" else "fp32"
        y_kda = chunk_parallel_kda_scan(
            q,
            k,
            v,
            log_alpha,
            beta,
            chunk_size=self.scan_chunk_size,
            precision=scan_prec,
            return_final_state=False,
        )
        assert isinstance(y_kda, torch.Tensor)
        y_norm = self.out_norm(y_kda.float().reshape(B, T, D))
        g_o = F.silu(self.g_out(h_f32.to(x.dtype), precision_override=precision_override).float())
        x = x + self.out_proj(
            (y_norm * g_o).to(x.dtype),
            delta=wreath_out_delta,
            precision_override=precision_override,
        )

        h2 = self.norm2(x.float()).to(x.dtype)
        if isinstance(self.mlp, V5AuxFreeFineGrainedMoE):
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
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        B, T, D = x.shape
        H, dh = self.n_heads, self.d_head
        ks = self.q_conv.kernel_size[0]
        h_f32 = self.norm1(x.float())
        q_raw, k_raw, v_raw = self.qkv(
            h_f32.to(x.dtype), precision_override=precision_override
        ).chunk(3, dim=-1)
        qt, kt, vt = q_raw.float().transpose(1, 2), k_raw.float().transpose(1, 2), v_raw.float().transpose(1, 2)
        qc = F.silu(self.q_conv(qt)[:, :, :T].transpose(1, 2))
        kc = F.silu(self.k_conv(kt)[:, :, :T].transpose(1, 2))
        vc = F.silu(self.v_conv(vt)[:, :, :T].transpose(1, 2))

        def _tail(t_in: torch.Tensor) -> torch.Tensor:
            return t_in[:, :, -(ks - 1) :].contiguous() if T >= ks - 1 else F.pad(t_in, (ks - 1 - T, 0))

        q_cb, k_cb, v_cb = _tail(qt), _tail(kt), _tail(vt)
        q = F.normalize(qc.view(B, T, H, dh), dim=-1, eps=1e-6)
        k = F.normalize(kc.view(B, T, H, dh), dim=-1, eps=1e-6)
        v = vc.view(B, T, H, dh)
        log_alpha, beta = self._compute_gates(h_f32, x.dtype, None, precision_override)

        scan_prec = "fp8_sim" if precision_override == "fp8_sim" else "fp32"
        y_kda, S_end = chunk_parallel_kda_scan(
            q,
            k,
            v,
            log_alpha,
            beta,
            chunk_size=self.scan_chunk_size,
            precision=scan_prec,
            return_final_state=True,
        )
        y_norm = self.out_norm(y_kda.float().reshape(B, T, D))
        g_o = F.silu(self.g_out(h_f32.to(x.dtype), precision_override=precision_override).float())
        x = x + self.out_proj((y_norm * g_o).to(x.dtype), precision_override=precision_override)
        h2 = self.norm2(x.float()).to(x.dtype)
        m_out = (
            self.mlp.forward_with_aux(h2, precision_override=precision_override)[0]
            if isinstance(self.mlp, V5AuxFreeFineGrainedMoE)
            else self.mlp(h2, precision_override=precision_override)
        )
        return x + m_out, (q_cb, k_cb, v_cb, S_end.contiguous())

    @torch.no_grad()
    def step_multi(
        self,
        x_step: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
        *,
        precision_override: str | None = None,
        record_per_step_states: bool = False,
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    ]:
        B, L, D = x_step.shape
        H, dh = self.n_heads, self.d_head
        device = x_step.device
        ks = self.q_conv.kernel_size[0]

        if state is None:
            q_cb = torch.zeros((B, D, ks - 1), device=device, dtype=torch.float32)
            k_cb = torch.zeros((B, D, ks - 1), device=device, dtype=torch.float32)
            v_cb = torch.zeros((B, D, ks - 1), device=device, dtype=torch.float32)
            S = torch.zeros((B, H, dh, dh), device=device, dtype=torch.float32)
        else:
            q_cb, k_cb, v_cb, S = state

        h_f32 = self.norm1(x_step.float())
        q_raw, k_raw, v_raw = self.qkv(
            h_f32.to(x_step.dtype), precision_override=precision_override
        ).chunk(3, dim=-1)

        def _conv_step(
            raw_t: torch.Tensor, cb: torch.Tensor, conv: nn.Conv1d
        ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
            cin = torch.cat([cb, raw_t.float().transpose(1, 2)], dim=2)
            wc = conv.weight.squeeze(1)
            bc = conv.bias
            outs_c: list[torch.Tensor] = []
            cbs_p: list[torch.Tensor] = []
            for p in range(L):
                win = cin[:, :, p : p + ks]
                c_val = (win * wc.unsqueeze(0)).sum(dim=2)
                if bc is not None:
                    c_val = c_val + bc.unsqueeze(0)
                outs_c.append(F.silu(c_val))
                if record_per_step_states:
                    cbs_p.append(win[:, :, 1:].contiguous() if ks > 1 else cb.clone())
            cb_end = cin[:, :, -(ks - 1) :].contiguous() if ks > 1 else cb
            return torch.stack(outs_c, dim=1), cb_end, cbs_p

        qc, q_cb_end, q_cbs = _conv_step(q_raw, q_cb, self.q_conv)
        kc, k_cb_end, k_cbs = _conv_step(k_raw, k_cb, self.k_conv)
        vc, v_cb_end, v_cbs = _conv_step(v_raw, v_cb, self.v_conv)

        q = F.normalize(qc.view(B, L, H, dh), dim=-1, eps=1e-6)
        k = F.normalize(kc.view(B, L, H, dh), dim=-1, eps=1e-6)
        v = vc.view(B, L, H, dh)
        log_alpha, beta = self._compute_gates(h_f32, x_step.dtype, None, precision_override)
        alpha = torch.exp(log_alpha.clamp(max=0.0))

        S_cur = S.float()
        y_list = []
        step_states: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for p in range(L):
            qp, kp, vp = q[:, p], k[:, p], v[:, p]
            ap = alpha[:, p].unsqueeze(-1)  # [B, H, dh, 1]
            bp = beta[:, p].unsqueeze(-1)  # [B, H, 1]
            S_dec = ap * S_cur
            pred_v = torch.matmul(kp.unsqueeze(-2), S_dec).squeeze(-2)
            u_p = bp * (vp - pred_v)
            S_cur = S_dec + kp.unsqueeze(-1) * u_p.unsqueeze(-2)
            y_list.append(torch.matmul(qp.unsqueeze(-2), S_cur).squeeze(-2))
            if record_per_step_states:
                step_states.append((q_cbs[p], k_cbs[p], v_cbs[p], S_cur.clone()))

        y_all = torch.stack(y_list, dim=1).reshape(B, L, D)
        y_norm = self.out_norm(y_all.float())
        g_o = F.silu(self.g_out(h_f32.to(x_step.dtype), precision_override=precision_override).float())
        x_out = x_step + self.out_proj((y_norm * g_o).to(x_step.dtype), precision_override=precision_override)
        h2 = self.norm2(x_out.float()).to(x_out.dtype)
        m_out = (
            self.mlp.forward_with_aux(h2, precision_override=precision_override)[0]
            if isinstance(self.mlp, V5AuxFreeFineGrainedMoE)
            else self.mlp(h2, precision_override=precision_override)
        )
        return x_out + m_out, (q_cb_end, k_cb_end, v_cb_end, S_cur), step_states


# =====================================================================
# 4. V5AuxFreeFineGrainedMoE (E=64, K=4, d_exp=320, d_shared=512, CUDA grouped_mm + Zero-Drop)
# =====================================================================

class V5AuxFreeFineGrainedMoE(nn.Module):
    """DeepSeek-V3 Fine-Grained Aux-Loss-Free Sparse SwiGLU MoE (`E=64, K=4, d_exp=320, d_shared=512`).

    Features:
      - FP32 zero-WD router (``self.router``) with non-differentiable per-expert bias buffer
        ``expert_bias`` clamped to ``[-1.0, +1.0]`` updated strictly over non-PAD tokens.
      - Warmup dead-expert watchdog: boosts any zero-load expert slightly faster during warmup.
      - ``0%`` PAD capacity theft during training.
      - Auto CUDA H100 ``torch._grouped_mm`` dispatch when available (with clean static ``bmm``
        fallback on MPS/CPU).
      - Native static zero-drop micro-chunking at eval/decode -> exact ``bs = 1, 8, 16, 32`` parity.
      - Function-preserving zero-shock ``expand_experts_zero_shock_`` AND ``widen_shared_mlp_net2net_``
        (both guaranteed exact ``Step-0 max logit diff == 0.000000``!).
    """

    def __init__(
        self,
        d_model: int,
        n_experts: int = 64,
        top_k: int = 4,
        d_exp: int = 320,
        d_shared: int = 512,
        *,
        aux_loss_free: bool = True,
        capacity_factor: float = 2.0,
        router_noise_std: float = 0.015,
        bias_clamp: float = 1.0,
        eval_micro_chunk_size: int = 8,
        use_grouped_mm_cuda: bool = True,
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
        self.use_grouped_mm_cuda = bool(use_grouped_mm_cuda)

        # FP32 zero-WD router (meta-device safe!)
        self.router = nn.Linear(self.d_model, self.n_experts, bias=False)
        if not self.router.weight.is_meta:
            nn.init.orthogonal_(self.router.weight, gain=0.02)
        self.register_buffer("expert_bias", torch.zeros(self.n_experts, dtype=torch.float32))

        self.exp_w12 = nn.Parameter(
            torch.empty((self.n_experts, self.d_model, 2 * self.d_exp), dtype=weight_dtype)
        )
        self.exp_w3 = nn.Parameter(
            torch.empty((self.n_experts, self.d_exp, self.d_model), dtype=weight_dtype)
        )
        if not self.exp_w12.is_meta:
            nn.init.normal_(self.exp_w12, mean=0.0, std=0.02)
            nn.init.normal_(self.exp_w3, mean=0.0, std=float(down_init_std))

        if self.d_shared > 0:
            self.shared_w12 = BF16Linear(
                self.d_model, 2 * self.d_shared, bias=False, weight_dtype=weight_dtype
            )
            self.shared_down = V5FastWeightLinear(
                self.d_shared,
                self.d_model,
                bias=False,
                weight_dtype=weight_dtype,
                init_std=down_init_std,
            )
        else:
            self.shared_w12 = None
            self.shared_down = None

        self._cur_lb_loss: torch.Tensor | None = None
        self._cur_z_loss: torch.Tensor | None = None
        self._active_pad_mask: torch.Tensor | None = None
        self._explicit_precision_override: str | None = None
        self._has_explicit_precision: bool = False
        self._last_f_e_tensor: torch.Tensor | None = None
        self._telemetry_stale: bool = False

        self.last_expert_loads: list[float] = [1.0 / max(1, self.n_experts)] * self.n_experts
        self.last_load_cv: float = 0.0
        self.last_drop_rate: float = 0.0
        self.last_routing_entropy_norm: float = 1.0
        self.last_pad_theft_count: int = 0
        self.last_dead_expert_count: int = 0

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
    def update_expert_bias_(
        self, gamma: float, *, dead_boost: float = 2.0, recenter: bool = True
    ) -> None:
        """DeepSeek-V3 non-differentiable bias update with warmup dead-expert watchdog & zero-mean recentering."""
        if (not self.aux_loss_free) or float(gamma) <= 0.0 or self._last_f_e_tensor is None:
            return
        f_e = self._last_f_e_tensor.to(self.expert_bias.device, dtype=torch.float32)
        target = 1.0 / float(max(1, self.n_experts))
        step = float(gamma) * torch.sign(target - f_e)
        if dead_boost > 1.0:
            dead_mask = f_e <= 1e-8
            step = torch.where(dead_mask, step * float(dead_boost), step)
        self.expert_bias.add_(step)
        if recenter:
            self.expert_bias.sub_(self.expert_bias.mean())
        self.expert_bias.clamp_(-self.bias_clamp, self.bias_clamp)

    @torch.no_grad()
    def refresh_telemetry_from_last_f_e_(self) -> None:
        """Updates host-side routing diagnostics lazily outside ``torch.compile`` regions."""
        if self._last_f_e_tensor is None:
            return
        loads = self._last_f_e_tensor.detach().cpu()
        self.last_expert_loads = [round(float(v), 5) for v in loads.tolist()]
        mean_l = float(loads.mean().clamp(min=1e-6).item())
        self.last_load_cv = round(float(loads.std(unbiased=False).item()) / mean_l, 4)
        p_clip = loads.clamp(min=1e-9)
        ent = float(-(p_clip * p_clip.log()).sum().item())
        self.last_routing_entropy_norm = round(ent / max(1e-6, math.log(float(max(2, self.n_experts)))), 4)
        self.last_dead_expert_count = int((loads <= 1e-8).sum().item())
        self._telemetry_stale = False

    @torch.no_grad()
    def expand_experts_zero_shock_(
        self,
        n_new_experts: int,
        *,
        copy_top_loaded: bool = True,
        init_bias_suppress: float = -2.0,
    ) -> int:
        """Function-preserving zero-shock routed expert expansion (``Step-0 diff == 0.000000``)."""
        n_add = int(n_new_experts)
        if n_add <= 0:
            return self.n_experts
        old_e = self.n_experts
        new_e = old_e + n_add
        dev = self.exp_w12.device
        w_dt = self.exp_w12.dtype

        new_w12 = torch.empty((n_add, self.d_model, 2 * self.d_exp), device=dev, dtype=w_dt)
        if copy_top_loaded and len(self.last_expert_loads) == old_e:
            order = sorted(range(old_e), key=lambda i: -self.last_expert_loads[i])
            for j in range(n_add):
                new_w12[j].copy_(self.exp_w12.data[order[j % old_e]])
        else:
            nn.init.normal_(new_w12, mean=0.0, std=0.02)
        new_w3 = torch.zeros((n_add, self.d_exp, self.d_model), device=dev, dtype=w_dt)

        self.exp_w12 = nn.Parameter(torch.cat([self.exp_w12.data, new_w12], dim=0))
        self.exp_w3 = nn.Parameter(torch.cat([self.exp_w3.data, new_w3], dim=0))

        new_router = nn.Linear(self.d_model, new_e, bias=False, device=dev, dtype=torch.float32)
        new_router.weight.data[:old_e].copy_(self.router.weight.data)
        new_router.weight.data[old_e:].zero_()
        self.router = new_router

        old_min = float(self.expert_bias.min().item()) if old_e > 0 else 0.0
        sup_val = min(float(init_bias_suppress), old_min - 1.5)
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

    @torch.no_grad()
    def widen_shared_mlp_net2net_(
        self,
        n_add_channels: int,
        *,
        symmetry_noise_std: float = 1e-3,
        seed: int = 42,
    ) -> int:
        """Function-preserving Net2Net shared-expert widening (exact ``Step-0 diff == 0.000000``)."""
        n_add = int(n_add_channels)
        if n_add <= 0 or self.shared_w12 is None or self.shared_down is None:
            return self.d_shared
        old_d = int(self.d_shared)
        new_d = old_d + n_add
        D = int(self.d_model)
        w_dt = self.shared_w12.weight.dtype
        dev = self.shared_w12.weight.device
        gen = torch.Generator(device="cpu").manual_seed(int(seed))

        w_a, w_b = self.shared_w12.weight.data.chunk(2, dim=0)
        row_norms = (w_a.float().pow(2).sum(dim=-1) + w_b.float().pow(2).sum(dim=-1)).sqrt()
        order = torch.argsort(row_norms, descending=True).tolist()

        extra_a = torch.empty((n_add, D), device=dev, dtype=torch.float32)
        extra_b = torch.empty((n_add, D), device=dev, dtype=torch.float32)
        for j in range(n_add):
            src = order[j % old_d]
            na = torch.randn((D,), generator=gen, dtype=torch.float32).to(dev) * float(symmetry_noise_std)
            nb = torch.randn((D,), generator=gen, dtype=torch.float32).to(dev) * float(symmetry_noise_std)
            extra_a[j].copy_(w_a[src].float() + na)
            extra_b[j].copy_(w_b[src].float() + nb)

        new_w12_w = torch.cat([w_a, extra_a.to(w_dt), w_b, extra_b.to(w_dt)], dim=0).contiguous()
        new_w12 = BF16Linear(D, 2 * new_d, bias=False, weight_dtype=w_dt).to(dev)
        new_w12.weight.data.copy_(new_w12_w)

        old_down = self.shared_down.weight.data  # [D, old_d]
        zero_cols = torch.zeros((D, n_add), device=dev, dtype=old_down.dtype)
        new_down_w = torch.cat([old_down, zero_cols], dim=1).contiguous()
        new_down = V5FastWeightLinear(new_d, D, bias=False, weight_dtype=old_down.dtype).to(dev)
        new_down.weight.data.copy_(new_down_w)
        # Preserve any attached FP32 WSP residual patches (zero-padded along expanded d_shared input!)
        if self.shared_down._wsp_patches:
            for a_p, b_p, sc in self.shared_down._wsp_patches:
                a_pad = F.pad(a_p, (0, n_add), value=0.0)
                new_down.attach_wsp_patch_(a_pad, b_p, scale=sc, replace=False)

        self.shared_w12 = new_w12
        self.shared_down = new_down
        self.d_shared = new_d
        return new_d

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

    def _try_cuda_grouped_mm(
        self,
        x_flat: torch.Tensor,
        top_idx: torch.Tensor,
        top_w: torch.Tensor,
        v_mask: torch.Tensor,
        *,
        _allow_non_cuda_for_test: bool = False,
    ) -> torch.Tensor | None:
        """Fused Hopper H100 CUDA ``torch._grouped_mm`` dispatch (zero-drop, zero PAD theft).

        Guards against PyTorch #152668 Hopper CUTLASS backward hang when any expert has
        ``counts[e] == 0`` or ``N < 64`` by falling back cleanly to the static ``bmm`` path.
        Also skips ``.item()`` stream syncs when ``torch.compiler.is_compiling()`` is True
        so block-level ``torch.compile`` traces a single graph with zero host syncs.
        """
        N, D = x_flat.shape
        is_compiling = bool(hasattr(torch, "compiler") and torch.compiler.is_compiling())
        if (
            is_compiling
            or (not self.use_grouped_mm_cuda)
            or ((not x_flat.is_cuda) and (not _allow_non_cuda_for_test))
            or (N < 64)
            or (not hasattr(torch, "_grouped_mm"))
        ):
            return None
        try:
            E = self.n_experts
            K = self.top_k
            flat_tok = torch.arange(N, device=x_flat.device).unsqueeze(1).expand(N, K).reshape(-1)
            flat_exp = top_idx.reshape(-1)
            flat_w = (top_w * v_mask.unsqueeze(-1)).reshape(-1)
            valid = flat_w > 0.0
            if not bool(valid.any().item()):
                return torch.zeros_like(x_flat)
            v_tok = flat_tok[valid]
            v_exp = flat_exp[valid]
            v_w = flat_w[valid]

            order = torch.argsort(v_exp, stable=True)
            s_tok = v_tok[order]
            s_exp = v_exp[order]
            s_w = v_w[order]

            counts = torch.bincount(s_exp, minlength=E).to(torch.int32)
            # Mandatory H100 PyTorch #152668 guard: every expert must have >= 1 token!
            if not bool((counts > 0).all().item()):
                return None
            offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
            x_sorted = x_flat.index_select(0, s_tok).to(torch.bfloat16)
            h12 = torch._grouped_mm(x_sorted, self.exp_w12.to(torch.bfloat16), offs=offs)
            a, b = h12.chunk(2, dim=-1)
            y_sorted = torch._grouped_mm(
                (F.silu(a) * b).to(torch.bfloat16), self.exp_w3.to(torch.bfloat16), offs=offs
            )
            out_f32 = torch.zeros((N, D), device=x_flat.device, dtype=torch.float32)
            out_f32.index_add_(0, s_tok, y_sorted.float() * s_w.unsqueeze(-1))
            return out_f32.to(x_flat.dtype)
        except Exception:
            return None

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

        r_logits = self.router(x_flat.float())  # [N, E]
        if self.training and self.router_noise_std > 0.0:
            r_logits = r_logits + torch.randn_like(r_logits) * self.router_noise_std

        if self.aux_loss_free:
            scores = torch.sigmoid(r_logits)
            sel_scores = scores + self.expert_bias.unsqueeze(0)
            _, top_idx = torch.topk(sel_scores, k=K, dim=-1)
            top_w = scores.gather(1, top_idx)
            top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)

            dispatch_oh = F.one_hot(top_idx, num_classes=E).float().sum(dim=1)
            f_e = (dispatch_oh * v_mask.unsqueeze(-1)).sum(dim=0) / (v_denom * float(K))

            oh_bt = dispatch_oh.view(B, T, E)
            s_norm = scores / scores.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            p_bt = s_norm.view(B, T, E)
            seq_den = v_mask_bt.sum(dim=1, keepdim=True).clamp(min=1.0)
            f_seq = (oh_bt * v_mask_bt.unsqueeze(-1)).sum(dim=1) / (seq_den * float(K))
            p_seq = (p_bt * v_mask_bt.unsqueeze(-1)).sum(dim=1) / seq_den
            lb_loss = (float(E) * (f_seq * p_seq).sum(dim=-1)).mean()
            z_loss = x.new_zeros((), dtype=torch.float32)
        else:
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
        drop_rate = 0.0

        is_compiling = bool(hasattr(torch, "compiler") and torch.compiler.is_compiling())

        # Auto CUDA H100 `_grouped_mm` fast path when available (BF16/CUDA eager only; compile uses static bmm)
        gmm_out: torch.Tensor | None = None
        if (not is_compiling) and precision_override not in ("fp32", "fp8_sim") and comp_dtype == torch.bfloat16:
            gmm_out = self._try_cuda_grouped_mm(x_flat, top_idx, top_w, v_mask)

        if gmm_out is not None:
            out_flat = gmm_out
            drop_rate = 0.0
        elif use_zero_drop:
            c_sz = max(1, self.eval_micro_chunk_size)
            if N <= c_sz:
                out_flat = self._run_gathered_chunk(
                    x_flat, top_idx, top_w, v_mask, comp_dtype, precision_override
                )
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
            w_route = torch.zeros((N, E), device=dev, dtype=torch.float32)
            w_route.scatter_add_(1, top_idx, top_w)
            w_route = w_route * v_mask.unsqueeze(-1)
            w_en = w_route.transpose(0, 1)  # [E, N]

            raw_cap = int(math.ceil(self.capacity_factor * float(K * N) / float(E)))
            align = 16 if N >= 32 else 4
            cap = min(N, max(align, ((raw_cap + align - 1) // align) * align))
            cap_w, cap_tok = torch.topk(w_en, k=cap, dim=-1)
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

            if not is_compiling:
                with torch.no_grad():
                    n_ass = float((w_en > 0.0).float().sum().item())
                    n_kept = float((cap_w > 0.0).float().sum().item())
                    drop_rate = max(0.0, 1.0 - n_kept / max(1.0, n_ass))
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
            if is_compiling:
                self._telemetry_stale = True
            else:
                self.last_drop_rate = round(float(drop_rate), 5)
                self.last_pad_theft_count = pad_theft_count
                self.refresh_telemetry_from_last_f_e_()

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
# 5. Native 4-Level Continuum Memory & Depth-Axis Modules
#    (Engram + Side-Engram, MIRAS-Yaad LaCT LMM, Plastic MoE-LoRA,
#     Block AttnRes, V5HuginnInject + Adaptive Halting)
# =====================================================================

class EngramMemoryLayer(nn.Module):
    """Native DeepSeek ``Engram`` Conditional Memory (``arXiv:2601.07372``) + Append-Only ``Side-Engram``.

    Exact base params per layer (``4`` prime heads, e.g. ``(81853, 81869, 81919, 82039)``, ``d_mem=128``):
      - Base table: ``sum(prime_buckets) * d_mem`` (``41,943,040`` at flagship)
      - Projections/Norms/Conv: ``k_proj(e_dim*D) + v_proj(e_dim*D) + norm_h(D) + norm_k(D) + conv(5*D)``
        ``= 2 * e_dim * D + 7 * D`` (``791,808`` at flagship)
      - Total: ``42,734,848`` / layer -> ``85,469,696`` across ``2`` layers (exact spec parity!).

    Append-only ``Side-Engram`` vault is stored in zero-init FP32 buffers (NOT base parameters),
    enabling lifelong ``O(1)`` verified fact writes during Wake with **exact ``0.0`` base weight drift**
    and zero-shock ``expand_side_engram_capacity_zero_shock_`` growth!
    """

    _HEAD_NGRAMS: tuple[int, ...] = (2, 2, 3, 3)
    _HEAD_M1: tuple[int, ...] = (1315423911, 2654435761, 16777619, 2166136261)
    _HEAD_M2: tuple[int, ...] = (2246822519, 3266489917, 374761393, 668265263)
    _HEAD_M3: tuple[int, ...] = (1597334677, 3812015801, 2869860233, 3592172831)

    def __init__(
        self,
        d_model: int,
        *,
        prime_buckets: tuple[int, ...] = (81853, 81869, 81919, 82039),
        d_mem: int = 128,
        side_capacity: int = 256,
        weight_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.prime_buckets = tuple(int(p) for p in prime_buckets)
        self.n_heads = len(self.prime_buckets)
        self.d_mem = int(d_mem)
        self.e_dim = self.n_heads * self.d_mem
        self.total_slots = int(sum(self.prime_buckets))

        offsets: list[int] = []
        acc = 0
        for p in self.prime_buckets:
            offsets.append(acc)
            acc += int(p)
        self.head_offsets: tuple[int, ...] = tuple(offsets)

        # Single contiguous prime-bucket table (`total_slots * d_mem` params)
        self.table = nn.Embedding(self.total_slots, self.d_mem)
        if not self.table.weight.is_meta:
            nn.init.normal_(self.table.weight, mean=0.0, std=0.02)
        if weight_dtype == torch.bfloat16:
            self.table.weight.data = self.table.weight.data.to(torch.bfloat16)

        self.k_proj = BF16Linear(self.e_dim, self.d_model, bias=False, weight_dtype=weight_dtype)
        self.v_proj = BF16Linear(self.e_dim, self.d_model, bias=False, weight_dtype=weight_dtype)
        if not self.v_proj.weight.is_meta:
            nn.init.normal_(self.v_proj.weight, mean=0.0, std=0.01)
        self.norm_h = nn.RMSNorm(self.d_model)
        self.norm_k = nn.RMSNorm(self.d_model)
        self.conv = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=4, padding=3, groups=self.d_model
        )

        # Zero-init append-only Side-Engram vault (buffers -> 0.0 base weight drift!)
        cap = max(8, int(side_capacity))
        self.side_capacity = cap
        self.register_buffer("side_hashes", torch.full((cap,), -1, dtype=torch.long))
        self.register_buffer("side_values", torch.zeros((cap, self.d_model), dtype=torch.float32))
        self.register_buffer("side_count", torch.zeros((1,), dtype=torch.long))

    def _compute_head_indices(
        self,
        tok_ids: torch.Tensor,
        prev_tok_ids: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        """Deterministic input-ID n-gram prime hashing (supports cached ``prev_tok_ids [B, 2]``)."""
        B, T = tok_ids.shape
        t0 = tok_ids.to(torch.long)
        if prev_tok_ids is None:
            t_m1 = F.pad(t0[:, :-1], (1, 0), value=0)
            t_m2 = F.pad(t0[:, :-2], (2, 0), value=0) if T >= 2 else torch.zeros_like(t0)
        else:
            cat = torch.cat([prev_tok_ids.to(device=tok_ids.device, dtype=torch.long), t0], dim=1)
            t_m1 = cat[:, 1 : 1 + T]
            t_m2 = cat[:, 0:T]

        idxs: list[torch.Tensor] = []
        for h_i, (p_h, off_h) in enumerate(zip(self.prime_buckets, self.head_offsets)):
            ng = self._HEAD_NGRAMS[h_i % len(self._HEAD_NGRAMS)]
            m1 = self._HEAD_M1[h_i % len(self._HEAD_M1)]
            m2 = self._HEAD_M2[h_i % len(self._HEAD_M2)]
            m3 = self._HEAD_M3[h_i % len(self._HEAD_M3)]
            if ng == 2:
                raw = (t_m1 * m1) ^ (t0 * m2)
            else:
                raw = (t_m2 * m1) ^ (t_m1 * m2) ^ (t0 * m3)
            slot = torch.remainder(raw.abs(), p_h) + off_h
            idxs.append(slot)
        return idxs

    @staticmethod
    def _compute_side_hash(tok_ids: torch.Tensor, prev_tok_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Deterministic positive 63-bit bigram hash for append-only ``Side-Engram`` lookup."""
        t0 = tok_ids.to(torch.long)
        if prev_tok_ids is None:
            t_m1 = F.pad(t0[:, :-1], (1, 0), value=0)
        else:
            cat = torch.cat([prev_tok_ids.to(device=tok_ids.device, dtype=torch.long), t0], dim=1)
            t_m1 = cat[:, 1 : 1 + tok_ids.shape[1]]
        # Keep strictly non-negative and != -1 sentinel
        return ((t_m1 * 1000003) ^ (t0 * 2654435761)) & 0x7FFFFFFFFFFFFFFF

    def _lookup_side_engram(
        self,
        h_f32: torch.Tensor,
        tok_ids: torch.Tensor,
        prev_tok_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n_used = int(self.side_count.item())
        if n_used <= 0:
            return torch.zeros_like(h_f32)
        q_hash = self._compute_side_hash(tok_ids, prev_tok_ids=prev_tok_ids)  # [B, T]
        used_h = self.side_hashes[:n_used]  # [U]
        used_v = self.side_values[:n_used]  # [U, D]
        matches = (q_hash.unsqueeze(-1) == used_h.view(1, 1, n_used))  # [B, T, U]
        any_hit = matches.any(dim=-1)  # [B, T]
        if not bool(any_hit.any().item()):
            return torch.zeros_like(h_f32)
        hit_idx = matches.float().argmax(dim=-1)  # [B, T]
        vals = used_v[hit_idx] * any_hit.unsqueeze(-1).to(torch.float32)
        # Context-aware familiarity scaling (bounded residual)
        cos = (F.normalize(h_f32, dim=-1, eps=1e-6) * F.normalize(vals, dim=-1, eps=1e-6)).sum(
            dim=-1, keepdim=True
        )
        gate = torch.sigmoid(2.0 * cos) * any_hit.unsqueeze(-1).to(torch.float32)
        return gate * vals

    @torch.no_grad()
    def upsert_side_engram_(
        self,
        tok_ids: Sequence[int] | torch.Tensor,
        value_vec: torch.Tensor,
        *,
        blend: float = 0.5,
    ) -> int:
        """Appends or updates verified bigram hashes into ``Side-Engram`` (``0.0`` base weight drift!)."""
        dev = self.side_hashes.device
        t = (
            tok_ids.to(device=dev, dtype=torch.long)
            if isinstance(tok_ids, torch.Tensor)
            else torch.tensor(list(tok_ids), device=dev, dtype=torch.long)
        )
        if t.ndim == 1:
            t = t.unsqueeze(0)
        if t.shape[1] < 2:
            return int(self.side_count.item())
        hashes = self._compute_side_hash(t)[0, 1:].tolist()  # non-trivial bigrams
        v_f32 = value_vec.detach().to(device=dev, dtype=torch.float32).reshape(-1)
        if v_f32.numel() != self.d_model:
            raise ValueError(f"Expected value_vec of size {self.d_model}, got {v_f32.numel()}")
        v_norm = v_f32 / v_f32.norm().clamp(min=1.0) * min(float(v_f32.norm().item()), 1.0)

        used = int(self.side_count.item())
        existing_map: dict[int, int] = {
            int(self.side_hashes[i].item()): i for i in range(used)
        }
        for hv in hashes:
            h_int = int(hv)
            if h_int in existing_map:
                slot = existing_map[h_int]
                self.side_values[slot].mul_(1.0 - float(blend)).add_(v_norm, alpha=float(blend))
            elif used < self.side_capacity:
                self.side_hashes[used] = h_int
                self.side_values[used].copy_(v_norm)
                existing_map[h_int] = used
                used += 1
        self.side_count.fill_(used)
        return used

    @torch.no_grad()
    def expand_side_engram_capacity_zero_shock_(self, n_add_slots: int = 256) -> int:
        """Expands ``Side-Engram`` vault capacity with zero-init entries (exact ``Step-0 diff == 0.0``)."""
        n_add = int(n_add_slots)
        if n_add <= 0:
            return self.side_capacity
        dev = self.side_hashes.device
        new_hashes = torch.cat(
            [self.side_hashes, torch.full((n_add,), -1, device=dev, dtype=torch.long)], dim=0
        )
        new_vals = torch.cat(
            [self.side_values, torch.zeros((n_add, self.d_model), device=dev, dtype=torch.float32)],
            dim=0,
        )
        self.register_buffer("side_hashes", new_hashes)
        self.register_buffer("side_values", new_vals)
        self.side_capacity = int(new_hashes.shape[0])
        return self.side_capacity

    def side_state_dict(self) -> dict[str, Any]:
        return {
            "side_capacity": int(self.side_capacity),
            "side_hashes": self.side_hashes.detach().cpu().clone(),
            "side_values": self.side_values.detach().cpu().clone(),
            "side_count": self.side_count.detach().cpu().clone(),
        }

    @torch.no_grad()
    def load_side_state_dict_(self, state: dict[str, Any]) -> None:
        dev = self.side_hashes.device
        sh = state["side_hashes"].to(device=dev, dtype=torch.long).clone()
        sv = state["side_values"].to(device=dev, dtype=torch.float32).clone()
        sc = state["side_count"].to(device=dev, dtype=torch.long).clone()
        self.register_buffer("side_hashes", sh)
        self.register_buffer("side_values", sv)
        self.register_buffer("side_count", sc)
        self.side_capacity = int(sh.shape[0])

    def _lookup_base_kv(
        self,
        tok_ids: torch.Tensor,
        x_dtype: torch.dtype,
        prev_tok_ids: torch.Tensor | None,
        precision_override: str | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        head_idxs = self._compute_head_indices(tok_ids, prev_tok_ids=prev_tok_ids)
        e_parts = [self.table(idx_h) for idx_h in head_idxs]
        e_cat = torch.cat(e_parts, dim=-1).to(x_dtype)
        k_t = self.k_proj(e_cat, precision_override=precision_override)
        v_t = self.v_proj(e_cat, precision_override=precision_override)
        return k_t, v_t

    def forward(
        self,
        x: torch.Tensor,
        tok_ids: torch.Tensor,
        *,
        pad_mask: torch.Tensor | None = None,
        use_side_engram: bool = True,
        precision_override: str | None = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        k_t, v_t = self._lookup_base_kv(tok_ids, x.dtype, None, precision_override)
        h_f32 = x.float()
        nh = self.norm_h(h_f32)
        nk = self.norm_k(k_t.float())
        alpha = torch.sigmoid((nh * nk).sum(dim=-1, keepdim=True) / math.sqrt(float(D)))
        gv = alpha * v_t.float()
        if pad_mask is not None:
            gv = gv * pad_mask.to(torch.float32).unsqueeze(-1)
        conv_out = F.silu(self.conv(gv.transpose(1, 2))[:, :, :T].transpose(1, 2))
        if pad_mask is not None:
            conv_out = conv_out * pad_mask.to(torch.float32).unsqueeze(-1)
        delta = conv_out + gv
        if use_side_engram:
            side_d = self._lookup_side_engram(h_f32, tok_ids, prev_tok_ids=None)
            if pad_mask is not None:
                side_d = side_d * pad_mask.to(torch.float32).unsqueeze(-1)
            delta = delta + side_d
        return x + delta.to(x.dtype)

    @torch.no_grad()
    def step_multi(
        self,
        x_step: torch.Tensor,
        tok_ids: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor] | None,
        *,
        use_side_engram: bool = True,
        precision_override: str | None = None,
        record_per_step_states: bool = False,
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor],
        list[tuple[torch.Tensor, torch.Tensor]],
    ]:
        """Cached multi-token Engram step carrying ``(prev_tok_ids [B, 2], conv_cbuf [B, D, 3])``."""
        B, L, D = x_step.shape
        dev = x_step.device
        ks = self.conv.kernel_size[0]
        if state is None:
            prev_toks = torch.zeros((B, 2), device=dev, dtype=torch.long)
            cbuf = torch.zeros((B, D, ks - 1), device=dev, dtype=torch.float32)
        else:
            prev_toks, cbuf = state

        k_t, v_t = self._lookup_base_kv(tok_ids, x_step.dtype, prev_toks, precision_override)
        h_f32 = x_step.float()
        nh = self.norm_h(h_f32)
        nk = self.norm_k(k_t.float())
        alpha = torch.sigmoid((nh * nk).sum(dim=-1, keepdim=True) / math.sqrt(float(D)))
        gv = alpha * v_t.float()

        cin = torch.cat([cbuf, gv.transpose(1, 2)], dim=2)
        w_c = self.conv.weight.squeeze(1)
        b_c = self.conv.bias
        tok_hist = torch.cat([prev_toks, tok_ids.to(torch.long)], dim=1)  # [B, 2 + L]

        conv_outs = []
        step_states: list[tuple[torch.Tensor, torch.Tensor]] = []
        for p in range(L):
            win = cin[:, :, p : p + ks]
            c_val = (win * w_c.unsqueeze(0)).sum(dim=2)
            if b_c is not None:
                c_val = c_val + b_c.unsqueeze(0)
            conv_outs.append(F.silu(c_val))
            if record_per_step_states:
                pt_p = tok_hist[:, p + 1 : p + 3].contiguous()
                cb_p = win[:, :, 1:].contiguous() if ks > 1 else cbuf.clone()
                step_states.append((pt_p, cb_p))

        conv_out = torch.stack(conv_outs, dim=1)
        delta = conv_out + gv
        if use_side_engram:
            delta = delta + self._lookup_side_engram(h_f32, tok_ids, prev_tok_ids=prev_toks)

        prev_end = tok_hist[:, -2:].contiguous()
        cbuf_end = cin[:, :, -(ks - 1) :].contiguous() if ks > 1 else cbuf
        return x_step + delta.to(x_step.dtype), (prev_end, cbuf_end), step_states


class MIRASYaadLaCTLMM(nn.Module):
    """Native ``MIRAS-Yaad + LaCT`` 2-Layer SwiGLU Neural Long-Term Memory (``arXiv:2504.13173``, ``2505.23884``).

    Exact parameter count per layer:
      ``q,k,v,o [4 * D * d_lmm] + slow prior SwiGLU W_0 [3 * d_lmm^2] + norm_in/norm_m/fam_gate/ctrl_proj [6 * D]``
      ``= 4 * D * d_lmm + 3 * d_lmm^2 + 6 * D`` (``1,626,624`` at ``D=768, d_lmm=384`` -> ``3,253,248`` across 2 layers!).

    Invariants:
      - **Exact ``Step-0 diff == 0.000000``:** Centered Context-Familiarity Gate starts at exact ``0.0``
        while receiving strictly non-zero Step-0 gradients!
      - **Yaad Huber Outlier Clipping (``delta_H = 1.0``):** Bounds fast-weight update gradients against
        adversarial/noisy token spikes!
      - **Memora Elastic Retention:** Fast-weight deltas ``fast_delta_*`` (FP32 buffers, ``0.0`` base drift!)
        continuously decay back toward meta-learned slow prior ``W_0``!
    """

    def __init__(
        self,
        d_model: int,
        d_lmm: int = 384,
        *,
        huber_delta: float = 1.0,
        fam_bias_init: float = -2.0,
        max_lr: float = 0.03,
        max_ret: float = 0.05,
        tau_w: float = 0.25,
        weight_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_lmm = int(d_lmm)
        self.huber_delta = float(huber_delta)
        self.fam_bias_init = float(fam_bias_init)
        self.max_lr = float(max_lr)
        self.max_ret = float(max_ret)
        self.tau_w = float(tau_w)
        self._fam_zero_anchor = 1.0 / (1.0 + math.exp(-float(fam_bias_init)))

        # Projections (4 * D * d_lmm)
        self.q_proj = BF16Linear(self.d_model, self.d_lmm, bias=False, weight_dtype=weight_dtype)
        self.k_proj = BF16Linear(self.d_model, self.d_lmm, bias=False, weight_dtype=weight_dtype)
        self.v_proj = BF16Linear(self.d_model, self.d_lmm, bias=False, weight_dtype=weight_dtype)
        self.o_proj = BF16Linear(self.d_lmm, self.d_model, bias=False, weight_dtype=weight_dtype)

        # Slow meta-learned prior SwiGLU W_0 strictly in FP32 (3 * d_lmm^2)
        s = 1.0 / math.sqrt(float(max(1, self.d_lmm)))
        self.w0_gate = nn.Parameter(torch.empty((self.d_lmm, self.d_lmm), dtype=torch.float32))
        self.w0_up = nn.Parameter(torch.empty((self.d_lmm, self.d_lmm), dtype=torch.float32))
        self.w0_down = nn.Parameter(torch.empty((self.d_lmm, self.d_lmm), dtype=torch.float32))
        if not self.w0_gate.is_meta:
            nn.init.normal_(self.w0_gate, std=s)
            nn.init.normal_(self.w0_up, std=s)
            nn.init.normal_(self.w0_down, std=s)

        # Gates & norms strictly in FP32 (1*D + 1*D + 2*D + 2*D = 6*D)
        self.norm_in = nn.RMSNorm(self.d_model)
        self.norm_m = nn.RMSNorm(self.d_model)
        self.fam_gate = nn.Linear(2 * self.d_model, 1, bias=False)
        self.ctrl_proj = nn.Linear(self.d_model, 2, bias=False)
        if not self.fam_gate.weight.is_meta:
            nn.init.zeros_(self.fam_gate.weight)
            nn.init.normal_(self.ctrl_proj.weight, std=0.02)

        # FP32 fast-weight deltas & momentum buffers (0.0 base weight drift during Wake!)
        self.register_buffer("fast_delta_gate", torch.zeros((self.d_lmm, self.d_lmm), dtype=torch.float32))
        self.register_buffer("fast_delta_up", torch.zeros((self.d_lmm, self.d_lmm), dtype=torch.float32))
        self.register_buffer("fast_delta_down", torch.zeros((self.d_lmm, self.d_lmm), dtype=torch.float32))
        self.register_buffer("fast_z_gate", torch.zeros((self.d_lmm, self.d_lmm), dtype=torch.float32))
        self.register_buffer("fast_z_up", torch.zeros((self.d_lmm, self.d_lmm), dtype=torch.float32))
        self.register_buffer("fast_z_down", torch.zeros((self.d_lmm, self.d_lmm), dtype=torch.float32))
        self.register_buffer("fast_fam_bias", torch.zeros((1,), dtype=torch.float32))
        self.register_buffer("ema_surprise", torch.zeros((1,), dtype=torch.float32))

        self.last_gate_mean: float = 0.0
        self.last_delta_rms: float = 0.0
        self.last_yaad_loss: float = 0.0

    def _effective_weights(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.w0_gate + self.fast_delta_gate,
            self.w0_up + self.fast_delta_up,
            self.w0_down + self.fast_delta_down,
        )

    def _eval_memory_mlp(
        self,
        inp_f32: torch.Tensor,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
    ) -> torch.Tensor:
        g = F.silu(F.linear(inp_f32, w_gate))
        u = F.linear(inp_f32, w_up)
        return F.linear(g * u, w_down)

    def forward(
        self,
        x: torch.Tensor,
        *,
        use_fast_weights: bool = True,
        return_aux: bool = False,
        precision_override: str | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        h_n = self.norm_in(x.float())
        q = F.normalize(
            self.q_proj(h_n.to(x.dtype), precision_override=precision_override).float(),
            dim=-1,
            eps=1e-6,
        )
        if use_fast_weights:
            wg, wu, wd = self._effective_weights()
            fam_b = self.fam_bias_init + self.fast_fam_bias
        else:
            wg, wu, wd = self.w0_gate, self.w0_up, self.w0_down
            fam_b = x.new_tensor(self.fam_bias_init, dtype=torch.float32)

        m_raw = self._eval_memory_mlp(q, wg, wu, wd)
        m_out = self.o_proj(m_raw.to(x.dtype), precision_override=precision_override).float()
        m_n = self.norm_m(m_out)

        fam_logit = self.fam_gate(torch.cat([h_n, m_n], dim=-1))
        g_fam = torch.sigmoid(fam_logit + fam_b) - self._fam_zero_anchor
        delta_f32 = 1.5 * torch.tanh((g_fam * m_out) / 1.5)

        with torch.no_grad():
            self.last_gate_mean = float(g_fam.abs().mean().item())
            self.last_delta_rms = float(delta_f32.pow(2).mean().sqrt().item())

        y = x + delta_f32.to(x.dtype)
        if return_aux:
            return y, {"h_in": h_n, "g_fam": g_fam, "delta_f32": delta_f32}
        return y

    def compute_yaad_assoc_loss(
        self,
        x: torch.Tensor,
        *,
        pad_mask: torch.Tensor | None = None,
        precision_override: str | None = None,
    ) -> torch.Tensor:
        """Differentiable Yaad Huber associative memory + control-gate loss (for pretraining & dead-param audit)."""
        h_n = self.norm_in(x.float())
        h_cast = h_n.to(x.dtype)
        q = F.normalize(self.q_proj(h_cast, precision_override=precision_override).float(), dim=-1, eps=1e-6)
        k = F.normalize(self.k_proj(h_cast, precision_override=precision_override).float(), dim=-1, eps=1e-6)
        v = self.v_proj(h_cast, precision_override=precision_override).float()
        wg, wu, wd = self._effective_weights()
        pred_v = self._eval_memory_mlp(k, wg, wu, wd)
        huber_kv = F.huber_loss(pred_v, v, reduction="none", delta=self.huber_delta).mean(dim=-1)

        # Auto-associative readout consistency exercises q_proj, o_proj & norm_m cleanly at Step 0
        read_q = self.o_proj(
            self._eval_memory_mlp(q, wg, wu, wd).to(x.dtype), precision_override=precision_override
        ).float()
        huber_read = F.huber_loss(
            self.norm_m(read_q), h_n.detach(), reduction="none", delta=self.huber_delta
        ).mean(dim=-1)
        ctrl = self.ctrl_proj(h_n)
        ctrl_reg = ctrl.pow(2).mean(dim=-1)

        tot_tok = huber_kv + 0.1 * huber_read + 0.01 * ctrl_reg
        if pad_mask is not None:
            pm = pad_mask.float()
            loss = (tot_tok * pm).sum() / pm.sum().clamp(min=1.0)
        else:
            loss = tot_tok.mean()
        with torch.no_grad():
            self.last_yaad_loss = float(loss.detach().item())
        return loss

    @torch.no_grad()
    def lact_update_chunk_(
        self,
        x_chunk: torch.Tensor,
        *,
        pad_mask: torch.Tensor | None = None,
        lr_scale: float = 1.0,
        open_fam_bias_step: float = 0.15,
    ) -> dict[str, float]:
        """Large-Chunk Test-Time Training (LaCT) FP32 fast-weight update with Yaad Huber outlier clipping!

        Strictly updates FP32 fast-weight buffers (``0.0`` base ``W_0`` parameter drift!).
        """
        h_n = self.norm_in(x_chunk.detach().float())
        h_cast = h_n.to(self.k_proj.weight.dtype)
        k = F.normalize(self.k_proj(h_cast).float(), dim=-1, eps=1e-6)
        v = self.v_proj(h_cast).float()
        if pad_mask is not None:
            pm = pad_mask.to(device=h_n.device, dtype=torch.float32).unsqueeze(-1)
            denom = pm.sum().clamp(min=1.0)
            ctrl_mean = (self.ctrl_proj(h_n) * pm).sum(dim=(0, 1)) / denom
        else:
            pm = None
            ctrl_mean = self.ctrl_proj(h_n).mean(dim=(0, 1))

        eta_m = 0.50 + 0.40 * float(torch.sigmoid(ctrl_mean[0]).item())
        theta_lr = self.max_lr * float(torch.sigmoid(ctrl_mean[1]).item()) * float(lr_scale)
        alpha_ret = self.max_ret * (1.0 - eta_m)

        # Compute exact Yaad Huber gradient strictly wrt local temporary clones of fast_delta_*
        with torch.enable_grad():
            dg = self.fast_delta_gate.detach().clone().requires_grad_(True)
            du = self.fast_delta_up.detach().clone().requires_grad_(True)
            dd = self.fast_delta_down.detach().clone().requires_grad_(True)
            wg = self.w0_gate.detach() + dg
            wu = self.w0_up.detach() + du
            wd = self.w0_down.detach() + dd
            pred = self._eval_memory_mlp(k, wg, wu, wd)
            per_tok = F.huber_loss(pred, v, reduction="none", delta=self.huber_delta).sum(dim=-1)
            if pm is not None:
                loss = (per_tok * pm.squeeze(-1)).sum() / pm.sum().clamp(min=1.0)
            else:
                loss = per_tok.mean()
            grads = torch.autograd.grad(loss, (dg, du, dd))

        def _clip_norm(t: torch.Tensor, max_n: float) -> torch.Tensor:
            nrm = float(t.norm().item())
            if nrm > max_n and nrm > 1e-8:
                return t * (max_n / nrm)
            return t

        for buf_d, buf_z, g_t in zip(
            (self.fast_delta_gate, self.fast_delta_up, self.fast_delta_down),
            (self.fast_z_gate, self.fast_z_up, self.fast_z_down),
            grads,
        ):
            g_clean = g_t.clamp(-self.huber_delta, self.huber_delta)
            buf_z.mul_(eta_m).add_(g_clean, alpha=-theta_lr)
            step_upd = _clip_norm(buf_z, self.tau_w)
            # Memora elastic retention: fast_delta decays back toward 0 -> W_eff decays toward W_0!
            buf_d.mul_(1.0 - alpha_ret).add_(step_upd)
            # Bound overall fast-weight deviation norm for long-horizon stability
            d_norm = float(buf_d.norm().item())
            if d_norm > 4.0 * self.tau_w:
                buf_d.mul_((4.0 * self.tau_w) / d_norm)

        if open_fam_bias_step > 0.0:
            self.fast_fam_bias.add_(float(open_fam_bias_step)).clamp_(0.0, 2.0)

        l_val = float(loss.detach().item())
        self.ema_surprise.mul_(0.8).add_(0.2 * l_val)
        self.last_yaad_loss = l_val
        return {
            "yaad_huber_loss": round(l_val, 5),
            "eta_m": round(eta_m, 4),
            "theta_lr": round(theta_lr, 6),
            "alpha_ret": round(alpha_ret, 5),
            "fast_delta_norm": round(
                float(
                    (
                        self.fast_delta_gate.pow(2).sum()
                        + self.fast_delta_up.pow(2).sum()
                        + self.fast_delta_down.pow(2).sum()
                    )
                    .sqrt()
                    .item()
                ),
                5,
            ),
        }

    @torch.no_grad()
    def decay_momentum_(self, factor: float = 0.0) -> None:
        self.fast_z_gate.mul_(float(factor))
        self.fast_z_up.mul_(float(factor))
        self.fast_z_down.mul_(float(factor))

    @torch.no_grad()
    def reset_fast_weights_(self) -> None:
        self.fast_delta_gate.zero_()
        self.fast_delta_up.zero_()
        self.fast_delta_down.zero_()
        self.fast_z_gate.zero_()
        self.fast_z_up.zero_()
        self.fast_z_down.zero_()
        self.fast_fam_bias.zero_()
        self.ema_surprise.zero_()

    def fast_state_dict(self) -> dict[str, torch.Tensor]:
        return {
            "fast_delta_gate": self.fast_delta_gate.detach().cpu().clone(),
            "fast_delta_up": self.fast_delta_up.detach().cpu().clone(),
            "fast_delta_down": self.fast_delta_down.detach().cpu().clone(),
            "fast_z_gate": self.fast_z_gate.detach().cpu().clone(),
            "fast_z_up": self.fast_z_up.detach().cpu().clone(),
            "fast_z_down": self.fast_z_down.detach().cpu().clone(),
            "fast_fam_bias": self.fast_fam_bias.detach().cpu().clone(),
            "ema_surprise": self.ema_surprise.detach().cpu().clone(),
        }

    @torch.no_grad()
    def load_fast_state_dict_(self, state: dict[str, torch.Tensor]) -> None:
        dev = self.fast_delta_gate.device
        for k in (
            "fast_delta_gate",
            "fast_delta_up",
            "fast_delta_down",
            "fast_z_gate",
            "fast_z_up",
            "fast_z_down",
            "fast_fam_bias",
            "ema_surprise",
        ):
            if k in state:
                getattr(self, k).copy_(state[k].to(device=dev, dtype=torch.float32))


class V5NativePlasticMoELoRA(nn.Module):
    """Native Expandable Plastic MoE-LoRA Bank mounted strictly on Coda layers ``D2-D5``.

    Exact parameter count per layer:
      ``router [D * n_slots] + lora_A [n_slots * r * D] + lora_B [n_slots * D * r]``
      ``= n_slots * 2 * D * r + D * n_slots`` (``202,752`` at ``D=768, n_slots=8, r=16`` -> ``811,008`` across 4 layers!).

    Guarantees:
      - ``lora_B == 0.0`` init -> **exact ``Step-0 max diff == 0.000000``**.
      - ``expand_plastic_slots_zero_shock_(n_new)`` uses ``-60.0`` ``slot_enable_bias`` + zero ``lora_B``
        so expanding slots even after old slots are trained preserves **exact ``0.000000`` Step-0 diff**!
      - Core-prototype similarity suppression curbs stability tax on core prompts.
    """

    def __init__(
        self,
        d_model: int,
        *,
        n_slots: int = 8,
        top_k: int = 2,
        lora_rank: int = 16,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_slots = int(n_slots)
        self.top_k = min(int(top_k), self.n_slots)
        self.lora_rank = int(lora_rank)

        self.router = nn.Linear(self.d_model, self.n_slots, bias=False)
        self.lora_A = nn.Parameter(
            torch.empty((self.n_slots, self.lora_rank, self.d_model), dtype=torch.float32)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((self.n_slots, self.d_model, self.lora_rank), dtype=torch.float32)
        )
        if not self.lora_A.is_meta:
            nn.init.orthogonal_(self.router.weight, gain=0.1)
            # Gram-Schmidt orthogonal slot initializations
            existing: list[torch.Tensor] = []
            for s_i in range(self.n_slots):
                mat = torch.randn((self.lora_rank, self.d_model), dtype=torch.float32)
                if existing:
                    ex = torch.cat(existing, dim=0)
                    mat = mat - (mat @ ex.t()) @ ex
                q_t, _ = torch.linalg.qr(mat.t(), mode="reduced")
                slot_a = q_t.t()[: self.lora_rank].contiguous()
                self.lora_A.data[s_i].copy_(slot_a)
                existing.append(F.normalize(slot_a, dim=-1, eps=1e-6))

        self.register_buffer("slot_prototypes", torch.zeros((self.n_slots, self.d_model), dtype=torch.float32))
        self.register_buffer("slot_counts", torch.zeros((self.n_slots,), dtype=torch.long))
        self.register_buffer("consolidated_slots", torch.zeros((self.n_slots,), dtype=torch.bool))
        self.register_buffer("slot_enable_bias", torch.zeros((self.n_slots,), dtype=torch.float32))
        self.register_buffer("core_prototype", torch.zeros((self.d_model,), dtype=torch.float32))
        self.register_buffer("core_proto_count", torch.zeros((1,), dtype=torch.long))

        self.last_gate_mean: float = 0.0
        self.last_delta_rms: float = 0.0
        self.last_slot_usage: list[float] = [1.0 / max(1, self.n_slots)] * self.n_slots

    def orthogonality_loss(self) -> torch.Tensor:
        """O-LoRA cross-slot subspace orthogonality penalty on ``lora_A``."""
        if self.n_slots <= 1:
            return self.lora_A.new_zeros(())
        a_hat = F.normalize(self.lora_A.float(), dim=-1, eps=1e-6)  # [S, r, D]
        a_flat = a_hat.reshape(self.n_slots * self.lora_rank, self.d_model)
        gram = torch.matmul(a_flat, a_flat.t())  # [Sr, Sr]
        slot_id = torch.arange(self.n_slots, device=self.lora_A.device).repeat_interleave(self.lora_rank)
        cross = (slot_id.unsqueeze(1) != slot_id.unsqueeze(0)).float()
        return (gram.pow(2) * cross).sum() / cross.sum().clamp(min=1.0)

    @torch.no_grad()
    def activate_slot_(self, slot_idx: int) -> None:
        s = int(slot_idx) % self.n_slots
        self.slot_enable_bias[s] = 0.0

    @torch.no_grad()
    def mark_slot_consolidated_(self, slot_idx: int) -> None:
        s = int(slot_idx) % self.n_slots
        self.consolidated_slots[s] = True

    @torch.no_grad()
    def protect_consolidated_slot_grads_(self, active_slot: int, old_scale: float = 0.0) -> None:
        act = int(active_slot) % self.n_slots
        for s in range(self.n_slots):
            if s != act and bool(self.consolidated_slots[s].item()):
                if self.lora_A.grad is not None:
                    self.lora_A.grad[s].mul_(float(old_scale))
                if self.lora_B.grad is not None:
                    self.lora_B.grad[s].mul_(float(old_scale))

    @torch.no_grad()
    def update_slot_prototype_(
        self, slot_idx: int, h_norm: torch.Tensor, pad_mask: torch.Tensor | None = None
    ) -> None:
        s = int(slot_idx) % self.n_slots
        hf = h_norm.detach().float()
        if pad_mask is not None:
            pm = pad_mask.to(device=hf.device, dtype=torch.float32).unsqueeze(-1)
            mean_h = (hf * pm).sum(dim=(0, 1)) / pm.sum().clamp(min=1.0)
        else:
            mean_h = hf.mean(dim=(0, 1))
        cnt = int(self.slot_counts[s].item())
        if cnt == 0:
            proto = F.normalize(mean_h, dim=-1, eps=1e-6)
        else:
            proto = F.normalize(0.8 * self.slot_prototypes[s] + 0.2 * F.normalize(mean_h, dim=-1, eps=1e-6), dim=-1, eps=1e-6)
        self.slot_prototypes[s].copy_(proto)
        self.slot_counts[s] = cnt + 1

    @torch.no_grad()
    def update_core_prototype_(
        self, h_norm: torch.Tensor, pad_mask: torch.Tensor | None = None
    ) -> None:
        hf = h_norm.detach().float()
        if pad_mask is not None:
            pm = pad_mask.to(device=hf.device, dtype=torch.float32).unsqueeze(-1)
            mean_h = (hf * pm).sum(dim=(0, 1)) / pm.sum().clamp(min=1.0)
        else:
            mean_h = hf.mean(dim=(0, 1))
        cnt = int(self.core_proto_count.item())
        if cnt == 0:
            proto = F.normalize(mean_h, dim=-1, eps=1e-6)
        else:
            proto = F.normalize(0.85 * self.core_prototype + 0.15 * F.normalize(mean_h, dim=-1, eps=1e-6), dim=-1, eps=1e-6)
        self.core_prototype.copy_(proto)
        self.core_proto_count.fill_(cnt + 1)

    @torch.no_grad()
    def project_slot_basis_nullspace_(self, slot_idx: int, projector: Any, proj_key: str) -> None:
        s = int(slot_idx) % self.n_slots
        if int(self.slot_counts[s].item()) > 0 or not getattr(projector, "is_fitted", False):
            return
        a_proj = projector.project_right(proj_key, self.lora_A.data[s])
        norms = a_proj.norm(dim=-1, keepdim=True)
        valid = norms > 1e-6
        self.lora_A.data[s].copy_(torch.where(valid, a_proj / norms.clamp(min=1e-6), self.lora_A.data[s]))

    @torch.no_grad()
    def expand_plastic_slots_zero_shock_(self, n_new_slots: int = 4) -> int:
        """Adds ``n_new_slots`` orthogonal zero-init slots with exact ``Step-0 max diff == 0.000000``."""
        n_add = int(n_new_slots)
        if n_add <= 0:
            return self.n_slots
        dev = self.lora_A.device
        old_s = self.n_slots
        new_s = old_s + n_add
        D = self.d_model
        r = self.lora_rank

        new_router = nn.Linear(D, new_s, bias=False, device=dev, dtype=torch.float32)
        new_router.weight.data[:old_s].copy_(self.router.weight.data)
        nn.init.orthogonal_(new_router.weight.data[old_s:], gain=0.1)
        self.router = new_router

        existing_rows = F.normalize(self.lora_A.data.reshape(-1, D).float(), dim=-1, eps=1e-6)
        new_a = torch.randn((n_add, r, D), device=dev, dtype=torch.float32)
        for j in range(n_add):
            mat = new_a[j]
            mat = mat - (mat @ existing_rows.t()) @ existing_rows
            q_t, _ = torch.linalg.qr(mat.cpu().t(), mode="reduced")
            new_a[j].copy_(q_t.t()[:r].to(dev))
            existing_rows = torch.cat([existing_rows, F.normalize(new_a[j], dim=-1, eps=1e-6)], dim=0)

        new_b = torch.zeros((n_add, D, r), device=dev, dtype=torch.float32)
        self.lora_A = nn.Parameter(torch.cat([self.lora_A.data, new_a], dim=0))
        self.lora_B = nn.Parameter(torch.cat([self.lora_B.data, new_b], dim=0))

        self.register_buffer(
            "slot_prototypes",
            torch.cat([self.slot_prototypes, torch.zeros((n_add, D), device=dev, dtype=torch.float32)], dim=0),
        )
        self.register_buffer(
            "slot_counts",
            torch.cat([self.slot_counts, torch.zeros((n_add,), device=dev, dtype=torch.long)], dim=0),
        )
        self.register_buffer(
            "consolidated_slots",
            torch.cat([self.consolidated_slots, torch.zeros((n_add,), device=dev, dtype=torch.bool)], dim=0),
        )
        self.register_buffer(
            "slot_enable_bias",
            torch.cat([self.slot_enable_bias, torch.full((n_add,), -60.0, device=dev, dtype=torch.float32)], dim=0),
        )
        self.n_slots = new_s
        self.last_slot_usage = self.last_slot_usage + [0.0] * n_add
        return new_s

    def slot_saturation_stats(self) -> dict[str, Any]:
        counts = self.slot_counts.detach().cpu().tolist()
        cons = self.consolidated_slots.detach().cpu().tolist()
        used = sum(1 for c in counts if c > 0)
        n_cons = sum(1 for c in cons if c)
        usage = self.last_slot_usage or [1.0 / max(1, self.n_slots)] * self.n_slots
        ent = -sum(p * math.log(max(1e-9, p)) for p in usage)
        ent_norm = ent / max(1e-6, math.log(float(max(2, len(usage)))))
        return {
            "total_slots": int(self.n_slots),
            "used_slots": int(used),
            "consolidated_slots": int(n_cons),
            "saturation_ratio": round(float(used) / float(max(1, self.n_slots)), 4),
            "consolidated_ratio": round(float(n_cons) / float(max(1, self.n_slots)), 4),
            "usage_entropy_norm": round(ent_norm, 4),
        }

    def forward(
        self,
        x: torch.Tensor,
        *,
        pad_mask: torch.Tensor | None = None,
        prefix_state: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_aux: bool = False,
        return_state: bool = False,
        record_per_step_states: bool = False,
    ) -> Any:
        B, T, D = x.shape
        h = F.rms_norm(x.float(), (D,), eps=1e-6)
        if pad_mask is not None:
            pm = pad_mask.float().unsqueeze(-1)
            h_sum = (h * pm).cumsum(dim=1)
            h_cnt = pm.cumsum(dim=1)
        else:
            h_sum = h.cumsum(dim=1)
            h_cnt = torch.arange(1, T + 1, device=h.device, dtype=torch.float32).view(1, T, 1).expand(B, T, 1)
        if prefix_state is not None:
            prev_sum, prev_cnt = prefix_state
            h_sum = h_sum + prev_sum
            h_cnt = h_cnt + prev_cnt

        next_state = (h_sum[:, -1:, :].detach(), h_cnt[:, -1:, :].detach())
        per_step_states = (
            [(h_sum[:, p : p + 1, :].detach().clone(), h_cnt[:, p : p + 1, :].detach().clone()) for p in range(T)]
            if record_per_step_states
            else []
        )
        h_cum_hat = F.normalize(h_sum / h_cnt.clamp(min=1.0), dim=-1, eps=1e-6)

        w_hat = F.normalize(self.router.weight.float(), dim=-1, eps=1e-6)
        slot_logits = 8.0 * torch.matmul(h_cum_hat, w_hat.t()) + self.slot_enable_bias.view(1, 1, -1)

        active_slots = self.slot_counts > 0
        has_protos = bool(active_slots.any().item())
        fam_gate = torch.ones((B, T, 1), device=x.device, dtype=torch.float32)
        if has_protos:
            sim_slots = torch.matmul(h_cum_hat, self.slot_prototypes.t())
            sim_masked = sim_slots.masked_fill(~active_slots.view(1, 1, -1), -1.0)
            slot_logits = slot_logits + 12.0 * sim_masked
            if int(self.core_proto_count.item()) > 0:
                max_slot_sim = sim_masked.max(dim=-1, keepdim=True).values
                core_sim = torch.matmul(h_cum_hat, self.core_prototype).unsqueeze(-1)
                # Suppress plastic delta cleanly when query matches core formal distribution!
                fam_gate = torch.sigmoid(8.0 * (max_slot_sim - core_sim) + 0.5)

        probs = F.softmax(slot_logits, dim=-1)
        top_w, top_idx = torch.topk(probs, k=self.top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        w_sparse = torch.zeros_like(probs).scatter_(-1, top_idx, top_w)

        low = torch.einsum("btd,srd->btsr", h, self.lora_A)
        y_s = torch.einsum("btsr,sdr->btsd", low, self.lora_B)
        raw_delta = fam_gate * (y_s * w_sparse.unsqueeze(-1)).sum(dim=2)
        delta_f32 = 1.5 * torch.tanh(raw_delta / 1.5)
        y_out = x + delta_f32.to(x.dtype)

        with torch.no_grad():
            self.last_gate_mean = float(fam_gate.mean().item())
            self.last_delta_rms = float(delta_f32.pow(2).mean().sqrt().item())
            su = probs.mean(dim=(0, 1)).detach().cpu().tolist()
            self.last_slot_usage = [round(float(v), 4) for v in su]

        if record_per_step_states:
            return y_out, next_state, per_step_states
        if return_aux:
            aux_out = {
                "h": h,
                "slot_logits": slot_logits,
                "probs": probs,
                "fam_gate": fam_gate,
                "delta_f32": delta_f32,
            }
            if return_state:
                return y_out, aux_out, next_state
            return y_out, aux_out
        if return_state:
            return y_out, next_state
        return y_out


class BlockAttnRes(nn.Module):
    """Kimi Stage-Boundary Block Attention Residuals (``arXiv:2603.15031``).

    Exact parameter count per stage boundary:
      ``w_q [d_ar, D] + w_k [d_ar, D] + norm [D] + gamma [1] = 2 * D * d_ar + D + 1``
      (``99,073`` at ``D=768, d_ar=64`` -> ``297,219`` across 3 boundaries ``U5, U11, U15``!).

    Mathematical guarantees:
      1. **Exact ``Step-0 max diff == 0.000000``:** Orthogonal-half ``w_q / w_k`` initialization yields
         exact ``scores == 0.0`` -> ``alpha == 1/M`` and ``gamma == 0.0`` -> ``(1 + gamma)*alpha - 1/M == 0.0``!
      2. **100% Live Step-0 Gradients:** Because ``w_q`` and ``w_k`` occupy complementary non-zero halves,
         ``w_q``, ``w_k``, ``norm``, AND ``gamma`` ALL receive strictly non-zero gradients at Step 0!
      3. **Variable-``R`` Safe:** Accepts any dynamic tap list ``M >= 2`` (``R in {1, 2, 3, 4}``).
    """

    def __init__(self, d_model: int, d_attn_res: int = 64) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_attn_res = int(d_attn_res)
        if self.d_attn_res < 2 or (self.d_attn_res % 2) != 0:
            raise ValueError(f"BlockAttnRes d_attn_res must be an even integer >= 2, got {d_attn_res}")
        self.w_q = nn.Linear(self.d_model, self.d_attn_res, bias=False)
        self.w_k = nn.Linear(self.d_model, self.d_attn_res, bias=False)
        self.norm = nn.RMSNorm(self.d_model, eps=1e-6)
        self.gamma = nn.Parameter(torch.zeros((1,), dtype=torch.float32))
        if not self.w_q.weight.is_meta:
            half = self.d_attn_res // 2
            with torch.no_grad():
                self.w_q.weight.zero_()
                self.w_k.weight.zero_()
                nn.init.normal_(self.w_q.weight[:half], std=0.02)
                nn.init.normal_(self.w_k.weight[half:], std=0.02)

    def forward(self, h_cur: torch.Tensor, taps: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(taps) < 2:
            return h_cur
        M = len(taps)
        h_cur_f = h_cur.float()
        h_cur_u = F.rms_norm(h_cur_f, (self.d_model,), eps=1e-6)
        h_cur_n = h_cur_u * self.norm.weight
        h_stack = torch.stack([t.float() for t in taps], dim=2)  # [B, T, M, D]
        q = self.w_q(h_cur_n)  # [B, T, d_ar]
        k = self.w_k(self.norm(h_stack))  # [B, T, M, d_ar]
        scores = (q.unsqueeze(2) * k).sum(dim=-1) / math.sqrt(float(self.d_attn_res))  # [B, T, M]
        alpha = F.softmax(scores, dim=2)  # exact 1/M at Step 0!
        weights = (1.0 + self.gamma) * alpha - (1.0 / float(M))  # exact 0.0 at Step 0!
        # `(self.norm.weight - 1.0) * h_cur_u == 0.0` bit-for-bit at Step 0 with live Step-0 norm grad!
        delta = (weights.unsqueeze(-1) * h_stack).sum(dim=2) + (self.norm.weight - 1.0) * h_cur_u
        return h_cur + delta.to(h_cur.dtype)


class V5HuginnInject(nn.Module):
    """Huginn Prelude-to-Core state adapter + Step-Level Adaptive Halting Gate.

    Exact parameter count:
      ``norm_state(D) + norm_pre(D) + proj(2*D^2) + loop_step_proj(4*D) + halt_gate(D + 1)``
      ``= 2 * D^2 + 7 * D + 1`` (``1,185,025`` at ``D=768``!).
    """

    def __init__(self, d_model: int, *, weight_dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.norm_state = nn.RMSNorm(self.d_model)
        self.norm_pre = nn.RMSNorm(self.d_model)
        self.proj = BF16Linear(2 * self.d_model, self.d_model, bias=False, weight_dtype=weight_dtype)
        if not self.proj.weight.is_meta:
            with torch.no_grad():
                eye = torch.eye(self.d_model, dtype=torch.float32) * 0.5
                self.proj.weight.copy_(torch.cat([eye, eye], dim=1).to(self.proj.weight.dtype))
        # Continuous 4-feature sinusoidal loop embedding (4*D params, 100% live at ANY R >= 1!)
        self.loop_step_proj = nn.Linear(4, self.d_model, bias=False)
        if not self.loop_step_proj.weight.is_meta:
            nn.init.zeros_(self.loop_step_proj.weight)
        # Step-level Huginn adaptive halting gate (D + 1 params)
        self.halt_gate = nn.Linear(self.d_model, 1, bias=True)
        if not self.halt_gate.weight.is_meta:
            nn.init.normal_(self.halt_gate.weight, std=0.02)
            nn.init.constant_(self.halt_gate.bias, -2.0)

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
        z = self.proj(torch.cat([ns, np_], dim=-1), precision_override=precision_override)
        r_num = float(loop_idx + 1)
        feat = torch.tensor(
            [
                math.sin(0.5 * r_num),
                math.cos(0.5 * r_num),
                math.sin(1.0 * r_num),
                math.cos(1.0 * r_num),
            ],
            device=s_prev.device,
            dtype=torch.float32,
        )
        e_loop = self.loop_step_proj(feat).to(z.dtype).view(1, 1, self.d_model)
        return z + e_loop

    def compute_halt_prob(self, s_cur: torch.Tensor) -> torch.Tensor:
        """Step-level halting probability ``p_halt(r) = sigmoid(w_halt^T RMSNorm(s^{(r)}) + b_halt)``."""
        s_norm = F.rms_norm(s_cur.float(), (self.d_model,), eps=1e-6)
        return torch.sigmoid(self.halt_gate(s_norm))  # [B, T, 1]


# =====================================================================
# 6. NorMuonAdamW (NorMuon + Moonlight RMS Scaling + H100 FP32 Master / M4 BF16 SR)
# =====================================================================

def partition_v5_muon_params(
    model: nn.Module,
    min_matrix_dim: int = 8,
) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
    """Partitions unique trainable params into:
      1. ``muon_params``: 2D hidden weights + 3D MoE experts (WD=0.01, NorMuon + Moonlight RMS).
      2. ``adamw_decay_params``: non-Muon 2D weights needing WD (typically empty).
      3. ``adamw_zero_wd_params``: STRICT ``weight_decay = 0.0`` on embeddings, Engram tables/proj,
         FP32 Wreath gears, FP32 MoE routers, Block AttnRes, MIRAS-Yaad LMM, PlasticMoELoRA,
         norms, biases, convs, alpha/beta gates, probes, conf/abstain heads, halt_gate, loop_step_proj.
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
        "engram",
        "lmm",
        "plastic",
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
        "halt_gate",
        "attn_res",
    )

    wreath_non_mlp_ids: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, WreathV2Layer):
            for pn, pp in mod.named_parameters():
                if not pn.startswith("mlp."):
                    wreath_non_mlp_ids.add(id(pp))

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen:
            continue
        seen.add(pid)
        lname = name.lower()
        is_zero_wd = (
            (param.ndim < 2)
            or (pid in wreath_non_mlp_ids)
            or any(sub in lname for sub in zero_wd_substrings)
        )
        if is_zero_wd:
            adamw_zero_wd_params.append(param)
        elif param.ndim == 2 and min(param.shape[0], param.shape[1]) >= min_matrix_dim:
            muon_params.append(param)
        elif param.ndim == 3 and min(param.shape[1], param.shape[2]) >= min_matrix_dim:
            muon_params.append(param)
        else:
            adamw_decay_params.append(param)
    return muon_params, adamw_decay_params, adamw_zero_wd_params


class NorMuonAdamW(torch.optim.Optimizer):
    """``NorMuon`` (``arXiv:2510.05491``) + Moonlight RMS-Matched Scaling (``arXiv:2502.16982``)
    + Zero-WD FP32 AdamW, supporting BOTH:
      - **M4 Pro Lean Mode** (``fp32_master_weights=False, bf16_momentum=True, stochastic_rounding=True``)
      - **H100 80 GB Pure FP32 Master Mode** (``fp32_master_weights=True``, zero BF16 weight stagnation!)
    """

    def __init__(
        self,
        param_groups: list[dict[str, Any]],
        lr: float = 1.5e-3,
        momentum: float = 0.95,
        normuon_beta2: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        use_normuon: bool = True,
        bf16_momentum: bool = True,
        stochastic_rounding: bool = True,
        fp32_master_weights: bool = False,
        fused: bool = False,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            normuon_beta2=normuon_beta2,
            nesterov=nesterov,
            ns_steps=ns_steps,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            use_muon=False,
            use_normuon=use_normuon,
            bf16_momentum=bf16_momentum,
            stochastic_rounding=stochastic_rounding,
            fp32_master_weights=fp32_master_weights,
            fused=bool(fused),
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
            use_normuon = bool(group.get("use_normuon", True))
            wd = float(group["weight_decay"])
            use_sr = bool(group.get("stochastic_rounding", True))
            bf16_mom = bool(group.get("bf16_momentum", True))
            use_master = bool(group.get("fp32_master_weights", False))
            lr = float(group["lr"])
            eps = float(group["eps"])

            if use_muon:
                mom = float(group["momentum"])
                nm_b2 = float(group.get("normuon_beta2", 0.95))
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
                            if (bf16_mom and p.dtype == torch.bfloat16 and not use_master)
                            else torch.float32
                        )
                        state["momentum_buffer"] = torch.zeros_like(p, dtype=buf_dtype)
                        if use_normuon:
                            v_shape = (*p.shape[:-1], 1)
                            state["row_var"] = torch.zeros(v_shape, device=p.device, dtype=torch.float32)
                        if use_master and p.dtype != torch.float32:
                            state["fp32_master"] = p.float().clone()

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
                    moonlight_scale = 0.2 * math.sqrt(max(rows, cols))
                    if use_normuon:
                        # NorMuon neuron-wise second-order EMA normalization (O(r) memory!),
                        # strictly preserving ortho's Frobenius/RMS norm so Moonlight scaling
                        # yields RMS(step / lr) ~ 0.185-0.200 across all 2D/3D parameter shapes!
                        row_var = state["row_var"]
                        row_sq = ortho.pow(2).mean(dim=-1, keepdim=True)
                        row_var.mul_(nm_b2).add_(row_sq, alpha=1.0 - nm_b2)
                        o_hat = ortho / torch.sqrt(row_var + eps)
                        ortho_rms = ortho.pow(2).mean(dim=(-2, -1), keepdim=True).sqrt()
                        rms_o = o_hat.pow(2).mean(dim=(-2, -1), keepdim=True).sqrt().add_(eps)
                        upd = o_hat * (ortho_rms / rms_o)
                    else:
                        upd = ortho

                    if use_master and "fp32_master" in state:
                        p_f32 = state["fp32_master"]
                        if wd != 0.0:
                            p_f32.mul_(1.0 - lr * wd)
                        p_f32.add_(upd, alpha=-lr * moonlight_scale)
                        p.copy_(p_f32.to(p.dtype))
                    else:
                        p_f32 = p.float()
                        if wd != 0.0:
                            p_f32.mul_(1.0 - lr * wd)
                        p_f32.add_(upd, alpha=-lr * moonlight_scale)
                        if p.dtype == torch.bfloat16:
                            p.copy_(
                                bf16_stochastic_round(p_f32) if use_sr else p_f32.to(torch.bfloat16)
                            )
                        else:
                            p.copy_(p_f32.to(p.dtype))
            else:
                beta1, beta2 = group["betas"]
                use_fused_cuda = bool(
                    group.get("fused", False)
                    and torch.cuda.is_available()
                    and hasattr(torch, "_fused_adamw_")
                )
                fused_decay_params: list[torch.Tensor] = []
                fused_decay_grads: list[torch.Tensor] = []
                fused_decay_ea: list[torch.Tensor] = []
                fused_decay_eas: list[torch.Tensor] = []
                fused_decay_steps: list[torch.Tensor] = []
                fused_decay_copyback: list[tuple[torch.Tensor, torch.Tensor]] = []

                fused_nod_params: list[torch.Tensor] = []
                fused_nod_grads: list[torch.Tensor] = []
                fused_nod_ea: list[torch.Tensor] = []
                fused_nod_eas: list[torch.Tensor] = []
                fused_nod_steps: list[torch.Tensor] = []
                fused_nod_copyback: list[tuple[torch.Tensor, torch.Tensor]] = []

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g_f32 = p.grad.float()
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                        if use_master and p.dtype != torch.float32:
                            state["fp32_master"] = p.float().clone()
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]

                    if use_fused_cuda and p.is_cuda and (p.dtype == torch.float32 or (use_master and "fp32_master" in state)):
                        p_target = state["fp32_master"] if (use_master and "fp32_master" in state) else p
                        state["step"] = int(state["step"]) + 1
                        step_tensor = torch.tensor(float(state["step"]), device=p_target.device, dtype=torch.float32)
                        if wd != 0.0 and p.ndim >= 2:
                            fused_decay_params.append(p_target)
                            fused_decay_grads.append(g_f32)
                            fused_decay_ea.append(exp_avg)
                            fused_decay_eas.append(exp_avg_sq)
                            fused_decay_steps.append(step_tensor)
                            if p_target is not p:
                                fused_decay_copyback.append((p, p_target))
                        else:
                            fused_nod_params.append(p_target)
                            fused_nod_grads.append(g_f32)
                            fused_nod_ea.append(exp_avg)
                            fused_nod_eas.append(exp_avg_sq)
                            fused_nod_steps.append(step_tensor)
                            if p_target is not p:
                                fused_nod_copyback.append((p, p_target))
                        continue

                    state["step"] += 1
                    step_t = state["step"]

                    p_f32 = state["fp32_master"] if (use_master and "fp32_master" in state) else p.float()
                    if wd != 0.0 and p.ndim >= 2:
                        p_f32.mul_(1.0 - lr * wd)

                    exp_avg.mul_(beta1).add_(g_f32, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g_f32, g_f32, value=1.0 - beta2)
                    bc1 = 1.0 - beta1**step_t
                    bc2 = 1.0 - beta2**step_t
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    p_f32.addcdiv_(exp_avg, denom, value=-lr / bc1)

                    if use_master and "fp32_master" in state:
                        p.copy_(p_f32.to(p.dtype))
                    elif p.dtype == torch.bfloat16:
                        p.copy_(
                            bf16_stochastic_round(p_f32) if use_sr else p_f32.to(torch.bfloat16)
                        )
                    else:
                        p.copy_(p_f32.to(p.dtype))

                for p_list, g_list, ea_list, eas_list, st_list, cb_list, eff_wd in (
                    (fused_decay_params, fused_decay_grads, fused_decay_ea, fused_decay_eas, fused_decay_steps, fused_decay_copyback, wd),
                    (fused_nod_params, fused_nod_grads, fused_nod_ea, fused_nod_eas, fused_nod_steps, fused_nod_copyback, 0.0),
                ):
                    if not p_list:
                        continue
                    torch._fused_adamw_(
                        p_list,
                        g_list,
                        ea_list,
                        eas_list,
                        [],
                        st_list,
                        amsgrad=False,
                        lr=lr,
                        beta1=beta1,
                        beta2=beta2,
                        weight_decay=eff_wd,
                        eps=eps,
                        maximize=False,
                        grad_scale=None,
                        found_inf=None,
                    )
                    for orig_p, master_p in cb_list:
                        orig_p.copy_(master_p.to(orig_p.dtype))
        return loss


def build_v5_optimizer(
    model: nn.Module,
    *,
    lr: float = 1.5e-3,
    muon_lr: float | None = None,
    weight_decay: float = 0.01,
    use_normuon: bool = True,
    bf16_momentum: bool = True,
    stochastic_rounding: bool = True,
    fp32_master_weights: bool = False,
    fused: bool | None = None,
) -> NorMuonAdamW:
    """Constructs ``NorMuonAdamW`` with FP32 zero-WD routers/Wreath/Engram/LMM/norms & optional CUDA fused AdamW."""
    m_params, a_decay, a_zero = partition_v5_muon_params(model)
    eff_muon_lr = float(muon_lr) if muon_lr is not None else float(lr)
    eff_fused = (
        bool(torch.cuda.is_available() and hasattr(torch, "_fused_adamw_"))
        if fused is None
        else bool(fused and torch.cuda.is_available() and hasattr(torch, "_fused_adamw_"))
    )

    groups: list[dict[str, Any]] = []
    if m_params:
        groups.append(
            {
                "name": "normuon_hidden_and_experts",
                "params": m_params,
                "use_muon": True,
                "use_normuon": bool(use_normuon),
                "lr": eff_muon_lr,
                "momentum": 0.95,
                "normuon_beta2": 0.95,
                "nesterov": True,
                "ns_steps": 5,
                "weight_decay": float(weight_decay),
                "bf16_momentum": bf16_momentum,
                "stochastic_rounding": stochastic_rounding,
                "fp32_master_weights": fp32_master_weights,
                "fused": False,
            }
        )
    if a_decay:
        groups.append(
            {
                "name": "adamw_decay",
                "params": a_decay,
                "use_muon": False,
                "lr": float(lr),
                "betas": (0.9, 0.95),
                "weight_decay": float(weight_decay),
                "stochastic_rounding": stochastic_rounding,
                "fp32_master_weights": fp32_master_weights,
                "fused": eff_fused,
            }
        )
    if a_zero:
        groups.append(
            {
                "name": "adamw_zero_wd_routers_wreath_engram_lmm_norms",
                "params": a_zero,
                "use_muon": False,
                "lr": float(lr),
                "betas": (0.9, 0.95),
                "weight_decay": 0.0,
                "stochastic_rounding": stochastic_rounding,
                "fp32_master_weights": fp32_master_weights,
                "fused": eff_fused,
            }
        )
    return NorMuonAdamW(
        groups,
        lr=float(lr),
        weight_decay=float(weight_decay),
        use_normuon=use_normuon,
        bf16_momentum=bf16_momentum,
        stochastic_rounding=stochastic_rounding,
        fp32_master_weights=fp32_master_weights,
        fused=eff_fused,
    )


# =====================================================================
# 7. PhilosopherV5Config & Presets (950.60M Flagship, 15.8M Proxy, 0.5M Smoke)
# =====================================================================

@dataclass
class PhilosopherV5Config:
    """Configuration for Philosopher v5.0 950.60M Core Architecture."""

    preset_name: str = "v5_950m_moe_wreath"
    arch_type: str = "ar"
    precision: Literal["fp32", "bf16", "fp8_sim"] = "bf16"
    use_bf16_weights: bool = True
    gradient_checkpointing: bool = True

    # Vocabulary & special IDs (0..7 + atomic <tool>/<obs> IDs)
    vocab_size: int = 32768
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
    max_seq_len: int = 16384
    think_len: int = 64
    ans_len: int = 24

    # Huginn Prelude / Recurrent Core / Coda Topology (`16U -> 20Eff` at R=2)
    d_model: int = 768
    n_heads: int = 12
    n_prelude: int = 6
    n_core: int = 4
    n_coda: int = 6
    core_repeats: int = 2
    use_huginn_core: bool = True
    adaptive_halt_threshold: float | None = None
    min_core_repeats: int = 1
    tie_embeddings: bool = True
    emb_init_std: float = 0.02

    # Per-unique-layer mixer roles (exact 3:1 cadence at EVERY R in {1,2,3,4}!)
    attn_layers: tuple[int, ...] = (3, 7, 11, 15)
    wreath_clk_layers: tuple[int, ...] = (1,)
    wreath_swap_layers: tuple[int, ...] = (2, 5)
    deltaproduct_layers: tuple[int, ...] = (0, 4)
    # Remaining layers default to Kimi Delta Attention (KDA): (6, 8, 9, 10, 12, 13, 14)
    allow_unsafe_wreath_loop: bool = False

    # Gated Attention: QK-Norm, SDPA Output Gate & Dynamic YaRN RoPE (`2048 -> 16K`)
    use_qk_norm: bool = True
    use_dynamic_yarn: bool = True
    yarn_train_len: int = 2048
    yarn_beta_fast: float = 32.0
    yarn_beta_slow: float = 1.0
    rope_base: float = 50000.0
    attn_window: int | None = None
    attn_gate_init_bias: float = 2.0

    # GatedDeltaProduct (`n_h = 2, beta <= 1.98`) & KDA
    delta_n_h: int = 2
    delta_beta_max: float = 1.98
    prelude_std_alpha_max: float | None = 0.45
    core_std_alpha_max: float | None = 0.995
    scan_chunk_size: int = 32
    kda_scan_chunk_size: int = 16

    # Kimi Stage-Boundary Block AttnRes (3 stage boundaries: U5, U11, U15)
    use_block_attn_res: bool = True
    attn_res_layers: tuple[int, ...] = (5, 11, 15)
    attn_res_dim: int = 64
    prelude_tap_layer: int = 3

    # Fine-Grained DeepSeek-V3 Aux-Loss-Free Sparse SwiGLU MoE (`E=64, K=4, d_exp=320, d_sh=512`)
    use_moe: bool = True
    moe_aux_loss_free: bool = True
    moe_n_experts: int = 64
    moe_top_k: int = 4
    moe_d_exp: int = 320
    moe_d_shared: int = 512
    moe_capacity_factor: float = 2.0
    moe_bias_clamp: float = 1.0
    moe_seq_aux_weight: float = 0.02
    moe_aux_lb_weight: float = 0.0
    moe_z_loss_weight: float = 0.0
    moe_bias_gamma: float = 2e-3
    moe_eval_micro_chunk_size: int = 8
    use_grouped_mm_cuda: bool = True
    mlp_hid: int = 2048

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

    # Native Level-3 DeepSeek Engram Conditional Memory (`U2, U10`)
    use_engram: bool = True
    engram_layers: tuple[int, ...] = (2, 10)
    engram_prime_buckets: tuple[int, ...] = (81853, 81869, 81919, 82039)
    engram_d_mem: int = 128
    side_engram_capacity: int = 256

    # Native Level-1 MIRAS-Yaad LaCT Neural LMM (`D0=U10, D5=U15`, strictly post-Prelude!)
    use_miras_lmm: bool = True
    lmm_layers: tuple[int, ...] = (10, 15)
    lmm_d_mem: int = 384
    lmm_huber_delta: float = 1.0
    lmm_assoc_loss_weight: float = 0.02

    # Native Level-2 Expandable Plastic MoE-LoRA (`D2-D5 = U12-U15`, strictly post-Prelude!)
    use_native_plastic_lora: bool = True
    plastic_layers: tuple[int, ...] = (12, 13, 14, 15)
    plastic_n_slots: int = 8
    plastic_top_k: int = 2
    plastic_lora_rank: int = 16
    plastic_ortho_weight: float = 0.01

    # Multi-Token Prediction (`MTP D = 2`, stateless SwiGLU)
    mtp_depth: int = 2
    mtp_block_type: Literal["swiglu", "attn"] = "swiglu"
    mtp_ffn_hid: int = 1536
    mtp_loss_weight: float = 0.30

    # Auxiliary heads (exact v4 compatibility: 4 probes, conf_head, abstain_head)
    enable_probes: bool = True
    probe_n_vals: int = 12
    enable_confidence_head: bool = True
    conf_detach_backbone: bool = True
    enable_abstention_head: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must divide by n_heads ({self.n_heads})")
        for attr in (
            "attn_layers",
            "wreath_clk_layers",
            "wreath_swap_layers",
            "deltaproduct_layers",
            "attn_res_layers",
            "clock_moduli",
            "snap_boundary_token_ids",
            "engram_layers",
            "engram_prime_buckets",
            "lmm_layers",
            "plastic_layers",
        ):
            setattr(self, attr, tuple(int(x) for x in getattr(self, attr)))

        if self.n_prelude < 0 or self.n_core < 0 or self.n_coda < 0:
            raise ValueError("n_prelude, n_core, n_coda must be non-negative")
        if self.n_unique_blocks <= 0:
            raise ValueError("Total unique blocks must be >= 1")
        if self.core_repeats < 1:
            raise ValueError("core_repeats must be >= 1")

        # Hard Architectural Firewall #1: Wreath gears MUST reside strictly in unlooped Prelude!
        if self.use_wreath and self.use_huginn_core and self.core_repeats > 1 and not self.allow_unsafe_wreath_loop:
            core_lo = self.n_prelude
            core_hi = self.n_prelude + self.n_core
            for w_idx in self.wreath_clk_layers + self.wreath_swap_layers:
                if core_lo <= w_idx < core_hi:
                    raise ValueError(
                        f"Wreath unlooped invariant violated: Wreath layer U{w_idx} sits inside "
                        f"Recurrent Core [{core_lo}, {core_hi}) with core_repeats={self.core_repeats}!"
                    )

        # Hard Architectural Firewall #2: Plastic MoE-LoRA & MIRAS-Yaad LMM MUST sit strictly post-Prelude!
        if self.use_native_plastic_lora:
            for p_idx in self.plastic_layers:
                if not (self.n_prelude <= p_idx < self.n_unique_blocks):
                    raise ValueError(
                        f"Plastic MoE-LoRA Prelude firewall violation: U{p_idx} must lie in "
                        f"[{self.n_prelude}, {self.n_unique_blocks - 1}]!"
                    )
        if self.use_miras_lmm:
            for l_idx in self.lmm_layers:
                if not (self.n_prelude <= l_idx < self.n_unique_blocks):
                    raise ValueError(
                        f"MIRAS-Yaad LMM Prelude firewall violation: U{l_idx} must lie in "
                        f"[{self.n_prelude}, {self.n_unique_blocks - 1}]!"
                    )

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    @property
    def n_unique_blocks(self) -> int:
        return int(self.n_prelude + self.n_core + self.n_coda)

    @property
    def n_layers(self) -> int:
        reps = int(self.core_repeats) if (self.use_huginn_core and self.n_core > 0) else 1
        return int(self.n_prelude + self.n_core * reps + self.n_coda)

    @property
    def is_dual_stream(self) -> bool:
        return False

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PhilosopherV5Config":
        cleaned = dict(data)
        for tkey in (
            "attn_layers",
            "wreath_clk_layers",
            "wreath_swap_layers",
            "deltaproduct_layers",
            "attn_res_layers",
            "clock_moduli",
            "snap_boundary_token_ids",
            "engram_layers",
            "engram_prime_buckets",
            "lmm_layers",
            "plastic_layers",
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


def _sync_v5_tokenizer_kwargs(tokenizer: Any | None, vocab_size: int) -> dict[str, Any]:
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


def preset_v5_950m_moe_wreath(
    *,
    tokenizer: Any | None = None,
    vocab_size: int = 32768,
    **overrides: Any,
) -> PhilosopherV5Config:
    """Flagship ``v5_950m_moe_wreath``: **EXACT ``950,602,194`` (``950.60M``) unique params**,
    ``179.55M`` active at ``R=2`` (``154.38M`` non-emb), ``1.918 GB`` BF16+FP32 checkpoint.
    """
    kw = _sync_v5_tokenizer_kwargs(tokenizer, vocab_size)
    kw.update(
        preset_name="v5_950m_moe_wreath",
        d_model=768,
        n_heads=12,
        n_prelude=6,
        n_core=4,
        n_coda=6,
        core_repeats=2,
        use_huginn_core=True,
        attn_layers=(3, 7, 11, 15),
        wreath_clk_layers=(1,),
        wreath_swap_layers=(2, 5),
        deltaproduct_layers=(0, 4),
        attn_res_layers=(5, 11, 15),
        attn_res_dim=64,
        prelude_tap_layer=3,
        use_qk_norm=True,
        use_dynamic_yarn=True,
        yarn_train_len=2048,
        yarn_beta_fast=32.0,
        yarn_beta_slow=1.0,
        rope_base=50000.0,
        max_seq_len=16384,
        delta_n_h=2,
        delta_beta_max=1.98,
        prelude_std_alpha_max=0.45,
        core_std_alpha_max=0.995,
        scan_chunk_size=32,
        kda_scan_chunk_size=16,
        use_block_attn_res=True,
        use_moe=True,
        moe_aux_loss_free=True,
        moe_n_experts=64,
        moe_top_k=4,
        moe_d_exp=320,
        moe_d_shared=512,
        moe_bias_clamp=1.0,
        moe_bias_gamma=2e-3,
        use_wreath=True,
        clk_wreath_heads=8,
        swap_wreath_heads=8,
        use_engram=True,
        engram_layers=(2, 10),
        engram_prime_buckets=(81853, 81869, 81919, 82039),
        engram_d_mem=128,
        use_miras_lmm=True,
        lmm_layers=(10, 15),
        lmm_d_mem=384,
        use_native_plastic_lora=True,
        plastic_layers=(12, 13, 14, 15),
        plastic_n_slots=8,
        plastic_top_k=2,
        plastic_lora_rank=16,
        mtp_depth=2,
        mtp_block_type="swiglu",
        mtp_ffn_hid=1536,
        precision="bf16",
        use_bf16_weights=True,
        gradient_checkpointing=True,
    )
    kw.update(overrides)
    return PhilosopherV5Config(**kw)


def preset_v5_15m_moe_wreath_proxy(
    *,
    tokenizer: Any | None = None,
    vocab_size: int = 8192,
    ablation_arm: str = "V5_full",
    **overrides: Any,
) -> PhilosopherV5Config:
    """``~15.8M`` M4 Pro MPS multi-seed proxy preset (``12U -> 16Eff``, exact ``3:1`` cadence).

    Supports ``ablation_arm`` values for ``exp17B``:
      - ``V5_full``: Full v5.0 (KDA Core + GatedAttn + BlockAttnRes + Engram + MIRAS-Yaad LMM + PlasticMoELoRA).
      - ``V5_deltaproduct_core``: Swaps Core KDA for GatedDeltaProduct (``n_h=2``) for KDA vs DP ablation.
      - ``V4_baseline``: Disables Engram/LMM/BlockAttnRes and uses DeltaProduct Core for controlled paired t-test.
    """
    kw = _sync_v5_tokenizer_kwargs(tokenizer, vocab_size)
    kw.update(
        preset_name=f"v5_15m_{ablation_arm}",
        d_model=192,
        n_heads=6,  # d_head = 32
        n_prelude=6,
        n_core=4,
        n_coda=2,
        core_repeats=2,
        use_huginn_core=True,
        attn_layers=(3, 7, 11),
        wreath_clk_layers=(1,),
        wreath_swap_layers=(2, 5),
        deltaproduct_layers=(0, 4),
        attn_res_layers=(5, 11),
        attn_res_dim=32,
        prelude_tap_layer=3,
        use_qk_norm=True,
        use_dynamic_yarn=True,
        yarn_train_len=512,
        yarn_beta_fast=32.0,
        yarn_beta_slow=1.0,
        rope_base=50000.0,
        max_seq_len=2048,
        delta_n_h=2,
        delta_beta_max=1.98,
        prelude_std_alpha_max=0.45,
        core_std_alpha_max=0.995,
        scan_chunk_size=32,
        kda_scan_chunk_size=16,
        use_block_attn_res=True,
        use_moe=True,
        moe_aux_loss_free=True,
        moe_n_experts=16,
        moe_top_k=2,
        moe_d_exp=80,
        moe_d_shared=128,
        moe_bias_clamp=1.0,
        moe_bias_gamma=2e-3,
        use_wreath=True,
        clk_wreath_heads=4,
        swap_wreath_heads=4,
        use_engram=True,
        engram_layers=(2, 10),
        engram_prime_buckets=(4093, 4099, 4111, 4127),
        engram_d_mem=32,
        side_engram_capacity=128,
        use_miras_lmm=True,
        lmm_layers=(10, 11),
        lmm_d_mem=96,
        use_native_plastic_lora=True,
        plastic_layers=(10, 11),
        plastic_n_slots=4,
        plastic_top_k=2,
        plastic_lora_rank=12,
        mtp_depth=2,
        mtp_block_type="swiglu",
        mtp_ffn_hid=384,
        precision="bf16",
        use_bf16_weights=True,
        gradient_checkpointing=False,
    )
    if ablation_arm == "V5_deltaproduct_core":
        kw.update(deltaproduct_layers=(0, 4, 6, 8, 9, 10))
    elif ablation_arm == "V4_baseline":
        kw.update(
            deltaproduct_layers=(0, 4, 6, 8, 9, 10),
            use_engram=False,
            use_miras_lmm=False,
            use_native_plastic_lora=False,
            use_block_attn_res=False,
        )
    elif ablation_arm != "V5_full":
        raise ValueError(f"Unknown v5_15m ablation_arm: {ablation_arm!r}")

    kw.update(overrides)
    return PhilosopherV5Config(**kw)


def preset_v5_smoke(
    *,
    tokenizer: Any | None = None,
    vocab_size: int = 512,
    **overrides: Any,
) -> PhilosopherV5Config:
    """Tiny ``~0.52M`` CPU CI preset exercising EVERY v5.0 subsystem (Wreath CRT/Swap,
    GatedDeltaProduct, KDA, GatedFullAttn, Huginn + Halting, BlockAttnRes, Fine-Grained MoE,
    Engram + Side-Engram, MIRAS-Yaad LaCT LMM, PlasticMoELoRA, MTP D=2) in ``< 2s``!
    """
    kw = _sync_v5_tokenizer_kwargs(tokenizer, vocab_size)
    kw.update(
        preset_name="v5_smoke",
        d_model=64,
        n_heads=4,  # d_head = 16
        n_prelude=3,  # U0=CRT, U1=Swap(+Engram), U2=GatedDP(+BlockAttnRes#1)
        n_core=2,     # U3=GatedAttn, U4=KDA (looped R=2!)
        n_coda=2,     # U5=KDA(+Engram+LMM+Plastic), U6=GatedAttn(+BlockAttnRes#2+LMM+Plastic)
        core_repeats=2,
        use_huginn_core=True,
        attn_layers=(3, 6),
        wreath_clk_layers=(0,),
        wreath_swap_layers=(1,),
        deltaproduct_layers=(2,),
        attn_res_layers=(2, 6),
        attn_res_dim=16,
        prelude_tap_layer=1,
        use_qk_norm=True,
        use_dynamic_yarn=True,
        yarn_train_len=32,
        yarn_beta_fast=16.0,
        yarn_beta_slow=1.0,
        rope_base=10000.0,
        max_seq_len=512,
        delta_n_h=2,
        delta_beta_max=1.98,
        prelude_std_alpha_max=0.45,
        core_std_alpha_max=0.995,
        scan_chunk_size=16,
        kda_scan_chunk_size=16,
        use_block_attn_res=True,
        use_moe=True,
        moe_aux_loss_free=True,
        moe_n_experts=4,
        moe_top_k=2,
        moe_d_exp=32,
        moe_d_shared=32,
        moe_bias_clamp=1.0,
        moe_bias_gamma=2e-3,
        use_wreath=True,
        clk_wreath_heads=2,
        swap_wreath_heads=2,
        use_engram=True,
        engram_layers=(1, 5),
        engram_prime_buckets=(47, 53, 59, 61),
        engram_d_mem=16,
        side_engram_capacity=64,
        use_miras_lmm=True,
        lmm_layers=(5, 6),
        lmm_d_mem=32,
        use_native_plastic_lora=True,
        plastic_layers=(5, 6),
        plastic_n_slots=4,
        plastic_top_k=2,
        plastic_lora_rank=8,
        mtp_depth=2,
        mtp_block_type="swiglu",
        mtp_ffn_hid=96,
        precision="fp32",
        use_bf16_weights=False,
        gradient_checkpointing=False,
    )
    kw.update(overrides)
    return PhilosopherV5Config(**kw)


# =====================================================================
# 8. Unified PhilosopherV5Model
# =====================================================================

class PhilosopherV5Model(nn.Module):
    """Philosopher v5.0 950.60M Frontier Hybrid Model with Native 4-Level Continuum Memory."""

    def __init__(self, config: PhilosopherV5Config) -> None:
        super().__init__()
        self.config = config
        D = config.d_model
        w_dtype = torch.bfloat16 if config.use_bf16_weights else torch.float32
        down_std = 0.02 / math.sqrt(float(max(1, 2 * config.n_layers)))

        self.base_emb = nn.Embedding(config.vocab_size, D)
        if not self.base_emb.weight.is_meta:
            nn.init.normal_(self.base_emb.weight, mean=0.0, std=float(config.emb_init_std))
        if config.use_bf16_weights:
            self.base_emb.weight.data = self.base_emb.weight.data.to(torch.bfloat16)

        w2_subcfg = config.to_wreath_v2_subconfig() if config.use_wreath else None

        self.enc_blocks = nn.ModuleList()
        self.enc_block_types: list[str] = []

        for idx in range(config.n_unique_blocks):
            is_prelude = idx < config.n_prelude
            mlp: nn.Module
            if config.use_moe:
                mlp = V5AuxFreeFineGrainedMoE(
                    d_model=D,
                    n_experts=config.moe_n_experts,
                    top_k=config.moe_top_k,
                    d_exp=config.moe_d_exp,
                    d_shared=config.moe_d_shared,
                    aux_loss_free=config.moe_aux_loss_free,
                    capacity_factor=config.moe_capacity_factor,
                    bias_clamp=config.moe_bias_clamp,
                    eval_micro_chunk_size=config.moe_eval_micro_chunk_size,
                    use_grouped_mm_cuda=config.use_grouped_mm_cuda,
                    weight_dtype=w_dtype,
                    down_init_std=down_std,
                )
            else:
                mlp = BF16SwiGLU(D, config.mlp_hid, weight_dtype=w_dtype, down_init_std=down_std)

            if idx in config.attn_layers:
                blk: nn.Module = GatedFullAttnBlock(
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
                    gate_init_bias=config.attn_gate_init_bias,
                    weight_dtype=w_dtype,
                    out_init_std=down_std,
                )
                self.enc_blocks.append(blk)
                self.enc_block_types.append("gated_attn")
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
            elif idx in config.deltaproduct_layers:
                dp_alpha_max = (
                    config.prelude_std_alpha_max if is_prelude else config.core_std_alpha_max
                )
                dpblk = GatedDeltaProductBlock(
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
                self.enc_block_types.append("gated_deltaproduct")
            else:
                kdablk = KimiDeltaAttentionBlock(
                    d_model=D,
                    n_heads=config.n_heads,
                    mlp=mlp,
                    scan_chunk_size=config.kda_scan_chunk_size,
                    weight_dtype=w_dtype,
                    out_init_std=down_std,
                )
                self.enc_blocks.append(kdablk)
                self.enc_block_types.append("kda")

        self.huginn_inject = (
            V5HuginnInject(D, weight_dtype=w_dtype)
            if (config.use_huginn_core and config.n_core > 0)
            else None
        )

        # Stage-boundary Block AttnRes (3 boundaries on 950M: U5, U11, U15)
        self.block_attn_res = nn.ModuleDict()
        if config.use_block_attn_res:
            for ar_idx in config.attn_res_layers:
                if 0 <= ar_idx < config.n_unique_blocks:
                    self.block_attn_res[str(ar_idx)] = BlockAttnRes(D, d_attn_res=config.attn_res_dim)

        # Native Level-3 DeepSeek Engram Conditional Memory (`U2, U10`)
        self.engram_modules = nn.ModuleDict()
        if config.use_engram:
            for e_idx in config.engram_layers:
                if 0 <= e_idx < config.n_unique_blocks:
                    self.engram_modules[str(e_idx)] = EngramMemoryLayer(
                        D,
                        prime_buckets=config.engram_prime_buckets,
                        d_mem=config.engram_d_mem,
                        side_capacity=config.side_engram_capacity,
                        weight_dtype=w_dtype,
                    )

        # Native Level-1 MIRAS-Yaad LaCT Neural LMM (`D0, D5`, strictly post-Prelude!)
        self.lmm_modules = nn.ModuleDict()
        if config.use_miras_lmm:
            for l_idx in config.lmm_layers:
                self.lmm_modules[str(l_idx)] = MIRASYaadLaCTLMM(
                    D,
                    d_lmm=config.lmm_d_mem,
                    huber_delta=config.lmm_huber_delta,
                    weight_dtype=w_dtype,
                )

        # Native Level-2 Expandable Plastic MoE-LoRA (`D2-D5`, strictly post-Prelude!)
        self.plastic_modules = nn.ModuleDict()
        if config.use_native_plastic_lora:
            for p_idx in config.plastic_layers:
                self.plastic_modules[str(p_idx)] = V5NativePlasticMoELoRA(
                    D,
                    n_slots=config.plastic_n_slots,
                    top_k=config.plastic_top_k,
                    lora_rank=config.plastic_lora_rank,
                )

        # Final FP32 norms + tied LM head (computed strictly in FP32 for exact logits!)
        self.enc_norm_f = nn.RMSNorm(D)
        self.out_norm = nn.RMSNorm(D)
        self.base_head = nn.Linear(D, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.base_head.weight = self.base_emb.weight
        elif config.use_bf16_weights:
            self.base_head.weight.data = self.base_head.weight.data.to(torch.bfloat16)

        # Stateless SwiGLU Multi-Token Prediction (`D = 2`)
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

        # Exact v4-compatible auxiliary heads (`4` probes, `conf_head`, `abstain_head`)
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
        self._last_continual_aux: dict[str, Any] = {}

    def _lm_head_fp32(self, h_out: torch.Tensor) -> torch.Tensor:
        """Exact FP32 LM head projection preserving tied ``base_head.weight is base_emb.weight``."""
        return F.linear(h_out.float(), self.base_head.weight.float())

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
                total += int(p.numel())
        return total

    def count_active_parameters(
        self,
        *,
        core_repeats: int = 2,
        include_mtp: bool = False,
        include_embedding: bool = True,
    ) -> int:
        """Exact active parameters per token at depth ``R`` (matching spec Section 6.2!).

        Accounts for:
          - Sparse MoE ``top_k / n_experts`` active routed experts + full shared expert + router/norm.
          - ``O(1)`` indexed Engram lookup table (``0`` table GEMM params; projections/conv fully active).
          - ``top_k / n_slots`` active Plastic MoE-LoRA slots + router.
          - ``R`` passes through ``huginn_inject`` and Core blocks ``C0..C(n_core-1)``.
        """
        cfg = self.config
        R = max(1, int(core_repeats))

        def _block_active(mod: nn.Module) -> int:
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

        seen_top: set[int] = set()
        active = 0
        for name, p in self.named_parameters():
            if name.startswith(("enc_blocks.", "huginn_inject.")):
                continue
            if (not include_mtp) and name.startswith("mtp_modules."):
                continue
            if (not include_embedding) and name.startswith(("base_emb", "base_head")):
                continue
            if id(p) in seen_top:
                continue
            seen_top.add(id(p))
            n = int(p.numel())
            if name.startswith("engram_modules.") and name.endswith(".table.weight"):
                # O(1) deterministic table lookup: zero GEMM active weight FLOPs
                continue
            if name.startswith("plastic_modules.") and (name.endswith(".lora_A") or name.endswith(".lora_B")):
                act_p = int(round(n * (float(cfg.plastic_top_k) / float(max(1, cfg.plastic_n_slots)))))
                active += act_p
            else:
                active += n

        if self.huginn_inject is not None:
            hug_n = sum(int(p.numel()) for p in self.huginn_inject.parameters())
            active += R * hug_n

        for i in self.prelude_indices:
            active += _block_active(self.enc_blocks[i])
        for i in self.core_indices:
            active += R * _block_active(self.enc_blocks[i])
        for i in self.coda_indices:
            active += _block_active(self.enc_blocks[i])
        return active

    # ---- MoE Bias Updates, WSP v4.0 Targets & Zero-Shock Growth Hooks ----
    @torch.no_grad()
    def update_moe_biases(
        self, gamma: float | None = None, *, dead_boost: float = 2.0, recenter: bool = True
    ) -> None:
        g = float(self.config.moe_bias_gamma) if gamma is None else float(gamma)
        for blk in self.enc_blocks:
            if isinstance(blk.mlp, V5AuxFreeFineGrainedMoE):
                blk.mlp.update_expert_bias_(g, dead_boost=dead_boost, recenter=recenter)

    def editable_modules(self) -> dict[str, Any]:
        targets: dict[str, Any] = {}
        for idx, (blk, btype) in enumerate(zip(self.enc_blocks, self.enc_block_types)):
            targets[f"enc.L{idx}.mixer_o"] = blk.out_proj
            if hasattr(blk.mlp, "shared_down") and blk.mlp.shared_down is not None:
                targets[f"enc.L{idx}.shared_down"] = blk.mlp.shared_down
            elif hasattr(blk.mlp, "w3"):
                targets[f"enc.L{idx}.shared_down"] = blk.mlp.w3
        return targets

    def wsp_target_modules(self) -> dict[str, V5FastWeightLinear]:
        """Strictly post-Prelude Core+Coda WSP v4.0 target modules (``20`` on 950M, ZERO Prelude!)."""
        allowed = set(self.core_indices) | set(self.coda_indices)
        targets: dict[str, V5FastWeightLinear] = {}
        for idx in sorted(allowed):
            blk = self.enc_blocks[idx]
            if isinstance(blk.out_proj, V5FastWeightLinear):
                targets[f"enc.L{idx}.mixer_o"] = blk.out_proj
            if hasattr(blk.mlp, "shared_down") and isinstance(blk.mlp.shared_down, V5FastWeightLinear):
                targets[f"enc.L{idx}.shared_down"] = blk.mlp.shared_down
        return targets

    @torch.no_grad()
    def attach_wsp_patch_(
        self,
        patches: dict[str, tuple[torch.Tensor, torch.Tensor]],
        *,
        scale: float = 1.0,
        replace: bool = False,
    ) -> list[str]:
        """Attaches strictly-FP32 WSP v4.0 residual patches ONLY to post-Prelude targets (``0.0`` base drift!)."""
        allowed = self.wsp_target_modules()
        applied: list[str] = []
        for name, (a_perp, b_mat) in patches.items():
            if name not in allowed:
                raise ValueError(f"Refused to attach WSP patch to non-target or Prelude module {name!r}!")
            allowed[name].attach_wsp_patch_(a_perp, b_mat, scale=scale, replace=replace)
            applied.append(name)
        return applied

    @torch.no_grad()
    def detach_wsp_patch_(self) -> int:
        """Removes ALL attached WSP residual patches (exact ``0.000000`` rollback!)."""
        n_removed = 0
        for mod in self.editable_modules().values():
            if isinstance(mod, V5FastWeightLinear):
                n_removed += mod.detach_wsp_patch_()
        return n_removed

    @torch.no_grad()
    def expand_moe_experts_zero_shock_(
        self,
        n_new_experts: int,
        *,
        target_layers: Sequence[int] | None = None,
        copy_top_loaded: bool = True,
    ) -> dict[int, int]:
        if not self.config.use_moe:
            raise ValueError("Cannot expand MoE experts on non-MoE model.")
        layer_ids = (
            [int(i) for i in target_layers]
            if target_layers is not None
            else list(self.coda_indices)
        )
        updated: dict[int, int] = {}
        for idx in layer_ids:
            blk = self.enc_blocks[idx]
            if isinstance(blk.mlp, V5AuxFreeFineGrainedMoE):
                updated[idx] = blk.mlp.expand_experts_zero_shock_(
                    n_new_experts, copy_top_loaded=copy_top_loaded
                )
        if len(updated) == self.config.n_unique_blocks and updated:
            self.config.moe_n_experts = next(iter(updated.values()))
        return updated

    @torch.no_grad()
    def widen_shared_mlp_net2net_zero_shock_(
        self,
        n_add_channels: int,
        *,
        target_layers: Sequence[int] | None = None,
        symmetry_noise_std: float = 1e-3,
        seed: int = 42,
    ) -> dict[int, int]:
        if not self.config.use_moe:
            raise ValueError("Cannot widen shared MLP on non-MoE model.")
        layer_ids = (
            [int(i) for i in target_layers]
            if target_layers is not None
            else list(self.coda_indices)
        )
        updated: dict[int, int] = {}
        for idx in layer_ids:
            blk = self.enc_blocks[idx]
            if isinstance(blk.mlp, V5AuxFreeFineGrainedMoE):
                updated[idx] = blk.mlp.widen_shared_mlp_net2net_(
                    n_add_channels, symmetry_noise_std=symmetry_noise_std, seed=seed + idx
                )
        if len(updated) == self.config.n_unique_blocks and updated:
            self.config.moe_d_shared = next(iter(updated.values()))
        return updated

    @torch.no_grad()
    def expand_plastic_slots_zero_shock_(self, n_new_slots: int = 4) -> dict[int, int]:
        updated: dict[int, int] = {}
        for k_str, pmod in self.plastic_modules.items():
            assert isinstance(pmod, V5NativePlasticMoELoRA)
            updated[int(k_str)] = pmod.expand_plastic_slots_zero_shock_(n_new_slots)
        if updated:
            self.config.plastic_n_slots = next(iter(updated.values()))
        return updated

    @torch.no_grad()
    def expand_side_engram_capacity_zero_shock_(
        self, n_add_slots: int = 256, *, post_prelude_only: bool = True
    ) -> dict[int, int]:
        updated: dict[int, int] = {}
        for k_str, emod in self.engram_modules.items():
            idx = int(k_str)
            if post_prelude_only and idx < self.config.n_prelude:
                continue
            assert isinstance(emod, EngramMemoryLayer)
            updated[idx] = emod.expand_side_engram_capacity_zero_shock_(n_add_slots)
        if updated:
            self.config.side_engram_capacity = max(updated.values())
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

    # ---- Backbone Forward & Document Prefix Encoding ----
    def _build_boundary_mask(self, input_ids: torch.Tensor) -> torch.Tensor | None:
        b_ids = self.config.snap_boundary_token_ids
        if not b_ids:
            return None
        mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for tid in b_ids:
            mask = mask | (input_ids == int(tid))
        return mask

    def _resolve_block_deltas(
        self, idx: int, deltas: dict[str, tuple[torch.Tensor, torch.Tensor]]
    ) -> tuple[tuple[torch.Tensor, torch.Tensor] | None, tuple[torch.Tensor, torch.Tensor] | None]:
        if not deltas:
            return None, None
        m_d = (
            deltas.get(f"enc.L{idx}.mixer_o")
            or deltas.get(f"enc.L{idx}.attn_o")
            or deltas.get(f"enc.L{idx}.wreath_out")
        )
        s_d = deltas.get(f"enc.L{idx}.shared_down") or deltas.get(f"enc.L{idx}.mlp_down")
        return m_d, s_d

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
        m_delta, s_delta = self._resolve_block_deltas(idx, deltas)

        if btype == "gated_attn":
            assert isinstance(blk, GatedFullAttnBlock)
            x_out, lb_l, z_l = blk(
                x,
                attention_mask=pad_mask,
                precision_override=precision_override,
                attn_o_delta=m_delta,
                mlp_down_delta=s_delta,
                seq_len_total=seq_len_total,
            )
            return x_out, zero, lb_l.float(), z_l.float()

        if btype == "gated_deltaproduct":
            assert isinstance(blk, GatedDeltaProductBlock)
            x_out, lb_l, z_l = blk(
                x,
                pad_mask=pad_mask,
                precision_override=precision_override,
                wreath_out_delta=m_delta,
                mlp_down_delta=s_delta,
            )
            return x_out, zero, lb_l.float(), z_l.float()

        if btype == "kda":
            assert isinstance(blk, KimiDeltaAttentionBlock)
            x_out, lb_l, z_l = blk(
                x,
                pad_mask=pad_mask,
                precision_override=precision_override,
                wreath_out_delta=m_delta,
                mlp_down_delta=s_delta,
            )
            return x_out, zero, lb_l.float(), z_l.float()

        # Wreath v1.2 Gear Layer (FP32 algebraic gear + BF16 V5AuxFreeFineGrainedMoE!)
        assert isinstance(blk, WreathV2Layer)
        if isinstance(blk.mlp, V5AuxFreeFineGrainedMoE):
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
            wreath_out_delta=m_delta,
            mlp_down_delta=s_delta,
        )
        if isinstance(blk.mlp, V5AuxFreeFineGrainedMoE):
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

    @torch.no_grad()
    def encode_document_prefix(
        self,
        doc_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        core_repeats: int | None = None,
        precision_override: str | None = None,
    ) -> torch.Tensor:
        """Runs frozen Prelude + Huginn Core once to harvest normalized activations ``H_d [B, T, D]``
        for ``V5HyperAlphaEditWSP`` (``Doc-to-LoRA`` backbone reuse)."""
        cfg = self.config
        pad_mask = (
            attention_mask.bool()
            if attention_mask is not None
            else (doc_ids != cfg.pad_token_id)
        )
        boundary_mask = self._build_boundary_mask(doc_ids)
        x = self.base_emb(doc_ids)
        if pad_mask is not None:
            x = x * pad_mask.to(x.dtype).unsqueeze(-1)
        if cfg.use_bf16_weights and precision_override != "fp32":
            x = x.to(torch.bfloat16)
        elif precision_override == "fp32":
            x = x.float()

        taps: list[torch.Tensor] = [x]
        for idx in self.prelude_indices:
            x, _, _, _ = self._run_single_block(
                idx,
                x,
                pad_mask,
                boundary_mask,
                tracker_enabled=True,
                snap_mode_override="config",
                snap_chunk=None,
                precision_override=precision_override,
                train_overrides=None,
                deltas={},
            )
            s_idx = str(idx)
            if s_idx in self.engram_modules:
                x = self.engram_modules[s_idx](
                    x, doc_ids, pad_mask=pad_mask, use_side_engram=False, precision_override=precision_override
                )
            if idx == cfg.prelude_tap_layer:
                taps.append(x)
            if s_idx in self.block_attn_res:
                x = self.block_attn_res[s_idx](x, taps)
        h_prelude = x
        taps.append(h_prelude)

        R = (
            int(core_repeats)
            if core_repeats is not None
            else (int(cfg.core_repeats) if (cfg.use_huginn_core and cfg.n_core > 0) else 1)
        )
        R = max(1, R)
        if cfg.n_core > 0:
            s_cur = h_prelude
            for r in range(R):
                z_in = (
                    self.huginn_inject(s_cur, h_prelude, loop_idx=r, precision_override=precision_override)
                    if self.huginn_inject is not None
                    else s_cur
                )
                for idx in self.core_indices:
                    z_in, _, _, _ = self._run_single_block(
                        idx,
                        z_in,
                        pad_mask,
                        boundary_mask,
                        tracker_enabled=True,
                        snap_mode_override="config",
                        snap_chunk=None,
                        precision_override=precision_override,
                        train_overrides=None,
                        deltas={},
                    )
                s_cur = z_in
            x = s_cur
        return F.rms_norm(x.float(), (cfg.d_model,), eps=1e-6)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        mod_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        core_repeats: int | None = None,
        adaptive_halt_threshold: float | None = None,
        tracker_enabled: bool = True,
        snap_mode_override: str = "config",
        snap_chunk: int | None = None,
        precision_override: str | None = None,
        fast_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        lora_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        train_overrides: dict[str, Any] | None = None,
        use_continual_memory: bool = True,
        collect_continual_aux: bool = False,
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
        elif precision_override == "fp32":
            x = x.float()

        zero_f = torch.zeros((), device=input_ids.device, dtype=torch.float32)
        total_wreath_reg = zero_f
        total_moe_lb = zero_f
        total_moe_z = zero_f
        total_lmm_yaad = zero_f
        total_plastic_aux = zero_f
        n_moe_passes = 0
        n_lmm_calls = 0
        n_plastic_calls = 0

        cont_aux: dict[str, Any] = {"lmm": {}, "plastic": {}, "engram": {}}
        use_ckpt = bool(
            cfg.gradient_checkpointing
            and self.training
            and torch.is_grad_enabled()
            and not deltas
            and not collect_continual_aux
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

        def _apply_native_hooks(idx: int, x_cur: torch.Tensor) -> torch.Tensor:
            nonlocal total_lmm_yaad, total_plastic_aux, n_lmm_calls, n_plastic_calls
            s_idx = str(idx)
            # 1. Native DeepSeek Engram (+ Side-Engram on post-Prelude sites when continual memory active)
            if s_idx in self.engram_modules:
                use_side = bool(use_continual_memory and idx >= cfg.n_prelude)
                x_cur = self.engram_modules[s_idx](
                    x_cur,
                    input_ids,
                    pad_mask=pad_mask,
                    use_side_engram=use_side,
                    precision_override=precision_override,
                )
                if collect_continual_aux:
                    cont_aux["engram"][idx] = {"h_post": x_cur.detach().float()}
            # 2. Native ExpandablePlasticMoELoRA (strictly post-Prelude!)
            if s_idx in self.plastic_modules and use_continual_memory:
                pmod = self.plastic_modules[s_idx]
                assert isinstance(pmod, V5NativePlasticMoELoRA)
                if collect_continual_aux or self.training:
                    x_cur, p_aux = pmod(x_cur, pad_mask=pad_mask, return_aux=True)
                    if collect_continual_aux:
                        cont_aux["plastic"][idx] = p_aux
                    # Tiny O-LoRA + router-balance aux keeps router & lora_A live even at Step 0!
                    p_probs = p_aux["probs"].mean(dim=(0, 1))
                    r_bal = (p_probs * p_probs).sum() * float(pmod.n_slots)
                    total_plastic_aux = total_plastic_aux + pmod.orthogonality_loss() + 0.05 * r_bal
                    n_plastic_calls += 1
                else:
                    x_cur = pmod(x_cur, pad_mask=pad_mask, return_aux=False)
            # 3. Native MIRAS-Yaad LaCT LMM (strictly post-Prelude!)
            if s_idx in self.lmm_modules:
                lmod = self.lmm_modules[s_idx]
                assert isinstance(lmod, MIRASYaadLaCTLMM)
                if self.training:
                    total_lmm_yaad = total_lmm_yaad + lmod.compute_yaad_assoc_loss(
                        x_cur, pad_mask=pad_mask, precision_override=precision_override
                    )
                    n_lmm_calls += 1
                if collect_continual_aux:
                    x_pre_lmm = x_cur.detach().float()
                    x_cur, l_aux = lmod(
                        x_cur,
                        use_fast_weights=use_continual_memory,
                        return_aux=True,
                        precision_override=precision_override,
                    )
                    l_aux["x_in"] = x_pre_lmm
                    cont_aux["lmm"][idx] = l_aux
                else:
                    x_cur = lmod(
                        x_cur,
                        use_fast_weights=use_continual_memory,
                        return_aux=False,
                        precision_override=precision_override,
                    )
            return x_cur

        # Stage-boundary taps for Block AttnRes (starts with embedding anchor h^(0))
        taps: list[torch.Tensor] = [x]

        # 1. Strictly Unlooped Prelude (`L0..L(n_prelude-1)`) protecting ALL Wreath v1.2 gears!
        for idx in self.prelude_indices:
            x = _exec_block(idx, x)
            x = _apply_native_hooks(idx, x)
            if idx == cfg.prelude_tap_layer:
                taps.append(x)
            if str(idx) in self.block_attn_res:
                x = self.block_attn_res[str(idx)](x, taps)
        h_prelude = x
        taps.append(h_prelude)

        # 2. Huginn Recurrent Semantic Core (`C0..C(n_core-1)` looped `R` times + Adaptive Halting!)
        R_max = (
            int(core_repeats)
            if core_repeats is not None
            else (int(cfg.core_repeats) if (cfg.use_huginn_core and cfg.n_core > 0) else 1)
        )
        R_max = max(1, R_max)
        eff_halt_thr = (
            adaptive_halt_threshold
            if adaptive_halt_threshold is not None
            else cfg.adaptive_halt_threshold
        )
        halt_probs_list: list[torch.Tensor] = []
        actual_R = 0
        if cfg.n_core > 0:
            s_cur = h_prelude
            for r in range(R_max):
                z_in = (
                    self.huginn_inject(
                        s_cur, h_prelude, loop_idx=r, precision_override=precision_override
                    )
                    if self.huginn_inject is not None
                    else s_cur
                )
                for idx in self.core_indices:
                    z_in = _exec_block(idx, z_in)
                    z_in = _apply_native_hooks(idx, z_in)
                s_cur = z_in
                actual_R = r + 1
                taps.append(s_cur)
                if self.huginn_inject is not None:
                    p_halt = self.huginn_inject.compute_halt_prob(s_cur)
                    halt_probs_list.append(p_halt)
                    if (
                        (not self.training)
                        and eff_halt_thr is not None
                        and actual_R >= int(cfg.min_core_repeats)
                        and float(p_halt.mean().item()) >= float(eff_halt_thr)
                    ):
                        break
            x = s_cur

        # 3. Unlooped Coda (`D0..D(n_coda-1)`) + Stage-Boundary Block AttnRes + Native Memory!
        for idx in self.coda_indices:
            x = _exec_block(idx, x)
            x = _apply_native_hooks(idx, x)
            if str(idx) in self.block_attn_res:
                x = self.block_attn_res[str(idx)](x, taps)
                taps.append(x)

        if collect_continual_aux:
            self._last_continual_aux = cont_aux

        # 4. FP32 Final Norms + Tied FP32 LM Head
        h_enc = self.enc_norm_f(x.float())
        last_h, mean_h = self._pool_last_valid(h_enc, pad_mask)
        h_out = self.out_norm(h_enc)
        logits = self._lm_head_fp32(h_out)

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

        lmm_yaad_mean = total_lmm_yaad / float(max(1, n_lmm_calls))
        plastic_aux_mean = total_plastic_aux / float(max(1, n_plastic_calls))
        halt_reg = (
            sum((p - 0.15).pow(2).mean() for p in halt_probs_list) / float(len(halt_probs_list))
            if halt_probs_list
            else zero_f
        )

        layer_metrics: dict[str, Any] = {}
        moe_cvs: list[float] = []
        moe_drops: list[float] = []
        moe_ents: list[float] = []
        min_expert_load = 1.0
        pad_theft_total = 0
        dead_experts_total = 0
        for idx, (blk, btype) in enumerate(zip(self.enc_blocks, self.enc_block_types)):
            if isinstance(blk, WreathV2Layer) and blk.last_metrics:
                layer_metrics[f"L{idx}_{btype}"] = dict(blk.last_metrics)
            if isinstance(blk.mlp, V5AuxFreeFineGrainedMoE):
                if blk.mlp._telemetry_stale:
                    blk.mlp.refresh_telemetry_from_last_f_e_()
                moe_cvs.append(blk.mlp.last_load_cv)
                moe_drops.append(blk.mlp.last_drop_rate)
                moe_ents.append(blk.mlp.last_routing_entropy_norm)
                pad_theft_total += int(blk.mlp.last_pad_theft_count)
                dead_experts_total += int(blk.mlp.last_dead_expert_count)
                if blk.mlp.last_expert_loads:
                    min_expert_load = min(min_expert_load, min(blk.mlp.last_expert_loads))

        aux_stats: dict[str, Any] = {
            "layer_metrics": layer_metrics,
            "abstain_logit": abstain_logit,
            "effective_core_repeats": actual_R,
            "effective_depth": cfg.n_prelude + cfg.n_core * actual_R + cfg.n_coda,
            "halt_probs": [round(float(p.detach().mean().item()), 4) for p in halt_probs_list],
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
            aux_stats["moe_dead_experts_total"] = dead_experts_total

        reg_components = {
            "wreath_reg": total_wreath_reg,
            "moe_lb": moe_lb_mean,
            "moe_z": moe_z_mean,
            "moe_aux": moe_aux_loss,
            "lmm_yaad": lmm_yaad_mean,
            "plastic_aux": plastic_aux_mean,
            "halt_reg": halt_reg,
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
        if not self.mtp_modules:
            return h_enc.new_zeros((), dtype=torch.float32)
        T = target_ids.shape[1]
        D_mtp = len(self.mtp_modules)
        if T <= D_mtp:
            return h_enc.new_zeros((), dtype=torch.float32)

        w_dt = (
            torch.bfloat16
            if (self.config.use_bf16_weights and precision_override != "fp32")
            else torch.float32
        )
        h_prev = h_enc.to(w_dt)
        total_mtp = h_enc.new_zeros((), dtype=torch.float32)
        n_valid_k = 0
        pad_id = self.config.pad_token_id

        for k_idx, mtp_mod in enumerate(self.mtp_modules):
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
            mtp_logits = self._lm_head_fp32(self.out_norm(h_cur.float()))
            mtp_tgt = target_ids[:, k : k + L_k]
            mtp_lw = loss_weights[:, k : k + L_k] * (next_toks != pad_id).to(loss_weights.dtype)
            if float(mtp_lw.sum().item()) > 0.0:
                loss_k = compute_v5_lm_loss(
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
        use_continual_memory: bool = True,
        collect_continual_aux: bool = False,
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
            use_continual_memory=use_continual_memory,
            collect_continual_aux=collect_continual_aux,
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
        if collect_continual_aux:
            self._last_continual_aux["packed_mask"] = packed_mask[:, :-1]
            self._last_continual_aux["prompt_lens"] = p_lens_list
            self._last_continual_aux["packed_ids"] = packed_ids[:, :-1]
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
        adaptive_halt_threshold: float | None = None,
        use_continual_memory: bool = True,
        precision_override: str | None = None,
        fast_deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        thinking_budget_valve: bool = False,
        stop_on_tool_end: bool = False,
        bucket: int = 64,
        **unused_kwargs: Any,
    ) -> GenerationOutput:
        was_training = self.training
        self.eval()
        cfg = self.config
        device = self.base_emb.weight.device
        K = int(k if k is not None else num_samples)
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
        prompt_state_saved: torch.Tensor | None = None
        last_hidden_saved = torch.zeros((BK, cfg.d_model), device=device, dtype=torch.float32)
        ar_rows = torch.arange(BK, device=device)

        row_totals_bk = torch.tensor(
            [min(int(cfg.max_seq_len), pl + max_new) for pl in prompt_lens_bk],
            dtype=torch.long,
            device=device,
        )
        gen_yarn_tot: torch.Tensor | None = (
            row_totals_bk
            if (cfg.use_dynamic_yarn and int(row_totals_bk.max().item()) > cfg.yarn_train_len)
            else None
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
                adaptive_halt_threshold=adaptive_halt_threshold,
                use_continual_memory=use_continual_memory,
                precision_override=precision_override,
                fast_deltas=fast_deltas,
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
                    or (seen_ans[row] and t_val == cfg.ans_end_id)
                    or (stop_on_tool_end and tool_end_id >= 0 and t_val == tool_end_id)
                    or cur_lens[row] >= buf_cap
                ):
                    done[row] = True
                else:
                    buf[row, cur_lens[row]] = t_val
                    buf_mask[row, cur_lens[row]] = True
                    cur_lens[row] += 1

        toks_3d = out_toks.view(B, K, max_new)
        lps_3d = out_lps.view(B, K, max_new)
        ents_3d = out_ents.view(B, K, max_new)
        resp_mask_3d = out_valid.view(B, K, max_new)
        think_mask_3d, ans_mask_3d = self._compute_zone_masks_ar(toks_3d, resp_mask_3d)
        seq_lps_2d = (lps_3d * resp_mask_3d.to(lps_3d.dtype)).sum(dim=-1)

        conf_l, conf_s = None, None
        if self.conf_head is not None and prompt_state_saved is not None:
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
            token_logprobs=lps_3d,
            seq_logprobs=seq_lps_2d,
            resp_mask=resp_mask_3d,
            think_mask=think_mask_3d,
            ans_mask=ans_mask_3d,
            conf_logits=conf_l,
            confidence_scores=conf_s,
            token_entropies=ents_3d,
            prompt_state=p_state_b,
        )

    generate_rollouts = generate


# =====================================================================
# 9. Exact O(T) Cached AR & Lossless MTP (D=2) + PromptLookup Speculative Decode
# =====================================================================

def _clone_v5_state(st: Any) -> Any:
    if st is None:
        return None
    if isinstance(st, torch.Tensor):
        return st.clone()
    if isinstance(st, list):
        return [_clone_v5_state(v) for v in st]
    if isinstance(st, tuple):
        return tuple(_clone_v5_state(v) for v in st)
    return st


def compute_v5_state_max_diff(state_a: dict[Any, Any], state_b: dict[Any, Any]) -> float:
    """Computes exact max abs diff across all recurrent, Engram, Plastic & KV tensors."""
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


def measure_v5_recurrent_state_bytes(states: dict[Any, Any], attn_slots: set[Any]) -> int:
    """Measures exact byte footprint of ONLY non-KV recurrent/Engram/Plastic states."""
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


class V5CachedRunner:
    """Exact O(T) cached runner for ``PhilosopherV5Model`` supporting 1-token AR decode AND
    batched ``L``-token MTP+PromptLookup speculative verification with zero-leakage rollback!
    """

    def __init__(
        self,
        model: PhilosopherV5Model,
        batch_size: int,
        device: str | torch.device,
        *,
        core_repeats: int | None = None,
        snap_mode_override: str = "config",
        snap_chunk: int | None = None,
        precision_override: str | None = None,
        use_continual_memory: bool = True,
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
        self.use_continual_memory = bool(use_continual_memory)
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

        self.states: dict[Any, Any] = {}
        self.attn_slots: set[Any] = set()
        for slot in self.model.effective_schedule(self.R):
            self.states[slot] = None
            idx, pass_id = slot
            if self.model.enc_block_types[idx] == "gated_attn":
                self.attn_slots.add(slot)
            if str(idx) in self.model.engram_modules:
                self.states[("engram", idx, pass_id)] = None
            if str(idx) in self.model.plastic_modules:
                self.states[("plastic", idx, pass_id)] = None
        self.cur_pos: int = 0

        self.mtp_kv: list[tuple[torch.Tensor, torch.Tensor] | None] = [
            None for _ in range(len(self.model.mtp_modules))
        ]
        self.mtp_pending_h: list[torch.Tensor | None] = [
            None for _ in range(len(self.model.mtp_modules))
        ]
        self.mtp_pos: list[int] = [0 for _ in range(len(self.model.mtp_modules))]

    def _run_wreath_mlp_v5(self, blk: WreathV2Layer, x_w: torch.Tensor) -> torch.Tensor:
        h2 = blk.norm2(x_w.float()).to(self.x_dt)
        if isinstance(blk.mlp, V5AuxFreeFineGrainedMoE):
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
                x_w = x_w + self._run_wreath_mlp_v5(blk, x_w)
                outs.append(x_w.to(self.x_dt))
                cur_st = (dial_states, S_clk_st, std_state)
                if record_per_step:
                    per_step_states.append(_clone_v5_state(cur_st))
            self.states[slot] = (dial_states, S_clk_st, std_state)
            return torch.cat(outs, dim=1), per_step_states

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
            x_w = x_w + self._run_wreath_mlp_v5(blk, x_w)
            outs.append(x_w.to(self.x_dt))
            cur_st = (sw_grp, S_swap, cbuf, S_std)
            if record_per_step:
                per_step_states.append(_clone_v5_state(cur_st))
        self.states[slot] = (sw_grp, S_swap, cbuf, S_std)
        return torch.cat(outs, dim=1), per_step_states

    @torch.no_grad()
    def step_tokens(
        self,
        tok_ids: torch.Tensor,
        *,
        record_per_step: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, list[dict[Any, Any]]]:
        """Advances the full V5 backbone by ``L >= 1`` tokens with exact per-step rollback snapshots."""
        B, L = tok_ids.shape
        start_t = self.cur_pos
        tok_ids_2d = tok_ids.detach().cpu().tolist()
        x = self.model.base_emb(tok_ids).to(self.x_dt)

        per_step_rec: list[dict[Any, Any]] = [{} for _ in range(L)] if record_per_step else []

        def _exec_slot(idx: int, pass_id: int, x_in: torch.Tensor) -> torch.Tensor:
            slot = (idx, pass_id)
            blk = self.model.enc_blocks[idx]
            btype = self.model.enc_block_types[idx]
            if btype == "gated_attn":
                assert isinstance(blk, GatedFullAttnBlock)
                x_o, new_kv = blk.step_cached(
                    x_in,
                    self.states[slot],
                    offset=start_t,
                    seq_len_total=self.yarn_total_len,
                    precision_override=self.precision_override,
                    mutate_cache=True,
                )
                self.states[slot] = new_kv
            elif btype == "gated_deltaproduct":
                assert isinstance(blk, GatedDeltaProductBlock)
                if (
                    self.states[slot] is None
                    and L >= 16
                    and (not record_per_step)
                    and self.precision_override != "fp8_sim"
                ):
                    x_o, end_st = blk.prefill_with_state(x_in, precision_override=self.precision_override)
                    self.states[slot] = end_st
                else:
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
            elif btype == "kda":
                assert isinstance(blk, KimiDeltaAttentionBlock)
                if (
                    self.states[slot] is None
                    and L >= 16
                    and (not record_per_step)
                    and self.precision_override != "fp8_sim"
                ):
                    x_o, end_st = blk.prefill_with_state(x_in, precision_override=self.precision_override)
                    self.states[slot] = end_st
                else:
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
            else:
                assert isinstance(blk, WreathV2Layer)
                x_o, step_sts = self._wreath_step_multi(
                    blk, btype, slot, x_in, tok_ids_2d, start_t, record_per_step=record_per_step
                )
                if record_per_step:
                    for p in range(L):
                        per_step_rec[p][slot] = step_sts[p]

            # Native post-block hooks: Engram, PlasticMoELoRA, MIRAS-Yaad LMM
            s_idx = str(idx)
            if s_idx in self.model.engram_modules:
                e_slot = ("engram", idx, pass_id)
                emod = self.model.engram_modules[s_idx]
                assert isinstance(emod, EngramMemoryLayer)
                use_side = bool(self.use_continual_memory and idx >= self.cfg.n_prelude)
                x_o, e_end, e_snaps = emod.step_multi(
                    x_o,
                    tok_ids,
                    self.states[e_slot],
                    use_side_engram=use_side,
                    precision_override=self.precision_override,
                    record_per_step_states=record_per_step,
                )
                self.states[e_slot] = e_end
                if record_per_step:
                    for p in range(L):
                        per_step_rec[p][e_slot] = e_snaps[p]

            if s_idx in self.model.plastic_modules and self.use_continual_memory:
                p_slot = ("plastic", idx, pass_id)
                pmod = self.model.plastic_modules[s_idx]
                assert isinstance(pmod, V5NativePlasticMoELoRA)
                if record_per_step:
                    x_o, p_end, p_snaps = pmod(
                        x_o, prefix_state=self.states[p_slot], record_per_step_states=True
                    )
                    self.states[p_slot] = p_end
                    for p in range(L):
                        per_step_rec[p][p_slot] = p_snaps[p]
                else:
                    x_o, p_end = pmod(x_o, prefix_state=self.states[p_slot], return_state=True)
                    self.states[p_slot] = p_end

            if s_idx in self.model.lmm_modules:
                lmod = self.model.lmm_modules[s_idx]
                assert isinstance(lmod, MIRASYaadLaCTLMM)
                x_o = lmod(
                    x_o,
                    use_fast_weights=self.use_continual_memory,
                    precision_override=self.precision_override,
                )
            return x_o

        taps: list[torch.Tensor] = [x]
        for idx in self.model.prelude_indices:
            x = _exec_slot(idx, 0, x)
            if idx == self.cfg.prelude_tap_layer:
                taps.append(x)
            if str(idx) in self.model.block_attn_res:
                x = self.model.block_attn_res[str(idx)](x, taps)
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

        for idx in self.model.coda_indices:
            x = _exec_slot(idx, 0, x)
            if str(idx) in self.model.block_attn_res:
                x = self.model.block_attn_res[str(idx)](x, taps)
                taps.append(x)

        self.cur_pos += L
        h_enc = self.model.enc_norm_f(x.float())
        logits = self.model._lm_head_fp32(self.model.out_norm(h_enc))
        return logits, h_enc, per_step_rec

    @torch.no_grad()
    def rollback_to(self, new_pos: int, recurrent_snapshot: dict[Any, Any]) -> None:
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
    def draft_mtp_tokens(self, h_last_enc: torch.Tensor, first_tok: int) -> list[int]:
        if not self.model.mtp_modules:
            return []
        drafts: list[int] = []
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
        z1 = self.model._lm_head_fp32(self.model.out_norm(h1_t.float()))
        d1 = int(z1[0, 0].argmax(dim=-1).item())
        drafts.append(d1)

        if len(self.model.mtp_modules) >= 2:
            t2_t = torch.tensor([[d1]], dtype=torch.long, device=self.device)
            e2 = self.model.base_emb(t2_t).to(self.x_dt)
            h2_t, _ = self.model.mtp_modules[1].step_cached(
                h1_t,
                e2,
                self.mtp_kv[1],
                offset=self.mtp_pos[1],
                seq_len_total=self.yarn_total_len,
                precision_override=self.precision_override,
                mutate_cache=False,
            )
            z2 = self.model._lm_head_fp32(self.model.out_norm(h2_t.float()))
            d2 = int(z2[0, 0].argmax(dim=-1).item())
            drafts.append(d2)
        return drafts


def _v5_prompt_lookup_draft(history: list[int], n_draft: int = 2, max_ngram: int = 3) -> list[int] | None:
    n = len(history)
    for ng in range(min(max_ngram, n - 1), 1, -1):
        pat = history[-ng:]
        for i in range(n - ng - 1, -1, -1):
            if history[i : i + ng] == pat and i + ng + n_draft <= n:
                return history[i + ng : i + ng + n_draft]
    return None


@torch.no_grad()
def greedy_decode_v5_cached(
    model: PhilosopherV5Model,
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
    use_continual_memory: bool = True,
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

    runner = V5CachedRunner(
        model,
        B,
        device,
        core_repeats=core_repeats,
        snap_mode_override=snap_mode_override,
        snap_chunk=snap_chunk,
        precision_override=precision_override,
        use_continual_memory=use_continual_memory,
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
def greedy_decode_v5_speculative(
    model: PhilosopherV5Model,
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
    use_continual_memory: bool = True,
    use_prompt_lookup: bool = True,
    stop_on_tool_end: bool = False,
    return_stats: bool = False,
) -> (
    list[tuple[str, str]]
    | tuple[list[tuple[str, str]], list[list[int]], dict[str, Any]]
):
    """Exact Lossless ``MTP (D = 2)`` + ``PromptLookup`` Self-Speculative Decode for ``PhilosopherV5Model``."""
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

        runner = V5CachedRunner(
            model,
            batch_size=1,
            device=device,
            core_repeats=core_repeats,
            snap_mode_override=snap_mode_override,
            snap_chunk=snap_chunk,
            precision_override=precision_override,
            use_continual_memory=use_continual_memory,
            yarn_total_len=yarn_tot,
        )
        pre_t = torch.tensor([pb], dtype=torch.long, device=device)
        logits_pre, h_enc_pre, _ = runner.step_tokens(pre_t, record_per_step=False)
        rec_bytes = measure_v5_recurrent_state_bytes(runner.states, runner.attn_slots)
        if rec_bytes > max_rec_bytes:
            max_rec_bytes = rec_bytes

        h_last = h_enc_pre[:, -1:]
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
            gen_toks.append(next_tok)
            history.append(next_tok)
            if _is_stop(next_tok) or len(gen_toks) >= max_new or runner.cur_pos + 1 >= max_seq:
                break
            rem = min(max_new - len(gen_toks), max_seq - (runner.cur_pos + 1))
            n_draft_want = min(len(model.mtp_modules) if model.mtp_modules else 2, rem)
            if n_draft_want <= 0:
                break

            drafts: list[int] = []
            if use_prompt_lookup:
                pl = _v5_prompt_lookup_draft(history, n_draft=n_draft_want)
                if pl is not None:
                    drafts = pl[:n_draft_want]
            if not drafts and model.mtp_modules:
                drafts = runner.draft_mtp_tokens(h_last, next_tok)[:n_draft_want]

            cand_tokens = [next_tok] + drafts
            base_pos = runner.cur_pos
            cand_t = torch.tensor([cand_tokens], dtype=torch.long, device=device)
            z_ver, h_ver, step_snaps = runner.step_tokens(cand_t, record_per_step=True)
            total_verify_passes += 1
            total_draft_proposed += len(drafts)

            preds = z_ver[0].float().argmax(dim=-1).tolist()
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
            n_committed = 1 + n_acc_drafts
            if n_committed < len(cand_tokens):
                runner.rollback_to(base_pos + n_committed, step_snaps[n_committed - 1])

            if stopped_mid or len(gen_toks) >= max_new:
                break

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
def audit_v5_speculative_parity_and_rollback(
    model: PhilosopherV5Model,
    tokenizer: PhilosopherV2Tokenizer,
    prompts: Sequence[str],
    device: str | torch.device,
    *,
    max_think_tokens: int = 24,
    max_ans_tokens: int = 12,
    core_repeats: int | None = None,
    use_prompt_lookup: bool = True,
) -> dict[str, Any]:
    """Audits 100.0% lossless MTP+PromptLookup parity & forced-rejection ``rollback_leakage == 0.0``."""
    was_train = model.training
    model.eval()
    dev = torch.device(device)

    p0 = tokenizer.encode(prompts[0], add_bos=True, add_eos=False)[
        : max(4, min(64, model.config.max_seq_len - 4))
    ]
    pre_t = torch.tensor([p0], dtype=torch.long, device=dev)
    yt = max(int(model.config.yarn_train_len), len(p0) + 4)

    r_clean = V5CachedRunner(model, 1, dev, core_repeats=core_repeats, yarn_total_len=yt)
    r_spec_a = V5CachedRunner(model, 1, dev, core_repeats=core_repeats, yarn_total_len=yt)
    r_spec_b = V5CachedRunner(model, 1, dev, core_repeats=core_repeats, yarn_total_len=yt)
    z_c0, _, _ = r_clean.step_tokens(pre_t, record_per_step=False)
    r_spec_a.step_tokens(pre_t, record_per_step=False)
    r_spec_b.step_tokens(pre_t, record_per_step=False)
    base_pos = r_clean.cur_pos
    tok_true = int(z_c0[0, -1].float().argmax(dim=-1).item())

    V = model.config.vocab_size
    wrong_a1, wrong_a2 = (tok_true + 17) % V, (tok_true + 31) % V
    wrong_b1, wrong_b2 = (tok_true + 73) % V, (tok_true + 109) % V

    t_acc = torch.tensor([[tok_true]], dtype=torch.long, device=dev)
    z_c1, _, _ = r_clean.step_tokens(t_acc, record_per_step=False)

    t_cand_a = torch.tensor([[tok_true, wrong_a1, wrong_a2]], dtype=torch.long, device=dev)
    t_cand_b = torch.tensor([[tok_true, wrong_b1, wrong_b2]], dtype=torch.long, device=dev)
    z_sa, _, snaps_a = r_spec_a.step_tokens(t_cand_a, record_per_step=True)
    _, _, snaps_b = r_spec_b.step_tokens(t_cand_b, record_per_step=True)

    r_spec_a.rollback_to(base_pos + 1, snaps_a[0])
    r_spec_b.rollback_to(base_pos + 1, snaps_b[0])

    rollback_leakage_max_diff = compute_v5_state_max_diff(r_spec_a.states, r_spec_b.states)
    gemm_vs_gemv_state_diff = compute_v5_state_max_diff(r_clean.states, r_spec_a.states)

    tok_after = int(z_c1[0, 0].float().argmax(dim=-1).item())
    t_after = torch.tensor([[tok_after]], dtype=torch.long, device=dev)
    z_c2, _, _ = r_clean.step_tokens(t_after, record_per_step=False)
    z_sa2, _, _ = r_spec_a.step_tokens(t_after, record_per_step=False)
    z_sb2, _, _ = r_spec_b.step_tokens(t_after, record_per_step=False)
    post_rollback_leakage_logit_diff = float((z_sa2.float() - z_sb2.float()).abs().max().item())
    post_rollback_vs_clean_logit_diff = float((z_c2.float() - z_sa2.float()).abs().max().item())

    t0 = time.perf_counter()
    std_pairs: list[tuple[str, str]] = []
    std_toks: list[list[int]] = []
    for pr in prompts:
        p_i, t_i = greedy_decode_v5_cached(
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
    std_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    spec_pairs, spec_toks, spec_stats = greedy_decode_v5_speculative(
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
        "std_ms": round(std_ms, 2),
        "spec_ms": round(spec_ms, 2),
        "wall_clock_speedup_x": round(std_ms / max(1e-6, spec_ms), 4),
        **spec_stats,
    }


# =====================================================================
# 10. Parameter Budget, Memory Estimator, Zero-Dead Audit & Checkpoints
# =====================================================================

def measure_v5_param_counts(
    model_or_cfg: PhilosopherV5Model | PhilosopherV5Config,
) -> dict[str, Any]:
    """Exact unique total, R=1..4 active, BF16/FP32 split & component breakdown (meta-device safe!)."""
    model = model_or_cfg if isinstance(model_or_cfg, PhilosopherV5Model) else PhilosopherV5Model(model_or_cfg)
    cfg = model.config

    seen: set[int] = set()
    total_unique = 0
    bf16_params = 0
    fp32_params = 0
    emb_params = 0
    mixer_params = 0
    huginn_params = 0
    attn_res_params = 0
    moe_expert_params = 0
    moe_router_norm2_params = 0
    shared_ffn_params = 0
    engram_params = 0
    lmm_params = 0
    plastic_params = 0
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
        elif name.startswith("block_attn_res."):
            attn_res_params += n
        elif name.startswith("engram_modules."):
            engram_params += n
        elif name.startswith("lmm_modules."):
            lmm_params += n
        elif name.startswith("plastic_modules."):
            plastic_params += n
        elif ".exp_w12" in name or ".exp_w3" in name:
            moe_expert_params += n
        elif ".router." in name or name.endswith(".norm2.weight"):
            moe_router_norm2_params += n
        elif ".mlp." in name:
            shared_ffn_params += n
        elif name.startswith(("probe_", "conf_head", "abstain_head", "enc_norm_f", "out_norm")):
            aux_head_params += n
        else:
            mixer_params += n

    active_r1 = model.count_active_parameters(core_repeats=1, include_mtp=False)
    active_r2 = model.count_active_parameters(core_repeats=2, include_mtp=False)
    active_r2_non_emb = model.count_active_parameters(
        core_repeats=2, include_mtp=False, include_embedding=False
    )
    active_r3 = model.count_active_parameters(core_repeats=3, include_mtp=False)
    active_r4 = model.count_active_parameters(core_repeats=4, include_mtp=False)

    m_ps, a_dec, a_zero = partition_v5_muon_params(model)
    muon_params = sum(int(p.numel()) for p in m_ps)
    adamw_params = sum(int(p.numel()) for p in a_dec) + sum(int(p.numel()) for p in a_zero)
    tied_ok = (not cfg.tie_embeddings) or (model.base_head.weight is model.base_emb.weight)

    deploy_bytes = bf16_params * 2 + fp32_params * 4
    deploy_gb = deploy_bytes / 1e9
    deploy_gib = deploy_bytes / float(1024**3)

    return {
        "preset_name": cfg.preset_name,
        "total_unique_params": total_unique,
        "total_millions": round(total_unique / 1e6, 4),
        "active_r1_params": active_r1,
        "active_r1_millions": round(active_r1 / 1e6, 4),
        "active_r2_params": active_r2,
        "active_r2_millions": round(active_r2 / 1e6, 4),
        "active_r2_non_emb_params": active_r2_non_emb,
        "active_r2_non_emb_millions": round(active_r2_non_emb / 1e6, 4),
        "active_r3_millions": round(active_r3 / 1e6, 4),
        "active_r4_millions": round(active_r4 / 1e6, 4),
        "bf16_weight_params": bf16_params,
        "fp32_weight_params": fp32_params,
        "deployable_ckpt_gb": round(deploy_gb, 4),
        "deployable_ckpt_gib": round(deploy_gib, 4),
        "embedding_params": emb_params,
        "mixer_params": mixer_params,
        "huginn_inject_params": huginn_params,
        "block_attn_res_params": attn_res_params,
        "moe_total_params": moe_expert_params + shared_ffn_params + moe_router_norm2_params,
        "moe_expert_params": moe_expert_params,
        "moe_shared_ffn_params": shared_ffn_params,
        "moe_router_and_norm2_params": moe_router_norm2_params,
        "engram_params": engram_params,
        "lmm_params": lmm_params,
        "plastic_lora_params": plastic_params,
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
            "yarn_train_len": cfg.yarn_train_len,
            "moe_n_experts": cfg.moe_n_experts if cfg.use_moe else 0,
            "moe_top_k": cfg.moe_top_k if cfg.use_moe else 0,
            "moe_d_exp": cfg.moe_d_exp if cfg.use_moe else 0,
            "moe_d_shared": cfg.moe_d_shared if cfg.use_moe else 0,
            "block_types": list(model.enc_block_types),
            "engram_layers": list(cfg.engram_layers),
            "lmm_layers": list(cfg.lmm_layers),
            "plastic_layers": list(cfg.plastic_layers),
            "attn_res_layers": list(cfg.attn_res_layers),
        },
    }


def verify_v5_param_budget(
    model_or_cfg: PhilosopherV5Model | PhilosopherV5Config,
) -> dict[str, Any]:
    """Verifies exact ``v5_950m_moe_wreath`` / proxy / smoke parameter, cadence, firewall & disk budgets."""
    model = model_or_cfg if isinstance(model_or_cfg, PhilosopherV5Model) else PhilosopherV5Model(model_or_cfg)
    cfg = model.config
    counts = measure_v5_param_counts(model)

    wreath_u = set(cfg.wreath_clk_layers) | set(cfg.wreath_swap_layers)
    wreath_firewall_ok = all(u < cfg.n_prelude for u in wreath_u)
    for R in (1, 2, 3, 4):
        sched = model.effective_schedule(core_repeats=R)
        for u in wreath_u:
            if sum(1 for (uid, _) in sched if uid == u) != 1:
                wreath_firewall_ok = False

    cadence_3_to_1_ok = True
    if cfg.n_prelude == 6 and cfg.n_core == 4 and cfg.n_coda in (2, 6):
        for R in (1, 2, 3, 4):
            sched = model.effective_schedule(core_repeats=R)
            attn_pos = [
                pos for pos, (uid, _) in enumerate(sched) if model.enc_block_types[uid] == "gated_attn"
            ]
            expected = [3 + 4 * k for k in range((cfg.n_prelude + cfg.n_core * R + cfg.n_coda) // 4)]
            if attn_pos != expected:
                cadence_3_to_1_ok = False

    wsp_targets = model.wsp_target_modules()
    wsp_zero_prelude = all(
        not any(k.startswith(f"enc.L{p}.") for p in model.prelude_indices) for k in wsp_targets
    )

    is_flagship = cfg.preset_name == "v5_950m_moe_wreath"
    budget_ok = True
    if is_flagship:
        budget_ok = (
            (940.0 <= counts["total_millions"] <= 960.0)
            and (counts["deployable_ckpt_gb"] <= 1.95)
            and counts["weight_tying_verified"]
            and wreath_firewall_ok
            and cadence_3_to_1_ok
            and wsp_zero_prelude
            and len(wsp_targets) == 20
        )
    else:
        budget_ok = counts["weight_tying_verified"] and wreath_firewall_ok and wsp_zero_prelude

    return {
        "passed": bool(budget_ok),
        "is_flagship": bool(is_flagship),
        "wreath_prelude_firewall_ok": bool(wreath_firewall_ok),
        "cadence_3_to_1_all_R_ok": bool(cadence_3_to_1_ok),
        "wsp_target_count": len(wsp_targets),
        "wsp_zero_prelude_ok": bool(wsp_zero_prelude),
        **counts,
    }


def estimate_v5_memory_gb(
    model_or_cfg: PhilosopherV5Model | PhilosopherV5Config,
    *,
    micro_batch_size: int = 16,
    seq_len: int = 2048,
    h100_fp32_master: bool = True,
) -> dict[str, Any]:
    """Estimates H100 80 GB training VRAM & M4 Pro 24 GB local chat RSS budgets."""
    counts = measure_v5_param_counts(model_or_cfg)
    arch = counts["architecture"]
    n_tot = int(counts["total_unique_params"])
    n_bf16 = int(counts["bf16_weight_params"])
    n_fp32 = int(counts["fp32_weight_params"])
    n_muon = int(counts["muon_params"])
    n_adam = int(counts["adamw_params"])
    gib = float(1024**3)

    w_bf16_gib = (n_bf16 * 2.0 + n_fp32 * 4.0) / gib
    if h100_fp32_master:
        static_h100_gib = (
            w_bf16_gib
            + (n_tot * 4.0) / gib  # FP32 master weights
            + (n_tot * 4.0) / gib  # FP32 grad accum
            + (n_muon * 2.0 + n_adam * 8.0) / gib  # NorMuon BF16 mom + AdamW FP32 m,v
        )
    else:
        static_h100_gib = 2.0 * w_bf16_gib + (n_muon * 2.0 + n_adam * 8.0) / gib

    B, T = int(micro_batch_size), int(seq_len)
    L_eff = int(arch["n_effective_layers"])
    D, V = int(arch["d_model"]), int(arch["vocab_size"])
    ckpt_res_gib = (L_eff * B * T * D * 2.0) / gib
    chunk_logits_gib = (min(B * T, 4096) * V * 4.0) / gib
    peak_h100_gib = static_h100_gib + ckpt_res_gib + chunk_logits_gib + 10.3

    n_eff_attn = sum(1 for t in arch["block_types"] if t == "gated_attn") + (
        max(0, int(arch["core_repeats"]) - 1)
    )
    kv_4k_mib = (n_eff_attn * 2 * 4096 * D * 2.0) / float(1024**2)
    kv_16k_mib = kv_4k_mib * 4.0
    m4_live_rss_gib = w_bf16_gib + kv_4k_mib / 1024.0 + 0.85

    return {
        "deployable_ckpt_gb": counts["deployable_ckpt_gb"],
        "deployable_ckpt_gib": counts["deployable_ckpt_gib"],
        "h100_static_train_gib": round(static_h100_gib, 3),
        "h100_est_peak_gib": round(peak_h100_gib, 2),
        "fits_h100_80gb": bool(peak_h100_gib <= 78.0),
        "m4_kv_4k_mib": round(kv_4k_mib, 2),
        "m4_kv_16k_mib": round(kv_16k_mib, 2),
        "m4_est_live_chat_rss_gib": round(m4_live_rss_gib, 3),
        "fits_m4_pro_24gb": bool(m4_live_rss_gib <= 16.0),
    }


def verify_zero_dead_parameters_v5(
    model_or_cfg: PhilosopherV5Model | PhilosopherV5Config,
    *,
    batch_size: int = 4,
    seq_len: int = 32,
    seed: int = 0,
) -> dict[str, Any]:
    """CPU forward/backward audit verifying ZERO dead parameters & ZERO dead experts across ALL v5 subsystems!"""
    torch.manual_seed(int(seed))
    model = model_or_cfg if isinstance(model_or_cfg, PhilosopherV5Model) else PhilosopherV5Model(model_or_cfg)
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
        loss = compute_v5_lm_loss(out.logits, y, lw)
        if cfg.use_wreath:
            loss = loss + 0.1 * out.reg_loss.float()
        if cfg.use_moe:
            loss = loss + out.reg_components["moe_aux"].float()
        if cfg.use_miras_lmm:
            loss = loss + 0.05 * out.reg_components["lmm_yaad"].float()
        if cfg.use_native_plastic_lora:
            loss = loss + 0.05 * out.reg_components["plastic_aux"].float()
        if cfg.use_huginn_core and cfg.n_core > 0:
            loss = loss + 0.05 * out.reg_components["halt_reg"].float()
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
        "active_r1_params": model.count_active_parameters(core_repeats=1),
        "active_r2_params": model.count_active_parameters(core_repeats=cfg.core_repeats),
        "weight_tying_ok": bool(tied_ok),
        "finite_ok": bool(finite_ok),
        "dead_params": dead_params,
        "dead_experts_total": dead_experts_total,
        "nonfinite_grad_params": sorted(set(nonfinite)),
        "full_loss": round(loss_val, 4),
    }


def save_v5_checkpoint(
    path: str | Path,
    model: PhilosopherV5Model,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Atomic weight-only BF16+FP32 ``weights_only=True`` checkpoint with SHA-256 verification."""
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
        "format_version": V5_CHECKPOINT_FORMAT_VERSION,
        "state_dict": sd,
        "config": cfg_clean,
        "metadata": meta_clean,
    }
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(out_path)

    ckpt_sha256 = compute_v5_file_sha256(out_path)
    sidecar = {
        "format_version": V5_CHECKPOINT_FORMAT_VERSION,
        "checkpoint_sha256": ckpt_sha256,
        "config": cfg_clean,
        "metadata": meta_clean,
        "param_count": int(model.count_parameters()),
        "active_r1_params": int(model.count_active_parameters(core_repeats=1)),
        "active_r2_params": int(model.count_active_parameters(core_repeats=model.config.core_repeats)),
        "file_size_mb": round(out_path.stat().st_size / (1024.0 * 1024.0), 2),
        "state_dict_keys_count": len(sd),
    }
    save_json_clean(out_path.with_suffix(".json"), sidecar)
    return out_path


def load_v5_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
    *,
    verify_sha256: bool = True,
) -> tuple[PhilosopherV5Model, PhilosopherV5Config, dict[str, Any]]:
    """Loads ``PhilosopherV5Model`` safely with ``weights_only=True``, SHA-256 check & weight tying."""
    in_path = Path(path)
    if verify_sha256:
        sidecar_path = in_path.with_suffix(".json")
        if sidecar_path.is_file():
            sc = json.loads(sidecar_path.read_text(encoding="utf-8"))
            expected_sha = str(sc.get("checkpoint_sha256", "")).strip()
            if expected_sha:
                actual_sha = compute_v5_file_sha256(in_path)
                if actual_sha != expected_sha:
                    raise ValueError(
                        f"v5 checkpoint SHA-256 mismatch for {in_path.name}: "
                        f"expected={expected_sha[:16]}, got={actual_sha[:16]}"
                    )

    payload = torch.load(in_path, map_location=map_location, weights_only=True)
    if payload.get("format_version") != V5_CHECKPOINT_FORMAT_VERSION:
        raise ValueError(f"Unsupported v5 checkpoint format: {payload.get('format_version')!r}")
    cfg = PhilosopherV5Config.from_dict(payload["config"])
    model = PhilosopherV5Model(cfg)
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
