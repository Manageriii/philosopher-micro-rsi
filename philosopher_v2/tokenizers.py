"""Unified 100%-lossless tokenizers for philosopher_v2.

Supports 4 modes under one consistent API:
  1. `philosopher_v1`: wraps the existing dual-stream `PhilosopherTokenizer` (base+mod)
     for apples-to-apples comparison against Philosopher 1.0.
  2. `superbpe_op_atomic`: lossless ByteLevel SuperBPE with atomic Philosopher &
     Wreath operators (`if clk even then swap a,b`, `if a even then swap b,c`,
     `if Ava even then swap Ben,Zoe`, `if dial even then swap Ava,Ben`, `induce:`
     primitives, digits `0..11`, delimiters `; . \\n`, and special tags).
  3. `bpe`: standard ByteLevel BPE with preserved special tags.
  4. `byte`: raw ByteLevel tokenizer (`V = 264`).
"""

from __future__ import annotations

import heapq
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from philosopher.tokenizer import PhilosopherTokenizer

VALID_TOKENIZER_MODES: tuple[str, ...] = (
    "philosopher_v1",
    "superbpe_op_atomic",
    "bpe",
    "byte",
)

# Exact special token IDs 0..7 match Philosopher 1.0 for clean cross-mode compatibility
SPECIAL_TOKENS: tuple[str, ...] = (
    "<PAD>",
    "<MASK>",
    "<BOS>",
    "<EOS>",
    "<think>",
    "</think>",
    "<ans>",
    "</ans>",
)
PAD_TOKEN_ID = 0
MASK_TOKEN_ID = 1
BOS_TOKEN_ID = 2
EOS_TOKEN_ID = 3
THINK_START_ID = 4
THINK_END_ID = 5
ANS_START_ID = 6
ANS_END_ID = 7
_SPECIAL_ID_SET = frozenset(range(len(SPECIAL_TOKENS)))
_SPECIAL_MAP = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
_SPECIAL_RE = re.compile("|".join(re.escape(t) for t in SPECIAL_TOKENS))

# Operator-atomic vocabulary for `superbpe_op_atomic` (ordered longest-first!)
MULTI_CHAR_ATOMICS: tuple[str, ...] = (
    "if Ava even then swap Ben,Zoe",
    "if dial even then swap Ava,Ben",
    "if clk even then swap a,b",
    "if a even then swap b,c",
    "t = (t + 1) % 12",
    "t = (t + 2) % 12",
    "t = (t + 5) % 12",
    "a, b, c, t = ",
    "a, b = b, a",
    "b, c = c, b",
    "tick dial +1",
    "tick dial +2",
    "tick dial +5",
    "tick clk +1",
    "tick clk +2",
    "tick clk +5",
    "tick clk -1",
    "swap Ava,Ben",
    "swap Ben,Zoe",
    "set dial= ",
    "set Ava= ",
    "set Ben= ",
    "set Zoe= ",
    "set clk= ",
    "if0ev_sw12",
    "swap a,b",
    "swap b,c",
    "tick dial",
    "tick clk",
    "induce:",
    "reason:",
    "story:",
    "think:",
    "reverse",
    "+a0m12",
    "# out: ",
    "set a= ",
    "set b= ",
    "set c= ",
    "swap01",
    "swap12",
    "query ->",
    " +1m8",
    " +2m8",
    "+1m8",
    "+2m8",
    "rotL",
    "then",
    "rule",
    " -> ",
    " ; ",
    "py:",
    "->",
    ", ",
    "10",
    "11",
)
SINGLE_CHAR_ATOMICS: tuple[str, ...] = (
    "\n",
    ";",
    ".",
    ",",
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
)

# Combined regex: special tokens first, then longest-first multi-char atomics, then single-char atomics
_ATOMIC_PATTERN = "|".join(
    [re.escape(t) for t in SPECIAL_TOKENS]
    + [re.escape(t) for t in sorted(MULTI_CHAR_ATOMICS, key=len, reverse=True)]
    + [re.escape(t) for t in SINGLE_CHAR_ATOMICS]
)
ATOMIC_RE = re.compile(_ATOMIC_PATTERN)

_FORMAT_VERSION = "philosopher_v2_tokenizer_1"
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_USER_PATH_RE = re.compile(
    "|".join(
        [
            "/" + "Us" + "ers/",
            "/" + "ho" + "me/",
            "C:" + "\\\\" + "+Us" + "ers" + "\\\\" + "+",
            "C:" + "/" + "Us" + "ers" + "/",
        ]
    ),
    flags=re.IGNORECASE,
)


def _assert_privacy_clean(payload: dict[str, Any]) -> None:
    serialized = json.dumps(payload, sort_keys=True)
    if _USER_PATH_RE.search(serialized) is not None:
        raise ValueError("Privacy guard rejected local user path in serialized tokenizer.")
    for match in _EMAIL_RE.findall(serialized):
        if not match.endswith("@users.noreply.github.com"):
            raise ValueError("Privacy guard rejected personal email in serialized tokenizer.")


def _build_base_vocab() -> dict[str, int]:
    vocab: dict[str, int] = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
    for ch in pre_tokenizers.ByteLevel.alphabet():
        if ch not in vocab:
            vocab[ch] = len(vocab)
    return vocab


def _build_id2tok(vocab: dict[str, int]) -> list[str]:
    id2tok = [""] * len(vocab)
    for tok, idx in vocab.items():
        id2tok[int(idx)] = tok
    return id2tok


def _build_byte_level_tokenizer(
    vocab: dict[str, int],
    merges: list[tuple[str, str]] | None = None,
    *,
    use_regex: bool = False,
) -> Tokenizer:
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges or []))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=use_regex)
    tok.decoder = decoders.ByteLevel()
    return tok


def _strip_added_tokens(tok: Tokenizer) -> tuple[Tokenizer, dict[str, Any]]:
    data = json.loads(tok.to_str())
    data["added_tokens"] = []
    clean_tok = Tokenizer.from_str(json.dumps(data))
    return clean_tok, data


def _train_stage1_bpe(
    texts: list[str],
    vocab_size: int,
    min_frequency: int,
) -> tuple[Tokenizer, dict[str, Any]]:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=int(vocab_size),
        min_frequency=int(min_frequency),
        special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(texts or [" "], trainer=trainer)
    return _strip_added_tokens(tok)


def _run_stage2_merges(
    tok_s1: Tokenizer,
    text_counts: Counter[str],
    vocab: dict[str, int],
    target_vocab_size: int,
    min_frequency: int,
    max_superword_len: int,
) -> tuple[dict[str, int], list[str], list[tuple[str, str]]]:
    id2tok = _build_id2tok(vocab)
    if len(vocab) >= target_vocab_size or not text_counts:
        return vocab, id2tok, []

    unique_texts = list(text_counts.keys())
    encoded = tok_s1.encode_batch(unique_texts, add_special_tokens=False)
    seq_freq_map: dict[tuple[int, ...], int] = defaultdict(int)
    for txt, enc in zip(unique_texts, encoded):
        if len(enc.ids) >= 2:
            seq_freq_map[tuple(enc.ids)] += text_counts[txt]
    if not seq_freq_map:
        return vocab, id2tok, []

    seqs: list[list[int]] = [list(k) for k in seq_freq_map.keys()]
    freqs: list[int] = list(seq_freq_map.values())
    pair_counts: Counter[tuple[int, int]] = Counter()
    pair_to_seqs: defaultdict[tuple[int, int], set[int]] = defaultdict(set)
    for idx, (seq, freq) in enumerate(zip(seqs, freqs)):
        for p in zip(seq, seq[1:]):
            pair_counts[p] += freq
            pair_to_seqs[p].add(idx)

    def _is_valid_pair(id_a: int, id_b: int) -> bool:
        if id_a in _SPECIAL_ID_SET or id_b in _SPECIAL_ID_SET:
            return False
        a_s = id2tok[id_a]
        b_s = id2tok[id_b]
        if "Ċ" in a_s or "Ċ" in b_s or ";" in a_s or ";" in b_s:
            return False
        ab_s = a_s + b_s
        if len(ab_s) > max_superword_len or ab_s in vocab:
            return False
        return True

    heap: list[tuple[int, int, int]] = []
    for (id_a, id_b), cnt in pair_counts.items():
        if cnt >= min_frequency and _is_valid_pair(id_a, id_b):
            heapq.heappush(heap, (-cnt, id_a, id_b))

    stage2_merges: list[tuple[str, str]] = []
    while heap and len(vocab) < target_vocab_size:
        neg_cnt, id_a, id_b = heapq.heappop(heap)
        cnt = -neg_cnt
        pair = (id_a, id_b)
        cur_cnt = pair_counts.get(pair, 0)
        if cur_cnt != cnt or cur_cnt < min_frequency or not _is_valid_pair(id_a, id_b):
            continue

        a_s, b_s = id2tok[id_a], id2tok[id_b]
        ab_s = a_s + b_s
        new_id = len(vocab)
        vocab[ab_s] = new_id
        id2tok.append(ab_s)
        stage2_merges.append((a_s, b_s))

        affected = list(pair_to_seqs.get(pair, ()))
        dirty_pairs: set[tuple[int, int]] = set()
        for seq_idx in affected:
            old_seq = seqs[seq_idx]
            freq = freqs[seq_idx]
            for p, p_cnt in Counter(zip(old_seq, old_seq[1:])).items():
                pair_counts[p] -= p_cnt * freq
                if pair_counts[p] <= 0:
                    pair_counts.pop(p, None)
                pair_to_seqs[p].discard(seq_idx)
                dirty_pairs.add(p)

            new_seq: list[int] = []
            i, n = 0, len(old_seq)
            while i < n:
                if i + 1 < n and old_seq[i] == id_a and old_seq[i + 1] == id_b:
                    new_seq.append(new_id)
                    i += 2
                else:
                    new_seq.append(old_seq[i])
                    i += 1
            seqs[seq_idx] = new_seq
            for p, p_cnt in Counter(zip(new_seq, new_seq[1:])).items():
                pair_counts[p] += p_cnt * freq
                pair_to_seqs[p].add(seq_idx)
                dirty_pairs.add(p)

        pair_to_seqs.pop(pair, None)
        for p in dirty_pairs:
            p_cnt = pair_counts.get(p, 0)
            if p_cnt >= min_frequency and _is_valid_pair(p[0], p[1]):
                heapq.heappush(heap, (-p_cnt, p[0], p[1]))

    return vocab, id2tok, stage2_merges


class PhilosopherV2Tokenizer:
    """Unified tokenizer supporting `philosopher_v1`, `superbpe_op_atomic`, `bpe`, and `byte`."""

    pad_token_id: int = PAD_TOKEN_ID
    mask_token_id: int = MASK_TOKEN_ID
    bos_token_id: int = BOS_TOKEN_ID
    eos_token_id: int = EOS_TOKEN_ID
    think_start_id: int = THINK_START_ID
    think_end_id: int = THINK_END_ID
    ans_start_id: int = ANS_START_ID
    ans_end_id: int = ANS_END_ID

    def __init__(
        self,
        mode: str = "superbpe_op_atomic",
        vocab_size: int | None = None,
        *,
        stage1_ratio: float = 0.8,
        min_frequency: int = 2,
        max_superword_len: int = 32,
        v1_tokenizer: PhilosopherTokenizer | None = None,
    ) -> None:
        if mode not in VALID_TOKENIZER_MODES:
            raise ValueError(
                f"Invalid tokenizer mode {mode!r}; expected one of {VALID_TOKENIZER_MODES}"
            )
        self.mode: str = mode
        self.stage1_ratio: float = float(stage1_ratio)
        self.min_frequency: int = int(min_frequency)
        self.max_superword_len: int = int(max_superword_len)
        self._v1_tok: PhilosopherTokenizer | None = v1_tokenizer

        self._byte_pre = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
        self._byte_decoder = decoders.ByteLevel()

        base_v = 256 + len(SPECIAL_TOKENS)  # 264
        default_v = base_v if mode == "byte" else 1024
        req_v = default_v if vocab_size is None else int(vocab_size)
        min_req = base_v + len(MULTI_CHAR_ATOMICS) if mode == "superbpe_op_atomic" else base_v
        if mode != "philosopher_v1" and req_v < min_req:
            raise ValueError(f"vocab_size must be >= {min_req} for mode={mode!r}, got {req_v}")
        self._requested_vocab_size = req_v

        self._vocab: dict[str, int] = _build_base_vocab()
        self._id2tok: list[str] = _build_id2tok(self._vocab)
        self._tok_s1: Tokenizer = _build_byte_level_tokenizer(self._vocab, use_regex=False)
        self._s1_json: dict[str, Any] = json.loads(self._tok_s1.to_str())
        self._stage2_merges: list[tuple[str, str]] = []
        self._id_pair_rank: dict[tuple[int, int], tuple[int, int]] = {}
        self.atomic_token_ids: dict[str, int] = {}
        self._trained: bool = mode in ("byte", "philosopher_v1")

        if mode == "superbpe_op_atomic":
            self._insert_atomic_tokens()

    @property
    def is_dual_stream(self) -> bool:
        return self.mode == "philosopher_v1"

    @property
    def vocab_size(self) -> int:
        if self.mode == "philosopher_v1":
            if self._v1_tok is None:
                raise RuntimeError("philosopher_v1 tokenizer not loaded or trained yet.")
            return len(self._v1_tok.base_to_id)
        return len(self._id2tok)

    @property
    def mod_vocab_size(self) -> int:
        if self.mode == "philosopher_v1":
            if self._v1_tok is None:
                raise RuntimeError("philosopher_v1 tokenizer not loaded or trained yet.")
            return len(self._v1_tok.mod_to_id)
        return 0

    @property
    def boundary_token_ids(self) -> tuple[int, ...]:
        """Statement-boundary token IDs (`;`, ` ; `, `.`, `\\n`) for op-boundary Wreath snapping."""
        if self.mode == "philosopher_v1":
            assert self._v1_tok is not None
            ids = []
            for s in (";", ".", "\n", "; "):
                if s in self._v1_tok.base_to_id:
                    ids.append(int(self._v1_tok.base_to_id[s]))
            return tuple(sorted(set(ids)))

        ids = []
        for s in (";", " ; ", ".", "\n"):
            bl = self._byte_pre.pre_tokenize_str(s)[0][0]
            if bl in self._vocab:
                ids.append(int(self._vocab[bl]))
        return tuple(sorted(set(ids)))

    def _insert_atomic_tokens(self) -> None:
        for atom in MULTI_CHAR_ATOMICS:
            bl_atom = self._byte_pre.pre_tokenize_str(atom)[0][0]
            if bl_atom not in self._vocab:
                idx = len(self._vocab)
                self._vocab[bl_atom] = idx
                self._id2tok.append(bl_atom)
        atomic_map: dict[str, int] = dict(_SPECIAL_MAP)
        for atom in MULTI_CHAR_ATOMICS + SINGLE_CHAR_ATOMICS:
            bl_atom = self._byte_pre.pre_tokenize_str(atom)[0][0]
            atomic_map[atom] = int(self._vocab[bl_atom])
        self.atomic_token_ids = atomic_map

    def _rebuild_stage2_lookup(self) -> None:
        rank_map: dict[tuple[int, int], tuple[int, int]] = {}
        for rank, (a_s, b_s) in enumerate(self._stage2_merges):
            id_a = self._vocab.get(a_s)
            id_b = self._vocab.get(b_s)
            id_ab = self._vocab.get(a_s + b_s)
            if id_a is not None and id_b is not None and id_ab is not None:
                rank_map[(int(id_a), int(id_b))] = (rank, int(id_ab))
        self._id_pair_rank = rank_map

    @classmethod
    def from_v1_checkpoint(cls, path: str | Path) -> "PhilosopherV2Tokenizer":
        v1 = PhilosopherTokenizer.load(str(path))
        return cls(mode="philosopher_v1", v1_tokenizer=v1)

    @classmethod
    def from_corpus(
        cls,
        corpus: Iterable[str],
        mode: str = "superbpe_op_atomic",
        vocab_size: int = 1024,
        *,
        stage1_ratio: float = 0.8,
        min_frequency: int = 2,
    ) -> "PhilosopherV2Tokenizer":
        tok = cls(
            mode=mode,
            vocab_size=vocab_size,
            stage1_ratio=stage1_ratio,
            min_frequency=min_frequency,
        )
        tok.train(corpus, vocab_size=vocab_size)
        return tok

    def train(
        self, corpus: Iterable[str], vocab_size: int | None = None
    ) -> "PhilosopherV2Tokenizer":
        texts = [str(t) for t in corpus if t]
        if self.mode == "philosopher_v1":
            v1 = PhilosopherTokenizer(subword_merges=380, superword_merges=150)
            v1.train(texts)
            self._v1_tok = v1
            self._trained = True
            return self

        target_v = self._requested_vocab_size if vocab_size is None else int(vocab_size)
        base_v = 256 + len(SPECIAL_TOKENS)
        if self.mode == "byte":
            self._vocab = _build_base_vocab()
            self._id2tok = _build_id2tok(self._vocab)
            self._tok_s1 = _build_byte_level_tokenizer(self._vocab, use_regex=False)
            self._s1_json = json.loads(self._tok_s1.to_str())
            self._stage2_merges = []
            self._id_pair_rank = {}
            self.atomic_token_ids = {}
            self._trained = True
            return self

        if self.mode == "bpe":
            # Split around special tags so tags remain strictly atomic
            spans = [sp for t in texts for sp in _SPECIAL_RE.split(t) if sp]
            tok_bpe, s1_data = _train_stage1_bpe(
                spans or [" "], vocab_size=target_v, min_frequency=self.min_frequency
            )
            self._tok_s1 = tok_bpe
            self._s1_json = s1_data
            self._vocab = {str(k): int(v) for k, v in s1_data["model"]["vocab"].items()}
            self._id2tok = _build_id2tok(self._vocab)
            self._stage2_merges = []
            self._id_pair_rank = {}
            self.atomic_token_ids = {}
            self._trained = True
            return self

        # mode == "superbpe_op_atomic"
        bpe_budget = max(base_v, target_v - len(MULTI_CHAR_ATOMICS))
        s1_target = max(base_v, min(bpe_budget, int(round(bpe_budget * self.stage1_ratio))))
        span_counts: Counter[str] = Counter()
        s1_spans: list[str] = []
        for t in texts:
            for sp in ATOMIC_RE.split(t):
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
        self._insert_atomic_tokens()
        self._rebuild_stage2_lookup()
        self._trained = True
        return self

    def _apply_stage2_merges(self, ids: list[int]) -> list[int]:
        if len(ids) < 2 or not self._id_pair_rank:
            return ids
        cur = list(ids)
        pair_rank = self._id_pair_rank
        while len(cur) >= 2:
            best_rank: int | None = None
            best_pair: tuple[int, int] | None = None
            best_merged = -1
            for i in range(len(cur) - 1):
                entry = pair_rank.get((cur[i], cur[i + 1]))
                if entry is not None:
                    rank, merged_id = entry
                    if best_rank is None or rank < best_rank:
                        best_rank = rank
                        best_pair = (cur[i], cur[i + 1])
                        best_merged = merged_id
            if best_pair is None:
                break
            a, b = best_pair
            nxt: list[int] = []
            i, n = 0, len(cur)
            while i < n:
                if i + 1 < n and cur[i] == a and cur[i + 1] == b:
                    nxt.append(best_merged)
                    i += 2
                else:
                    nxt.append(cur[i])
                    i += 1
            cur = nxt
        return cur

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

        if self.mode in ("byte", "bpe"):
            ids: list[int] = []
            pos = 0
            for m in _SPECIAL_RE.finditer(text):
                start, end = m.span()
                if start > pos:
                    ids.extend(
                        int(t) for t in self._tok_s1.encode(text[pos:start], add_special_tokens=False).ids
                    )
                ids.append(_SPECIAL_MAP[m.group(0)])
                pos = end
            if pos < len(text):
                ids.extend(
                    int(t) for t in self._tok_s1.encode(text[pos:], add_special_tokens=False).ids
                )
        else:
            # superbpe_op_atomic
            segments: list[tuple[bool, Any]] = []
            gaps: list[str] = []
            pos = 0
            for m in ATOMIC_RE.finditer(text):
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

            ids = []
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

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Returns base token IDs (use `encode_streams` if `is_dual_stream`)."""
        if self.mode == "philosopher_v1":
            assert self._v1_tok is not None
            b_ids, _ = self._v1_tok.encode_span(text, add_bos=add_bos, add_eos=add_eos)
            return b_ids
        return self._encode_single_stream(text, add_bos=add_bos, add_eos=add_eos)

    def encode_streams(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> tuple[list[int], list[int] | None]:
        """Returns `(base_ids, mod_ids)` where `mod_ids` is None for single-stream modes."""
        if self.mode == "philosopher_v1":
            assert self._v1_tok is not None
            return self._v1_tok.encode_span(text, add_bos=add_bos, add_eos=add_eos)
        return self._encode_single_stream(text, add_bos=add_bos, add_eos=add_eos), None

    def decode(
        self,
        ids: Sequence[int],
        mod_ids: Sequence[int] | None = None,
        *,
        skip_special_tokens: bool = True,
    ) -> str:
        if not ids:
            return ""
        if self.mode == "philosopher_v1":
            assert self._v1_tok is not None
            m_ids = list(mod_ids) if mod_ids is not None else [0] * len(ids)
            if skip_special_tokens:
                return self._v1_tok.decode(list(ids), m_ids, show_masks=False)
            # Keep <think>/<ans> tags when skip_special_tokens=False (v1 decode already keeps them)
            return self._v1_tok.decode(list(ids), m_ids, show_masks=False)

        vsize = len(self._id2tok)
        clean_ids: list[int] = []
        skip_set = _SPECIAL_ID_SET if skip_special_tokens else {PAD_TOKEN_ID, BOS_TOKEN_ID, EOS_TOKEN_ID, MASK_TOKEN_ID}
        for raw_id in ids:
            tid = int(raw_id)
            if tid < 0 or tid >= vsize:
                continue
            if tid in skip_set:
                continue
            clean_ids.append(tid)
        if not clean_ids:
            return ""

        parts: list[str] = []
        buf: list[str] = []
        for tid in clean_ids:
            if tid in _SPECIAL_ID_SET:
                if buf:
                    parts.append(self._byte_decoder.decode(buf))
                    buf.clear()
                parts.append(self._id2tok[tid])
            else:
                buf.append(self._id2tok[tid])
        if buf:
            parts.append(self._byte_decoder.decode(buf))
        return "".join(parts)

    def decode_think_and_ans(
        self,
        ids: Sequence[int],
        mod_ids: Sequence[int] | None = None,
        *,
        zone_split: int | None = None,
    ) -> tuple[str, str]:
        """Extracts `(think_text, ans_text)` for both AR and two-zone Diffusion outputs."""
        if zone_split is not None:
            th_ids = list(ids[:zone_split])
            an_ids = list(ids[zone_split:])
            th_m = list(mod_ids[:zone_split]) if mod_ids is not None else None
            an_m = list(mod_ids[zone_split:]) if mod_ids is not None else None
            th_raw = self.decode(th_ids, th_m, skip_special_tokens=False)
            an_raw = self.decode(an_ids, an_m, skip_special_tokens=False)
        else:
            # Trim at first EOS or PAD
            trimmed: list[int] = []
            trimmed_m: list[int] | None = [] if mod_ids is not None else None
            for idx, tid in enumerate(ids):
                t = int(tid)
                if t in (PAD_TOKEN_ID, EOS_TOKEN_ID):
                    break
                trimmed.append(t)
                if trimmed_m is not None and mod_ids is not None:
                    trimmed_m.append(int(mod_ids[idx]))
            full = self.decode(trimmed, trimmed_m, skip_special_tokens=False)
            th_raw, an_raw = full, full

        think_s = th_raw
        if "<think>" in think_s:
            think_s = think_s.split("<think>", 1)[1]
        if "</think>" in think_s:
            think_s = think_s.split("</think>", 1)[0]
        elif "<ans>" in think_s:
            think_s = think_s.split("<ans>", 1)[0]

        ans_s = an_raw
        if "<ans>" in ans_s:
            ans_s = ans_s.split("<ans>", 1)[1]
        if "</ans>" in ans_s:
            ans_s = ans_s.split("</ans>", 1)[0]
        if "\n" in ans_s:
            ans_s = ans_s.split("\n", 1)[0]

        return think_s.strip(), ans_s.strip().replace(" ", "")

    def verify_roundtrip(self, texts: Iterable[str]) -> float:
        """Checks lossless decode(encode(s)) == s for single-stream modes."""
        checked = 0
        passed = 0
        for s in texts:
            checked += 1
            b_ids, m_ids = self.encode_streams(s)
            dec = self.decode(b_ids, m_ids, skip_special_tokens=False)
            if dec == s:
                passed += 1
        return 100.0 * passed / max(1, checked)

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        json_path = out_path if out_path.suffix.lower() == ".json" else out_path / "tokenizer.json"
        json_path.parent.mkdir(parents=True, exist_ok=True)

        if self.mode == "philosopher_v1":
            assert self._v1_tok is not None
            payload: dict[str, Any] = {
                "format_version": _FORMAT_VERSION,
                "mode": self.mode,
                "v1_data": {
                    "subword_merges": self._v1_tok.subword_merges,
                    "superword_merges": self._v1_tok.superword_merges,
                    "stage1_merges": [list(p) for p in self._v1_tok.stage1_merges],
                    "stage2_merges": [list(p) for p in self._v1_tok.stage2_merges],
                    "vocab_list": [
                        self._v1_tok.id_to_base[i] for i in range(len(self._v1_tok.id_to_base))
                    ],
                },
            }
        else:
            payload = {
                "format_version": _FORMAT_VERSION,
                "mode": self.mode,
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
        _assert_privacy_clean(payload)
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
        return json_path

    @classmethod
    def load(cls, path: str | Path) -> "PhilosopherV2Tokenizer":
        in_path = Path(path)
        json_path = in_path / "tokenizer.json" if in_path.is_dir() else in_path
        with open(json_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if payload.get("format_version") != _FORMAT_VERSION:
            raise ValueError(f"Unsupported tokenizer format: {payload.get('format_version')!r}")
        mode = str(payload["mode"])
        if mode == "philosopher_v1":
            d = payload["v1_data"]
            v1 = PhilosopherTokenizer(d["subword_merges"], d["superword_merges"])
            v1.stage1_merges = [tuple(p) for p in d["stage1_merges"]]
            v1.stage2_merges = [tuple(p) for p in d["stage2_merges"]]
            v1.base_to_id = {b: i for i, b in enumerate(d["vocab_list"])}
            v1.id_to_base = {i: b for i, b in enumerate(d["vocab_list"])}
            return cls(mode="philosopher_v1", v1_tokenizer=v1)

        tok = cls(
            mode=mode,
            vocab_size=int(payload.get("requested_vocab_size", payload["vocab_size"])),
            stage1_ratio=float(payload.get("stage1_ratio", 0.8)),
            min_frequency=int(payload.get("min_frequency", 2)),
            max_superword_len=int(payload.get("max_superword_len", 32)),
        )
        tok._s1_json = dict(payload["stage1_tokenizer"])
        tok._tok_s1 = Tokenizer.from_str(json.dumps(tok._s1_json))
        tok._vocab = {str(k): int(v) for k, v in payload["vocab"].items()}
        tok._id2tok = _build_id2tok(tok._vocab)
        tok._stage2_merges = [(str(a), str(b)) for a, b in payload.get("stage2_merges", [])]
        tok.atomic_token_ids = {
            str(k): int(v) for k, v in payload.get("atomic_token_ids", {}).items()
        }
        tok._rebuild_stage2_lookup()
        tok._trained = True
        return tok
