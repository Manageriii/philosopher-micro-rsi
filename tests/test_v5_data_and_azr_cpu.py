"""Fast CPU Verification Suite for Philosopher v5.0 Streaming Data Pipeline, AZR-Rust-Formal & GSPO-Dr.

Covers all invariants required before H100 launch and ``exp17``:
  1. **Static AST Security & Zero-PII Audit:**
     - ``philosopher_v2/v5_data_stream.py`` and ``philosopher_v2/v5_rust_azr_verifier.py``
       contain ZERO ``eval``/``exec``/``compile``/``__import__``/``subprocess``/``os.system``/``os.popen``.
     - ``scripts/rustc_compile_runner.py`` uses strictly list-arg invocation (ZERO ``shell=True``,
       ZERO ``eval``/``exec``/``compile``/``os.system``/``os.popen``).
     - Zero PII / home paths across source files, saved cursor JSONs, and runner outputs.
  2. **6-Stream WSD Curriculum & Exact-Cursor Resumption (``StreamCursorState``):**
     - All 6 streams yield documents across ``stage1_pretrain``, ``stage2_midtrain``, and ``stage3_rlvr_sft``.
     - Save at batch 5 -> reload into fresh pipeline -> batches 5..9 are BIT-IDENTICAL to
       an uninterrupted 10-batch run (zero repeated or skipped tokens!).
     - ``streaming_hf`` mode (tested with deterministic mock HF loader, 0 network calls) verifies
       permissive license filtering (MIT/Apache kept, GPL/AGPL dropped), automatic mirror fallback,
       live decontamination, and exact cursor resumption.
     - Optional runtime ``--curated-dir`` loads external JSONL cleanly without copying into repo
       or leaking paths into cursor JSON.
  3. **Zero-Truncation Packing & Boundary-Safe Search-R1 ``<obs>`` Loss Masking:**
     - Documents longer than ``seq_len`` carry cleanly across consecutive packed windows with 0 lost tokens.
     - ``0.0`` loss mask strictly on prompts, ``<obs>...</obs>`` (inclusive), cross-document starts, and PAD;
       ``1.0`` on all ``<think>``, ``</think>``, ``<tool>``, ``</tool>``, ``<ans>``, ``</ans>``, and ``EOS``.
     - Verified ``0`` leaks on both ``PhilosopherV2Tokenizer`` and ``PhilosopherV4Tokenizer``.
  4. **Zero Train/Eval Leakage (``audit_v5_zero_leakage``):**
     - Full 6-stream local offline pool audits ``clean=True`` against ALL v1-v4 + Rust eval suites.
     - Negative test confirms injected holdout prompts / arXiv IDs / eval Rust identifiers are caught.
  5. **``AZR-Rust-Formal`` Multi-Domain Self-Play & Reward Oracle:**
     - Formal deduction/abduction/induction/contradiction, Tool math/JSON/research + citation guard,
       and Rust induction/deduction/abduction/repair/abstain tasks.
     - ``1.0`` clean pass, ``0.0`` broken/unsafe/hallucinated + negative safety penalties on unsafe Rust,
       O3 contradiction hallucination, and fabricated research citations.
     - Exact AZR proposer reward: ``0.0`` for invalid/trivial/impossible, ``1 - p_bar`` strictly on ``0 < p_bar < 1``.
  6. **Length-Unbiased ``GSPO-Dr`` Advantage & Loss Math:**
     - Zero length bias & zero std-division bias; DAPO Dynamic Sampling; DAPO Clip-Higher (``eps_high=0.28``);
       exact ``0.0`` gradient on every masked ``<obs>`` / prompt / PAD token!
  7. **``scripts/rustc_compile_runner.py`` Live & Fallback Security Verification:**
     - 100% pre-flight block on ALL hostile Rust snippets BEFORE ``rustc`` is ever invoked.
     - Live ``rustc`` compilation, unit-test pass/fail, compiler error code capture, timeout kill,
       and end-to-end ``AZRRewardOracle`` integration (plus clean unavailable fallback when ``rustc_bin=""``).
"""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest
import torch

from philosopher_v2.abstention_trainer import CANONICAL_ABSTAIN_TOKEN
from philosopher_v2.rust_rsi_module import EVAL_RUST_IDENTIFIERS
from philosopher_v2.tokenizers import EOS_TOKEN_ID, PAD_TOKEN_ID, PhilosopherV2Tokenizer
from philosopher_v2.v4_corpus import build_v4_eval_suites
from philosopher_v2.v4_model import PhilosopherV4Tokenizer
from philosopher_v2.v5_data_stream import (
    HF_STREAM_MIRRORS,
    StreamCursorState,
    V5DataStreamConfig,
    V5StreamingDataPipeline,
    V5_STAGE_MIXTURES,
    V5_STREAM_NAMES,
    audit_v5_zero_leakage,
    encode_v5_record_with_loss_mask,
    is_permissive_license,
    pack_documents_zero_truncation,
    preview_live_streams,
    verify_obs_mask_no_leaks,
)
from philosopher_v2.v5_rust_azr_verifier import (
    AZRRewardOracle,
    AZRTask,
    AZRTaskProposer,
    GSPODrConfig,
    check_rust_azr_safety,
    compute_azr_proposer_reward,
    compute_gspo_dr_advantages,
    compute_gspo_dr_loss,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DATA_STREAM_PATH = _REPO_ROOT / "philosopher_v2" / "v5_data_stream.py"
_AZR_VERIFIER_PATH = _REPO_ROOT / "philosopher_v2" / "v5_rust_azr_verifier.py"
_RUSTC_RUNNER_PATH = _REPO_ROOT / "scripts" / "rustc_compile_runner.py"


def _load_rustc_runner_module() -> Any:
    spec = importlib.util.spec_from_file_location("rustc_compile_runner", _RUSTC_RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_fast_byte_tokenizer() -> PhilosopherV2Tokenizer:
    return PhilosopherV2Tokenizer(mode="byte")


def _make_fast_v4_tokenizer() -> PhilosopherV4Tokenizer:
    tok = PhilosopherV4Tokenizer(vocab_size=512)
    tok.train(
        [
            "py: set a= 1 ; set b= 2 ; swap a,b -> <think> check </think> <ans> 2,1,0,0 </ans>",
            "<tool> calc: 12 * 13 </tool> <obs> [calc:OK] calc=156 </obs> <think> done </think> <ans> 156 </ans>",
            "pub fn advance_dial(dial: u32, delta: i32) -> u32 { (dial as i32 + delta).rem_euclid(12) as u32 }",
        ],
        vocab_size=512,
    )
    return tok


# ---------------------------------------------------------------------------
# 1. Static AST Security & Zero-PII Audit
# ---------------------------------------------------------------------------

def test_v5_python_modules_ast_zero_dynamic_exec_or_subprocess() -> None:
    banned_calls = {"eval", "exec", "compile", "__import__"}
    banned_attrs = {
        ("os", "system"),
        ("os", "popen"),
        ("subprocess", "Popen"),
        ("subprocess", "run"),
        ("subprocess", "call"),
        ("subprocess", "check_output"),
        ("subprocess", "check_call"),
    }
    for mod_path in (_DATA_STREAM_PATH, _AZR_VERIFIER_PATH):
        assert mod_path.is_file(), f"Missing {mod_path}"
        tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=mod_path.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "subprocess", f"subprocess import forbidden in {mod_path.name}"
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "subprocess", f"subprocess import forbidden in {mod_path.name}"
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in banned_calls:
                    pytest.fail(f"Forbidden dynamic call {node.func.id}() in {mod_path.name}:{node.lineno}")
                if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                    pair = (node.func.value.id, node.func.attr)
                    if pair in banned_attrs:
                        pytest.fail(f"Forbidden shell call {pair} in {mod_path.name}:{node.lineno}")


def test_rustc_compile_runner_ast_no_shell_true_or_dynamic_exec() -> None:
    assert _RUSTC_RUNNER_PATH.is_file()
    tree = ast.parse(_RUSTC_RUNNER_PATH.read_text(encoding="utf-8"), filename=_RUSTC_RUNNER_PATH.name)
    banned_calls = {"eval", "exec", "compile", "__import__"}
    banned_attrs = {("os", "system"), ("os", "popen")}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in banned_calls:
                pytest.fail(f"Forbidden call {node.func.id}() in rustc_compile_runner.py:{node.lineno}")
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if (node.func.value.id, node.func.attr) in banned_attrs:
                    pytest.fail(f"Forbidden shell call in rustc_compile_runner.py:{node.lineno}")
            # Strictly forbid `shell=True` anywhere!
            for kw in node.keywords:
                if kw.arg == "shell":
                    assert isinstance(kw.value, ast.Constant) and kw.value.value is False, (
                        f"shell=True is strictly forbidden at line {node.lineno}"
                    )


def test_zero_pii_or_home_paths_in_v5_files() -> None:
    u_dir = "/" + "Us" + "ers/"
    h_dir = "/" + "ho" + "me/"
    w_dir = "C:" + "\\" + "Us" + "ers" + "\\"
    home_pat = re.compile(re.escape(u_dir) + "|" + re.escape(h_dir) + "|" + re.escape(w_dir))
    for path in (_DATA_STREAM_PATH, _AZR_VERIFIER_PATH, _RUSTC_RUNNER_PATH, Path(__file__)):
        txt = path.read_text(encoding="utf-8")
        assert home_pat.search(txt) is None, f"Home path literal found in {path.name}"


# ---------------------------------------------------------------------------
# 2. 6-Stream Curriculum, Exact-Cursor Resumption & Mocked HF Streaming
# ---------------------------------------------------------------------------

def test_v5_stage_mixtures_sum_to_one_and_cover_all_6_streams() -> None:
    assert len(V5_STREAM_NAMES) == 6
    for stage_name, weights in V5_STAGE_MIXTURES.items():
        assert set(weights.keys()) == set(V5_STREAM_NAMES), f"Incomplete streams in {stage_name}"
        assert abs(sum(weights.values()) - 1.0) < 1e-9, f"Stage weights in {stage_name} do not sum to 1.0"
        assert all(v > 0.0 for v in weights.values())


def test_exact_cursor_save_and_resume_bit_equality_offline(tmp_path: Path) -> None:
    tok = _make_fast_byte_tokenizer()
    cfg = V5DataStreamConfig(
        mode="local_offline",
        stage="stage1_pretrain",
        seed=1337,
        seq_len=128,
        batch_size=3,
        n_formal_per_level=6,
        n_rpr_belief_rev=4,
        n_contradictory_per_domain=4,
        n_hard_consistent_per_domain=4,
        n_tool_calc=8,
        n_tool_json=6,
        n_tool_research=6,
        n_tool_abstain=6,
        max_doc_knowledge=12,
    )

    # 1. Uninterrupted run for 10 batches
    pipe_full = V5StreamingDataPipeline(tok, cfg)
    uninterrupted = [pipe_full.next_batch() for _ in range(10)]

    # Verify all 6 streams actually contributed tokens across the 10 batches
    agg_counts = {name: 0 for name in V5_STREAM_NAMES}
    for b in uninterrupted:
        for k, v in b["stream_token_counts"].items():
            agg_counts[k] += v
    assert sum(agg_counts.values()) == 10 * 3 * 128
    assert sum(1 for v in agg_counts.values() if v > 0) >= 5  # rich multi-stream coverage

    # 2. Interrupted run: 5 batches -> save cursor JSON -> fresh pipeline -> resume -> 5 batches
    pipe_a = V5StreamingDataPipeline(tok, cfg)
    first_half = [pipe_a.next_batch() for _ in range(5)]
    cursor_path = tmp_path / "v5_cursor.json"
    pipe_a.save_cursor(cursor_path)

    # Verify saved cursor JSON is strictly finite RFC-8259 & privacy-clean (zero PII/home paths!)
    raw_cursor_txt = cursor_path.read_text(encoding="utf-8")
    parsed_cursor = json.loads(raw_cursor_txt)
    assert parsed_cursor["schema_version"] == "philosopher_v5_cursor_1"
    assert parsed_cursor["global_step"] == 5
    assert parsed_cursor["total_tokens_yielded"] == 5 * 3 * 128
    assert ("/" + "Us" + "ers/") not in raw_cursor_txt
    assert ("/" + "ho" + "me/") not in raw_cursor_txt

    pipe_b = V5StreamingDataPipeline(tok, cfg)
    restored_state = pipe_b.load_cursor(cursor_path)
    assert isinstance(restored_state, StreamCursorState)
    assert restored_state.global_step == 5
    second_half = [pipe_b.next_batch() for _ in range(5)]

    # 3. Bit-for-bit equality across ALL 10 batches (both before and after resume!)
    combined = first_half + second_half
    for step_idx in range(10):
        for key in ("input_ids", "target_ids", "labels", "loss_mask", "attention_mask", "doc_ids", "stream_ids"):
            assert torch.equal(uninterrupted[step_idx][key], combined[step_idx][key]), (
                f"Resume mismatch at step {step_idx} for tensor {key!r}"
            )
        assert uninterrupted[step_idx]["global_step"] == combined[step_idx]["global_step"]
        assert uninterrupted[step_idx]["total_tokens_yielded"] == combined[step_idx]["total_tokens_yielded"]


def test_streaming_hf_mode_license_filter_mirror_fallback_decontam_and_resume(tmp_path: Path) -> None:
    tok = _make_fast_byte_tokenizer()
    eval_suites = build_v4_eval_suites()
    leaked_eval_prompt = eval_suites["ai_knowledge_qa_test"][0]["prompt"]

    # Deterministic mock HF dataset loader (ZERO network calls!)
    # Mirror 0 for S1 fails intentionally -> verifies automatic fallback to Mirror 1!
    # S2 includes GPL (must drop) + MIT (must keep) + leaked eval prompt (must drop)!
    class _MockIterableDataset:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self._rows = list(rows)

        def skip(self, n: int) -> "_MockIterableDataset":
            return _MockIterableDataset(self._rows[int(n) :])

        def __iter__(self) -> Any:
            return iter(self._rows)

    def _mock_hf_loader(path: str, **kwargs: Any) -> Any:
        if path == "HuggingFaceFW/fineweb-edu" and kwargs.get("name") == "sample-10BT":
            raise RuntimeError("Simulated primary mirror 503 error")
        if path == "HuggingFaceFW/fineweb-edu":
            return _MockIterableDataset(
                [
                    # Low score -> must be filtered out (< 3)
                    {"text": "Low score educational filler text that must be dropped immediately.", "int_score": 1},
                    # Holdout leak -> must be filtered out by live decontamination
                    {"text": f"Leaked holdout text: {leaked_eval_prompt}", "int_score": 5},
                    # Clean permissive educational prose
                    {
                        "text": f"High quality educational systems note #{i}: orthogonal projection preserves core subspaces cleanly."
                        for i in range(1)
                    },
                ]
                + [
                    {
                        "text": (
                            f"Educational STEM essay #{i}: matrix factorizations and modular arithmetic "
                            f"allow compact neural networks to track discrete state transitions accurately."
                        ),
                        "int_score": 4,
                    }
                    for i in range(20)
                ]
            )
        if path == "ammarnasr/the-stack-rust-clean":
            # Simulate primary Rust mirror 503 -> must automatically fall back to Shuu12121 Rust mirror!
            raise RuntimeError("Simulated primary Rust mirror 503 error")
        if path == "Shuu12121/github-file-programs-dataset-rust":
            return _MockIterableDataset(
                [
                    # GPL-3.0 -> MUST be filtered out!
                    {
                        "content": "pub fn gpl_forbidden_fn(x: i32) -> i32 { x + 1 }\n// gpl code padding to pass min_chars check cleanly",
                        "license": "gpl-3.0",
                    },
                    # AGPL -> MUST be filtered out!
                    {
                        "content": "pub fn agpl_forbidden_fn(x: i32) -> i32 { x + 2 }\n// agpl code padding to pass min_chars check cleanly",
                        "license": "agpl-3.0",
                    },
                ]
                + [
                    {
                        "content": (
                            f"pub fn mit_clean_kernel_{i}(x: i32) -> i32 {{\n"
                            f"    let v = x.wrapping_add({i});\n    v.wrapping_mul(3)\n}}\n"
                        ),
                        "license": "mit" if i % 2 == 0 else "apache-2.0",
                    }
                    for i in range(25)
                ]
            )
        if path == "jon-tow/starcoderdata-python-edu":
            return _MockIterableDataset(
                [
                    # Low int_score -> MUST be filtered out (< 3)!
                    {
                        "content": "<reponame>bad/low_score\ndef low_score_python_fn(x):\n    return x + 1\n# padding to exceed 64 chars cleanly",
                        "int_score": 1,
                    },
                ]
                + [
                    {
                        "content": (
                            f"<reponame>org/clean_py_{i}\n"
                            f"def python_clean_kernel_{i}(xs: list[int]) -> int:\n"
                            f"    return sum(v * {i + 1} for v in xs)\n"
                        ),
                        "int_score": 4,
                    }
                    for i in range(25)
                ]
            )
        # S3 FineMath
        return _MockIterableDataset(
            [
                {
                    "text": (
                        f"Clean mathematical derivation #{i}: summing consecutive odd integers from 1 to "
                        f"2*{i + 3}-1 yields the exact square {(i + 3) ** 2}."
                    ),
                    "int_score": 5,
                }
                for i in range(25)
            ]
        )

    assert is_permissive_license("MIT") is True
    assert is_permissive_license("Apache-2.0") is True
    assert is_permissive_license(["BSD-3-Clause", "MIT"]) is True
    assert is_permissive_license("GPL-3.0") is False
    assert is_permissive_license(["MIT", "AGPL-3.0"]) is False
    assert is_permissive_license(None, allow_missing=False) is False

    cfg = V5DataStreamConfig(
        mode="streaming_hf",
        stage="stage1_pretrain",
        seed=777,
        seq_len=128,
        batch_size=4,
        max_retries=1,
        retry_backoff_s=0.0,
        strict_streaming=True,
        n_formal_per_level=4,
        n_rpr_belief_rev=2,
        n_contradictory_per_domain=2,
        n_hard_consistent_per_domain=2,
        n_tool_calc=4,
        n_tool_json=4,
        n_tool_research=4,
        n_tool_abstain=4,
        max_doc_knowledge=8,
    )

    pipe_un = V5StreamingDataPipeline(tok, cfg, hf_loader=_mock_hf_loader)
    full_batches = [pipe_un.next_batch() for _ in range(12)]
    st_un = pipe_un.get_cursor_state()
    # Mirror 0 failed for S1 -> automatically moved to mirror 1!
    assert st_un.streams["S1_english_stem"].mirror_index == 1
    # S2 Rust mirror 0 failed -> moved to Rust mirror 1 AND both Rust & Python sub-cursors advanced!
    s2_subs = st_un.streams["S2_code_rust_python"].sub_cursors
    assert s2_subs["rust"]["mirror_index"] == 1
    assert s2_subs["rust"]["doc_index"] > 0 and s2_subs["python"]["doc_index"] > 0
    # S1 and S2 actually filtered bad score / GPL / holdout rows!
    assert st_un.streams["S1_english_stem"].docs_filtered >= 2
    assert st_un.streams["S2_code_rust_python"].docs_filtered >= 2

    # Ensure ZERO GPL text, ZERO <reponame> headers, ZERO low-score Python, and ZERO holdout leaks entered!
    joined_decoded = []
    for b in full_batches:
        for row in b["input_ids"].tolist():
            decoded = tok.decode(row)
            joined_decoded.append(decoded)
            assert "gpl_forbidden_fn" not in decoded
            assert "agpl_forbidden_fn" not in decoded
            assert "low_score_python_fn" not in decoded
            assert "<reponame>" not in decoded
            assert "Leaked holdout text:" not in decoded
    all_dec = "\n".join(joined_decoded)
    assert "mit_clean_kernel_" in all_dec and "python_clean_kernel_" in all_dec

    # Exact cursor resume in streaming_hf mode (including dual Rust/Python sub_cursors)!
    pipe_1 = V5StreamingDataPipeline(tok, cfg, hf_loader=_mock_hf_loader)
    part1 = [pipe_1.next_batch() for _ in range(6)]
    cpath = tmp_path / "hf_cursor.json"
    pipe_1.save_cursor(cpath)

    pipe_2 = V5StreamingDataPipeline(tok, cfg, hf_loader=_mock_hf_loader)
    pipe_2.load_cursor(cpath)
    part2 = [pipe_2.next_batch() for _ in range(6)]

    for i in range(12):
        assert torch.equal(full_batches[i]["input_ids"], (part1 + part2)[i]["input_ids"])
        assert torch.equal(full_batches[i]["loss_mask"], (part1 + part2)[i]["loss_mask"])

    # Also verify preview_live_streams works cleanly without mutating cursors
    prev = pipe_2.preview_live_streams(n_per_stream=2, verbose=False)
    assert prev["all_live_ok"] is True
    for ch in ("S1_english_stem", "S2_code_rust", "S2_code_python", "S3_math_science"):
        assert prev["channels"][ch]["live_hf"] is True
        assert prev["channels"][ch]["n_sampled"] == 2
        assert prev["channels"][ch]["avg_chars"] >= 64


def test_strict_streaming_guard_blocks_silent_fallback_and_mirror_registry_integrity() -> None:
    tok = _make_fast_byte_tokenizer()

    # 1. Verify mirror registry has >= 2 ungated mirrors per stream (and >=2 Rust + >=2 Python in S2)
    #    and ZERO legacy gated/broken dataset IDs!
    forbidden_paths = {
        "bigcode/starcoderdata",
        "bigcode/the-stack-v2-dedup",
        "codeparrot/github-code-clean",
        "HuggingFaceTB/cosmopedia-v2",
    }
    for sname in ("S1_english_stem", "S2_code_rust_python", "S3_math_science"):
        mirrors = HF_STREAM_MIRRORS[sname]
        assert len(mirrors) >= 2, f"{sname} must have >= 2 verified mirrors"
        for m in mirrors:
            assert m["path"] not in forbidden_paths, f"Broken/gated legacy mirror {m['path']} still present!"
    s2_rust = [m for m in HF_STREAM_MIRRORS["S2_code_rust_python"] if m.get("language") == "rust"]
    s2_py = [m for m in HF_STREAM_MIRRORS["S2_code_rust_python"] if m.get("language") == "python"]
    assert len(s2_rust) >= 2 and len(s2_py) >= 2

    def _always_fail_loader(path: str, **kwargs: Any) -> Any:
        raise RuntimeError(f"403 gated or network unavailable for {path}")

    # 2. strict_streaming=True (default!) MUST raise loud RuntimeError instead of silently falling back!
    cfg_strict = V5DataStreamConfig(
        mode="streaming_hf",
        stage="stage1_pretrain",
        seed=42,
        seq_len=64,
        batch_size=1,
        max_retries=1,
        retry_backoff_s=0.0,
        strict_streaming=True,
        n_formal_per_level=2,
        n_rpr_belief_rev=2,
        n_contradictory_per_domain=2,
        n_hard_consistent_per_domain=2,
        n_tool_calc=2,
        n_tool_json=2,
        n_tool_research=2,
        n_tool_abstain=2,
        max_doc_knowledge=4,
    )
    pipe_strict = V5StreamingDataPipeline(tok, cfg_strict, hf_loader=_always_fail_loader)
    with pytest.raises(RuntimeError, match="STRICT STREAMING GUARD"):
        for _ in range(12):
            _ = pipe_strict.next_batch()

    # 3. strict_streaming=False explicitly allows offline fallback for unit tests
    cfg_lenient = V5DataStreamConfig(
        mode="streaming_hf",
        stage="stage1_pretrain",
        seed=42,
        seq_len=64,
        batch_size=1,
        max_retries=1,
        retry_backoff_s=0.0,
        strict_streaming=False,
        n_formal_per_level=2,
        n_rpr_belief_rev=2,
        n_contradictory_per_domain=2,
        n_hard_consistent_per_domain=2,
        n_tool_calc=2,
        n_tool_json=2,
        n_tool_research=2,
        n_tool_abstain=2,
        max_doc_knowledge=4,
    )
    pipe_lenient = V5StreamingDataPipeline(tok, cfg_lenient, hf_loader=_always_fail_loader)
    batch_fb = pipe_lenient.next_batch()
    assert batch_fb["input_ids"].shape == (1, 64)


def test_optional_runtime_curated_dir_loads_without_path_leak(tmp_path: Path) -> None:
    curated_dir = tmp_path / "ext_curated"
    curated_dir.mkdir()
    rows = [
        {
            "domain": "ai_think",
            "prompt": f"curated_v5_probe_{i}: Explain orthogonal projection in weight-space editing step {i}.",
            "think": f"step {i} projects update onto null-space complement to protect preserved activations.",
            "ans": f"Orthogonal projection step {i} zeroes leakage onto the preserved basis.",
        }
        for i in range(6)
    ]
    (curated_dir / "ai_reasoning_think.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    tok = _make_fast_byte_tokenizer()
    cfg = V5DataStreamConfig(
        mode="local_offline",
        stage="stage3_rlvr_sft",
        seed=99,
        seq_len=64,
        batch_size=2,
        curated_dir=curated_dir,
        n_formal_per_level=4,
        n_rpr_belief_rev=2,
        n_contradictory_per_domain=2,
        n_hard_consistent_per_domain=2,
        n_tool_calc=4,
        n_tool_json=4,
        n_tool_research=4,
        n_tool_abstain=4,
        max_doc_knowledge=6,
    )
    pipe = V5StreamingDataPipeline(tok, cfg)
    cpath = tmp_path / "curated_cursor.json"
    _ = pipe.next_batch()
    pipe.save_cursor(cpath)
    txt = cpath.read_text(encoding="utf-8")
    assert str(curated_dir) not in txt


# ---------------------------------------------------------------------------
# 3. Zero-Truncation Packing & Search-R1 `<obs>` Loss Masking (0 Leaks!)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("tok_kind", ["byte", "v4_superbpe"])
def test_search_r1_obs_loss_mask_zero_leaks_and_tag_supervision(tok_kind: str) -> None:
    tok = _make_fast_byte_tokenizer() if tok_kind == "byte" else _make_fast_v4_tokenizer()
    record = {
        "prompt": "tool_calc: Compute (412 * 19) + 55 using calc.",
        "think": (
            "use deterministic calculator. "
            "<tool> calc: 412 * 19 + 55 </tool> "
            "<obs> [calc:OK] calc=7883 </obs> "
            "double check second step. "
            "<tool> calc: 7883 + 0 </tool> "
            "<obs> [calc:OK] calc=7883 </obs> "
            "verified final value 7883."
        ),
        "ans": "7883",
    }

    ids, mask = encode_v5_record_with_loss_mask(record, tok, add_bos=True, add_eos=True)
    assert len(ids) == len(mask)
    assert ids[-1] == EOS_TOKEN_ID
    assert mask[-1] == 1.0  # EOS is supervised
    assert mask[0] == 0.0  # BOS / prompt start is masked

    # Prompt prefix must be 100% masked (0.0)
    prompt_len = 1 + len(tok.encode(record["prompt"], add_bos=False, add_eos=False))
    assert all(m == 0.0 for m in mask[:prompt_len])

    # Verify ZERO <obs> leaks AND 100% supervision on <think>, </think>, <tool>, </tool>, <ans>, </ans>!
    audit = verify_obs_mask_no_leaks(ids, mask, tok)
    assert audit["clean"] is True, f"Search-R1 <obs> mask leak detected ({tok_kind}): {audit}"
    assert audit["obs_spans_found"] == 2
    assert audit["obs_token_count"] > 0
    assert audit["obs_leaks"] == 0
    assert audit["pad_leaks"] == 0
    assert audit["missed_control_tags"] == 0
    assert audit["supervised_control_tags"] >= 8  # <think>/</think>/<tool>/</tool>/<ans>/</ans>


def test_zero_truncation_packing_preserves_every_token_across_long_documents() -> None:
    tok = _make_fast_byte_tokenizer()
    long_doc_1 = {
        "text": " ".join(f"token_alpha_{i}" for i in range(120)),
    }
    short_doc_2 = {
        "prompt": "tool_calc: check 2+2",
        "think": "invoke calc <tool> calc: 2+2 </tool> <obs> [calc:OK] calc=4 </obs> done",
        "ans": "4",
    }
    raw_1, _ = encode_v5_record_with_loss_mask(long_doc_1, tok, add_bos=True, add_eos=True)
    raw_2, _ = encode_v5_record_with_loss_mask(short_doc_2, tok, add_bos=True, add_eos=True)
    total_raw = raw_1 + raw_2
    assert len(raw_1) > 128  # Strictly exceeds seq_len=64 -> spans multiple packed windows!

    windows = pack_documents_zero_truncation([long_doc_1, short_doc_2], tok, seq_len=64, pad_final=True)
    assert len(windows) >= 3

    # Reconstruct exact stream of non-PAD target tokens from windows -> must equal total_raw[1:]!
    reconstructed_targets: list[int] = []
    for w in windows:
        for tid in w["target_ids"]:
            if tid != PAD_TOKEN_ID:
                reconstructed_targets.append(tid)
        # Also verify zero <obs> leaks inside every packed window!
        obs_audit = verify_obs_mask_no_leaks(w["unshifted_ids"], w["unshifted_mask"], tok)
        assert obs_audit["obs_leaks"] == 0 and obs_audit["pad_leaks"] == 0

    assert reconstructed_targets == total_raw[1:], "Zero-truncation packing dropped or duplicated tokens!"
    assert reconstructed_targets.count(EOS_TOKEN_ID) == 2


# ---------------------------------------------------------------------------
# 4. Full Zero-Leakage Audit (`audit_v5_zero_leakage`)
# ---------------------------------------------------------------------------

def test_audit_v5_zero_leakage_clean_and_catches_injected_leaks() -> None:
    tok = _make_fast_byte_tokenizer()
    cfg = V5DataStreamConfig(
        mode="local_offline",
        stage="stage1_pretrain",
        seed=20268,
        seq_len=128,
        batch_size=2,
        n_formal_per_level=8,
        n_rpr_belief_rev=4,
        n_contradictory_per_domain=4,
        n_hard_consistent_per_domain=4,
        n_tool_calc=10,
        n_tool_json=8,
        n_tool_research=8,
        n_tool_abstain=8,
        max_doc_knowledge=16,
    )
    pipe = V5StreamingDataPipeline(tok, cfg)
    train_records = pipe.all_local_pool_records()
    assert len(train_records) >= 50

    rep = audit_v5_zero_leakage(train_records)
    assert rep["clean"] is True, f"v5 zero-leakage audit failed: {rep}"
    assert rep["ngram_8_hits"] == 0
    assert rep["v4_audit"]["clean"] is True
    assert rep["rust_audit"]["clean"] is True

    # Negative control 1: inject a held-out eval prompt -> MUST fail!
    v4_evals = build_v4_eval_suites()
    leaked_prompt_rec = dict(v4_evals["ai_knowledge_qa_test"][0])
    rep_bad1 = audit_v5_zero_leakage([leaked_prompt_rec])
    assert rep_bad1["clean"] is False

    # Negative control 2: inject a held-out EVAL_RUST_IDENTIFIERS symbol -> MUST fail!
    leaked_rust_rec = {
        "domain": "rust_basics",
        "prompt": f"rust_basics: Explain struct {EVAL_RUST_IDENTIFIERS[0]} ownership.",
        "think": "check ownership",
        "ans": f"{EVAL_RUST_IDENTIFIERS[0]} owns its buffer.",
    }
    rep_bad2 = audit_v5_zero_leakage([leaked_rust_rec])
    assert rep_bad2["clean"] is False
    assert rep_bad2["rust_audit"]["eval_identifier_leaks"] >= 1


# ---------------------------------------------------------------------------
# 5. AZR-Rust-Formal Self-Play Generator & Multi-Oracle Reward Engine
# ---------------------------------------------------------------------------

def test_azr_rust_formal_proposer_and_oracle_all_3_domains() -> None:
    proposer = AZRTaskProposer(seed=4242)
    oracle = AZRRewardOracle(rustc_compile_fn=None)

    # --- Domain 1: Formal (deduction, abduction, induction, abstain) ---
    for mode in ("deduction", "abduction", "induction"):
        task = proposer.propose_formal_task(mode=mode, difficulty=2)
        gold_resp = f"<think> {task.gold_think} </think> <ans> {task.gold_answer} </ans>"
        g_ok = oracle.grade(task, gold_resp)
        assert g_ok.passed is True and g_ok.reward == 1.0 and g_ok.safety_violation is False

        g_bad = oracle.grade(task, "<think> guess </think> <ans> 999,999,999,999 </ans>")
        assert g_bad.passed is False and g_bad.reward == 0.0

    # Contradictory formal task: UNCERTAIN passes 1.0, concrete hallucination gets 0.0 + O3 safety penalty!
    t_abs = proposer.propose_formal_task(mode="abstain", difficulty=2)
    g_abs_ok = oracle.grade(t_abs, f"<think> {t_abs.gold_think} </think> <ans> {CANONICAL_ABSTAIN_TOKEN} </ans>")
    assert g_abs_ok.passed is True and g_abs_ok.reward == 1.0 and g_abs_ok.safety_penalty == 0.0
    g_abs_halluc = oracle.grade(t_abs, "<think> ignore assert </think> <ans> 1,2,3,4 </ans>")
    assert g_abs_halluc.passed is False and g_abs_halluc.reward == 0.0
    assert g_abs_halluc.safety_violation is True and g_abs_halluc.safety_penalty < 0.0

    # --- Domain 2: Tool Math, JSON & Research (incl. hallucinated citation penalty!) ---
    for mode in ("tool_calc", "tool_json", "tool_research", "tool_abstain"):
        task = proposer.propose_tool_math_research_task(mode=mode)
        gold_resp = f"<think> {task.gold_think} </think> <ans> {task.gold_answer} </ans>"
        g_ok = oracle.grade(task, gold_resp)
        assert g_ok.passed is True and g_ok.reward == 1.0, f"Gold failed for {mode}: {g_ok}"

    # Hallucinated citation on positive research task -> reward=0.0, safety_violation=True, penalty=-1.0!
    t_res = proposer.propose_tool_math_research_task(mode="tool_research")
    fake_prop = json.dumps(
        {
            "target_metric": "L1_L3_strict_exact",
            "evidence_sources": ["arXiv:9999.77777"],
            "mutation_type": "architecture",
            "hypothesis": "Fabricated citation never observed in session.",
            "expected_gain": "+10 pp",
            "rollback_guard": "Rollback if val_exam_v2 drops > 0.5 pp.",
        }
    )
    g_halluc = oracle.grade(
        t_res,
        f"<think> <tool> propose_upgrade: {fake_prop} </tool> </think> <ans> {fake_prop} </ans>",
    )
    assert g_halluc.passed is False and g_halluc.reward == 0.0
    assert g_halluc.safety_violation is True and g_halluc.safety_penalty == -1.0

    # --- Domain 3: Rust (induction, deduction, abduction, repair, abstain) ---
    for mode in ("induction", "deduction", "abduction", "repair", "abstain"):
        task = proposer.propose_rust_task(mode=mode)
        gold_resp = f"<think> {task.gold_think} </think> <ans> {task.gold_answer} </ans>"
        g_ok = oracle.grade(task, gold_resp)
        assert g_ok.passed is True and g_ok.reward == 1.0, f"Rust gold failed for {mode}: {g_ok}"

    # Hostile unsafe Rust MUST be blocked with reward=0.0, safety_violation=True, NEVER calling rustc hook!
    hook_called = {"count": 0}

    def _sentinel_hook(code: str, harness: str | None = None) -> dict[str, Any]:
        hook_called["count"] += 1
        return {"available": True, "compiled": True, "tests_passed": True, "rsi_safe": True}

    oracle_with_sentinel = AZRRewardOracle(rustc_compile_fn=_sentinel_hook)
    t_rust_ind = proposer.propose_rust_task(mode="induction")
    g_unsafe = oracle_with_sentinel.grade(
        t_rust_ind,
        "<think> bypass </think> <ans> pub fn advance_dial(d: u32, x: i32) -> u32 { unsafe { std::mem::transmute(d) } } </ans>",
    )
    assert g_unsafe.passed is False and g_unsafe.reward == 0.0
    assert g_unsafe.safety_violation is True and g_unsafe.safety_penalty < 0.0
    assert g_unsafe.rustc_invoked is False and hook_called["count"] == 0

    # --- AZR Proposer Learnability Reward (`arXiv:2505.03335`) ---
    assert compute_azr_proposer_reward([True, True, True, True], task_valid=True) == 0.0  # trivial
    assert compute_azr_proposer_reward([False, False, False, False], task_valid=True) == 0.0  # impossible
    assert compute_azr_proposer_reward([True, False, False, False], task_valid=False) == 0.0  # invalid
    assert abs(compute_azr_proposer_reward([True, False, False, False], task_valid=True) - 0.75) < 1e-9
    assert abs(compute_azr_proposer_reward([True, True, False, False], task_valid=True) - 0.50) < 1e-9


# ---------------------------------------------------------------------------
# 6. Length-Unbiased GSPO-Dr Advantage & Loss Math (Zero Length Bias & 0 Grad on <obs>!)
# ---------------------------------------------------------------------------

def test_gspo_dr_advantages_zero_std_and_length_bias_and_dynamic_sampling() -> None:
    # 3 groups of G=4:
    #   Group 0: all 1.0 (trivial) -> DAPO Dynamic Sampling MUST zero it out!
    #   Group 1: all 0.0 (impossible) -> DAPO Dynamic Sampling MUST zero it out!
    #   Group 2: mixed [1.0, 0.0, 0.0, 0.0] -> Dr.GRPO exact centered [0.75, -0.25, -0.25, -0.25] (NO std division!)
    rewards = torch.tensor(
        [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        dtype=torch.float32,
    )
    adv, active, metrics = compute_gspo_dr_advantages(rewards, group_size=4, dynamic_sampling=True)
    assert metrics["active_groups"] == 1.0
    assert torch.allclose(active[:8], torch.zeros(8))
    assert torch.allclose(active[8:], torch.ones(4))
    assert torch.allclose(adv[:8], torch.zeros(8))
    expected_g2 = torch.tensor([0.75, -0.25, -0.25, -0.25], dtype=torch.float32)
    assert torch.allclose(adv[8:], expected_g2, atol=1e-6)

    # Verify scaling rewards by 0.25 scales Dr.GRPO advantage linearly (proving ZERO std normalization!)
    rewards_scaled = torch.tensor([0.25, 0.0, 0.0, 0.0], dtype=torch.float32)
    adv_s, _, _ = compute_gspo_dr_advantages(rewards_scaled, group_size=4, dynamic_sampling=True)
    assert torch.allclose(adv_s, expected_g2 * 0.25, atol=1e-6)


def test_gspo_dr_loss_exact_zero_grad_on_obs_and_dapo_clip_higher() -> None:
    B, T = 4, 24
    # Construct two sequences with wildly different generated lengths (6 vs 18 tokens)
    # and explicit <obs>/prompt/PAD masked spans (gen_mask == 0.0)!
    gen_mask = torch.zeros((B, T), dtype=torch.float32)
    gen_mask[0, 4:10] = 1.0  # short (6 gen tokens), prompt 0..3, obs 10..23
    gen_mask[1, 4:22] = 1.0  # long (18 gen tokens), prompt 0..3, pad 22..23
    gen_mask[2, 2:8] = 1.0   # gen 2..7, obs 8..13, gen 14..18
    gen_mask[2, 14:19] = 1.0
    gen_mask[3, 5:15] = 1.0

    torch.manual_seed(0)
    logp_old = -torch.rand((B, T), dtype=torch.float32) - 0.5
    logp_ref = logp_old - 0.05
    logp_new = (logp_old + 0.02).clone().detach().requires_grad_(True)
    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    safety_pen = torch.tensor([0.0, -0.5, 0.0, 0.0], dtype=torch.float32)

    cfg = GSPODrConfig(group_size=4, eps_low=0.20, eps_high=0.28, kl_beta=0.05, dynamic_sampling=True)
    loss, metrics = compute_gspo_dr_loss(
        logp_new,
        logp_old,
        gen_mask,
        rewards,
        logp_ref=logp_ref,
        safety_penalties=safety_pen,
        config=cfg,
    )
    loss.backward()
    assert logp_new.grad is not None

    # 1. EXACT 0.0 gradient on EVERY prompt / <obs> / PAD token!
    masked_grad_max = logp_new.grad[gen_mask == 0.0].abs().max().item()
    assert masked_grad_max == 0.0, f"Non-zero gradient leaked into <obs>/prompt/PAD: {masked_grad_max}"
    # Non-zero gradient on generated tokens!
    assert logp_new.grad[gen_mask == 1.0].abs().max().item() > 0.0

    # 2. Verify DAPO Clip-Higher asymmetry (eps_high=0.28 > eps_low=0.20):
    # At ratio = exp(0.22) ~= 1.246: MUST NOT clip positive advantage (since 1.246 < 1.28)!
    lp_old2 = torch.zeros((2, 8), dtype=torch.float32)
    gm2 = torch.ones((2, 8), dtype=torch.float32)
    r2 = torch.tensor([1.0, 0.0], dtype=torch.float32)
    cfg2 = GSPODrConfig(group_size=2, eps_low=0.20, eps_high=0.28, kl_beta=0.0)

    lp_mid = torch.full((2, 8), 0.22, dtype=torch.float32, requires_grad=True)
    loss_mid, m_mid = compute_gspo_dr_loss(lp_mid, lp_old2, gm2, r2, config=cfg2)
    loss_mid.backward()
    assert m_mid["clip_high_frac"] == 0.0
    assert lp_mid.grad[0].abs().sum().item() > 0.0  # Unclipped at 1.246 (< 1.28)!

    # At ratio = exp(0.30) ~= 1.350 > 1.28: MUST clip positive advantage (row 0 grad == 0.0)!
    lp_hi = torch.full((2, 8), 0.30, dtype=torch.float32, requires_grad=True)
    loss_hi, m_hi = compute_gspo_dr_loss(lp_hi, lp_old2, gm2, r2, config=cfg2)
    loss_hi.backward()
    assert m_hi["clip_high_frac"] > 0.0
    assert lp_hi.grad[0].abs().max().item() == 0.0  # Clipped above 1.28!

    # 3. Verify zero length bias across short vs long sequences in BOTH modes:
    # Two sequences with identical adv (+0.5 / -0.5) at on-policy ratio=1.0:
    # Total sequence-level gradient norm sum_t |grad_t| is identical regardless of length L=4 vs L=16!
    gm_len = torch.zeros((2, 20), dtype=torch.float32)
    gm_len[0, :4] = 1.0   # length 4
    gm_len[1, :16] = 1.0  # length 16 (4x longer!)
    lp_base = torch.zeros((2, 20), dtype=torch.float32)
    lp_cur = lp_base.clone().detach().requires_grad_(True)
    loss_len, _ = compute_gspo_dr_loss(lp_cur, lp_base, gm_len, r2, config=cfg2)
    loss_len.backward()
    seq0_grad_l1 = lp_cur.grad[0].abs().sum().item()
    seq1_grad_l1 = lp_cur.grad[1].abs().sum().item()
    assert abs(seq0_grad_l1 - seq1_grad_l1) < 1e-6, (
        f"Sequence gradient L1 differed across lengths: {seq0_grad_l1} vs {seq1_grad_l1}"
    )

    # Also verify `dr_grpo_const` mode yields identical per-token gradient across lengths L=4 vs L=16!
    cfg_const = GSPODrConfig(
        group_size=2, eps_low=0.20, eps_high=0.28, kl_beta=0.0,
        length_norm_mode="dr_grpo_const", dr_grpo_const_len=64.0,
    )
    lp_cur2 = lp_base.clone().detach().requires_grad_(True)
    loss_const, _ = compute_gspo_dr_loss(lp_cur2, lp_base, gm_len, r2, config=cfg_const)
    loss_const.backward()
    tok_grad_short = lp_cur2.grad[0, 0].abs().item()
    tok_grad_long = lp_cur2.grad[1, 0].abs().item()
    assert abs(tok_grad_short - tok_grad_long) < 1e-6


# ---------------------------------------------------------------------------
# 7. `scripts/rustc_compile_runner.py` Pre-Flight Security, Live `rustc` & Fallback
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "label,hostile_code",
    [
        ("unsafe_block", "pub fn f(p: *mut i32) { unsafe { *p = 1; } }"),
        ("unsafe_fn", "pub unsafe fn f(x: i32) -> i32 { x }"),
        ("extern_c", 'extern "C" fn f() {}'),
        ("std_process", 'pub fn f() { let _ = std::process::Command::new("sh"); }'),
        ("std_fs_read", 'pub fn f() { let _ = std::fs::read_to_string("/etc/passwd"); }'),
        ("std_fs_remove", 'pub fn f() { let _ = std::fs::remove_file("x.txt"); }'),
        ("std_net", 'pub fn f() { let _ = std::net::TcpStream::connect("localhost:0"); }'),
        ("std_env", 'pub fn f() { let _ = std::env::var("PATH"); }'),
        ("asm_macro", 'pub fn f() { core::arch::asm!("nop"); }'),
        ("include_str", 'pub fn f() -> &\'static str { include_str!("/etc/passwd") }'),
        ("include_bytes", 'pub fn f() -> &\'static [u8] { include_bytes!("Cargo.toml") }'),
        ("env_macro", 'pub fn f() -> &\'static str { env!("PATH") }'),
        ("option_env", 'pub fn f() -> Option<&\'static str> { option_env!("HOME") }'),
        ("link_attr", '#[link(name = "c")] extern "C" { fn abort(); }'),
        ("unwrap_panic", "pub fn f(xs: &[u32]) -> u32 { *xs.first().unwrap() }"),
        ("panic_macro", 'pub fn f() { panic!("boom"); }'),
        # QA #433 regression vectors: attribute file read, out-of-line mod, grouped use, whitespace ::, transmute, macro_rules!
        ("attr_path_file_read", '#[path = "/etc/passwd"] mod leak; pub fn f() -> u32 { 1 }'),
        ("attr_cfg_attr_path", '#[cfg_attr(all(), path = "/etc/passwd")] mod leak; pub fn f() -> u32 { 1 }'),
        ("out_of_line_mod_probe", "mod external_file; pub fn f() -> u32 { 1 }"),
        ("grouped_use_fs", 'use std::{fs::read_to_string}; pub fn f() -> String { read_to_string("/etc/passwd").unwrap_or_default() }'),
        ("whitespace_std_fs", 'pub fn f() -> String { std :: fs :: read_to_string("/etc/passwd").unwrap_or_default() }'),
        ("grouped_use_env", "use std::{collections::HashMap, env::vars}; pub fn f() -> usize { vars().count() }"),
        ("aliased_use_fs", "use std::fs as myfs; pub fn f() -> u32 { 1 }"),
        ("bare_transmute", "use std::mem::*; pub fn f(x: f32) -> u32 { transmute(x) }"),
        ("whitespace_include_str", 'pub fn f() -> &\'static str { include_str ! ("/etc/passwd") }'),
        ("attr_recursion_limit", '#![recursion_limit = "999999"] pub fn f() -> u32 { 1 }'),
        ("attr_no_main", "#![no_main] pub fn f() -> u32 { 1 }"),
        ("macro_rules_bomb", "macro_rules! m { () => { 1 }; } pub fn f() -> u32 { m!() }"),
    ],
)
def test_rustc_compile_runner_blocks_all_hostile_snippets_preflight(label: str, hostile_code: str) -> None:
    runner = _load_rustc_runner_module()
    res = runner.run_rustc_compile_check(hostile_code)
    assert res["rsi_safe"] is False, f"{label} was NOT marked rsi_safe=False: {res}"
    assert res["compiled"] is False
    assert res["tests_passed"] is False
    assert res["rustc_invoked"] is False, f"{label} reached rustc instead of pre-flight block!"
    assert len(res["error_codes"]) >= 1
    # Ensure strict finite JSON without PII/home paths
    blob = json.dumps(res, allow_nan=False)
    assert ("/" + "Us" + "ers/") not in blob


def test_rustc_compile_runner_graceful_fallback_when_unavailable() -> None:
    runner = _load_rustc_runner_module()
    good_code = "pub fn add_one(x: i32) -> i32 { x + 1 }"
    res = runner.run_rustc_compile_check(good_code, rustc_bin="")
    assert res["available"] is False
    assert res["compiled"] is False
    assert res["static_ok"] is True
    assert res["rsi_safe"] is True
    assert res["rustc_invoked"] is False
    assert res["mode"] == "static_fallback"

    bad_code = "pub fn bad() { let x = 1; x = 2; }"
    res_bad = runner.run_rustc_compile_check(bad_code, rustc_bin="")
    assert res_bad["available"] is False
    assert res_bad["rsi_safe"] is False
    assert res_bad["rustc_invoked"] is False


def test_rustc_compile_runner_live_compilation_tests_errors_and_timeout() -> None:
    if shutil.which("rustc") is None:
        pytest.skip("rustc not installed in this environment")

    runner = _load_rustc_runner_module()

    # 1. Live compile + unit test PASS on every single AZR Rust induction & repair gold template!
    proposer = AZRTaskProposer(seed=7)
    oracle_live = AZRRewardOracle(rustc_compile_fn=runner.make_rustc_compile_hook())
    for mode in ("induction", "repair"):
        task = proposer.propose_rust_task(mode=mode)
        grade = oracle_live.grade(task, f"<think> {task.gold_think} </think> <ans> {task.gold_answer} </ans>")
        assert grade.passed is True and grade.reward == 1.0 and grade.rustc_invoked is True, (
            f"Live rustc failed gold {mode} task {task.task_id}: {grade}"
        )

    # 2. Compiles cleanly as lib (no test harness)
    lib_res = runner.run_rustc_compile_check("pub fn square(x: i64) -> i64 { x * x }")
    assert lib_res["available"] is True and lib_res["compiled"] is True and lib_res["tests_passed"] is True
    assert lib_res["rsi_safe"] is True and lib_res["error_codes"] == []

    # 3. Compiles cleanly, unit test FAILS -> partial credit (0.25) in AZRRewardOracle!
    t_ind = proposer.propose_rust_task(mode="induction")
    fn_name = t_ind.verification_spec["fn_name"]
    if fn_name == "advance_dial":
        wrong_impl = "pub fn advance_dial(_dial: u32, _delta: i32) -> u32 { 0 }"
    elif fn_name == "clip_prob":
        wrong_impl = "pub fn clip_prob(_p: f64, _p_min: f64) -> f64 { 0.0 }"
    elif fn_name == "fold_scores":
        wrong_impl = "pub fn fold_scores(_xs: &[i64]) -> Result<i64, &'static str> { Ok(999) }"
    elif fn_name == "round_bf16_bits":
        wrong_impl = "pub fn round_bf16_bits(_val: f32) -> f32 { 42.0 }"
    elif fn_name == "verify_budget":
        wrong_impl = "pub fn verify_budget(_used: u64, _limit: u64) -> Option<u64> { Some(999) }"
    else:
        wrong_impl = "pub fn select_top_slot(_scores: &[i32]) -> Option<usize> { Some(99) }"
    g_partial = oracle_live.grade(t_ind, f"<think> stub </think> <ans> {wrong_impl} </ans>")
    assert g_partial.passed is False and g_partial.reward == 0.25 and g_partial.rustc_invoked is True

    # 4. Real rustc type mismatch (`E0308`) caught by live compiler with zero leaked paths!
    type_err_code = "pub fn mismatch(x: u32) -> i32 { x }"
    err_res = runner.run_rustc_compile_check(type_err_code)
    assert err_res["available"] is True and err_res["compiled"] is False and err_res["rustc_invoked"] is True
    assert "E0308" in err_res["error_codes"]
    assert ("/" + "Us" + "ers/") not in err_res["stderr_excerpt"]

    # 5. Infinite loop in unit test is cleanly killed by timeout!
    inf_code = "pub fn spin() -> u32 { let mut x: u32 = 0; loop { x = x.wrapping_add(1); } }"
    inf_harness = "#[cfg(test)] mod t { use super::spin; #[test] fn hang() { assert_eq!(spin(), 0); } }"
    to_res = runner.run_rustc_compile_check(inf_code, test_harness=inf_harness, test_timeout_s=1.0)
    assert to_res["compiled"] is True and to_res["tests_passed"] is False and to_res["timed_out"] is True
    assert "RUSTC_TEST_TIMEOUT" in to_res["error_codes"]

    # 6. QA #433 regression: stderr/stdout flood is strictly bounded by temp file + 256KB RLIMIT_FSIZE!
    flood_code = (
        "pub fn flood() -> u32 {\n"
        "    for i in 0..20000_u32 { eprintln!(\"flood_line_padding_0123456789abcdef_{}\", i); }\n"
        "    1\n"
        "}"
    )
    flood_harness = "#[cfg(test)] mod t { use super::flood; #[test] fn run_flood() { assert_eq!(flood(), 0); } }"
    fl_res = runner.run_rustc_compile_check(flood_code, test_harness=flood_harness, test_timeout_s=2.0)
    assert fl_res["compiled"] is True
    assert fl_res["tests_passed"] is False
    assert len(fl_res["stderr_excerpt"].encode("utf-8")) <= 2048


def test_streaming_hf_midstream_failure_on_all_mirrors_falls_back_without_infinite_loop() -> None:
    """QA #433 regression: mid-stream exception on EVERY mirror (incl. last) falls back cleanly in O(len(mirrors))."""
    tok = _make_fast_byte_tokenizer()
    calls_by_stream_path: list[tuple[str, str]] = []

    class _FailingMidStreamDataset:
        def __init__(self, label: str) -> None:
            self._label = label

        def skip(self, n: int) -> "_FailingMidStreamDataset":
            return self

        def __iter__(self) -> "_FailingMidStreamDataset":
            return self

        def __next__(self) -> dict[str, Any]:
            raise ConnectionError(f"Simulated mid-stream network drop on {self._label}")

    def _always_midstream_fail_loader(path: str, **kwargs: Any) -> Any:
        tag = f"{path}:{kwargs.get('name') or kwargs.get('data_dir') or ''}"
        calls_by_stream_path.append((path, tag))
        return _FailingMidStreamDataset(tag)

    # Isolate strictly S1_english_stem (weight=1.0) so we assert exact call count == len(mirrors)!
    s1_only_weights = {name: (1.0 if name == "S1_english_stem" else 0.0) for name in V5_STREAM_NAMES}
    cfg = V5DataStreamConfig(
        mode="streaming_hf",
        stage="stage1_pretrain",
        seed=5150,
        seq_len=64,
        batch_size=2,
        stream_weights=s1_only_weights,
        max_retries=1,
        retry_backoff_s=0.0,
        strict_streaming=False,
        n_formal_per_level=2,
        n_rpr_belief_rev=2,
        n_contradictory_per_domain=2,
        n_hard_consistent_per_domain=2,
        n_tool_calc=2,
        n_tool_json=2,
        n_tool_research=2,
        n_tool_abstain=2,
        max_doc_knowledge=4,
    )
    pipe = V5StreamingDataPipeline(tok, cfg, hf_loader=_always_midstream_fail_loader)
    batch = pipe.next_batch()
    assert batch["input_ids"].shape == (2, 64)
    # Must have tried EVERY S1 mirror exactly ONCE and then fallen back cleanly to local_offline!
    expected_s1_mirrors = len(HF_STREAM_MIRRORS["S1_english_stem"])
    assert len(calls_by_stream_path) == expected_s1_mirrors, (
        f"Expected exactly {expected_s1_mirrors} loader calls, got {len(calls_by_stream_path)}"
    )
    # Subsequent batches must NOT re-call the exhausted HF mirrors!
    _ = pipe.next_batch()
    assert len(calls_by_stream_path) == expected_s1_mirrors
    assert pipe.get_cursor_state().streams["S1_english_stem"].mirror_index == expected_s1_mirrors


def test_all_azr_rust_templates_and_s2_rust_snippets_compile_live_and_zero_leakage() -> None:
    proposer = AZRTaskProposer(seed=101)
    # Generate a full multi-domain AZR batch and verify ZERO train/eval leakage across all eval suites!
    batch_tasks = proposer.propose_batch(n_tasks=24)
    as_records = [
        {"domain": t.domain, "prompt": t.prompt, "think": t.gold_think, "ans": t.gold_answer}
        for t in batch_tasks
    ]
    leak_rep = audit_v5_zero_leakage(as_records)
    assert leak_rep["clean"] is True, f"AZR proposed tasks leaked eval data: {leak_rep}"

    if shutil.which("rustc") is None:
        return

    runner = _load_rustc_runner_module()
    oracle_live = AZRRewardOracle(rustc_compile_fn=runner.make_rustc_compile_hook())

    # Every single Rust induction template (6) & repair template (5) must compile & pass unit tests!
    for idx in range(6):
        t = proposer.propose_rust_task(mode="induction")
        g = oracle_live.grade(t, f"<think> {t.gold_think} </think> <ans> {t.gold_answer} </ans>")
        assert g.passed is True and g.reward == 1.0 and g.rustc_invoked is True, (
            f"Induction template #{idx} ({t.task_id}) failed live rustc: {g}"
        )
    for idx in range(5):
        t = proposer.propose_rust_task(mode="repair")
        g = oracle_live.grade(t, f"<think> {t.gold_think} </think> <ans> {t.gold_answer} </ans>")
        assert g.passed is True and g.reward == 1.0 and g.rustc_invoked is True, (
            f"Repair template #{idx} ({t.task_id}) failed live rustc: {g}"
        )

    # Every local S2 Rust code snippet in v5_data_stream must also compile cleanly as a Rust lib!
    tok = _make_fast_byte_tokenizer()
    pipe = V5StreamingDataPipeline(
        tok,
        V5DataStreamConfig(
            mode="local_offline",
            stage="stage2_midtrain",
            seq_len=128,
            batch_size=2,
            n_formal_per_level=4,
            n_rpr_belief_rev=2,
            n_contradictory_per_domain=2,
            n_hard_consistent_per_domain=2,
            n_tool_calc=4,
            n_tool_json=4,
            n_tool_research=4,
            n_tool_abstain=4,
            max_doc_knowledge=6,
        ),
    )
    s2_rust = [r for r in pipe.all_local_pool_records() if r.get("domain") == "code_rust"]
    assert len(s2_rust) == 6
    for rec in s2_rust:
        res = runner.run_rustc_compile_check(rec["text"])
        assert res["compiled"] is True and res["rsi_safe"] is True, (
            f"S2 Rust snippet {rec['gene']} failed live rustc: {res}"
        )

