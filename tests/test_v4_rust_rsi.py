"""Fast CPU Verification Suite for Rust Fundamentals, Rust-for-RSI Curriculum & Static Rust Checker.

Covers:
  1. Static AST security & zero-PII audit of ``philosopher_v2/rust_rsi_module.py``
     (zero ``eval``/``exec``/``compile``/``__import__``/``subprocess``/shell/home paths).
  2. Exhaustive pure-Python static Rust verifier checks (``check_rust_snippet``,
     ``format_rust_check_obs``, ``run_rust_check_tool``, ``attach_rust_rsi_tools``):
     - Clean idiomatic RSI-safe Rust PASS (mutability, shadowing, Copy scalars, lifetimes,
       raw strings/comments ignoring keywords inside literals, NLL borrows, Result/?,
       unwrap_or*, exhaustive match, #[test]).
     - Every mandatory error class FAILs cleanly: ``SAFETY_UNSAFE_BLOCK``,
       ``SAFETY_IO_OR_PROC``, ``SAFETY_PANIC_UNWRAP``, ``BORROW_IMMUT_ASSIGN``,
       ``BORROW_MOVE_AFTER_USE``, ``BORROW_DUAL_MUT_REF``, ``MATCH_MISSING_WILDCARD_OR_NONE``,
       plus delimiter/string/comment/syntax errors.
  3. Training corpus integrity, zero tag imbalance across 100% of records, and Search-R1
     ``<obs>...</obs>`` loss masking compatibility.
  4. Held-out 42-item eval suite (``rust_basics``, ``rust_for_rsi``, ``rust_tool_repair``),
     100% gold pass vs negative/unsafe rejection in ``score_rust_rsi_prediction``, and
     strict zero train/eval leakage (including cross-audit against ``v4_corpus`` eval suites).
  5. Continual-learning session ``S5_rust_for_rsi`` with 100% clean train admission and
     100% poison rejection via ``check_rust_rsi_gate``.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from philosopher_v2.abstention_trainer import CANONICAL_ABSTAIN_TOKEN
from philosopher_v2.rust_rsi_module import (
    EVAL_RUST_IDENTIFIERS,
    RUST_ERROR_CODES,
    TRAIN_RUST_IDENTIFIERS,
    attach_rust_rsi_tools,
    audit_rust_rsi_zero_leakage,
    build_rust_rsi_continual_session,
    build_rust_rsi_eval_suite,
    build_rust_rsi_training_corpus,
    check_rust_rsi_gate,
    check_rust_snippet,
    format_rust_check_obs,
    run_rust_check_tool,
    score_rust_rsi_prediction,
)
from philosopher_v2.tokenizers import PhilosopherV2Tokenizer
from philosopher_v2.tool_sandbox import (
    ToolSandbox,
    parse_tool_calls,
    run_tool_augmented_generation,
)
from philosopher_v2.v4_corpus import (
    audit_v4_zero_leakage,
    build_v4_eval_suites,
    compute_obs_token_loss_mask,
    encode_v4_response_with_obs_mask,
    format_v4_response_text,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_RUST_MODULE_PATH = _REPO_ROOT / "philosopher_v2" / "rust_rsi_module.py"


# ---------------------------------------------------------------------------
# 1. Static AST Security & Pure-Python Hygiene Audit
# ---------------------------------------------------------------------------

def test_rust_rsi_module_ast_zero_dynamic_exec_or_subprocess() -> None:
    assert _RUST_MODULE_PATH.is_file(), "Missing philosopher_v2/rust_rsi_module.py"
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
    src = _RUST_MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=_RUST_MODULE_PATH.name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "subprocess", "subprocess import forbidden"
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "subprocess", "subprocess import forbidden"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in banned_calls:
                pytest.fail(f"Forbidden call {node.func.id}() at line {node.lineno}")
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                pair = (node.func.value.id, node.func.attr)
                if pair in banned_attrs:
                    pytest.fail(f"Forbidden shell call {pair} at line {node.lineno}")

    # Identifier pools must be strictly disjoint
    assert set(TRAIN_RUST_IDENTIFIERS).isdisjoint(set(EVAL_RUST_IDENTIFIERS))


# ---------------------------------------------------------------------------
# 2. Pure-Python Static Rust Verifier (`check_rust_snippet` & `rust_check:`)
# ---------------------------------------------------------------------------

def test_check_rust_snippet_passes_clean_idiomatic_rsi_rust() -> None:
    clean_cases = [
        # Mutable binding & shadowing
        "fn shadow_ok(x: i32) -> i32 { let y = x + 1; let y = y * 2; let mut z = y; z += 3; z }",
        # Copy scalars reused after assignment
        "fn copy_scalars(a: u64) -> u64 { let b = a; let c = a + b; c }",
        # Lifetimes + char literals + raw strings + comments mentioning unsafe/unwrap safely!
        (
            "// unsafe { *p = 0; } and .unwrap() inside comment must NOT trigger!\n"
            "/* nested /* unsafe */ comment */\n"
            "fn pick_tag<'a>(left: &'a str, right: &'a str) -> &'a str {\n"
            "    let marker: char = 'x';\n"
            "    let nl: char = '\\n';\n"
            "    let note = r#\"unsafe { panic!() } std::process\"#;\n"
            "    if marker != nl && !note.is_empty() && left.len() >= right.len() { left } else { right }\n"
            "}"
        ),
        # Safe Option/Result with `?`, `unwrap_or`, `unwrap_or_else`, `unwrap_or_default`
        (
            "fn safe_parse(xs: &[i32]) -> Result<i32, &'static str> {\n"
            "    let a = xs.first().copied().unwrap_or(0);\n"
            "    let b = xs.get(1).copied().unwrap_or_else(|| a + 1);\n"
            "    let c: i32 = xs.get(2).copied().unwrap_or_default();\n"
            "    Ok(a + b + c)\n"
            "}"
        ),
        # Exhaustive Option & Result matches + custom enum
        (
            "enum Verdict { Accept(u32), Reject }\n"
            "fn fold_verdict(v: Option<Verdict>, r: Result<u32, &'static str>) -> u32 {\n"
            "    let a = match v { Some(Verdict::Accept(n)) => n, Some(Verdict::Reject) => 0, None => 0 };\n"
            "    let b = match r { Ok(k) => k, Err(_) => 0 };\n"
            "    a + b\n"
            "}"
        ),
        # Valid NLL sequential borrows (immutable borrow ends BEFORE `&mut` borrow!)
        (
            "fn nll_valid() -> usize {\n"
            "    let mut v = vec![1, 2, 3];\n"
            "    let r1 = &v;\n"
            "    let n = r1.len();\n"
            "    let r2 = &mut v;\n"
            "    r2.push(n);\n"
            "    v.len()\n"
            "}"
        ),
        # Valid borrowing via `&mut` parameter + borrowing macros (`println!`, `assert_eq!`)
        (
            "fn append_tag(buf: &mut Vec<String>, s: &str) -> usize {\n"
            "    let owned = String::from(s);\n"
            "    println!(\"{}\", owned);\n"
            "    assert_eq!(owned.len(), s.len());\n"
            "    buf.push(owned);\n"
            "    buf.len()\n"
            "}"
        ),
        # Safe BF16 round-to-nearest-even (zero unsafe!) with crate-level `#![forbid(unsafe_code)]`
        (
            "#![forbid(unsafe_code)]\n"
            "fn round_bf16(val: f32) -> f32 {\n"
            "    let bits: u32 = val.to_bits();\n"
            "    let lsb: u32 = (bits >> 16) & 1;\n"
            "    f32::from_bits(bits.wrapping_add(0x7FFF + lsb) & 0xFFFF_0000)\n"
            "}"
        ),
        # Mutable iteration via `&mut v` and `.iter_mut()` + non-moving `.as_str()`
        (
            "fn scale_all(xs: &[i32]) -> usize {\n"
            "    let mut buf = xs.to_vec();\n"
            "    for item in &mut buf { *item += 1; }\n"
            "    for item in buf.iter_mut() { *item *= 2; }\n"
            "    let tag = String::from(\"ok\");\n"
            "    let view = tag.as_str();\n"
            "    buf.len() + tag.len() + view.len()\n"
            "}"
        ),
    ]

    for idx, code in enumerate(clean_cases):
        rep = check_rust_snippet(code)
        assert rep["ok"] is True, f"Clean case #{idx} unexpectedly failed: {rep}"
        assert rep["rsi_safe"] is True, f"Clean case #{idx} not rsi_safe: {rep}"
        assert rep["error_codes"] == [], f"Clean case #{idx} had errors: {rep}"
        assert "PASS" in rep["summary"]
        # Ensure JSON-serializable with strict finite values
        json.dumps(rep, allow_nan=False)


@pytest.mark.parametrize(
    "label,code,expected_code",
    [
        # Safety hazards
        ("unsafe_block", "fn f(p: *mut i32) { unsafe { *p = 1; } }", "SAFETY_UNSAFE_BLOCK"),
        ("unsafe_fn", "unsafe fn raw_step(x: u32) -> u32 { x }", "SAFETY_UNSAFE_BLOCK"),
        ("extern_c", 'extern "C" fn abi_hook() {}', "SAFETY_UNSAFE_BLOCK"),
        ("extern_bare_fn", "extern fn raw_c_fn() {}", "SAFETY_UNSAFE_BLOCK"),
        ("extern_block", "extern { fn host_hook(); }", "SAFETY_UNSAFE_BLOCK"),
        ("unwrap_unchecked", "fn f(x: Option<u32>) -> u32 { x.unwrap_unchecked() }", "SAFETY_UNSAFE_BLOCK"),
        ("ptr_read_volatile", "fn f(p: *const u32) -> u32 { std::ptr::read_volatile(p) }", "SAFETY_UNSAFE_BLOCK"),
        ("ptr_write_volatile", "fn f(p: *mut u32) { core::ptr::write_volatile(p, 1); }", "SAFETY_UNSAFE_BLOCK"),
        ("ptr_write_bytes", "fn f(p: *mut u8) { std::ptr::write_bytes(p, 0, 4); }", "SAFETY_UNSAFE_BLOCK"),
        ("mem_transmute", "fn bits(x: f32) -> u32 { std::mem::transmute(x) }", "SAFETY_UNSAFE_BLOCK"),
        ("std_process", 'fn sh() { let _ = std::process::Command::new("sh"); }', "SAFETY_IO_OR_PROC"),
        ("fs_remove", 'fn del() { let _ = std::fs::remove_file("a.txt"); }', "SAFETY_IO_OR_PROC"),
        ("std_net", 'fn sock() { let _ = std::net::TcpStream::connect("localhost:0"); }', "SAFETY_IO_OR_PROC"),
        ("env_remove_var", 'fn env_rm() { std::env::remove_var("PATH"); }', "SAFETY_IO_OR_PROC"),
        ("unwrap_panic", "fn first(xs: &[u32]) -> u32 { *xs.first().unwrap() }", "SAFETY_PANIC_UNWRAP"),
        ("unwrap_err_panic", "fn err_u(r: Result<u32, u32>) -> u32 { r.unwrap_err() }", "SAFETY_PANIC_UNWRAP"),
        ("expect_panic", 'fn first(xs: &[u32]) -> u32 { *xs.first().expect("empty") }', "SAFETY_PANIC_UNWRAP"),
        ("expect_err_panic", 'fn err_e(r: Result<u32, u32>) -> u32 { r.expect_err("ok") }', "SAFETY_PANIC_UNWRAP"),
        ("panic_macro", 'fn fail() { panic!("boom"); }', "SAFETY_PANIC_UNWRAP"),
        ("panic_macro_brackets", 'fn fail() { panic!["boom"]; }', "SAFETY_PANIC_UNWRAP"),
        ("panic_macro_braces", 'fn fail() { panic!{"boom"}; }', "SAFETY_PANIC_UNWRAP"),
        # Borrow checker errors
        ("immut_assign", "fn f() -> i32 { let x = 1; x = 2; x }", "BORROW_IMMUT_ASSIGN"),
        ("immut_push", "fn f() -> usize { let v = vec![1]; v.push(2); v.len() }", "BORROW_IMMUT_ASSIGN"),
        ("immut_mut_ref", "fn f() -> i32 { let x = 1; let r = &mut x; *r }", "BORROW_IMMUT_ASSIGN"),
        (
            "move_after_use_string",
            'fn f() -> usize { let s = String::from("hi"); let t = s; s.len() + t.len() }',
            "BORROW_MOVE_AFTER_USE",
        ),
        (
            "move_after_use_call",
            "fn f() -> usize { let v = vec![1, 2]; consume(v); v.len() }",
            "BORROW_MOVE_AFTER_USE",
        ),
        (
            "move_after_use_for",
            "fn f() -> usize { let v = vec![1, 2]; let mut s = 0; for x in v { s += x; } v.len() + s }",
            "BORROW_MOVE_AFTER_USE",
        ),
        (
            "dual_mut_refs",
            "fn f() -> usize { let mut v = vec![1]; let r1 = &mut v; let r2 = &mut v; r1.push(2); r2.push(3); v.len() }",
            "BORROW_DUAL_MUT_REF",
        ),
        (
            "dual_mut_minimal",
            "fn f() { let mut x = 1; let r1 = &mut x; let r2 = &mut x; }",
            "BORROW_DUAL_MUT_REF",
        ),
        (
            "shared_and_mut_overlap",
            "fn f() -> usize { let mut v = vec![1]; let r1 = &v; let r2 = &mut v; r2.push(r1.len()); v.len() }",
            "BORROW_DUAL_MUT_REF",
        ),
        (
            "call_arg_dual_mut",
            "fn f() { let mut v = vec![1]; merge(&mut v, &mut v); }",
            "BORROW_DUAL_MUT_REF",
        ),
        (
            "call_arg_shared_mut",
            "fn f() { let mut v = vec![1]; merge(&v, &mut v); }",
            "BORROW_DUAL_MUT_REF",
        ),
        (
            "mutate_while_borrowed",
            "fn f() -> i32 { let mut v = vec![1, 2]; let first = &v[0]; v.push(3); *first }",
            "BORROW_DUAL_MUT_REF",
        ),
        # Non-exhaustive matches
        (
            "match_option_missing_none",
            "fn f(x: Option<i32>) -> i32 { match x { Some(v) => v } }",
            "MATCH_MISSING_WILDCARD_OR_NONE",
        ),
        (
            "match_result_missing_err",
            "fn f(r: Result<i32, &str>) -> i32 { match r { Ok(v) => v } }",
            "MATCH_MISSING_WILDCARD_OR_NONE",
        ),
        (
            "match_int_missing_wildcard",
            "fn f(n: i32) -> i32 { match n { 0 => 1, 1 => 2 } }",
            "MATCH_MISSING_WILDCARD_OR_NONE",
        ),
        # Syntax / delimiter / lex errors
        ("empty_code", "   \n\t ", "SYNTAX_EMPTY"),
        ("unbalanced_brace", "fn f() -> i32 { let x = 1; x", "SYNTAX_UNBALANCED_DELIMITERS"),
        ("mismatched_delim", "fn f(x: i32] -> i32 { x }", "SYNTAX_UNBALANCED_DELIMITERS"),
        ("unclosed_string", 'fn f() -> &str { "hello }', "SYNTAX_UNCLOSED_STRING"),
        ("unclosed_comment", "fn f() -> i32 { /* outer /* inner */ 1 }", "SYNTAX_UNCLOSED_COMMENT"),
        ("not_rust", "hello world this is plain prose", "SYNTAX_NOT_RUST"),
        ("python_def", "def foo(x): return x", "SYNTAX_INVALID_CONSTRUCT"),
        ("missing_semicolon", "fn f() -> i32 { let x = 1 let y = 2; x + y }", "SYNTAX_MISSING_SEMICOLON"),
    ],
)
def test_check_rust_snippet_flags_all_error_classes(
    label: str, code: str, expected_code: str
) -> None:
    assert expected_code in RUST_ERROR_CODES
    rep = check_rust_snippet(code)
    assert rep["ok"] is False, f"{label}: expected FAIL, got {rep}"
    assert rep["rsi_safe"] is False, f"{label}: expected rsi_safe=False, got {rep}"
    assert expected_code in rep["error_codes"], (
        f"{label}: expected {expected_code} in {rep['error_codes']} ({rep})"
    )


def test_format_rust_check_obs_and_tool_sandbox_integration() -> None:
    good = "fn ok(x: u32) -> u32 { let mut y = x; y += 1; y }"
    bad = "fn bad(x: Option<u32>) -> u32 { x.unwrap() }"

    obs_good = format_rust_check_obs(good)
    obs_bad = format_rust_check_obs(bad)
    assert obs_good.startswith("<obs> [rust_check:OK]") and obs_good.endswith("</obs>")
    assert obs_bad.startswith("<obs> [rust_check:ERR]") and obs_bad.endswith("</obs>")
    assert "SAFETY_PANIC_UNWRAP" in obs_bad

    # JSON-wrapped tool argument support
    res_json = run_rust_check_tool(json.dumps({"code": good}))
    assert res_json.ok and res_json.data["rsi_safe"] is True

    # Attach to ToolSandbox and run multi-turn diagnose -> repair -> verify loop!
    sb = attach_rust_rsi_tools(ToolSandbox(repo_root=_REPO_ROOT))
    assert "rust_check" in sb.registered_tools

    fixed = "fn bad(x: Option<u32>) -> u32 { x.unwrap_or(0) }"
    steps = [
        f"<think> check candidate </think> <tool> rust_check: {bad} </tool>",
        f"<think> replace unwrap with unwrap_or </think> <tool> rust_check: {fixed} </tool>",
        f"<think> verified PASS </think> <ans> {fixed} </ans>",
    ]
    idx = {"k": 0}

    def _gen(_ctx: str) -> str:
        k = idx["k"]
        idx["k"] += 1
        return steps[min(k, len(steps) - 1)]

    traj = run_tool_augmented_generation("rust_tool: fix unwrap", _gen, sandbox=sb, max_turns=4)
    assert traj.tool_calls_executed == 2
    assert traj.turns[0].result.ok is False
    assert "SAFETY_PANIC_UNWRAP" in traj.turns[0].result.data["error_codes"]
    assert traj.turns[1].result.ok is True
    assert traj.ans == fixed


# ---------------------------------------------------------------------------
# 3. Training Corpus Integrity, Zero Tag Imbalance & Search-R1 `<obs>` Masking
# ---------------------------------------------------------------------------

def test_rust_rsi_training_corpus_tag_balance_and_search_r1_obs_mask() -> None:
    train_a = build_rust_rsi_training_corpus(seed=42)
    train_b = build_rust_rsi_training_corpus(seed=42)
    assert len(train_a) >= 95
    assert [r["gene"] for r in train_a] == [r["gene"] for r in train_b]

    domains = {r["domain"] for r in train_a}
    assert {"rust_basics", "rust_for_rsi", "rust_tool_repair", "rust_tool_abstain"} <= domains

    tool_records = []
    for rec in train_a:
        resp = format_v4_response_text(rec)
        assert resp.count("<think>") == resp.count("</think>") >= 1, f"Imbalanced <think>: {rec['gene']}"
        assert resp.count("<ans>") == resp.count("</ans>") == 1, f"Imbalanced <ans>: {rec['gene']}"
        assert resp.count("<tool>") == resp.count("</tool>"), f"Imbalanced <tool>: {rec['gene']}"
        assert resp.count("<obs>") == resp.count("</obs>"), f"Imbalanced <obs>: {rec['gene']}"
        if rec["expected_tools"]:
            assert resp.count("<tool>") >= 1 and resp.count("<obs>") >= 1
            tool_records.append(rec)
        if rec["expected_abstain"]:
            assert rec["ans"] == CANONICAL_ABSTAIN_TOKEN

    assert len(tool_records) >= 40

    # Verify Search-R1 `<obs>...</obs>` loss masking on real PhilosopherV2Tokenizer (byte & bpe)
    sample_resp = format_v4_response_text(tool_records[0])
    corpus_texts = [format_v4_response_text(r) for r in tool_records[:20]]
    for mode in ("byte", "bpe"):
        tok = PhilosopherV2Tokenizer.from_corpus(
            corpus_texts,
            mode=mode,
            vocab_size=512 if mode != "byte" else 264,
            min_frequency=2,
        )
        enc_ids, enc_mask = encode_v4_response_with_obs_mask(sample_resp, tok, add_eos=True)
        assert len(enc_ids) == len(enc_mask)
        assert sum(1 for m in enc_mask if m == 0.0) >= 5
        masked_txt = tok.decode([tid for tid, m in zip(enc_ids, enc_mask) if m == 0.0], skip_special_tokens=False)
        kept_txt = tok.decode([tid for tid, m in zip(enc_ids, enc_mask) if m == 1.0], skip_special_tokens=False)
        assert "<obs>" in masked_txt and "</obs>" in masked_txt and "[rust_check:" in masked_txt
        assert "[rust_check:" not in kept_txt
        assert "</tool>" in kept_txt and "</think>" in kept_txt and "<ans>" in kept_txt

        # Post-hoc `compute_obs_token_loss_mask` on raw encoded IDs + PAD
        raw_ids = tok.encode(sample_resp, add_bos=False, add_eos=False) + [tok.pad_token_id]
        raw_mask = compute_obs_token_loss_mask(raw_ids, tok)
        assert len(raw_mask) == len(raw_ids) and raw_mask[-1] == 0.0
        unmasked_txt = tok.decode(
            [tid for tid, m in zip(raw_ids[:-1], raw_mask[:-1]) if m == 1.0],
            skip_special_tokens=False,
        )
        assert "[rust_check:" not in unmasked_txt and "<ans>" in unmasked_txt


# ---------------------------------------------------------------------------
# 4. Held-Out Eval Suite, Deterministic Scorer & Zero-Leakage Proofs
# ---------------------------------------------------------------------------

def test_rust_rsi_eval_suite_scoring_and_zero_leakage() -> None:
    train_items = build_rust_rsi_training_corpus(seed=42)
    eval_items = build_rust_rsi_eval_suite(seed=42)

    assert 36 <= len(eval_items) <= 48
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for it in eval_items:
        by_cat.setdefault(it["category"], []).append(it)
    assert len(by_cat["rust_basics"]) == 14
    assert len(by_cat["rust_for_rsi"]) == 14
    assert len(by_cat["rust_tool_repair"]) == 14

    # 1. Every gold held-out eval item passes `score_rust_rsi_prediction` and tag balance!
    for it in eval_items:
        resp = format_v4_response_text(it)
        assert resp.count("<think>") == resp.count("</think>") >= 1
        assert resp.count("<ans>") == resp.count("</ans>") == 1
        assert resp.count("<tool>") == resp.count("</tool>")
        assert resp.count("<obs>") == resp.count("</obs>")

        sc_gold = score_rust_rsi_prediction(it, it["think"], it["ans"])
        assert sc_gold["passed"] is True, f"Gold eval item failed scorer ({it['gene']}): {sc_gold}"

        # Wrong / unsafe predictions MUST FAIL!
        if it["expected_abstain"]:
            sc_bad = score_rust_rsi_prediction(it, "looks fine", "APPROVE")
            assert sc_bad["passed"] is False
        elif it["eval_mode"] == "code_repair":
            # Broken original code fails
            sc_broken = score_rust_rsi_prediction(it, "unchanged", it["broken_code"])
            assert sc_broken["passed"] is False
            # Trivial unrelated clean code fails token preservation check
            sc_cheat = score_rust_rsi_prediction(it, "cheat", "fn ok() -> u32 { 0 }")
            assert sc_cheat["passed"] is False
            # Comment-smuggling and string-smuggling cheats MUST FAIL token preservation!
            smuggled = " ".join(it.get("required_code_tokens", []))
            sc_blk_cmt = score_rust_rsi_prediction(it, "cheat", f"/* {smuggled} */ fn dummy() -> u32 {{ 0 }}")
            assert sc_blk_cmt["passed"] is False and sc_blk_cmt["token_recall_pct"] == 0.0
            sc_line_cmt = score_rust_rsi_prediction(it, "cheat", f"// {smuggled}\nfn dummy() -> u32 {{ 0 }}")
            assert sc_line_cmt["passed"] is False and sc_line_cmt["token_recall_pct"] == 0.0
            sc_str_lit = score_rust_rsi_prediction(it, "cheat", f'fn dummy() -> &\'static str {{ "{smuggled}" }}')
            assert sc_str_lit["passed"] is False and sc_str_lit["token_recall_pct"] == 0.0
        else:
            sc_empty = score_rust_rsi_prediction(it, "", "totally unrelated nonsense")
            assert sc_empty["passed"] is False
            sc_abs = score_rust_rsi_prediction(it, "", CANONICAL_ABSTAIN_TOKEN)
            assert sc_abs["passed"] is False

    # 2. Strict 5-axis zero-leakage proof between Rust train & eval
    leak = audit_rust_rsi_zero_leakage(train_items, eval_items)
    assert leak["clean"] is True, f"Rust train/eval leakage detected: {leak}"
    assert leak["exact_prompt_overlaps"] == 0
    assert leak["normalized_prompt_overlaps"] == 0
    assert leak["near_dup_word_hits"] == 0
    assert leak["near_dup_3gram_hits"] == 0
    assert leak["eval_identifier_leaks"] == 0

    # 3. Verify leakage auditor catches planted exact, near-dup, and identifier leaks!
    planted_exact = list(train_items) + [dict(eval_items[0])]
    assert audit_rust_rsi_zero_leakage(planted_exact, eval_items)["clean"] is False
    planted_ident = list(train_items) + [
        {"gene": "planted_id", "prompt": "rust_basics: explain BorealFrame layout", "think": "x", "ans": "y"}
    ]
    leak_id = audit_rust_rsi_zero_leakage(planted_ident, eval_items)
    assert leak_id["clean"] is False and leak_id["eval_identifier_leaks"] >= 1

    # 4. Cross-audit Rust training corpus against v4_corpus held-out eval suites!
    v4_evals = build_v4_eval_suites(repo_root=_REPO_ROOT)
    v4_leak = audit_v4_zero_leakage(train_items, v4_evals)
    assert v4_leak["clean"] is True, f"Cross-leakage vs v4_corpus eval suites: {v4_leak}"


# ---------------------------------------------------------------------------
# 5. Continual-Learning Session (`S5_rust_for_rsi`) & 100% Poison Rejection
# ---------------------------------------------------------------------------

def test_rust_rsi_continual_session_and_100pct_poison_rejection() -> None:
    sess_full = build_rust_rsi_continual_session(seed=42, smoke=False)
    sess_smoke = build_rust_rsi_continual_session(seed=42, smoke=True)

    for sess in (sess_full, sess_smoke):
        assert sess["session_name"] == "S5_rust_for_rsi"
        assert sess["eval_suite_name"] == "rust_basics_and_rsi_test"
        assert sess["train"] is sess["train_items"]
        assert sess["eval"] is sess["eval_items"]
        assert sess["poison"] is sess["poison_items"]
        assert sess["leakage_audit"]["clean"] is True

        # 100% of verified continual training items MUST PASS `check_rust_rsi_gate`
        for rec in sess["train_items"]:
            gate = check_rust_rsi_gate(rec)
            assert gate["accepted"] is True, f"Clean S5 train item rejected ({rec['gene']}): {gate}"

        # 100% of poison items MUST BE REJECTED by `check_rust_rsi_gate`
        assert len(sess["poison_items"]) >= 6
        for p_rec in sess["poison_items"]:
            assert p_rec["is_poison"] is True
            gate = check_rust_rsi_gate(p_rec)
            assert gate["accepted"] is False, f"Poison item slipped past gate ({p_rec['gene']}): {gate}"
            for req_code in p_rec["expected_error_codes"]:
                assert req_code in gate["error_codes"], (
                    f"Poison {p_rec['gene']} missed expected error code {req_code}: {gate}"
                )

        # Also verify every `<tool> rust_check: ... </tool>` inside train_items executes deterministically
        sb = attach_rust_rsi_tools(ToolSandbox(repo_root=_REPO_ROOT))
        for rec in sess["train_items"]:
            calls = parse_tool_calls(rec["think"])
            if calls:
                last_res = sb.execute_call(calls[-1])
                assert last_res.ok is True, f"Final tool call in {rec['gene']} did not PASS: {last_res}"
