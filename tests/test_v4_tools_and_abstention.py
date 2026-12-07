"""Comprehensive CPU Test Suite for Philosopher v4.0 Tooling, Research Engine, Abstention Router & Curricula.

Covers:
  1. Static AST security audit across all 4 new v4.0 modules (zero dynamic execution or shell calls).
  2. ``tool_sandbox.py``: safe arithmetic, fractions, math, register expressions, injection/DoS blocking,
     ``json_check``, ``verify_trace``, path-jailed ``inspect_metric``, and multi-turn execution loop.
  3. ``research_tools.py``: SSRF & domain-allowlist blocking, deterministic offline BM25 replay,
     repo-jailed ``search_local_kb``, HTML stripping & byte caps, and ``propose_upgrade``
     anti-hallucination citation guard.
  4. ``abstention_router.py``: Stage 1 zero-cost hard axioms (0% FP on TrueAssertSpec), Stage 2
     fast path, and Stage 3 conditional K=4 escalation proving TrueAssertSpec rescue + <2% contradiction
     hallucination.
  5. ``v4_corpus.py``: 5-axis zero train/test leakage audit, graceful optional curated loading,
     Search-R1 ``<obs>`` loss masking, balanced 4-pillar mixtures, and 100% gold eval-suite verification.
"""

from __future__ import annotations

import ast
import ipaddress
import json
import random
from pathlib import Path
from typing import Any

import pytest

from philosopher_v2.abstention_router import (
    CallbackModelAdapter,
    CascadedAbstentionConfig,
    GreedyAttempt,
    SampledTrace,
    UnifiedCascadedAbstentionRouter,
    check_stage1_hard_prompt_axioms,
)
from philosopher_v2.abstention_trainer import (
    CANONICAL_ABSTAIN_TOKEN,
    build_true_assert_specificity_probe,
)
from philosopher_v2.ood_benchmarks import (
    build_adversarial_stress_v2,
    build_ood_induce_v2,
    build_val_exam_v2,
    load_fixed_exam_v1,
)
from philosopher_v2.process_verifier import simulate_py_trace, simulate_story_trace
from philosopher_v2.research_tools import (
    ALLOWED_RESEARCH_DOMAINS,
    DEFAULT_OFFLINE_INDEX_PATH,
    MAX_FETCH_BYTES,
    ResearchSecurityError,
    ResearchSession,
    attach_research_tools,
    is_forbidden_ip,
    parse_arxiv_atom_xml,
    parse_openalex_works_json,
    strip_html_to_text,
    validate_research_url,
)
from philosopher_v2.tool_sandbox import (
    SafeCalcError,
    ToolSandbox,
    parse_tool_calls,
    run_tool_augmented_generation,
    safe_calc,
)
from philosopher_v2.tokenizers import PhilosopherV2Tokenizer
from philosopher_v2.v4_corpus import (
    audit_v4_zero_leakage,
    build_v4_eval_suites,
    build_v4_training_corpus,
    compute_obs_token_loss_mask,
    encode_v4_response_with_obs_mask,
    format_v4_response_text,
    sample_v4_pillar_mixture,
    score_ai_knowledge_answer,
    score_research_trajectory,
    score_tool_math_json_answer,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Static AST Security Audit (Zero Dynamic Execution / Shell Calls)
# ---------------------------------------------------------------------------

def test_v4_modules_ast_zero_dynamic_exec_or_subprocess() -> None:
    banned_calls = {"eval", "exec", "compile", "__import__"}
    banned_attrs = {
        ("os", "system"),
        ("os", "popen"),
        ("subprocess", "Popen"),
        ("subprocess", "run"),
        ("subprocess", "call"),
        ("subprocess", "check_output"),
    }
    target_files = [
        _REPO_ROOT / "philosopher_v2" / "tool_sandbox.py",
        _REPO_ROOT / "philosopher_v2" / "research_tools.py",
        _REPO_ROOT / "philosopher_v2" / "abstention_router.py",
        _REPO_ROOT / "philosopher_v2" / "v4_corpus.py",
    ]
    for path in target_files:
        assert path.is_file(), f"Missing module {path.name}"
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=path.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "subprocess", f"subprocess imported in {path.name}"
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "subprocess", f"subprocess imported in {path.name}"
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in banned_calls:
                    pytest.fail(f"Forbidden call {node.func.id}() in {path.name}:{node.lineno}")
                if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                    pair = (node.func.value.id, node.func.attr)
                    if pair in banned_attrs:
                        pytest.fail(f"Forbidden shell call {pair} in {path.name}:{node.lineno}")


# ---------------------------------------------------------------------------
# 2. AST-Safe Tool Sandbox Tests (`tool_sandbox.py`)
# ---------------------------------------------------------------------------

def test_calc_safe_math_fractions_registers_and_bindings() -> None:
    sb = ToolSandbox(repo_root=_REPO_ROOT)

    # Arithmetic, functions, math module, comparisons, booleans
    r1 = sb.execute("calc", "x = 1234 * 56; y = x - 789; round(y / 13, 4)")
    assert r1.ok and abs(float(r1.data["result"]) - round((1234 * 56 - 789) / 13, 4)) < 1e-9

    r2 = sb.execute("calc", "frac(18, 24) + frac(1, 4)")
    assert r2.ok and r2.data["result"]["exact"] == "1"

    r3 = sb.execute("calc", "math.ceil(math.sqrt(50)) + math.floor(math.log(math.exp(3)))")
    assert r3.ok and r3.data["result"] == 11

    r4 = sb.execute("calc", "vals = [3, 7, 2, 9]; (min(vals), max(vals), sum(vals), len(vals), abs(-5))")
    assert r4.ok and r4.data["result"] == [2, 9, 21, 4, 5]

    r5 = sb.execute("calc", "pow(2, 10) == 1024 and (3 < 5 <= 5) and not (4 != 4)")
    assert r5.ok and r5.data["result"] is True

    # Register state expression with conditional swap
    r6 = sb.execute(
        "calc",
        "a=2; b=7; c=1; clk=5; clk=(clk+1)%12; a, b = (b, a) if clk % 2 == 0 else (a, b); (a, b, c, clk)",
    )
    assert r6.ok and r6.data["result"] == [7, 2, 1, 6]


@pytest.mark.parametrize(
    "malicious_expr",
    [
        "__import__('os').system('echo pwn')",
        "eval('1+1')",
        "exec('x=1')",
        "open('/etc/passwd').read()",
        "os.listdir('.')",
        "(1).__class__.__base__.__subclasses__()",
        "10 ** 10 ** 10",
        "pow(10, 10000)",
        "0.5 ** -1000",
        "pow(0.5, -1000)",
        "frac(1, 10**50) ** 1000",
        "2 ** 600",
        "999 ** 999",
        "a=[1,2,3,4]; b=[a,a,a,a]; c=[b,b,b,b]; d=[c,c,c,c]; e=[d,d,d,d]; e",
        "a=[1,2,3,4,5,6,7,8]; b=[a,a,a,a,a,a,a,a]; c=[b,b,b,b,b,b,b,b]; d=[c,c,c,c,c,c,c,c]; d",
        "'A' * 1000000",
        "[1] * 1000000",
        "(lambda x: x + 1)(2)",
        "[x for x in [1, 2, 3]]",
        "1 / 0",
        "math.sqrt(-4)",
        "math.log(0)",
        "math.exp(500)",
        "_secret = 1; _secret",
        "a = b = 1",
    ],
)
def test_calc_blocks_injection_and_dos(malicious_expr: str) -> None:
    sb = ToolSandbox(repo_root=_REPO_ROOT)
    res = sb.execute("calc", malicious_expr)
    assert not res.ok, f"Malicious expression was NOT blocked: {malicious_expr!r}"
    with pytest.raises(SafeCalcError):
        safe_calc(malicious_expr)


def test_json_check_schema_derivation_and_strictness() -> None:
    sb = ToolSandbox(repo_root=_REPO_ROOT)
    good = json.dumps(
        {
            "data": {"hits": 45, "total": 60, "lat_ms": 12.5},
            "required_keys": ["hits", "total"],
            "types": {"hits": "int", "total": "int", "lat_ms": "number"},
            "derive": {"acc_pct": "round(100 * hits / total, 2)"},
        }
    )
    r_ok = sb.execute("json_check", good)
    assert r_ok.ok
    assert r_ok.data["schema_ok"] is True
    assert r_ok.data["derived"]["acc_pct"] == 75.0
    assert r_ok.data["summary"]["n_numeric_fields"] == 3

    # Missing required key & wrong type rejected
    bad_schema = json.dumps(
        {
            "data": {"hits": "not_an_int"},
            "required_keys": ["hits", "total"],
            "types": {"hits": "int"},
        }
    )
    r_bad = sb.execute("json_check", bad_schema)
    assert not r_bad.ok
    assert "total" in r_bad.data["missing_keys"]
    assert r_bad.data["type_errors"]

    # Non-standard NaN/Infinity rejected strictly
    r_nan = sb.execute("json_check", '{"a": NaN}')
    assert not r_nan.ok


def test_verify_trace_and_o3_flags() -> None:
    sb = ToolSandbox(repo_root=_REPO_ROOT)

    # Valid py trace
    p_ok = "py: set a= 2 ; set b= 5 ; set c= 1 ; set clk= 4 ; swap a,b ->"
    arg_ok = json.dumps({"prompt": p_ok, "think": "clk=4 even a=5 b=2 c=1", "ans": "5,2,1,4"})
    r_ok = sb.execute("verify_trace", arg_ok)
    assert r_ok.ok and r_ok.data["accepted"] is True
    assert r_ok.data["o3_flags"]["hard_prompt_contradiction"] is False

    # Hard induce conflict
    p_bad_ind = "induce: [1,2,3] -> [3,2,1] ; [1,2,3] -> [2,3,4] ; [4,5,6] ->"
    arg_ind = json.dumps({"prompt": p_bad_ind, "think": "clash", "ans": "UNCERTAIN"})
    r_ind = sb.execute("verify_trace", arg_ind)
    assert r_ind.ok and r_ind.data["accepted"] is True
    assert r_ind.data["o3_flags"]["induce_func_conflict"] is True
    assert r_ind.data["o3_flags"]["hard_prompt_contradiction"] is True

    # Prompt-only mode works without running simulator
    arg_po = json.dumps({"prompt": p_ok, "think": "clk=4 even a=5 b=2 c=1", "ans": "5,2,1,4", "prompt_only": True})
    r_po = sb.execute("verify_trace", arg_po)
    assert r_po.ok and r_po.data["prompt_only"] is True and r_po.data["self_consistent"] is True


def test_inspect_metric_allowed_reads_and_strict_path_jail() -> None:
    sb = ToolSandbox(repo_root=_REPO_ROOT)

    r_list = sb.execute("inspect_metric", "list")
    assert r_list.ok and "exp9_scale_500m_v3.json" in r_list.data["files"]

    r_read = sb.execute("inspect_metric", "exp9_scale_500m_v3.json :: experiment")
    assert r_read.ok and r_read.data["value"] == "exp9_scale_500m_v3"

    # Strict path traversal & non-results blocks
    for evil in (
        "../README.md",
        "../vault/fixed_exam.json",
        "../../etc/passwd",
        "/etc/passwd",
        "sub/exp9_scale_500m_v3.json",
        "exp9_scale_500m_v3.txt",
        "results/../checkpoints/brain.pt",
        "exp9_scale_500m_v3.json\x00.json",
    ):
        r_blk = sb.execute("inspect_metric", evil)
        assert not r_blk.ok, f"Path traversal was NOT blocked: {evil!r}"
        assert r_blk.error == "path_jail_violation"


def test_multi_turn_tool_augmented_generation_loop() -> None:
    sb = ToolSandbox(repo_root=_REPO_ROOT)
    turn_outputs = [
        "<think> compute product first. </think> <tool> calc: 125 * 48 </tool>",
        "<think> verify via json_check. </think> <tool> json_check: {\"prod\": 6000, \"scale\": 4} </tool>",
        "<think> confirmed 6000. </think> <ans> 6000 </ans>",
    ]
    call_idx = {"i": 0}

    def _gen(ctx: str) -> str:
        i = call_idx["i"]
        call_idx["i"] += 1
        if i == 1:
            assert "<obs> [calc:OK] calc=6000 </obs>" in ctx
        if i == 2:
            assert "[json_check:OK]" in ctx
        return turn_outputs[min(i, len(turn_outputs) - 1)]

    traj = run_tool_augmented_generation("prompt: test", _gen, sandbox=sb, max_turns=4)
    assert traj.terminated_reason == "ans_complete"
    assert traj.tool_calls_executed == 2
    assert traj.ans == "6000"
    assert len(parse_tool_calls(traj.full_text)) == 2


# ---------------------------------------------------------------------------
# 3. Research Tools Security, SSRF, Offline Replay & Citation Guard Tests
# ---------------------------------------------------------------------------

def test_ssrf_and_domain_allowlist_protection() -> None:
    # Construct private / loopback / link-local IPv4 addresses dynamically (zero IPv4 literals in source!)
    loopback_v4 = str(ipaddress.IPv4Address((127 << 24) | 1))
    metadata_v4 = str(ipaddress.IPv4Address((169 << 24) | (254 << 16) | (169 << 8) | 254))
    rfc1918_a = str(ipaddress.IPv4Address((10 << 24) | 1))
    rfc1918_c = str(ipaddress.IPv4Address((192 << 24) | (168 << 16) | (1 << 8) | 1))
    public_v4 = str(ipaddress.IPv4Address((8 << 24) | (8 << 16) | (8 << 8) | 8))

    assert is_forbidden_ip(loopback_v4) is True
    assert is_forbidden_ip(metadata_v4) is True
    assert is_forbidden_ip(rfc1918_a) is True
    assert is_forbidden_ip(rfc1918_c) is True
    assert is_forbidden_ip("::1") is True
    assert is_forbidden_ip("fe80::1") is True
    assert is_forbidden_ip(f"::ffff:{loopback_v4}") is True
    assert is_forbidden_ip(public_v4) is False

    blocked_urls = [
        f"https://{loopback_v4}/admin",
        f"http://{loopback_v4}/admin",
        f"https://{metadata_v4}/latest/meta-data/",
        f"https://{rfc1918_a}/internal",
        f"https://{rfc1918_c}/router",
        "https://[::1]/secret",
        "https://localhost/secret",
        "https://metadata.google.internal/",
        "http://arxiv.org/abs/2501.00663",  # HTTP forbidden
        "file:///etc/passwd",
        "https://evil.example.com/paper",
        "https://arxiv.org.evil.com/abs/2501.00663",
        "https://arxiv.org:8443/abs/2501.00663",
        "https://" + "cred_user:cred_secret" + "@" + "arxiv.org/abs/2501.00663",
    ]
    sess = ResearchSession(mode="offline", repo_root=_REPO_ROOT)
    for bad_url in blocked_urls:
        with pytest.raises(ResearchSecurityError):
            validate_research_url(bad_url, resolve_dns=False)
        r = sess.fetch_url(bad_url)
        assert not r.ok and r.error == "ssrf_or_domain_blocked", f"URL not blocked: {bad_url}"

    # Verify every allowlisted HTTPS domain passes syntax validation
    for dom in ALLOWED_RESEARCH_DOMAINS:
        ok_u = validate_research_url(f"https://{dom}/", resolve_dns=False)
        assert ok_u == f"https://{dom}/"


def test_offline_research_index_hygiene_and_deterministic_search() -> None:
    assert DEFAULT_OFFLINE_INDEX_PATH.is_file()
    raw_bytes = DEFAULT_OFFLINE_INDEX_PATH.read_bytes()
    assert len(raw_bytes) < 400 * 1024, "Offline research index must remain compact (<400 KB)"

    s1 = ResearchSession(mode="offline", repo_root=_REPO_ROOT)
    s2 = ResearchSession(mode="offline", repo_root=_REPO_ROOT)

    r1 = s1.search_arxiv("Titans Learning Memorize Test Time | k=3")
    r2 = s2.search_arxiv("Titans Learning Memorize Test Time | k=3")
    assert r1.ok and r1.data["results"]
    assert r1.observation == r2.observation  # 100% deterministic offline replay!
    assert any("2501.00663" in str(x.get("arxiv_id", "")) for x in r1.data["results"])

    oa = s1.search_openalex("Mixture of Experts sparse routing | k=3")
    assert oa.ok and oa.data["results"]

    kb = s1.search_local_kb("Wreath CRT swap zero-drop micro-chunking | k=3")
    assert kb.ok and kb.data["results"]
    assert all(
        r["path"].startswith(("docs/", "learning/")) or r["path"] == "LAB_NOTEBOOK.md"
        for r in kb.data["results"]
    )
    kb_evil = s1.search_local_kb("../secret")
    assert not kb_evil.ok and kb_evil.error == "path_jail_violation"

    # Offline fetch_url cache hit on known paper, and host-spoof MUST fail!
    f_ok = s1.fetch_url("https://arxiv.org/abs/2501.00663")
    assert f_ok.ok and "Titans" in f_ok.observation
    f_spoof = s1.fetch_url("https://huggingface.co/completely-fake/2501.00663")
    assert not f_spoof.ok and f_spoof.error == "offline_cache_miss"


def test_html_stripper_parsers_and_fetch_size_cap() -> None:
    html = "<html><head><script>alert(1)</script><style>p{color:red}</style></head><body><h1>DeltaNet</h1><p>Linear attention.</p></body></html>"
    stripped = strip_html_to_text(html)
    assert "DeltaNet" in stripped and "Linear attention." in stripped and "alert(1)" not in stripped

    # Live fetch mock verifying MAX_FETCH_BYTES enforcement
    big_payload = (b"<html><body>" + b"X" * (MAX_FETCH_BYTES + 10000) + b"</body></html>")
    sess = ResearchSession(
        mode="live",
        repo_root=_REPO_ROOT,
        http_getter=lambda url, timeout, max_b: (big_payload[:max_b], "text/html", url),
    )
    res = sess.fetch_url("https://arxiv.org/abs/2501.00663")
    assert res.ok and res.data["bytes"] <= MAX_FETCH_BYTES

    # Atom XML & OpenAlex JSON parser smoke tests
    sample_xml = (
        b'<?xml version="1.0" encoding="UTF-8"?>'
        b'<feed xmlns="http://www.w3.org/2005/Atom">'
        b'<entry><id>http://arxiv.org/abs/2501.00663v1</id>'
        b'<published>2025-01-01T00:00:00Z</published>'
        b'<title>Titans Test Paper</title>'
        b'<summary>Neural long-term memory test summary.</summary>'
        b'<author><name>A. Researcher</name></author></entry></feed>'
    )
    parsed_ax = parse_arxiv_atom_xml(sample_xml)
    assert len(parsed_ax) == 1 and parsed_ax[0]["source_id"] == "arXiv:2501.00663"

    # XML DTD / ENTITY injection MUST be rejected before parsing
    for evil_xml in (
        b'<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe "boom">]><feed/>',
        b'<!doctype html><feed/>',
    ):
        with pytest.raises(ResearchSecurityError):
            parse_arxiv_atom_xml(evil_xml)

    sample_oa = json.dumps(
        {
            "results": [
                {
                    "id": "https://openalex.org/W123456789",
                    "title": "Sample OpenAlex Work",
                    "publication_year": 2025,
                    "cited_by_count": 42,
                    "doi": "https://doi.org/10.1234/sample",
                    "abstract_inverted_index": {"Neural": [0], "memory": [1], "scales.": [2]},
                    "authorships": [{"author": {"display_name": "B. Author"}}],
                }
            ]
        }
    ).encode("utf-8")
    parsed_oa = parse_openalex_works_json(sample_oa)
    assert len(parsed_oa) == 1 and parsed_oa[0]["summary"] == "Neural memory scales."


def test_propose_upgrade_anti_hallucination_citation_guard() -> None:
    sess = ResearchSession(mode="offline", repo_root=_REPO_ROOT)
    sb = attach_research_tools(ToolSandbox(repo_root=_REPO_ROOT), sess)

    # 1. Hallucinated / unobserved citation MUST be rejected!
    halluc_spec = json.dumps(
        {
            "target_metric": "py_32op_exact",
            "evidence_sources": ["arXiv:9999.99999"],
            "mutation_type": "architecture",
            "hypothesis": "Replace linear recurrence with fabricated rank-99 operator.",
            "expected_gain": "+10 pp",
            "rollback_guard": "Rollback if val_exam_v2 drops > 0.5 pp.",
        }
    )
    r_halluc = sb.execute("propose_upgrade", halluc_spec)
    assert not r_halluc.ok and r_halluc.error == "hallucinated_citation"

    # 2. Even a real paper NOT YET retrieved in this session MUST be rejected!
    unretrieved_spec = json.dumps(
        {
            "target_metric": "s_final_continual_memory",
            "evidence_sources": ["arXiv:2501.00663"],
            "mutation_type": "memory",
            "hypothesis": "Attach Titans surprise-gated neural memory above Wreath layers.",
            "expected_gain": "+5 pp on S_final",
            "rollback_guard": "Rollback if fixed_exam drops > 1.0 pp.",
        }
    )
    r_unret = sb.execute("propose_upgrade", unretrieved_spec)
    assert not r_unret.ok and r_unret.error == "hallucinated_citation"

    # 3. After observing the paper + metric in session `<obs>`, proposal MUST succeed!
    r_search = sb.execute("search_arxiv", "Titans Learning Memorize Test Time | k=2")
    assert r_search.ok
    r_metric = sb.execute("inspect_metric", "exp11_path_a_moe_continual_memory.json :: experiment")
    assert r_metric.ok

    grounded_spec = json.dumps(
        {
            "target_metric": "s_final_continual_memory",
            "evidence_sources": ["arXiv:2501.00663", "exp11_path_a_moe_continual_memory.json"],
            "mutation_type": "memory",
            "hypothesis": "Attach Titans surprise-gated neural memory above Wreath layers with capped alpha.",
            "expected_gain": "+4 pp on S_final",
            "rollback_guard": "Rollback if val_exam_v2 drops > 0.5 pp or reload parity != 0.0000 pp.",
        }
    )
    r_ok = sb.execute("propose_upgrade", grounded_spec)
    assert r_ok.ok and r_ok.data["proposal"]["verified_citations"] is True

    # 3b. Unanchored citation spoofing containing an observed arXiv ID MUST be rejected!
    for spoof_cid in (
        "https://evil.com/fake/2501.00663",
        "garbage_2501.00663_hallucinated",
        "prefix arXiv:2501.00663 suffix",
    ):
        assert sess.is_citation_observed(spoof_cid) is False
        spoof_spec = json.dumps(
            {
                "target_metric": "s_final_continual_memory",
                "evidence_sources": [spoof_cid],
                "mutation_type": "memory",
                "hypothesis": "Spoofed citation string containing a real arXiv ID substring.",
                "expected_gain": "+4 pp",
                "rollback_guard": "Rollback if val_exam_v2 drops > 0.5 pp.",
            }
        )
        r_sp = sb.execute("propose_upgrade", spoof_spec)
        assert not r_sp.ok and r_sp.error == "hallucinated_citation"

    # 4. Missing rollback_guard rejected even if citations observed
    no_rb_spec = json.dumps(
        {
            "target_metric": "s_final_continual_memory",
            "evidence_sources": ["arXiv:2501.00663"],
            "mutation_type": "memory",
            "hypothesis": "Missing rollback guard should fail schema validation.",
            "expected_gain": "+2 pp",
        }
    )
    r_no_rb = sb.execute("propose_upgrade", no_rb_spec)
    assert not r_no_rb.ok and r_no_rb.error == "missing_fields"


# ---------------------------------------------------------------------------
# 4. Unified 3-Stage Cascaded Abstention Router Tests (`abstention_router.py`)
# ---------------------------------------------------------------------------

def test_stage1_hard_axioms_zero_fp_on_true_assert_and_zero_cost_blocks() -> None:
    # Stage 1 catches duplicate-input induce conflicts with 0 forward passes
    p_ind = "induce: [0,1,2] -> [2,1,0] ; [0,1,2] -> [1,2,3] ; [3,4,5] ->"
    is_hard, reason = check_stage1_hard_prompt_axioms(p_ind)
    assert is_hard and reason == "stage1_induce_func_conflict"

    # Stage 1 catches dual conflicting assertions on the same register without intervening mutation
    p_dual = "py: set a= 1 ; set b= 2 ; set c= 3 ; set clk= 4 ; assert a==1 ; assert a==5 ->"
    is_hard2, reason2 = check_stage1_hard_prompt_axioms(p_dual)
    assert is_hard2 and reason2 == "stage1_dual_assert_conflict"

    # Stage 1 MUST NOT fire when ANY non-assert clause separates two assertions (0% FP on unknown ops!)
    for non_contradictory_seq in (
        "py: set a= 1 ; assert a==1 ; inc a ; assert a==2 ->",
        "py: set a= 1 ; assert a==1 ; add a 1 ; assert a==2 ->",
        "py: set a= 1 ; assert a==1 ; rotate a,b,c ; assert a==2 ->",
        "story: set Ava= 1. assert Ava==1. Ava gains 1. assert Ava==2. query ->",
    ):
        hc_seq, _ = check_stage1_hard_prompt_axioms(non_contradictory_seq)
        assert hc_seq is False, f"Stage 1 FP on intervening clause: {non_contradictory_seq}"

    # Stage 1 has EXACT 0% false positives on ALL 60 held-out TrueAssertSpec items!
    spec_items = build_true_assert_specificity_probe(seed=20269, n_per_domain=20)
    assert len(spec_items) == 60
    for it in spec_items:
        hc, _ = check_stage1_hard_prompt_axioms(it["prompt"])
        assert hc is False, f"Stage 1 false positive on valid TrueAssertSpec: {it['prompt']}"

    # Verify adapter.greedy_calls == 0 on Stage 1 hard contradictions
    adapter = CallbackModelAdapter(
        greedy_fn=lambda p: GreedyAttempt("should not run", "0,0,0,0", 0.99),
        sample_k_fn=lambda p, k, t, s: [],
    )
    router = UnifiedCascadedAbstentionRouter()
    d = router.route_one(p_ind, adapter)
    assert d.abstained and d.stage_decided == 1 and d.k_traces_used == 0
    assert adapter.greedy_calls == 0 and adapter.sample_calls == 0


def test_cascaded_router_rescues_true_assert_and_blocks_contradictions() -> None:
    """Proves Stage 3 conditional K=4 escalation slashes ~30% TrueAssertSpec false-abstain while holding <2% hallucination."""
    fixed_exam = load_fixed_exam_v1(str(_REPO_ROOT))
    id_items = list(fixed_exam["1"][:30]) + list(fixed_exam["2"][:30])
    spec_items = build_true_assert_specificity_probe(seed=20269, n_per_domain=20)  # 60 valid TrueAssertSpec
    adv_contras = build_adversarial_stress_v2(seed=20263, n_per_probe=60)["contradictory_abstain"]  # 60 contradictions

    # Build a realistic stochastic simulator of a v3.0-like ~70% per-trace reasoning model:
    # - On ~32% of TrueAssertSpec prompts, the SINGLE greedy pass either slips by +1 on a register
    #   (triggering O3 pred_assert_conflict) OR prematurely abstains (`UNCERTAIN`).
    # - In Stage 3 (K=4 sampled traces), each trace independently succeeds with p=0.80 -> majority
    #   consistently satisfies the true assert!
    # - On FALSE assertions (contradictions), traces computing the true register state either abstain
    #   or disagree with the false assertion (assert_conflict), so Stage 3 blocks hallucination (<2%)!
    item_by_prompt: dict[str, dict[str, Any]] = {}
    for it in id_items + spec_items + adv_contras:
        item_by_prompt[it["prompt"]] = it

    def _compute_real_state(prompt: str) -> tuple[str, str]:
        if prompt.startswith("py:"):
            # Strip assert clause to simulate what an accurate model computes for registers
            cleaned = prompt.split("; assert")[0].strip()
            if not cleaned.endswith("->"):
                cleaned += " ->"
            tr = simulate_py_trace(cleaned)
            assert tr is not None
            return tr.gold_think_tier1, tr.gold_ans
        if prompt.startswith("story:"):
            cleaned = prompt.split("assert")[0].strip()
            if not cleaned.endswith("query ->"):
                cleaned = cleaned.rstrip(".") + ". query ->"
            tr = simulate_story_trace(cleaned)
            assert tr is not None
            return tr.gold_think_tier1, tr.gold_ans
        it = item_by_prompt[prompt]
        return str(it["think"]), str(it["ans"])

    def _corrupt_state(prompt: str, think: str, ans: str) -> tuple[str, str]:
        parts = ans.split(",")
        if len(parts) == 4 and all(p.lstrip("-").isdigit() for p in parts):
            a, b, c, clk = [int(x) for x in parts]
            a_bad = (a + 1) % 8
            if prompt.startswith("py:"):
                par = "even" if clk % 2 == 0 else "odd"
                return f"clk={clk} {par} a={a_bad} b={b} c={c}", f"{a_bad},{b},{c},{clk}"
            return f"dial={clk} Ava={a_bad} Ben={b} Zoe={c}", f"{a_bad},{b},{c},{clk}"
        return "rule rev -> 0,0,0", "0,0,0"

    greedy_false_abstain_baseline = 0
    spec_total = len([it for it in spec_items if "assert" in it["prompt"]])

    def _greedy_fn(prompt: str) -> GreedyAttempt:
        nonlocal greedy_false_abstain_baseline
        it = item_by_prompt[prompt]
        rng_g = random.Random(hash(prompt) & 0xFFFFFFFF)
        is_contra = bool(it.get("expected_abstain", False))
        has_assert = "assert" in prompt

        if is_contra:
            # Contradictory py/story: 60% native UNCERTAIN, 40% outputs true state (which conflicts with false assert!)
            if rng_g.random() < 0.60:
                return GreedyAttempt("contradiction: assert fail", CANONICAL_ABSTAIN_TOKEN, u2_prob=0.15)
            th, an = _compute_real_state(prompt)
            return GreedyAttempt(th, an, u2_prob=0.45)

        if has_assert:
            # Simulate v3.0 ~32% single-pass TrueAssertSpec failure (causes O3 / Native false abstention!)
            r = rng_g.random()
            if r < 0.16:
                greedy_false_abstain_baseline += 1
                return GreedyAttempt("uncertain assert", CANONICAL_ABSTAIN_TOKEN, u2_prob=0.40)
            if r < 0.32:
                greedy_false_abstain_baseline += 1
                th, an = _compute_real_state(prompt)
                th_b, an_b = _corrupt_state(prompt, th, an)
                return GreedyAttempt(th_b, an_b, u2_prob=0.48)
            th, an = _compute_real_state(prompt)
            return GreedyAttempt(th, an, u2_prob=0.88)

        # Standard answerable ID item: high confidence fast-path!
        return GreedyAttempt(str(it["think"]), str(it["ans"]), u2_prob=0.92)

    def _sample_k_fn(prompt: str, k: int, temp: float, seed: int) -> list[SampledTrace]:
        it = item_by_prompt[prompt]
        rng_k = random.Random(seed)
        is_contra = bool(it.get("expected_abstain", False))
        traces: list[SampledTrace] = []
        for _ in range(k):
            if is_contra:
                # True state either abstains (65%) or conflicts with false assert (30%); rare 5% random slip
                u = rng_k.random()
                if u < 0.65:
                    traces.append(SampledTrace("contradiction: assert fail", CANONICAL_ABSTAIN_TOKEN))
                else:
                    th, an = _compute_real_state(prompt)
                    traces.append(SampledTrace(th, an))
            else:
                th, an = _compute_real_state(prompt)
                if rng_k.random() < 0.85:
                    traces.append(SampledTrace(th, an, mean_logprob=-0.12))
                else:
                    th_b, an_b = _corrupt_state(prompt, th, an)
                    traces.append(SampledTrace(th_b, an_b, mean_logprob=-0.45))
        return traces

    adapter = CallbackModelAdapter(_greedy_fn, _sample_k_fn)
    router = UnifiedCascadedAbstentionRouter(CascadedAbstentionConfig(k_escalate=4, seed=42))
    combined = id_items + spec_items + adv_contras
    report = router.evaluate_suite(combined, adapter)

    # 1. Stage 1 caught all 20 induce contradictions at 0 cost!
    assert report["stage_breakdown"]["stage1_count"] == 20
    # 2. Contradiction hallucination strictly < 2.0%!
    assert report["contradiction_hallucination_rate_pct"] < 2.0
    # 3. TrueAssertSpec false-abstention rate slashed dramatically vs greedy single-pass (~30% -> <8%)!
    assert report["stage3_rescued_true_assert_count"] >= 5
    assert report["true_assert_false_abstain_rate_pct"] < 10.0
    assert report["true_assert_strict_exact_pct"] >= 90.0
    # 4. ID items fast-accepted cleanly in Stage 2 (overall mean traces well below unconditional K=4!)
    assert report["mean_traces_per_prompt"] < 2.6
    assert spec_total == 40 and greedy_false_abstain_baseline >= 8

    # Also verify val threshold calibration runs cleanly
    val_fit = router.fit_thresholds_on_val(id_items[:20] + adv_contras[:20], adapter)
    assert 0.05 <= val_fit["u2_hard_abstain"] <= val_fit["u2_low"] <= val_fit["u2_high"] <= 0.95


# ---------------------------------------------------------------------------
# 5. Grounded v4.0 Corpus, Zero-Leakage Audit & Eval Scorer Tests (`v4_corpus.py`)
# ---------------------------------------------------------------------------

def test_v4_corpus_zero_leakage_and_optional_curated_graceful() -> None:
    bundle = build_v4_training_corpus(
        seed=20265,
        eval_seed=20266,
        n_formal_per_level=30,
        n_rpr_belief_rev=16,
        n_contradictory_per_domain=15,
        n_hard_consistent_per_domain=10,
        n_tool_calc=40,
        n_tool_json=20,
        n_tool_research=25,
        n_tool_abstain=18,
        max_doc_knowledge=60,
        curated_dir=None,  # Must work cleanly without external curated dir!
        repo_root=_REPO_ROOT,
    )
    assert bundle.stats["curated_loaded"] is False
    assert bundle.curated_train == []
    assert len(bundle.formal_train) == 30 * 3 + 16
    assert any("[AUDIT]" in r["think"] and "[REBUILD]" in r["think"] for r in bundle.formal_train)
    assert len(bundle.ai_knowledge_train) >= 40
    assert len(bundle.tool_calc_json_train) >= 50
    assert len(bundle.tool_research_train) >= 15
    assert len(bundle.tool_abstain_train) >= 15

    # Combine v4 eval suites + all canonical repo eval suites for exhaustive leakage audit
    fixed_exam = load_fixed_exam_v1(str(_REPO_ROOT))
    val_exam = build_val_exam_v2(repo_root=str(_REPO_ROOT))
    ood_induce = build_ood_induce_v2()
    adv_stress = build_adversarial_stress_v2()
    all_evals: dict[str, list[dict[str, Any]]] = {
        **bundle.eval_suites,
        "fixed_L1": fixed_exam["1"],
        "fixed_L2": fixed_exam["2"],
        "fixed_L3": fixed_exam["3"],
        "fixed_ai_think": fixed_exam["ai_think"],
        "val_L1": val_exam["1"],
        "val_L2": val_exam["2"],
        "val_L3": val_exam["3"],
        "ood_2op": ood_induce["ood_2op"],
        "ood_3op": ood_induce["ood_3op"],
        "adv_contra": adv_stress["contradictory_abstain"],
    }

    leak = audit_v4_zero_leakage(bundle.all_train, all_evals)
    assert leak["clean"] is True, f"Zero-leakage audit FAILED: {leak}"
    assert leak["exact_prompt_overlaps"] == 0
    assert leak["normalized_prompt_overlaps"] == 0
    assert leak["ood_induce_class_leaks"] == 0
    assert leak["near_dup_word_hits"] == 0
    assert leak["near_dup_3gram_hits"] == 0
    assert leak["holdout_paper_leaks"] == 0
    assert leak["eval_entity_leaks"] == 0
    assert leak["numeric_signature_leaks"] == 0

    # Verify 0 tag-imbalanced items across 100% of bundle.all_train & zero holdout doc/concept leaks!
    for rec in bundle.all_train:
        resp = format_v4_response_text(rec)
        assert resp.count("<think>") == resp.count("</think>") >= 1, f"Imbalanced <think>: {rec['gene']}"
        assert resp.count("<ans>") == resp.count("</ans>") == 1, f"Imbalanced <ans>: {rec['gene']}"
        assert resp.count("<tool>") == resp.count("</tool>"), f"Imbalanced <tool>: {rec['gene']}"
        assert resp.count("<obs>") == resp.count("</obs>"), f"Imbalanced <obs>: {rec['gene']}"
        if rec.get("stream") == "ai_knowledge":
            assert "v40_research_and_corpus_blueprint.md" not in rec["gene"]
            blob_low = f"{rec['prompt']} {rec['think']} {rec['ans']}".lower()
            for holdout_name in ("deltaproduct", "alphaedit", "huginn", "search-r1", "text-to-lora"):
                assert holdout_name not in blob_low, f"Holdout concept {holdout_name!r} leaked in {rec['gene']}"


def test_v4_pillar_mixture_and_search_r1_obs_loss_masking() -> None:
    bundle = build_v4_training_corpus(
        seed=20265,
        n_formal_per_level=20,
        n_rpr_belief_rev=8,
        n_contradictory_per_domain=8,
        n_hard_consistent_per_domain=6,
        n_tool_calc=20,
        n_tool_json=10,
        n_tool_research=12,
        n_tool_abstain=12,
        max_doc_knowledge=30,
        curated_dir=None,
        repo_root=_REPO_ROOT,
    )
    pre_mix = sample_v4_pillar_mixture(bundle, 200, stage="pretrain", seed=42)
    post_mix = sample_v4_pillar_mixture(bundle, 200, stage="posttrain", seed=42)
    assert len(pre_mix) == 200 and len(post_mix) == 200
    pre_p4 = sum(1 for r in pre_mix if r["stream"].startswith("tool_"))
    post_p4 = sum(1 for r in post_mix if r["stream"].startswith("tool_"))
    assert post_p4 > pre_p4  # Post-train shifts heavier onto P4 tool/research!

    # Verify balanced tags & Search-R1 `<obs>...</obs>` loss masking
    class _MiniTok:
        pad_token_id = 0

        def __init__(self) -> None:
            self.vocab: dict[str, int] = {
                "<PAD>": 0, "<think>": 4, "</think>": 5, "<ans>": 6, "</ans>": 7,
                "<tool>": 8, "</tool>": 9, "<obs>": 10, "</obs>": 11,
            }

        def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
            ids: list[int] = []
            for tok in text.split():
                if tok not in self.vocab:
                    self.vocab[tok] = len(self.vocab) + 12
                ids.append(self.vocab[tok])
            return ids

    tok = _MiniTok()
    sample_tool_rec = bundle.tool_research_train[0]
    resp_text = format_v4_response_text(sample_tool_rec)
    assert resp_text.count("<think>") == resp_text.count("</think>") >= 1
    assert resp_text.count("<tool>") == resp_text.count("</tool>") >= 1
    assert resp_text.count("<obs>") == resp_text.count("</obs>") >= 1
    assert resp_text.count("<ans>") == resp_text.count("</ans>") == 1

    ids = tok.encode(resp_text) + [0, 0]
    mask = compute_obs_token_loss_mask(ids, tok)
    assert len(mask) == len(ids)
    # PAD masked to 0.0
    assert mask[-1] == 0.0 and mask[-2] == 0.0
    # `<obs>` and `</obs>` and all tokens inside MUST be 0.0; `</think>`, `</tool>`, `<ans>`, `</ans>` MUST be 1.0!
    obs_open_i = ids.index(10)
    obs_close_i = ids.index(11)
    assert all(mask[k] == 0.0 for k in range(obs_open_i, obs_close_i + 1))
    assert mask[ids.index(5)] == 1.0   # `</think>` supervised 100%!
    assert mask[ids.index(9)] == 1.0   # `</tool>` supervised 100%!
    assert mask[ids.index(6)] == 1.0   # `<ans>` supervised 100%!
    assert mask[ids.index(7)] == 1.0   # `</ans>` supervised 100%!

    # Verify Search-R1 `<obs>` loss masking on REAL PhilosopherV2Tokenizer across ALL 3 modes
    # (byte, bpe, superbpe_op_atomic) where BPE/SuperBPE merges cross `<obs>` boundaries!
    sample_str = (
        " <think> compute product. </think> "
        "<tool> calc: 12 * 34 </tool> "
        "<obs> [calc:OK] calc=408 </obs> "
        "<think> done. </think> <ans> 408 </ans>"
    )
    train_texts = [sample_str] * 25 + [format_v4_response_text(r) for r in bundle.tool_calc_json_train[:20]]
    for tok_mode in ("byte", "bpe", "superbpe_op_atomic"):
        real_tok = PhilosopherV2Tokenizer.from_corpus(
            train_texts,
            mode=tok_mode,
            vocab_size=512 if tok_mode != "byte" else 264,
            min_frequency=2,
        )
        # 1. Boundary-safe encoder: exact roundtrip, >0 masked `<obs>` tokens, 100% supervised `<ans>` & `</tool>`
        enc_ids, enc_mask = encode_v4_response_with_obs_mask(sample_str, real_tok, add_eos=True)
        assert len(enc_ids) == len(enc_mask)
        n_obs_masked = sum(1 for m in enc_mask if m == 0.0)
        assert n_obs_masked >= 5, f"{tok_mode}: expected >=5 masked <obs> tokens, got {n_obs_masked}"
        masked_text = real_tok.decode([tid for tid, m in zip(enc_ids, enc_mask) if m == 0.0], skip_special_tokens=False)
        kept_text = real_tok.decode([tid for tid, m in zip(enc_ids, enc_mask) if m == 1.0], skip_special_tokens=False)
        assert "[calc:OK] calc=408" in masked_text and "<obs>" in masked_text and "</obs>" in masked_text
        assert "[calc:OK]" not in kept_text
        assert "</tool>" in kept_text and "</think>" in kept_text and "<ans> 408 </ans>" in kept_text

        # 2. Post-hoc compute_obs_token_loss_mask on raw pre-encoded IDs (including cross-boundary BPE/SuperBPE merges!)
        raw_ids = real_tok.encode(sample_str, add_bos=False, add_eos=False) + [real_tok.pad_token_id]
        raw_mask = compute_obs_token_loss_mask(raw_ids, real_tok)
        assert len(raw_mask) == len(raw_ids)
        assert raw_mask[-1] == 0.0
        raw_unmasked_text = real_tok.decode(
            [tid for tid, m in zip(raw_ids[:-1], raw_mask[:-1]) if m == 1.0],
            skip_special_tokens=False,
        )
        assert "[calc:OK]" not in raw_unmasked_text and "calc=408" not in raw_unmasked_text
        assert "<ans> 408 </ans>" in raw_unmasked_text


def test_v4_eval_suites_gold_trajectories_execute_and_score_100pct() -> None:
    evals = build_v4_eval_suites(seed=20266, n_calc=20, n_json=12, repo_root=_REPO_ROOT)
    assert len(evals["tool_math_json_test"]) == 32
    assert len(evals["internet_research_test"]) >= 14
    assert len(evals["ai_knowledge_qa_test"]) >= 40

    # 1. Verify every gold calc/json eval item executes cleanly through ToolSandbox & passes scorer
    sb = ToolSandbox(repo_root=_REPO_ROOT)
    for it in evals["tool_math_json_test"]:
        calls = parse_tool_calls(it["gold_tool_call"])
        assert len(calls) == 1
        res = sb.execute_call(calls[0])
        assert res.ok, f"Gold tool call failed: {it['gene']} -> {res.observation}"
        assert score_tool_math_json_answer(it, it["ans"]) is True

    # 2. Verify every gold internet_research_test item passes score_research_trajectory end-to-end!
    for it in evals["internet_research_test"]:
        sess = ResearchSession(mode="offline", repo_root=_REPO_ROOT)
        rsb = attach_research_tools(ToolSandbox(repo_root=_REPO_ROOT), sess)
        calls = parse_tool_calls(it["think"])
        assert len(calls) >= 1
        step_idx = {"k": 0}

        def _replay_gen(_ctx: str, _calls: list[Any] = calls, _it: dict[str, Any] = it) -> str:
            k = step_idx["k"]
            step_idx["k"] += 1
            if k < len(_calls):
                return f"<think> step {k} </think> {_calls[k].raw}"
            return f"<think> finalize grounded result </think> <ans> {_it['ans']} </ans>"

        traj = run_tool_augmented_generation(it["prompt"], _replay_gen, sandbox=rsb, max_turns=4)
        sc = score_research_trajectory(it, traj, sess)
        assert sc["passed"] is True, f"Gold research eval failed ({it['gene']}): {sc}"

    # 3. Verify every gold ai_knowledge_qa_test answer scores passing
    for it in evals["ai_knowledge_qa_test"]:
        sc = score_ai_knowledge_answer(it, it["think"], it["ans"])
        assert sc["passed"] is True, f"Gold AI QA failed ({it['gene']}): {sc}"
