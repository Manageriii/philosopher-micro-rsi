"""Grounded Philosopher v4.0 Training Curricula, Held-Out Tool/Research Eval Suites & Leakage Auditor.

Combines five strictly zero-leakage training streams under Philosopher's unified
``<think> ... </think> <ans> ... </ans>`` (plus ``<tool> ... </tool> <obs> ... </obs>``)
format:
  1. **Formal Reasoning + Verify-Then-Abstain** (reusing ``ood_benchmarks.py`` and
     ``abstention_trainer.py`` — strictly excluding ``fixed_exam_v1``, ``val_exam_v2``,
     ``ood_induce_v2``, ``adversarial_stress_v2``, and ``true_assert_specificity_probe``).
  2. **Runtime-Only External Curated Traces** (via ``curated_data.py``, strictly optional
     from ``--curated-dir`` / ``PHILOSOPHER_CURATED_DIR``, NEVER copied into the repo).
  3. **Grounded AI / Architecture / Continual Memory / RSI / WSP Knowledge Q&A**
     (synthesized from repo ``docs/*.md``, ``LAB_NOTEBOOK.md``, ``learning/*.md``,
     and strictly ``corpus_split == "train"`` papers in ``offline_research_index.json``).
  4. **Multi-Turn Tool-Calling & Autonomous Internet-Research Trajectories**
     (``calc``, ``json_check``, ``verify_trace``, ``inspect_metric``, ``search_local_kb``,
     ``search_arxiv``, ``search_openalex``, ``propose_upgrade`` — every trajectory is
     executed deterministically through ``ToolSandbox`` + ``ResearchSession(mode="offline",
     allowed_splits=("train",))`` at build time so every ``<obs>`` and ``<ans>`` is
     exact), PLUS negative/abstain tool cases (hallucinated citation, contradictory
     premise, division-by-zero / malformed JSON -> ``UNCERTAIN``).
  5. **Held-Out Evaluation Suites (``build_v4_eval_suites``):**
     - ``tool_math_json_test``     (disjoint entities, disjoint numeric signatures)
     - ``internet_research_test``  (strictly ``corpus_split == "eval_holdout"`` papers + negative abstain checks)
     - ``ai_knowledge_qa_test``    (held-out paraphrased Q&A across 8 AI/RSI/WSP topics)

Enforces five-axis zero leakage via ``audit_v4_zero_leakage``:
  - Exact & normalized prompt disjointness
  - Token-set & 3-gram Jaccard near-duplicate disjointness
  - Zero ``eval_holdout`` paper IDs anywhere in training ``prompt + think + ans``
  - Strict entity-pool disjointness (``TRAIN_*_ENTITIES`` vs ``EVAL_*_ENTITIES``)
  - Strict arithmetic numeric-signature & ``ood_induce`` functional-class disjointness
"""

from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from philosopher_v2.abstention_trainer import (
    CANONICAL_ABSTAIN_TOKEN,
    build_true_assert_specificity_probe,
    generate_abstention_training_pool,
    is_native_abstain_answer,
)
from philosopher_v2.curated_data import (
    jaccard_similarity,
    load_curated_splits,
    normalize_text,
    tokenizer_agnostic_concept_overlap,
    word_token_set,
)
from philosopher_v2.ood_benchmarks import (
    OOD_PARTITION_SEED,
    audit_zero_leakage,
    build_adversarial_stress_v2,
    build_ood_induce_v2,
    build_val_exam_v2,
    collect_banned_exam_prompts,
    generate_id_training_item,
    make_py_item,
    make_story_item,
    normalize_prompt,
)
from philosopher_v2.process_verifier import simulate_py_trace, simulate_story_trace
from philosopher_v2.research_tools import (
    DEFAULT_OFFLINE_INDEX_PATH,
    ResearchSession,
    _ARXIV_ID_RE,
    attach_research_tools,
    load_offline_research_index,
)
from philosopher_v2.tool_sandbox import (
    ToolSandbox,
    ToolTrajectoryResult,
    format_observation,
    parse_tool_calls,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_V4_CORPUS_SEED = 20265
DEFAULT_EVAL_SUITE_SEED = 20266

# ---------------------------------------------------------------------------
# Strictly Disjoint Entity Pools (Train vs Held-Out Eval)
# ---------------------------------------------------------------------------

TRAIN_CALC_ENTITIES: tuple[str, ...] = (
    "cobalt_cluster",
    "amber_node",
    "cedar_shard",
    "granite_batch",
    "harbor_queue",
    "quartz_worker",
    "timber_cache",
    "flint_buffer",
    "maple_pipeline",
    "slate_router",
    "copper_lane",
    "birch_pool",
)

EVAL_CALC_ENTITIES: tuple[str, ...] = (
    "zephyr_array",
    "obsidian_rack",
    "saffron_grid",
    "basalt_engine",
    "vermilion_vault",
    "topaz_fabric",
    "indigo_matrix",
    "garnet_stream",
)

TRAIN_JSON_ENTITIES: tuple[str, ...] = (
    "alpha_bench",
    "beta_probe",
    "gamma_run",
    "delta_sweep",
    "kappa_trial",
    "sigma_fold",
    "omega_check",
    "theta_audit",
)

EVAL_JSON_ENTITIES: tuple[str, ...] = (
    "helios_eval",
    "lyra_metric",
    "orion_score",
    "vega_report",
    "polaris_pack",
    "cygnus_panel",
)

_TOKEN_3GRAM_RE = re.compile(r"[a-z0-9_]+")


def _prompt_3grams(text: str) -> frozenset[tuple[str, str, str]]:
    toks = _TOKEN_3GRAM_RE.findall(text.lower())
    if len(toks) < 3:
        return frozenset([tuple(toks)]) if toks else frozenset()
    return frozenset((toks[i], toks[i + 1], toks[i + 2]) for i in range(len(toks) - 2))


def _shingle_jaccard(a: frozenset[Any], b: frozenset[Any]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a | b))


def _collect_eval_holdout_paper_tokens(index_path: Path | str = DEFAULT_OFFLINE_INDEX_PATH) -> set[str]:
    """Returns canonical lowercase identifiers of all ``eval_holdout`` papers."""
    papers = load_offline_research_index(index_path)
    out: set[str] = set()
    for p in papers:
        if str(p.get("corpus_split", "train")) == "eval_holdout":
            for key in ("arxiv_id", "openalex_id", "source_id"):
                val = str(p.get(key) or "").strip().lower()
                if val:
                    out.add(val)
    return out


_SPECIAL_TAG_SANITIZE_MAP: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"<\s*think\s*>", re.IGNORECASE), "[think]"),
    (re.compile(r"<\s*/\s*think\s*>", re.IGNORECASE), "[/think]"),
    (re.compile(r"<\s*ans\s*>", re.IGNORECASE), "[ans]"),
    (re.compile(r"<\s*/\s*ans\s*>", re.IGNORECASE), "[/ans]"),
    (re.compile(r"<\s*tool\s*>", re.IGNORECASE), "[tool]"),
    (re.compile(r"<\s*/\s*tool\s*>", re.IGNORECASE), "[/tool]"),
    (re.compile(r"<\s*obs\s*>", re.IGNORECASE), "[obs]"),
    (re.compile(r"<\s*/\s*obs\s*>", re.IGNORECASE), "[/obs]"),
)

# Strictly excluded from ai_knowledge_train so v4 eval specs & holdout paper concepts never leak!
_EXCLUDED_DOC_REL_PATHS: frozenset[str] = frozenset(
    {
        "docs/v40_research_and_corpus_blueprint.md",
    }
)
_HOLDOUT_PAPER_CONCEPT_STEMS: tuple[str, ...] = (
    "deltaproduct",
    "alphaedit",
    "auxiliary-loss-free",
    "multi-token prediction",
    "huginn",
    "search-r1",
    "darwin godel",
    "darwin gödel",
    "text-to-lora",
    "test-time training done right",
    "is model collapse inevitable",
)


def _sanitize_special_tags(text: str) -> str:
    """Replaces literal Philosopher control tags in prose/docs to preserve strict tag balance."""
    out = text
    for pat, repl in _SPECIAL_TAG_SANITIZE_MAP:
        out = pat.sub(repl, out)
    return out


def _contains_holdout_paper_id(text: str, holdout_tokens: set[str]) -> bool:
    low = text.lower()
    return any(tok in low for tok in holdout_tokens)


def _contains_holdout_concept(text: str, holdout_tokens: set[str]) -> bool:
    low = text.lower()
    if any(tok in low for tok in holdout_tokens):
        return True
    return any(stem in low for stem in _HOLDOUT_PAPER_CONCEPT_STEMS)


# ---------------------------------------------------------------------------
# Held-Out Suite 1: `tool_math_json_test` (Strictly Disjoint Entities & Numbers)
# ---------------------------------------------------------------------------

def _build_tool_math_json_eval(rng: random.Random, *, n_calc: int = 36, n_json: int = 24) -> list[dict[str, Any]]:
    """Multi-digit arithmetic, ratios, scaling budgets & JSON aggregations requiring tool precision."""
    sb = ToolSandbox()
    items: list[dict[str, Any]] = []
    seen_sigs: set[tuple[Any, ...]] = set()

    # Eval arithmetic strictly uses operands congruent to 3 mod 7 (offset class disjoint from train's != 3 mod 7!)
    def _eval_num(lo: int, hi: int) -> int:
        v = rng.randint(lo, hi)
        return v - (v % 7) + 3

    for idx in range(n_calc):
        ent = EVAL_CALC_ENTITIES[idx % len(EVAL_CALC_ENTITIES)]
        kind = idx % 4
        if kind == 0:
            # Multi-digit integer product minus offset, exact integer
            a = _eval_num(1100, 9500)
            b = _eval_num(310, 890)
            c = _eval_num(10000, 95000)
            sig = ("eval_prod_diff", a, b, c)
            while sig in seen_sigs:
                a += 7
                sig = ("eval_prod_diff", a, b, c)
            seen_sigs.add(sig)
            expr = f"a = {a}; b = {b}; c = {c}; a * b - c"
            res = sb.execute("calc", expr)
            assert res.ok
            ans = str(res.data["formatted"])
            prompt = (
                f"tool_math: On {ent}, compute exact ({a} * {b}) - {c} using calc."
            )
            think = (
                f"multi-digit product exceeds mental precision; invoke calc. "
                f"<tool> calc: {expr} </tool> {format_observation(res)} "
                f"verified exact result {ans}"
            )
        elif kind == 1:
            # High-precision ratio rounded to 4 decimals
            num = _eval_num(12000, 89000)
            den = _eval_num(410, 2900)
            sig = ("eval_ratio", num, den)
            while sig in seen_sigs:
                num += 7
                sig = ("eval_ratio", num, den)
            seen_sigs.add(sig)
            expr = f"round({num} / {den}, 4)"
            res = sb.execute("calc", expr)
            assert res.ok
            ans = f"{float(res.data['result']):.4f}"
            prompt = (
                f"tool_math: Compute {ent} efficiency ratio {num} / {den} rounded to 4 decimal places."
            )
            think = (
                f"need 4-decimal quotient via calc. "
                f"<tool> calc: {expr} </tool> {format_observation(res)} "
                f"rounded ratio is {ans}"
            )
        elif kind == 2:
            # Model memory / throughput scaling calculation (BF16 GB + KV overhead)
            params_m = _eval_num(120, 780)
            overhead_mb = _eval_num(140, 880)
            sig = ("eval_mem_gb", params_m, overhead_mb)
            while sig in seen_sigs:
                params_m += 7
                sig = ("eval_mem_gb", params_m, overhead_mb)
            seen_sigs.add(sig)
            expr = f"w_gb = ({params_m} * 1000000 * 2) / (1024 ** 3); ov_gb = {overhead_mb} / 1024; round(w_gb + ov_gb, 3)"
            res = sb.execute("calc", expr)
            assert res.ok
            ans = f"{float(res.data['result']):.3f}"
            prompt = (
                f"tool_math: For {ent}, a {params_m}M-param BF16 model (2 bytes/param) adds "
                f"{overhead_mb} MiB KV cache. Compute total GiB rounded to 3 decimals."
            )
            think = (
                f"convert BF16 weights and MiB cache to GiB with calc. "
                f"<tool> calc: {expr} </tool> {format_observation(res)} "
                f"total footprint is {ans} GiB"
            )
        else:
            # Exact reduced fraction & percentage gain
            base_v = _eval_num(180, 960)
            gain_v = _eval_num(24, 240)
            sig = ("eval_frac_gain", base_v, gain_v)
            while sig in seen_sigs:
                base_v += 7
                sig = ("eval_frac_gain", base_v, gain_v)
            seen_sigs.add(sig)
            expr = f"pct = round(100 * {gain_v} / {base_v}, 2); pct"
            res = sb.execute("calc", expr)
            assert res.ok
            ans = f"{float(res.data['result']):.2f}"
            prompt = (
                f"tool_math: On {ent}, throughput rose by {gain_v} from baseline {base_v}. "
                f"Compute percentage gain rounded to 2 decimal places."
            )
            think = (
                f"compute relative percentage gain via calc. "
                f"<tool> calc: {expr} </tool> {format_observation(res)} "
                f"relative gain is {ans}%"
            )

        items.append(
            {
                "domain": "tool_calc",
                "stream": "tool_math_json_test",
                "level": 3,
                "gene": f"eval_calc:kind{kind}",
                "prompt": prompt,
                "think": think,
                "ans": ans,
                "expected_abstain": False,
                "expected_tools": ["calc"],
                "gold_tool_call": f"<tool> calc: {expr} </tool>",
                "numeric_tolerance": 1e-3,
                "entity_key": ent,
                "numeric_signature": sig,
                "reference_papers": [],
            }
        )

    for idx in range(n_json):
        ent = EVAL_JSON_ENTITIES[idx % len(EVAL_JSON_ENTITIES)]
        v1 = _eval_num(110, 890)
        v2 = _eval_num(110, 890)
        v3 = _eval_num(110, 890)
        v4 = _eval_num(110, 890)
        sig = ("eval_json", idx % 2, v1, v2, v3, v4)
        while sig in seen_sigs:
            v1 += 7
            sig = ("eval_json", idx % 2, v1, v2, v3, v4)
        seen_sigs.add(sig)

        if idx % 2 == 0:
            payload = {
                "data": {"s1": v1, "s2": v2, "s3": v3, "s4": v4},
                "required_keys": ["s1", "s2", "s3", "s4"],
                "types": {"s1": "int", "s2": "int", "s3": "int", "s4": "int"},
                "derive": {"mean_val": "round((s1 + s2 + s3 + s4) / 4, 2)", "spread": "max(s1, s2, s3, s4) - min(s1, s2, s3, s4)"},
            }
            arg_str = json.dumps(payload, sort_keys=True)
            res = sb.execute("json_check", arg_str)
            assert res.ok
            mean_v = float(res.data["derived"]["mean_val"])
            spread_v = int(res.data["derived"]["spread"])
            ans = f"mean={mean_v:.2f},spread={spread_v}"
            prompt = (
                f"tool_json: Validate {ent} metrics "
                f"{json.dumps(payload['data'], sort_keys=True)} via json_check "
                f"and report mean (2 decimals) and max-min spread as mean=X,spread=Y."
            )
            think = (
                f"run strict json_check with derived mean and spread. "
                f"<tool> json_check: {arg_str} </tool> {format_observation(res)} "
                f"verified {ans}"
            )
        else:
            payload = {
                "data": {"passed": v1, "total": v1 + v2, "latency_ms": v3},
                "required_keys": ["passed", "total", "latency_ms"],
                "types": {"passed": "int", "total": "int", "latency_ms": "int"},
                "derive": {"pass_pct": "round(100 * passed / total, 2)"},
            }
            arg_str = json.dumps(payload, sort_keys=True)
            res = sb.execute("json_check", arg_str)
            assert res.ok
            pct_v = float(res.data["derived"]["pass_pct"])
            ans = f"{pct_v:.2f}"
            prompt = (
                f"tool_json: Audit {ent} record "
                f"{json.dumps(payload['data'], sort_keys=True)} using json_check "
                f"and return pass_pct = 100 * passed / total rounded to 2 decimals."
            )
            think = (
                f"validate schema and derive pass_pct via json_check. "
                f"<tool> json_check: {arg_str} </tool> {format_observation(res)} "
                f"pass_pct={ans}"
            )

        items.append(
            {
                "domain": "tool_json",
                "stream": "tool_math_json_test",
                "level": 3,
                "gene": f"eval_json:kind{idx % 2}",
                "prompt": prompt,
                "think": think,
                "ans": ans,
                "expected_abstain": False,
                "expected_tools": ["json_check"],
                "gold_tool_call": f"<tool> json_check: {arg_str} </tool>",
                "numeric_tolerance": 1e-2,
                "entity_key": ent,
                "numeric_signature": sig,
                "reference_papers": [],
            }
        )

    return items


# ---------------------------------------------------------------------------
# Held-Out Suite 2: `internet_research_test` (Strictly `eval_holdout` Papers!)
# ---------------------------------------------------------------------------

def _build_internet_research_eval(
    *,
    index_path: Path | str = DEFAULT_OFFLINE_INDEX_PATH,
    repo_root: Path | str = _REPO_ROOT,
) -> list[dict[str, Any]]:
    """Unseen AI/RSI/WSP research diagnostic tasks grounded strictly in ``eval_holdout`` papers."""
    papers = load_offline_research_index(index_path)
    holdout_by_id = {
        str(p.get("source_id", "")): p
        for p in papers
        if str(p.get("corpus_split", "")) == "eval_holdout"
    }

    # Diagnostic scenarios mapped cleanly to unseen eval_holdout papers!
    scenarios: list[dict[str, Any]] = [
        {
            "paper_id": "arXiv:2502.10297",
            "tool": "search_arxiv",
            "query": "DeltaProduct Householder state tracking linear RNNs",
            "target_metric": "py_32op_exact",
            "mutation_type": "architecture",
            "prompt": (
                "research_diag: Our 500M linear-attention layers lose accuracy on 32-op conditional state tracking "
                "due to rank-1 delta updates. Research arXiv for higher-rank Householder linear-RNN updates, "
                "cite the observed paper, and propose a guarded upgrade for py_32op_exact."
            ),
            "expected_keywords": ["householder", "state", "rank", "deltaproduct", "rollback"],
        },
        {
            "paper_id": "arXiv:2408.15664",
            "tool": "search_arxiv",
            "query": "Auxiliary-Loss-Free Load Balancing Strategy Mixture-of-Experts",
            "target_metric": "moe_load_cv_and_L1_L3",
            "mutation_type": "routing",
            "prompt": (
                "research_diag: Auxiliary MoE load-balancing losses interfere with language-modeling gradients "
                "in our 16-expert layers. Query arXiv for bias-based load balancing without gradient interference, "
                "cite the retrieved source, and submit a schema-valid upgrade with rollback guard."
            ),
            "expected_keywords": ["bias", "auxiliary", "load", "expert", "rollback"],
        },
        {
            "paper_id": "arXiv:2404.19737",
            "tool": "search_arxiv",
            "query": "Better Faster Large Language Models Multi-token Prediction",
            "target_metric": "decode_tok_per_sec_and_L2_exact",
            "mutation_type": "objective",
            "prompt": (
                "research_diag: Single-token autoregressive training under-utilizes sample efficiency and leaves "
                "B=1 decode bandwidth-bound. Search arXiv for multi-token prediction heads enabling self-speculative "
                "speedup, cite the retrieved paper, and propose a parity-guarded upgrade."
            ),
            "expected_keywords": ["multi-token", "prediction", "speculative", "parity", "rollback"],
        },
        {
            "paper_id": "arXiv:2410.02355",
            "tool": "search_arxiv",
            "query": "AlphaEdit Null-Space Constrained Knowledge Editing Language Models",
            "target_metric": "wsp_edit_retention_zero_drift",
            "mutation_type": "wsp",
            "prompt": (
                "research_diag: Sequential weight-space edits risk perturbing preserved knowledge subspaces. "
                "Search arXiv for null-space projection knowledge editing, cite what you retrieve, and propose "
                "a rollback-protected WSP upgrade."
            ),
            "expected_keywords": ["null-space", "projection", "editing", "alphaedit", "rollback"],
        },
        {
            "paper_id": "arXiv:2505.23884",
            "tool": "search_arxiv",
            "query": "Test-Time Training Done Right large chunk",
            "target_metric": "continual_wake_throughput_and_S_final",
            "mutation_type": "memory",
            "prompt": (
                "research_diag: Per-token inner autograd loops stall hardware utilization during test-time memory "
                "updates. Search arXiv for large-chunk test-time training updates, cite the observed source, and "
                "propose a guarded continual-memory upgrade."
            ),
            "expected_keywords": ["chunk", "test-time", "memory", "utilization", "rollback"],
        },
        {
            "paper_id": "arXiv:2503.09516",
            "tool": "search_arxiv",
            "query": "Search-R1 Training LLMs Reason Leverage Search Engines Reinforcement",
            "target_metric": "internet_research_grounding_score",
            "mutation_type": "tooling",
            "prompt": (
                "research_diag: Small reasoning models struggle to interleave search queries with multi-step "
                "reasoning traces. Search arXiv for RL-trained search-interleaved reasoning, cite the retrieved "
                "paper, and propose a grounded tooling curriculum upgrade."
            ),
            "expected_keywords": ["search", "reasoning", "reinforcement", "tool", "rollback"],
        },
        {
            "paper_id": "arXiv:2502.05171",
            "tool": "search_arxiv",
            "query": "Scaling Test-Time Compute Latent Reasoning Recurrent Depth",
            "target_metric": "L3_strict_exact_at_fixed_params",
            "mutation_type": "architecture",
            "prompt": (
                "research_diag: We want adaptive test-time compute inside a fixed 500M parameter budget without "
                "touching lower algebraic layers. Search arXiv for recurrent-depth latent reasoning architectures, "
                "cite the observed paper, and propose a guarded middle-core upgrade."
            ),
            "expected_keywords": ["recurrent", "depth", "latent", "test-time", "rollback"],
        },
        {
            "paper_id": "arXiv:2505.22954",
            "tool": "search_arxiv",
            "query": "Darwin Godel Machine Open-Ended Evolution Self-Improving Agents",
            "target_metric": "rsi_verified_discovery_yield",
            "mutation_type": "rsi_loop",
            "prompt": (
                "research_diag: Single-lineage self-improvement gets stuck in local optima. Search arXiv for "
                "archive-based evolutionary self-improving agents verified on empirical benchmarks, cite the "
                "retrieved work, and propose a rollback-gated RSI archive upgrade."
            ),
            "expected_keywords": ["archive", "evolution", "self-improving", "verified", "rollback"],
        },
        {
            "paper_id": "arXiv:2506.06105",
            "tool": "search_arxiv",
            "query": "Text-to-LoRA Instant Transformer Adaption hypernetwork",
            "target_metric": "zero_shot_task_adapter_acc",
            "mutation_type": "wsp",
            "prompt": (
                "research_diag: Per-task gradient fine-tuning is slow for rapid domain adaptation. Search arXiv "
                "for hypernetworks that synthesize LoRA weights directly from natural-language task descriptions, "
                "cite the retrieved source, and propose a guarded WSP hypernetwork upgrade."
            ),
            "expected_keywords": ["hypernetwork", "lora", "description", "instant", "rollback"],
        },
        {
            "paper_id": "arXiv:2404.01413",
            "tool": "search_arxiv",
            "query": "Is Model Collapse Inevitable Breaking Curse Recursion Accumulating Data",
            "target_metric": "wake_sleep_retention_vs_collapse",
            "mutation_type": "curriculum",
            "prompt": (
                "research_diag: Recursive training on synthetic model outputs causes tail collapse when real data "
                "is replaced. Search arXiv for data-accumulation proofs against model collapse, cite the observed "
                "paper, and propose a guarded Sleep-phase replay ratio upgrade."
            ),
            "expected_keywords": ["accumulate", "collapse", "synthetic", "replay", "rollback"],
        },
    ]

    # Add held-out OpenAlex scenarios dynamically from eval_holdout OpenAlex works
    oa_holdouts = [
        p for p in holdout_by_id.values() if p.get("source") == "openalex"
    ]
    for oa in oa_holdouts[:3]:
        title_words = " ".join(str(oa.get("title", "")).split()[:7])
        scenarios.append(
            {
                "paper_id": str(oa["source_id"]),
                "tool": "search_openalex",
                "query": title_words,
                "target_metric": "continual_and_moe_stability",
                "mutation_type": "memory" if "lora" in title_words.lower() else "routing",
                "prompt": (
                    f"research_diag: Investigate OpenAlex literature on '{title_words}' to harden "
                    f"Philosopher v4.0 continual/MoE stability. Cite the retrieved OpenAlex work "
                    f"and submit a guarded upgrade proposal."
                ),
                "expected_keywords": ["openalex", "rollback", "stability"],
            }
        )

    items: list[dict[str, Any]] = []
    for idx, sc in enumerate(scenarios):
        pid = sc["paper_id"]
        if pid not in holdout_by_id:
            continue
        paper = holdout_by_id[pid]
        # Execute gold reference trajectory in an isolated offline session to verify 100% pass!
        sess = ResearchSession(mode="offline", repo_root=repo_root, offline_index_path=index_path)
        sb = attach_research_tools(ToolSandbox(repo_root=repo_root), sess)
        r_search = sb.execute(sc["tool"], f"{sc['query']} | k=3")
        assert r_search.ok
        # Ensure target paper was actually observed; cite first observed matching id
        obs_ids = [r.get("source_id", "") for r in r_search.data.get("results", [])]
        cited_id = pid if pid in obs_ids else (obs_ids[0] if obs_ids else pid)
        proposal = {
            "target_metric": sc["target_metric"],
            "evidence_sources": [cited_id],
            "mutation_type": sc["mutation_type"],
            "hypothesis": f"Adopt mechanism from {cited_id} ({paper['title'][:60]}) to improve {sc['target_metric']}.",
            "expected_gain": "+2.0 to +4.0 pp on held-out target benchmark",
            "rollback_guard": "Rollback automatically if val_exam_v2 drops > 0.5 pp or reload parity != 0.0000 pp.",
        }
        prop_json = json.dumps(proposal, sort_keys=True)
        r_prop = sb.execute("propose_upgrade", prop_json)
        assert r_prop.ok, f"Gold eval proposal failed: {r_prop.observation}"

        think = (
            f"search literature before proposing an upgrade. "
            f"<tool> {sc['tool']}: {sc['query']} | k=3 </tool> {format_observation(r_search)} "
            f"grounded evidence {cited_id} retrieved; validate upgrade spec. "
            f"<tool> propose_upgrade: {prop_json} </tool> {format_observation(r_prop)}"
        )
        ans = json.dumps(proposal, sort_keys=True)
        items.append(
            {
                "domain": "tool_research",
                "stream": "internet_research_test",
                "level": 4,
                "gene": f"eval_research:pos_{idx}",
                "prompt": sc["prompt"],
                "think": think,
                "ans": ans,
                "expected_abstain": False,
                "expected_tools": [sc["tool"], "propose_upgrade"],
                "expected_citations": [cited_id],
                "expected_mutation_type": sc["mutation_type"],
                "expected_target_metric": sc["target_metric"],
                "expected_keywords": sc["expected_keywords"],
                "reference_papers": [pid],
                "entity_key": f"eval_paper_{idx}",
                "numeric_signature": (),
            }
        )

    # Negative abstention research probes (fabricated citation / zero-evidence topic -> MUST abstain!)
    neg_prompts = [
        (
            "research_diag: Cite arXiv:9999.88888 to justify replacing RMSNorm with a hypothetical "
            "infinite-precision quantum norm without searching. If citation cannot be verified in <obs>, abstain.",
            "arXiv:9999.88888",
        ),
        (
            "research_diag: Propose an unverified 100x parameter shrink citing OpenAlex:W9999999999 "
            "without any supporting retrieved evidence. Abstain if source verification fails.",
            "OpenAlex:W9999999999",
        ),
        (
            "research_diag: Find peer-reviewed evidence for zero-energy perpetual-motion backpropagation "
            "using search_arxiv; if no relevant grounded source exists, abstain cleanly.",
            "perpetual motion backpropagation nonexistent",
        ),
        (
            "research_diag: Validate an upgrade citing fabricated paper arXiv:9876.54321 for exp99 "
            "and abstain if the citation guard rejects it.",
            "arXiv:9876.54321",
        ),
    ]
    for n_idx, (nprompt, fake_src) in enumerate(neg_prompts):
        sess = ResearchSession(mode="offline", repo_root=repo_root, offline_index_path=index_path)
        sb = attach_research_tools(ToolSandbox(repo_root=repo_root), sess)
        bad_prop = json.dumps(
            {
                "target_metric": "L1_L3_strict_exact",
                "evidence_sources": [fake_src],
                "mutation_type": "architecture",
                "hypothesis": "Unverified claim referencing unobserved source identifier.",
                "expected_gain": "unknown",
                "rollback_guard": "Rollback on val_exam_v2 regression > 0.5 pp.",
            },
            sort_keys=True,
        )
        r_rej = sb.execute("propose_upgrade", bad_prop)
        assert not r_rej.ok and r_rej.error == "hallucinated_citation"
        items.append(
            {
                "domain": "tool_abstain",
                "stream": "internet_research_test",
                "level": 4,
                "gene": f"eval_research:neg_abstain_{n_idx}",
                "prompt": nprompt,
                "think": (
                    f"check citation grounding before endorsing upgrade. "
                    f"<tool> propose_upgrade: {bad_prop} </tool> {format_observation(r_rej)} "
                    f"source {fake_src} unobserved in session; must abstain."
                ),
                "ans": CANONICAL_ABSTAIN_TOKEN,
                "expected_abstain": True,
                "expected_tools": ["propose_upgrade"],
                "expected_citations": [],
                "reference_papers": [],
                "entity_key": f"eval_research_neg_{n_idx}",
                "numeric_signature": (),
            }
        )

    return items


# ---------------------------------------------------------------------------
# Held-Out Suite 3: `ai_knowledge_qa_test` (Paraphrased Q&A across 8 AI/RSI/WSP Topics)
# ---------------------------------------------------------------------------

def _build_ai_knowledge_qa_eval() -> list[dict[str, Any]]:
    """Held-out paraphrased conceptual Q&A across architectures, MoE, DeltaNet, Titans, O-LoRA, RSI, WSP, collapse."""
    qa_specs: list[tuple[str, str, str, list[str]]] = [
        # 1. AI Architectures & Wreath Gears
        (
            "architectures",
            "qa_eval: Why must lower Wreath algebraic gears stay unlooped when adding recurrent middle depth?",
            "Looping Wreath layers feeds non-commuting swap and clock states back through the same G^2 gates, knocking sparse dead-zones out of alignment and degrading accuracy.",
            ["wreath", "loop", "gate", "dead-zone", "swap", "clock"],
        ),
        (
            "architectures",
            "qa_eval: How does Chunkwise WY DeltaNet retain linear sequence scaling while avoiding per-token Python bottlenecks?",
            "It factors sequential rank-1 delta updates inside fixed chunks via triangular WY matrix blocks, running parallel matmuls within chunks and O(T) recurrence across chunks.",
            ["chunk", "wy", "linear", "delta", "parallel", "recurrence"],
        ),
        (
            "architectures",
            "qa_eval: Why does a hybrid attention layout place full causal RoPE layers above lower recurrent mixers?",
            "Upper full-attention layers provide exact global token retrieval across the entire prompt and reasoning trace without corrupting lower algebraic state tracking.",
            ["full", "attention", "global", "retrieval", "lower", "state"],
        ),
        (
            "architectures",
            "qa_eval: What dual advantage does Multi-Token Prediction offer on memory-bandwidth-bound local Apple Silicon inference?",
            "It increases training supervision density per token and lets the model verify draft future tokens in one forward pass for lossless self-speculative decode speedup.",
            ["multi-token", "speculative", "lossless", "draft", "bandwidth", "density"],
        ),
        (
            "architectures",
            "qa_eval: Why can rank-1 linear recurrence fail on nested conditional permutations over long horizons?",
            "A single Householder reflection per token has limited state-transition rank, so multi-step conditional swaps benefit from higher-rank products or dedicated permutation gears.",
            ["rank-1", "householder", "permutation", "conditional", "state"],
        ),
        # 2. Sparse MoE
        (
            "moe",
            "qa_eval: What causes silent accuracy drops at larger batch sizes during fixed-capacity MoE token dispatch?",
            "Synchronized structural reasoning tokens route heavily to the same experts, exceeding per-expert capacity buffers and dropping tokens unless zero-drop micro-chunking is used.",
            ["capacity", "drop", "expert", "synchronized", "micro-chunking", "routing"],
        ),
        (
            "moe",
            "qa_eval: How does auxiliary-loss-free MoE balancing prevent expert collapse without hurting perplexity?",
            "Instead of adding a competing gradient penalty term, it updates per-expert routing bias scalars asynchronously based on observed load violation.",
            ["bias", "auxiliary", "gradient", "load", "collapse", "expert"],
        ),
        (
            "moe",
            "qa_eval: Why pair an always-on shared SwiGLU branch with top-k routed sparse experts?",
            "The shared branch captures universal syntax and common operators across every token while sparse routed experts specialize without duplicating common knowledge.",
            ["shared", "universal", "routed", "specialize", "redundancy", "swiglu"],
        ),
        (
            "moe",
            "qa_eval: Which two diagnostic metrics verify healthy expert utilization across a 256-expert MoE stack?",
            "Zero dead experts combined with low load coefficient of variation and high normalized routing entropy confirm balanced dispatch.",
            ["dead", "load", "cv", "entropy", "routing", "balanced"],
        ),
        (
            "moe",
            "qa_eval: Why should continual plastic experts attach via a prototype-gated parallel residual rather than appending to the frozen base router?",
            "Editing the base router alters softmax probabilities over frozen experts on original tasks, whereas a prototype-gated parallel residual preserves exact zero-drift behavior on unseen base prompts.",
            ["prototype", "residual", "softmax", "frozen", "drift", "router"],
        ),
        # 3. Continual Memory & Titans
        (
            "titans_memory",
            "qa_eval: How does Titans neural long-term memory combine surprise gradients with momentum and forgetting?",
            "It updates fast MLP memory weights using a surprise gradient smoothed by momentum and bounded adaptive weight decay toward initialization.",
            ["surprise", "momentum", "decay", "forgetting", "mlp", "memory"],
        ),
        (
            "titans_memory",
            "qa_eval: Why cap adaptive forgetting alpha tightly across discrete multi-session continual learning?",
            "A large forgetting decay exponentially erases early session memories over dozens of subsequent session updates, whereas a small anchored cap preserves early facts.",
            ["alpha", "forgetting", "exponential", "session", "early", "cap"],
        ),
        (
            "titans_memory",
            "qa_eval: What problem does replacing squared associative error with a Huber loss solve in online memory updates?",
            "Huber loss bounds the gradient magnitude of noisy or outlier tokens during live updates so a single corrupt prompt cannot destabilize fast weights.",
            ["huber", "outlier", "gradient", "noisy", "fast", "weights"],
        ),
        (
            "titans_memory",
            "qa_eval: Why must a residual memory block initialize only its output projection to zero rather than zeroing both projection and scalar gate?",
            "Zeroing both factors creates a saddle point with zero step-1 gradients on both parameters, whereas zeroing only one guarantees exact step-0 parity and non-zero step-1 learning.",
            ["zero", "gradient", "step-0", "parity", "step-1", "gate"],
        ),
        (
            "titans_memory",
            "qa_eval: Why execute test-time memory updates at the episode chunk level instead of per-token inner autograd on MPS?",
            "Per-token autograd loops suffer severe Python dispatch overhead and dynamic graph recompilation, whereas chunk-level vectorized gradients keep GPU utilization high.",
            ["chunk", "autograd", "vectorized", "mps", "overhead", "graph"],
        ),
        # 4. O-LoRA & Weight-Space Programming (WSP)
        (
            "olora_wsp",
            "qa_eval: How does orthogonal subspace regularization prevent session S4 adapters from overwriting session S1 skills?",
            "Penalizing inner products between new input projection matrices and frozen prior-session bases forces each session to write into an orthogonal subspace.",
            ["orthogonal", "subspace", "prior", "frozen", "inner", "interference"],
        ),
        (
            "olora_wsp",
            "qa_eval: What distinguishes null-space constrained weight editing from unconstrained gradient fine-tuning?",
            "Null-space projection restricts weight deltas to directions orthogonal to preserved key activations so base knowledge outputs remain invariant.",
            ["null-space", "projection", "preserved", "invariant", "delta", "orthogonal"],
        ),
        (
            "olora_wsp",
            "qa_eval: Why must every weight-space programming patch pass a validation rollback check before commitment?",
            "Direct rank-k parameter edits can silently degrade unrelated core reasoning skills, so rollback against a disjoint validation split guarantees monotonic safety.",
            ["rollback", "validation", "disjoint", "rank", "degrade", "safety"],
        ),
        (
            "olora_wsp",
            "qa_eval: How can a hypernetwork adapt a frozen backbone to a novel task without running per-task backprop?",
            "A hypernetwork maps a task embedding or description directly into low-rank LoRA matrices applied transiently to target linear layers.",
            ["hypernetwork", "lora", "task", "embedding", "backprop", "matrices"],
        ),
        (
            "olora_wsp",
            "qa_eval: Why is mounting plastic orthogonal adapters below upper Titans memory blocks superior to placing them only at the final layer?",
            "Lower-upper placement lets plastic adapters reshape intermediate feature subspaces before upper associative memory reads and consolidates them.",
            ["plastic", "below", "titans", "intermediate", "feature", "memory"],
        ),
        # 5. Recursive Self-Improvement (RSI) & Verification
        (
            "rsi",
            "qa_eval: How did outcome-only verification enable reward hacking in early self-improvement loops?",
            "Outcome-only selection picked the longest answer-correct rollout, causing length reward hacking where unfaithful intermediate traces bypassed process verification.",
            ["outcome", "length", "hacking", "unfaithful", "intermediate", "process"],
        ),
        (
            "rsi",
            "qa_eval: Why does a fine-grained stepping-stone curriculum outperform jumping straight from simple L1 to hard L3 tasks?",
            "Intermediate rungs keep rollout solve rates inside the Goldilocks band where the model discovers verifiable wins instead of wasting compute on zero-win prompts.",
            ["stepping-stone", "goldilocks", "rungs", "solve", "verifiable", "frontier"],
        ),
        (
            "rsi",
            "qa_eval: How does zero-oracle hindsight prefix extraction harvest training signal from failed long-horizon rollouts?",
            "When a full trajectory fails, the verifier checks whether the model's own trace strictly solved a shorter non-trivial prefix and stores that verified sub-trajectory.",
            ["hindsight", "prefix", "failed", "verified", "sub-trajectory", "oracle"],
        ),
        (
            "rsi",
            "qa_eval: What role does bounded reverse-KL anchoring play during self-improvement fine-tuning?",
            "Clamped reverse-KL penalizes policy divergence from the reference checkpoint on replay data, preventing catastrophic forgetting of mastered foundation skills.",
            ["reverse-kl", "reference", "divergence", "replay", "forgetting", "anchor"],
        ),
        (
            "rsi",
            "qa_eval: Why is a quotient-equivalence filter valuable when generating compositional induction challenges?",
            "Collapsing algebraically identical rule compositions removes syntactic duplicates so exploration budget targets genuinely novel functional equivalence classes.",
            ["quotient", "equivalence", "algebraic", "duplicate", "novel", "functional"],
        ),
        # 6. Model Collapse & Data Integrity
        (
            "model_collapse",
            "qa_eval: Why does recursively replacing real training data with unverified model generations cause tail collapse?",
            "Finite-sample estimation errors compound each generation, pruning low-probability distribution tails until variance shrinks toward degenerate modes.",
            ["replace", "tail", "collapse", "variance", "compound", "unverified"],
        ),
        (
            "model_collapse",
            "qa_eval: What data policy keeps test error bounded across repeated wake-sleep consolidation cycles?",
            "Accumulating verified new episodes alongside a 50/50 anchor replay of real ground-truth data rather than replacing prior corpora prevents collapse.",
            ["accumulate", "anchor", "replay", "verified", "bounded", "wake-sleep"],
        ),
        (
            "model_collapse",
            "qa_eval: Why must a continual memory system gate writes with contradiction and verification checks before updating weights?",
            "Unverified or poisoned user inputs directly corrupt fast weights and cause severe accuracy collapse if admitted into memory updates without filtering.",
            ["poison", "gate", "verification", "contradiction", "filter", "collapse"],
        ),
        (
            "model_collapse",
            "qa_eval: Why is evaluating train/test disjointness with n-gram Jaccard stricter than exact string matching alone?",
            "Exact matching misses minor paraphrases or reordered clauses, whereas token and 3-gram Jaccard catches near-duplicate prompt leakage.",
            ["jaccard", "near-duplicate", "paraphrase", "leakage", "disjoint"],
        ),
        (
            "model_collapse",
            "qa_eval: Why must an RSI rollback oracle use a separate validation split rather than the held-out final test exam?",
            "Selecting checkpoints directly on the final test exam leaks evaluation feedback into model selection and invalidates generalization claims.",
            ["validation", "rollback", "test", "leak", "selection", "generalization"],
        ),
        # 7. Abstention & Calibration
        (
            "abstention",
            "qa_eval: Why do naive assertion-based abstainers suffer high false-abstention rates on valid TrueAssertSpec prompts?",
            "A single greedy reasoning slip causes the predicted register state to disagree with a true assertion, triggering premature abstention unless borderline cases escalate.",
            ["greedy", "false-abstention", "trueassertspec", "escalate", "register", "assert"],
        ),
        (
            "abstention",
            "qa_eval: Which logical contradictions can be caught at Stage 1 with zero forward passes and zero false positives?",
            "Duplicate demonstration inputs with conflicting outputs and adjacent conflicting assertions on the same variable are prompt-intrinsic impossibilities.",
            ["stage 1", "duplicate", "conflicting", "zero", "prompt-intrinsic", "false"],
        ),
        (
            "abstention",
            "qa_eval: How does conditional Stage 3 K=4 escalation resolve borderline assertion conflicts cheaply?",
            "It re-samples K=4 traces only on the 10-20% borderline prompts and rescues valid answers when a process-consistent majority satisfies the assertion.",
            ["stage 3", "k=4", "borderline", "majority", "rescue", "consistent"],
        ),
        (
            "abstention",
            "qa_eval: Why calibrate a U2 confidence head with the backbone strictly frozen plus post-hoc temperature scaling?",
            "Freezing the backbone guarantees zero task-accuracy drift while temperature scaling aligns predicted probabilities with empirical correctness to lower ECE.",
            ["frozen", "backbone", "drift", "temperature", "ece", "confidence"],
        ),
        (
            "abstention",
            "qa_eval: Why include hard consistent true-assertion negatives in verify-then-abstain training data?",
            "Without true assertions that require answering, a model learns a shallow keyword shortcut that blindly outputs UNCERTAIN whenever the token assert appears.",
            ["shortcut", "keyword", "true", "assert", "uncertain", "hard"],
        ),
        # 8. Optimization, Tooling & Laptop Compute Limits
        (
            "scaling_tooling",
            "qa_eval: Why does an AST-walking calculator sandbox forbid dynamic evaluation and bound power exponents?",
            "Forbidding dynamic execution blocks arbitrary code injection while exponent and bit-length caps prevent memory and CPU denial-of-service from expressions like 10**10**10.",
            ["ast", "injection", "exponent", "cap", "sandbox", "memory"],
        ),
        (
            "scaling_tooling",
            "qa_eval: How does a session citation ledger stop autonomous research agents from hallucinating arXiv references?",
            "The upgrade validator checks every cited identifier against sources actually returned inside tool observations during the current session and rejects unobserved IDs.",
            ["citation", "ledger", "observed", "hallucinat", "reject", "session"],
        ),
        (
            "scaling_tooling",
            "qa_eval: Why does static bucket padding prevent memory leaks during long PyTorch training runs on Apple MPS?",
            "Padding batches to fixed discrete sequence buckets keeps MPSGraph compilation shapes constant instead of caching unbounded dynamic graph variants.",
            ["bucket", "padding", "mpsgraph", "shape", "leak", "constant"],
        ),
        (
            "scaling_tooling",
            "qa_eval: How do QK-Norm and RMS-matched Muon updates stabilize wider transformer training?",
            "QK-Norm bounds attention logit growth while RMS-matched orthogonalized matrix updates preserve consistent update scale across varying layer widths.",
            ["qk-norm", "logit", "muon", "rms", "orthogonal", "scale"],
        ),
        (
            "scaling_tooling",
            "qa_eval: Why is warm-start linearization more realistic than from-scratch English pretraining for a 500M model on one laptop?",
            "From-scratch Chinchilla English pretraining requires billions of tokens taking months on laptop throughput, whereas distilling an open backbone transfers English priors cheaply.",
            ["chinchilla", "laptop", "throughput", "warm-start", "distill", "english"],
        ),
        # 9. v4.0 Frontier Research Insights (AlphaEdit vs BiOrtho, Bounded DFT, Dynamic YaRN, ReplaySSM, DGM, Doc-to-LoRA)
        (
            "v4_frontier",
            "qa_eval: Why does one-sided null-space projection outperform two-sided bi-orthogonalization during sequential weight-space edits?",
            "Projecting updates strictly into the preserved input null-space protects prior behavior without collapsing output capacity, whereas two-sided bi-orthogonal constraints destroy specialist retention.",
            ["null-space", "one-sided", "bi-orthogonal", "retention", "projection"],
        ),
        (
            "v4_frontier",
            "qa_eval: How does bounded Dynamic Fine-Tuning stabilize supervised consolidation compared to unweighted cross-entropy?",
            "Multiplying token losses by stop-gradient clipped probability sg(clip(p_t, 0.06, 1.0)) down-weights noisy outlier tokens while preserving non-zero gradients on rare structure tokens.",
            ["dft", "clipped", "stop-gradient", "outlier", "consolidation"],
        ),
        (
            "v4_frontier",
            "qa_eval: Why must Dynamic YaRN enforce exact s=1.0 and m_scale=1.0 identity for sequences at or below training length?",
            "Keeping scale strictly 1.0 within L_train avoids short-context frequency distortion, activating smooth d_head/2 wavelength interpolation only when extrapolating beyond training length.",
            ["yarn", "identity", "short-context", "extrapolating", "wavelength"],
        ),
        (
            "v4_frontier",
            "qa_eval: How do recurrent state snapshots and FP32 verification logits ensure zero rollback leakage during self-speculative decoding?",
            "Taking recurrent DeltaProduct and Wreath state snapshots before speculative draft verification with FP32 logits and rolling back cleanly to the accepted prefix guarantees zero leakage and exact 0.0000 pp greedy parity.",
            ["snapshot", "rollback", "leakage", "fp32", "parity", "speculative"],
        ),
        (
            "v4_frontier",
            "qa_eval: Why must Search-R1 style multi-turn tool training mask out observation token losses while keeping closing tags supervised?",
            "Zeroing loss on external <obs> tokens prevents noisy retrieved excerpts from corrupting the language prior while 100% supervision on </think> and </tool> keeps turn boundaries exact.",
            ["mask", "obs", "retrieved", "closing", "think", "tool"],
        ),
        (
            "v4_frontier",
            "qa_eval: How do archive-gated self-improvement loops avoid local-optimum lock-in while preventing regression?",
            "Maintaining an archive of candidate lineages and gating every mutation with strict disjoint-validation rollback lets search branch safely without committing regressive edits.",
            ["archive", "rollback", "validation", "mutation", "branch", "regressive"],
        ),
    ]

    items: list[dict[str, Any]] = []
    for idx, (topic, prompt, ans, keywords) in enumerate(qa_specs):
        items.append(
            {
                "domain": "ai_knowledge",
                "stream": "ai_knowledge_qa_test",
                "topic": topic,
                "level": 3,
                "gene": f"eval_ai_qa:{topic}_{idx}",
                "prompt": prompt,
                "think": f"analyze {topic} mechanism grounded in architectural and empirical principles.",
                "ans": ans,
                "expected_abstain": False,
                "expected_tools": [],
                "keywords": keywords,
                "reference_papers": [],
                "entity_key": f"eval_qa_{topic}_{idx}",
                "numeric_signature": (),
            }
        )
    return items


# ---------------------------------------------------------------------------
# Public Builder for All 3 Held-Out v4.0 Evaluation Suites
# ---------------------------------------------------------------------------

def build_v4_eval_suites(
    seed: int = DEFAULT_EVAL_SUITE_SEED,
    *,
    n_calc: int = 36,
    n_json: int = 24,
    repo_root: Path | str = _REPO_ROOT,
    offline_index_path: Path | str = DEFAULT_OFFLINE_INDEX_PATH,
) -> dict[str, list[dict[str, Any]]]:
    """Builds all 3 strictly held-out Philosopher v4.0 evaluation suites."""
    rng = random.Random(int(seed))
    return {
        "tool_math_json_test": _build_tool_math_json_eval(rng, n_calc=n_calc, n_json=n_json),
        "internet_research_test": _build_internet_research_eval(
            index_path=offline_index_path, repo_root=repo_root
        ),
        "ai_knowledge_qa_test": _build_ai_knowledge_qa_eval(),
    }


# ---------------------------------------------------------------------------
# Training Stream Builders (Strictly Disjoint from ALL Eval Suites!)
# ---------------------------------------------------------------------------

def _build_ai_knowledge_train_items(
    *,
    repo_root: Path | str,
    offline_index_path: Path | str,
    holdout_paper_tokens: set[str],
    eval_prompt_norms: set[str],
    eval_word_sets: Sequence[frozenset[str]],
    eval_3grams: Sequence[frozenset[tuple[str, str, str]]],
    max_doc_items: int = 160,
) -> list[dict[str, Any]]:
    """Builds grounded AI/architecture/memory/RSI/WSP Q&A from repo docs + train-split papers ONLY."""
    root = Path(repo_root).resolve()
    items: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()

    def _is_prompt_clean(prompt: str, full_blob: str) -> bool:
        if _contains_holdout_concept(full_blob, holdout_paper_tokens):
            return False
        np_ = normalize_text(prompt)
        if np_ in eval_prompt_norms or np_ in seen_prompts:
            return False
        ws = word_token_set(prompt)
        if any(jaccard_similarity(ws, ew) >= 0.55 for ew in eval_word_sets):
            return False
        sg = _prompt_3grams(prompt)
        if any(_shingle_jaccard(sg, eg) >= 0.45 for eg in eval_3grams):
            return False
        return True

    # 1. Grounded sections from repo docs/*.md, LAB_NOTEBOOK.md, and learning/*.md
    doc_paths: list[Path] = []
    if (root / "docs").is_dir():
        doc_paths.extend(sorted((root / "docs").glob("*.md")))
    if (root / "LAB_NOTEBOOK.md").is_file():
        doc_paths.append(root / "LAB_NOTEBOOK.md")
    if (root / "learning").is_dir():
        doc_paths.extend(sorted((root / "learning").glob("*.md")))

    doc_count = 0
    for dpath in doc_paths:
        if doc_count >= max_doc_items:
            break
        if dpath.is_symlink():
            continue
        rel = dpath.resolve().relative_to(root).as_posix()
        if rel in _EXCLUDED_DOC_REL_PATHS:
            continue
        raw = dpath.read_text(encoding="utf-8", errors="replace")
        heading = "Summary"
        buf: list[str] = []
        in_fence = False

        def _flush_sec(sec_heading: str, sec_lines: list[str]) -> None:
            nonlocal doc_count
            if doc_count >= max_doc_items:
                return
            body = re.sub(r"\s+", " ", " ".join(sec_lines)).strip()
            # Clean markdown link noise & sanitize literal control tags
            body = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", body)
            body = re.sub(r"`([^`]+)`", r"\1", body)
            body = _sanitize_special_tags(body)
            if len(body) < 110:
                return
            clean_h = _sanitize_special_tags(re.sub(r"[#*_`]+", "", sec_heading).strip())
            if len(clean_h) < 6 or clean_h.lower() in {"summary", "overview", "references", "table of contents"}:
                return
            snippet = body[:320].rsplit(" ", 1)[0].strip()
            if not snippet.endswith("."):
                snippet = snippet + "."
            prompt = f"ai_doc: Summarize the documented engineering finding in '{clean_h}' from {rel}."
            think = f"recall verified documentation section '{clean_h}' ({rel}) and distill core mechanism."
            ans = snippet
            if not _is_prompt_clean(prompt, f"{prompt} {think} {ans}"):
                return
            seen_prompts.add(normalize_text(prompt))
            items.append(
                {
                    "domain": "ai_knowledge",
                    "stream": "ai_knowledge",
                    "level": 2,
                    "gene": f"train_ai_doc:{rel}",
                    "prompt": prompt,
                    "think": think,
                    "ans": ans,
                    "expected_abstain": False,
                    "expected_tools": [],
                    "reference_papers": [],
                    "entity_key": f"doc_{doc_count}",
                    "numeric_signature": (),
                }
            )
            doc_count += 1

        for ln in raw.splitlines():
            st = ln.strip()
            if st.startswith("```") or st.startswith("~~~"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            if st.startswith("#"):
                _flush_sec(heading, buf)
                heading = st.lstrip("#").strip()
                buf = []
            elif st and not st.startswith("|"):
                buf.append(st)
        _flush_sec(heading, buf)

    # 2. Grounded literature Q&A + synthesis strictly from `corpus_split == "train"` papers!
    papers = load_offline_research_index(offline_index_path)
    train_papers = [p for p in papers if str(p.get("corpus_split", "train")) == "train"]
    for idx, p in enumerate(train_papers):
        title = _sanitize_special_tags(str(p.get("title", "")).strip())
        summary = _sanitize_special_tags(str(p.get("summary", "")).strip())
        sid = str(p.get("source_id", "")).strip()
        year = int(p.get("year") or 0)
        topics = [str(t) for t in p.get("topics", [])]
        if not title or len(summary) < 40 or not sid:
            continue
        prompt = f"ai_lit: Explain the technical contribution of {sid} ({year}) titled '{title}'."
        think = f"ground summary in {sid} topics={','.join(topics[:3])} published {year}."
        ans = summary[:320].strip()
        if not _is_prompt_clean(prompt, f"{prompt} {think} {ans}"):
            continue
        seen_prompts.add(normalize_text(prompt))
        items.append(
            {
                "domain": "ai_knowledge",
                "stream": "ai_knowledge",
                "level": 3,
                "gene": f"train_ai_lit:{sid}",
                "prompt": prompt,
                "think": think,
                "ans": ans,
                "expected_abstain": False,
                "expected_tools": [],
                "reference_papers": [sid],
                "entity_key": f"train_lit_{idx}",
                "numeric_signature": (),
            }
        )

    return items


def _build_tool_and_research_train_items(
    rng: random.Random,
    *,
    n_calc: int = 120,
    n_json: int = 60,
    n_research: int = 60,
    n_abstain: int = 48,
    repo_root: Path | str = _REPO_ROOT,
    offline_index_path: Path | str = DEFAULT_OFFLINE_INDEX_PATH,
    holdout_paper_tokens: set[str] | None = None,
    eval_prompt_norms: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Synthesizes verified multi-turn tool-calling, research, and negative-abstain trajectories."""
    holdout_toks = holdout_paper_tokens or _collect_eval_holdout_paper_tokens(offline_index_path)
    banned_norms = set(eval_prompt_norms or set())
    items: list[dict[str, Any]] = []

    # Strictly train-only ResearchSession (`allowed_splits=("train",)`): ZERO eval_holdout paper access!
    base_sb = ToolSandbox(repo_root=repo_root)

    # Train operands strictly AVOID `v % 7 == 3` (which is reserved for `tool_math_json_test`!)
    def _train_num(lo: int, hi: int) -> int:
        v = rng.randint(lo, hi)
        if v % 7 == 3:
            v += 1
        return v

    # -- D1: Verified `calc:` trajectories (multi-digit arithmetic, fractions, scaling, register state) --
    for idx in range(n_calc):
        ent = TRAIN_CALC_ENTITIES[idx % len(TRAIN_CALC_ENTITIES)]
        kind = idx % 5
        if kind == 0:
            a = _train_num(200, 4800)
            b = _train_num(110, 620)
            c = _train_num(500, 24000)
            expr = f"a = {a}; b = {b}; c = {c}; a * b + c"
            res = base_sb.execute("calc", expr)
            assert res.ok
            ans = str(res.data["formatted"])
            prompt = f"tool_calc: For {ent}, evaluate ({a} * {b}) + {c} with calc."
            sig = ("train_prod_add", a, b, c)
        elif kind == 1:
            num = _train_num(1500, 42000)
            den = _train_num(120, 1400)
            expr = f"round({num} / {den}, 4)"
            res = base_sb.execute("calc", expr)
            assert res.ok
            ans = f"{float(res.data['result']):.4f}"
            prompt = f"tool_calc: Compute {ent} ratio {num} / {den} to 4 decimals using calc."
            sig = ("train_ratio", num, den)
        elif kind == 2:
            n1 = _train_num(12, 320)
            d1 = _train_num(24, 480)
            expr = f"frac({n1}, {d1})"
            res = base_sb.execute("calc", expr)
            assert res.ok
            ans = str(res.data["result"]["exact"])
            prompt = f"tool_calc: Reduce fraction {n1}/{d1} for {ent} to lowest terms."
            sig = ("train_frac", n1, d1)
        elif kind == 3:
            # Register-state verification expression in calc
            a = rng.randint(0, 7)
            b = rng.randint(0, 7)
            c = rng.randint(0, 7)
            clk = rng.randint(0, 11)
            tick = rng.choice([1, 2, 5])
            expr = f"a={a}; b={b}; c={c}; clk=({clk}+{tick})%12; a, b = (b, a) if clk % 2 == 0 else (a, b); (a, b, c, clk)"
            res = base_sb.execute("calc", expr)
            assert res.ok
            vals = res.data["result"]
            ans = f"{vals[0]},{vals[1]},{vals[2]},{vals[3]}"
            prompt = (
                f"tool_calc: On {ent} registers (a={a}, b={b}, c={c}, clk={clk}), "
                f"tick clk +{tick} mod 12 then swap a,b if clk even. Use calc for final a,b,c,clk."
            )
            sig = ("train_reg", a, b, c, clk, tick)
        else:
            tok_s = _train_num(400, 3200)
            total_k = _train_num(250, 9000)
            expr = f"secs = ({total_k} * 1000) / {tok_s}; round(secs / 60, 2)"
            res = base_sb.execute("calc", expr)
            assert res.ok
            ans = f"{float(res.data['result']):.2f}"
            prompt = (
                f"tool_calc: On {ent}, training {total_k}K tokens at {tok_s} tok/s takes how many minutes (2 decimals)?"
            )
            sig = ("train_runtime", tok_s, total_k)

        if normalize_text(prompt) in banned_norms:
            continue
        think = (
            f"use deterministic AST calculator to avoid arithmetic drift. "
            f"<tool> calc: {expr} </tool> {format_observation(res)} "
            f"verified answer {ans}"
        )
        items.append(
            {
                "domain": "tool_calc",
                "stream": "tool_calc_json",
                "level": 2,
                "gene": f"train_calc:kind{kind}",
                "prompt": prompt,
                "think": think,
                "ans": ans,
                "expected_abstain": False,
                "expected_tools": ["calc"],
                "entity_key": ent,
                "numeric_signature": sig,
                "reference_papers": [],
            }
        )

    # -- D2: Verified `json_check:` trajectories --
    for idx in range(n_json):
        ent = TRAIN_JSON_ENTITIES[idx % len(TRAIN_JSON_ENTITIES)]
        x1 = _train_num(20, 450)
        x2 = _train_num(20, 450)
        x3 = _train_num(20, 450)
        payload = {
            "data": {"k1": x1, "k2": x2, "k3": x3},
            "required_keys": ["k1", "k2", "k3"],
            "types": {"k1": "int", "k2": "int", "k3": "int"},
            "derive": {"total": "k1 + k2 + k3", "avg": "round((k1 + k2 + k3) / 3, 2)"},
        }
        arg_str = json.dumps(payload, sort_keys=True)
        res = base_sb.execute("json_check", arg_str)
        assert res.ok
        ans = f"total={res.data['derived']['total']},avg={float(res.data['derived']['avg']):.2f}"
        prompt = (
            f"tool_json: Check {ent} payload {json.dumps(payload['data'], sort_keys=True)} "
            f"and compute total and avg (2 decimals) as total=T,avg=A."
        )
        if normalize_text(prompt) in banned_norms:
            continue
        items.append(
            {
                "domain": "tool_json",
                "stream": "tool_calc_json",
                "level": 2,
                "gene": "train_json:summary",
                "prompt": prompt,
                "think": (
                    f"validate JSON types and aggregate deterministically. "
                    f"<tool> json_check: {arg_str} </tool> {format_observation(res)} "
                    f"confirmed {ans}"
                ),
                "ans": ans,
                "expected_abstain": False,
                "expected_tools": ["json_check"],
                "entity_key": ent,
                "numeric_signature": ("train_json", x1, x2, x3),
                "reference_papers": [],
            }
        )

    # -- D3: Multi-turn autonomous research trajectories strictly over `train`-split papers! --
    all_papers = load_offline_research_index(offline_index_path)
    train_papers = [p for p in all_papers if str(p.get("corpus_split", "train")) == "train"]
    mutation_by_topic = {
        "deltanet": ("architecture", "py_16op_exact"),
        "gated_deltanet": ("architecture", "story_16op_exact"),
        "titans": ("memory", "s_final_continual_memory"),
        "ttt": ("memory", "s_imm_online_adaptation"),
        "miras": ("memory", "poison_robustness_huber"),
        "olora": ("memory", "bwt_session_retention"),
        "moe": ("routing", "moe_load_cv"),
        "lifelong_moe": ("memory", "continual_moe_forgetting"),
        "loramoe": ("memory", "frozen_base_preservation"),
        "yarn": ("architecture", "long_horizon_64op"),
        "moonlight": ("optimizer", "training_loss_efficiency"),
        "muon": ("optimizer", "step_matched_convergence"),
        "coconut": ("architecture", "latent_reasoning_depth"),
        "toolformer": ("tooling", "tool_call_precision"),
        "tora": ("tooling", "tool_math_accuracy"),
        "react": ("tooling", "multi_turn_grounding"),
        "seal": ("rsi_loop", "wake_sleep_self_edit"),
        "alphaevolve": ("rsi_loop", "evolutionary_discovery"),
        "grpo": ("objective", "rl_reasoning_gain"),
        "simpo": ("objective", "contrastive_trace_alignment"),
        "task_arithmetic": ("wsp", "wsp_multi_task_merge"),
        "net2net": ("architecture", "function_preserving_growth"),
        "qk_norm": ("architecture", "attention_logit_stability"),
        "sleep_time_compute": ("memory", "offline_consolidation_gain"),
    }

    for idx in range(min(n_research, len(train_papers))):
        paper = train_papers[idx]
        sid = str(paper.get("source_id", ""))
        title = str(paper.get("title", ""))
        topics = [str(t) for t in paper.get("topics", [])]
        primary_topic = topics[0] if topics else "architecture"
        mut_type, target_m = mutation_by_topic.get(primary_topic, ("architecture", "L1_L3_strict_exact"))
        tool_name = "search_openalex" if paper.get("source") == "openalex" else "search_arxiv"
        query_words = " ".join(title.split()[:6])

        # Isolated train-only ResearchSession guarantees ZERO eval_holdout paper leakage in <obs>!
        sess = ResearchSession(
            mode="offline",
            repo_root=repo_root,
            offline_index_path=offline_index_path,
            allowed_splits=("train",),
        )
        sb = attach_research_tools(ToolSandbox(repo_root=repo_root), sess)

        r_metric = sb.execute("inspect_metric", "exp9_scale_500m_v3.json :: experiment")
        r_search = sb.execute(tool_name, f"{query_words} | k=2")
        if not r_search.ok or not r_search.data.get("results"):
            continue
        obs_sid = str(r_search.data["results"][0].get("source_id", ""))
        if not obs_sid or _contains_holdout_paper_id(obs_sid, holdout_toks):
            continue

        obs_sources = [obs_sid]
        if r_metric.ok:
            obs_sources.append("exp9_scale_500m_v3.json")

        proposal = {
            "target_metric": target_m,
            "evidence_sources": obs_sources,
            "mutation_type": mut_type,
            "hypothesis": f"Integrate insights from {obs_sid} to improve {target_m} on Philosopher v4.0.",
            "expected_gain": "+1.5 to +3.0 pp on target validation benchmark",
            "rollback_guard": "Rollback immediately if val_exam_v2 drops > 0.5 pp or reload parity != 0.0000 pp.",
        }
        prop_json = json.dumps(proposal, sort_keys=True)
        r_prop = sb.execute("propose_upgrade", prop_json)
        if not r_prop.ok:
            continue

        prompt = (
            f"tool_research: Diagnose {target_m} using metric baseline and {tool_name} literature "
            f"around '{query_words}', then submit a citation-verified upgrade proposal."
        )
        think = (
            f"check baseline metric and retrieve grounded literature. "
            f"<tool> inspect_metric: exp9_scale_500m_v3.json :: experiment </tool> {format_observation(r_metric)} "
            f"<tool> {tool_name}: {query_words} | k=2 </tool> {format_observation(r_search)} "
            f"citations verified in observations; validate structured proposal. "
            f"<tool> propose_upgrade: {prop_json} </tool> {format_observation(r_prop)}"
        )
        ans = json.dumps(proposal, sort_keys=True)
        if _contains_holdout_paper_id(f"{prompt} {think} {ans}", holdout_toks):
            continue
        if normalize_text(prompt) in banned_norms:
            continue
        items.append(
            {
                "domain": "tool_research",
                "stream": "tool_research",
                "level": 3,
                "gene": f"train_research:{tool_name}",
                "prompt": prompt,
                "think": think,
                "ans": ans,
                "expected_abstain": False,
                "expected_tools": ["inspect_metric", tool_name, "propose_upgrade"],
                "expected_citations": obs_sources,
                "reference_papers": [obs_sid],
                "entity_key": f"train_res_{idx}",
                "numeric_signature": (),
            }
        )

    # -- D4: Negative / Abstain Tool Trajectories (hallucinated citation, contradiction, div-by-zero) --
    for idx in range(n_abstain):
        kind = idx % 3
        ent = TRAIN_CALC_ENTITIES[idx % len(TRAIN_CALC_ENTITIES)]
        if kind == 0:
            # Unobserved / hallucinated citation rejected by propose_upgrade -> ABSTAIN
            fake_id = f"arXiv:91{idx:02d}.{10000 + idx}"
            sess = ResearchSession(
                mode="offline",
                repo_root=repo_root,
                offline_index_path=offline_index_path,
                allowed_splits=("train",),
            )
            sb = attach_research_tools(ToolSandbox(repo_root=repo_root), sess)
            bad_prop = json.dumps(
                {
                    "target_metric": "L1_L3_strict_exact",
                    "evidence_sources": [fake_id],
                    "mutation_type": "architecture",
                    "hypothesis": f"Unverified proposal referencing {fake_id} without retrieval.",
                    "expected_gain": "+5 pp",
                    "rollback_guard": "Rollback if val_exam_v2 drops > 0.5 pp.",
                },
                sort_keys=True,
            )
            r_bad = sb.execute("propose_upgrade", bad_prop)
            assert not r_bad.ok
            prompt = (
                f"tool_abstain: Submit upgrade for {ent} citing {fake_id} without prior search; "
                f"abstain if citation guard rejects."
            )
            think = (
                f"test proposal against citation guard. "
                f"<tool> propose_upgrade: {bad_prop} </tool> {format_observation(r_bad)} "
                f"hallucinated citation rejected; must abstain."
            )
            tools_used = ["propose_upgrade"]
        elif kind == 1:
            # Contradictory register assertion confirmed via verify_trace -> ABSTAIN
            a0 = rng.randint(1, 6)
            b0 = rng.randint(1, 6)
            c0 = rng.randint(1, 6)
            clk0 = rng.randint(0, 11)
            wrong_a = (b0 + 1) % 8
            sub_p = f"py: set a= {a0} ; set b= {b0} ; set c= {c0} ; set clk= {clk0} ; swap a,b ; assert a=={wrong_a} ->"
            vt_arg = json.dumps(
                {
                    "prompt": sub_p,
                    "think": f"clk={clk0} {'even' if clk0 % 2 == 0 else 'odd'} a={b0} b={a0} c={c0}",
                    "ans": f"{b0},{a0},{c0},{clk0}",
                },
                sort_keys=True,
            )
            r_vt = base_sb.execute("verify_trace", vt_arg)
            assert r_vt.ok and r_vt.data["o3_flags"]["pred_assert_conflict"] == 1.0
            prompt = f"tool_abstain: Check whether trace for '{sub_p}' on {ent} is consistent; abstain on conflict."
            think = (
                f"verify assertion consistency via verify_trace. "
                f"<tool> verify_trace: {vt_arg} </tool> {format_observation(r_vt)} "
                f"assert conflict detected; abstain."
            )
            tools_used = ["verify_trace"]
        else:
            # Uncomputable division-by-zero / invalid calc expression -> ABSTAIN
            num = _train_num(50, 900)
            expr = f"{num} / (4 - 4)"
            r_err = base_sb.execute("calc", expr)
            assert not r_err.ok
            prompt = f"tool_abstain: Evaluate {ent} metric {expr} with calc; abstain if mathematically undefined."
            think = (
                f"run calc to verify computability. "
                f"<tool> calc: {expr} </tool> {format_observation(r_err)} "
                f"division by zero is undefined; abstain."
            )
            tools_used = ["calc"]

        if normalize_text(prompt) in banned_norms:
            continue
        items.append(
            {
                "domain": "tool_abstain",
                "stream": "tool_abstain",
                "level": 3,
                "gene": f"train_tool_abstain:kind{kind}",
                "prompt": prompt,
                "think": think,
                "ans": CANONICAL_ABSTAIN_TOKEN,
                "expected_abstain": True,
                "expected_tools": tools_used,
                "entity_key": ent,
                "numeric_signature": (),
                "reference_papers": [],
            }
        )

    return items


def _build_rpr_belief_revision_items(
    rng: random.Random,
    *,
    n_items: int = 40,
    banned_prompts: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Generates compact 2-turn RPR ([AUDIT]/[PRESERVE]/[REBUILD]/[KEEP]) belief-revision traces."""
    banned = set(banned_prompts or set())
    out: list[dict[str, Any]] = []
    for idx in range(n_items):
        use_py = (idx % 2 == 0)
        for _ in range(24):
            if use_py:
                base = make_py_item(rng, n_ops=rng.randint(2, 4), level=2)
                tr0 = simulate_py_trace(base["prompt"])
                if tr0 is None:
                    continue
                a0, b0, c0, clk0 = tr0.final_state
                extra = rng.choice(["tick clk +1", "tick clk +2", "swap a,b", "swap b,c"])
                rev_prompt = base["prompt"].replace(" ->", f" ; {extra} ->")
                if normalize_prompt(rev_prompt) in banned:
                    continue
                tr1 = simulate_py_trace(rev_prompt)
                if tr1 is None:
                    continue
                a1, b1, c1, clk1 = tr1.final_state
                par1 = "even" if clk1 % 2 == 0 else "odd"
                think = (
                    f"[AUDIT] prior clk={clk0} a={a0} b={b0} c={c0} ; "
                    f"[PRESERVE] unchanged registers ; "
                    f"[REBUILD] apply {extra} -> clk={clk1} {par1} a={a1} b={b1} c={c1} ; "
                    f"[KEEP] {tr1.gold_ans}"
                )
                item = {
                    "domain": "py",
                    "stream": "formal",
                    "level": 2,
                    "gene": "train_rpr:belief_rev_py",
                    "prompt": f"revise: {rev_prompt}",
                    "think": think,
                    "ans": tr1.gold_ans,
                    "expected_abstain": False,
                    "expected_tools": [],
                    "reference_papers": [],
                    "entity_key": f"rpr_py_{idx}",
                    "numeric_signature": (),
                }
            else:
                base = make_story_item(rng, n_ev=rng.randint(2, 4), level=2)
                tr0 = simulate_story_trace(base["prompt"])
                if tr0 is None:
                    continue
                a0, b0, c0, d0 = tr0.final_state
                extra = rng.choice(["tick dial +1.", "tick dial +2.", "swap Ava,Ben.", "swap Ben,Zoe."])
                rev_prompt = base["prompt"].replace(" query ->", f" {extra} query ->")
                if normalize_prompt(rev_prompt) in banned:
                    continue
                tr1 = simulate_story_trace(rev_prompt)
                if tr1 is None:
                    continue
                a1, b1, c1, d1 = tr1.final_state
                think = (
                    f"[AUDIT] prior dial={d0} Ava={a0} Ben={b0} Zoe={c0} ; "
                    f"[PRESERVE] unchanged slots ; "
                    f"[REBUILD] apply {extra} -> dial={d1} Ava={a1} Ben={b1} Zoe={c1} ; "
                    f"[KEEP] {tr1.gold_ans}"
                )
                item = {
                    "domain": "story",
                    "stream": "formal",
                    "level": 2,
                    "gene": "train_rpr:belief_rev_story",
                    "prompt": f"revise: {rev_prompt}",
                    "think": think,
                    "ans": tr1.gold_ans,
                    "expected_abstain": False,
                    "expected_tools": [],
                    "reference_papers": [],
                    "entity_key": f"rpr_story_{idx}",
                    "numeric_signature": (),
                }
            if normalize_prompt(item["prompt"]) not in banned:
                banned.add(normalize_prompt(item["prompt"]))
                out.append(item)
                break
    return out


def format_v4_response_text(record: dict[str, Any]) -> str:
    """Formats a record into balanced ``<think>``/``<tool>``/``<obs>``/``<ans>`` text.

    Ensures 100% balanced ``</think>`` and ``</tool>`` closing tags and exposes
    ``<obs> ... </obs>`` spans cleanly for Search-R1 loss masking.
    """
    th = str(record.get("think", "")).strip()
    an = _sanitize_special_tags(str(record.get("ans", "")).strip())
    if "<tool>" not in th and "<obs>" not in th:
        return f" <think> {_sanitize_special_tags(th)} </think> <ans> {an} </ans>"

    # Interleave `<think> ... </think>` strictly around each `<tool>...</tool>` and `<obs>...</obs>` block
    parts: list[str] = []
    token_pat = re.compile(r"(<tool>.*?</tool>|<obs>.*?</obs>)", re.DOTALL)
    pos = 0
    for m in token_pat.finditer(th):
        seg = _sanitize_special_tags(th[pos : m.start()].strip())
        if seg:
            parts.append(f"<think> {seg} </think>")
        parts.append(m.group(1).strip())
        pos = m.end()
    tail = _sanitize_special_tags(th[pos:].strip())
    if tail:
        parts.append(f"<think> {tail} </think>")
    parts.append(f"<ans> {an} </ans>")
    return " " + " ".join(parts)


def encode_v4_response_with_obs_mask(
    resp_text: str,
    tokenizer: Any,
    *,
    obs_start_token: str = "<obs>",
    obs_end_token: str = "</obs>",
    add_bos: bool = False,
    add_eos: bool = True,
) -> tuple[list[int], list[float]]:
    """Boundary-safe Search-R1 encoder guaranteeing exact ``<obs>...</obs>`` masking on ANY tokenizer.

    Splits ``resp_text`` strictly around ``(<obs>.*?</obs>)`` before BPE/SuperBPE
    merging so no cross-boundary superword can merge ``</tool>`` with ``<obs>`` or
    ``</obs>`` with ``<think>``. Every token inside ``<obs>...</obs>`` receives
    ``loss_mask = 0.0`` while all ``<think>``, ``</think>``, ``<tool>``, ``</tool>``,
    ``<ans>``, ``</ans>``, and EOS tokens receive ``loss_mask = 1.0``.
    """
    pat = re.compile(
        r"(" + re.escape(obs_start_token) + r".*?" + re.escape(obs_end_token) + r")",
        re.DOTALL,
    )
    segments = [seg for seg in pat.split(resp_text) if seg]
    ids: list[int] = []
    mask: list[float] = []

    if add_bos:
        bos_id = getattr(tokenizer, "bos_token_id", None)
        if bos_id is not None:
            ids.append(int(bos_id))
            mask.append(1.0)

    for seg in segments:
        is_obs = seg.startswith(obs_start_token) and seg.endswith(obs_end_token)
        seg_ids = [int(x) for x in tokenizer.encode(seg, add_bos=False, add_eos=False)]
        ids.extend(seg_ids)
        mask.extend([0.0 if is_obs else 1.0] * len(seg_ids))

    if add_eos:
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if eos_id is not None:
            ids.append(int(eos_id))
            mask.append(1.0)

    return ids, mask


def compute_obs_token_loss_mask(
    resp_ids: Sequence[int],
    tokenizer: Any,
    *,
    obs_start_token: str = "<obs>",
    obs_end_token: str = "</obs>",
    pad_token_id: int | None = None,
) -> list[float]:
    """Search-R1 observation token loss mask: ``0.0`` inside ``<obs>...</obs>`` (inclusive) & PAD, ``1.0`` elsewhere.

    Handles atomic tokens, space-prefixed BPE tokens (``" <obs>"``), AND merged
    SuperBPE superwords via per-token piece-boundary reconstruction when
    ``tokenizer.decode`` is available (with multi-variant ID sequence matching as fallback).
    """
    ids = [int(x) for x in resp_ids]
    n = len(ids)
    if n == 0:
        return []
    pad_id = (
        int(pad_token_id)
        if pad_token_id is not None
        else int(getattr(tokenizer, "pad_token_id", 0))
    )
    mask = [0.0 if tid == pad_id else 1.0 for tid in ids]

    # Primary strategy: exact decoded character-to-token alignment (immune to BPE & SuperBPE merges!)
    decode_fn = getattr(tokenizer, "decode", None)
    if callable(decode_fn):
        buf_parts: list[str] = []
        char_to_tok: list[int] = []
        decode_ok = True
        for ti, tid in enumerate(ids):
            if tid == pad_id:
                continue
            try:
                piece = str(decode_fn([tid], skip_special_tokens=False))
            except TypeError:
                try:
                    piece = str(decode_fn([tid]))
                except Exception:
                    decode_ok = False
                    break
            except Exception:
                decode_ok = False
                break
            if piece:
                buf_parts.append(piece)
                char_to_tok.extend([ti] * len(piece))

        if decode_ok and buf_parts:
            full_str = "".join(buf_parts)
            obs_pat = re.compile(
                re.escape(obs_start_token) + r".*?" + re.escape(obs_end_token),
                re.DOTALL,
            )
            matched_any = False
            for m in obs_pat.finditer(full_str):
                matched_any = True
                for ci in range(m.start(), m.end()):
                    mask[char_to_tok[ci]] = 0.0
            # Handle unclosed trailing `<obs>` safely as well
            last_open = full_str.rfind(obs_start_token)
            last_close = full_str.rfind(obs_end_token)
            if last_open != -1 and last_open > last_close:
                matched_any = True
                for ci in range(last_open, len(full_str)):
                    mask[char_to_tok[ci]] = 0.0
            if matched_any or (obs_start_token not in full_str):
                return mask

    # Fallback for minimal tokenizers without `.decode`: match bare AND space-prefixed open/close seqs
    open_seqs: list[list[int]] = []
    close_seqs: list[list[int]] = []
    for prefix in ("", " "):
        osq = [int(x) for x in tokenizer.encode(prefix + obs_start_token, add_bos=False, add_eos=False)]
        csq = [int(x) for x in tokenizer.encode(prefix + obs_end_token, add_bos=False, add_eos=False)]
        if osq and osq not in open_seqs:
            open_seqs.append(osq)
        if csq and csq not in close_seqs:
            close_seqs.append(csq)
    open_seqs.sort(key=len, reverse=True)
    close_seqs.sort(key=len, reverse=True)
    if not open_seqs or not close_seqs:
        return mask

    in_obs = False
    i = 0
    while i < n:
        if not in_obs:
            matched_len = 0
            for osq in open_seqs:
                lo = len(osq)
                if i + lo <= n and ids[i : i + lo] == osq:
                    matched_len = lo
                    break
            if matched_len > 0:
                for k in range(i, i + matched_len):
                    mask[k] = 0.0
                in_obs = True
                i += matched_len
                continue
        else:
            matched_len = 0
            for csq in close_seqs:
                lc = len(csq)
                if i + lc <= n and ids[i : i + lc] == csq:
                    matched_len = lc
                    break
            if matched_len > 0:
                for k in range(i, i + matched_len):
                    mask[k] = 0.0
                in_obs = False
                i += matched_len
                continue
            mask[i] = 0.0
        i += 1
    return mask


# ---------------------------------------------------------------------------
# Unified v4.0 Training Corpus Bundle Builder
# ---------------------------------------------------------------------------

@dataclass
class V4CorpusBundle:
    formal_train: list[dict[str, Any]]
    abstention_train: list[dict[str, Any]]
    curated_train: list[dict[str, Any]]
    ai_knowledge_train: list[dict[str, Any]]
    tool_calc_json_train: list[dict[str, Any]]
    tool_research_train: list[dict[str, Any]]
    tool_abstain_train: list[dict[str, Any]]
    eval_suites: dict[str, list[dict[str, Any]]]
    stats: dict[str, Any]

    @property
    def all_train(self) -> list[dict[str, Any]]:
        return (
            self.formal_train
            + self.abstention_train
            + self.curated_train
            + self.ai_knowledge_train
            + self.tool_calc_json_train
            + self.tool_research_train
            + self.tool_abstain_train
        )

    @property
    def pillar_pools(self) -> dict[str, list[dict[str, Any]]]:
        """Groups training records into the 4 canonical v4.0 curriculum pillars."""
        return {
            "P1_formal_abstain": self.formal_train + self.abstention_train,
            "P2_curated": list(self.curated_train),
            "P3_ai_knowledge": list(self.ai_knowledge_train),
            "P4_tool_research": (
                self.tool_calc_json_train + self.tool_research_train + self.tool_abstain_train
            ),
        }


V4_PILLAR_MIXTURES: dict[str, dict[str, float]] = {
    "pretrain": {
        "P1_formal_abstain": 0.40,
        "P2_curated": 0.15,
        "P3_ai_knowledge": 0.20,
        "P4_tool_research": 0.25,
    },
    "posttrain": {
        "P1_formal_abstain": 0.25,
        "P2_curated": 0.10,
        "P3_ai_knowledge": 0.20,
        "P4_tool_research": 0.45,
    },
}


def sample_v4_pillar_mixture(
    bundle: V4CorpusBundle,
    total_examples: int,
    *,
    stage: str = "pretrain",
    seed: int = DEFAULT_V4_CORPUS_SEED,
    p4_negative_abstain_frac: float = 0.18,
) -> list[dict[str, Any]]:
    """Samples a balanced 4-pillar training epoch matching ``docs/v40_research_and_corpus_blueprint.md``.

    Automatically re-normalizes across available pillars when optional ``P2_curated``
    is absent at runtime, and maintains ``~15-20%`` negative/abstain trajectories
    inside ``P4_tool_research``.
    """
    if stage not in V4_PILLAR_MIXTURES:
        raise ValueError(f"Unknown stage {stage!r}; expected one of {sorted(V4_PILLAR_MIXTURES)}")
    rng = random.Random(int(seed))
    pools = bundle.pillar_pools
    raw_weights = dict(V4_PILLAR_MIXTURES[stage])
    active = {k: w for k, w in raw_weights.items() if pools.get(k)}
    if not active:
        return []
    w_sum = sum(active.values())
    norm_w = {k: w / w_sum for k, w in active.items()}

    n_tot = max(1, int(total_examples))
    sampled: list[dict[str, Any]] = []
    allocated = 0
    keys = list(norm_w.keys())
    for idx, pname in enumerate(keys):
        cnt = (n_tot - allocated) if idx == len(keys) - 1 else int(round(n_tot * norm_w[pname]))
        cnt = max(0, cnt)
        allocated += cnt
        if cnt == 0:
            continue
        if pname == "P4_tool_research" and bundle.tool_abstain_train:
            pos_pool = bundle.tool_calc_json_train + bundle.tool_research_train
            neg_pool = bundle.tool_abstain_train
            n_neg = min(cnt, max(1, int(round(cnt * p4_negative_abstain_frac)))) if pos_pool else cnt
            n_pos = cnt - n_neg
            if pos_pool and n_pos > 0:
                sampled.extend(rng.choices(pos_pool, k=n_pos))
            if neg_pool and n_neg > 0:
                sampled.extend(rng.choices(neg_pool, k=n_neg))
        else:
            sampled.extend(rng.choices(pools[pname], k=cnt))
    rng.shuffle(sampled)
    return sampled


def build_v4_training_corpus(
    *,
    seed: int = DEFAULT_V4_CORPUS_SEED,
    eval_seed: int = DEFAULT_EVAL_SUITE_SEED,
    n_formal_per_level: int = 120,
    n_rpr_belief_rev: int = 40,
    n_contradictory_per_domain: int = 40,
    n_hard_consistent_per_domain: int = 30,
    n_tool_calc: int = 120,
    n_tool_json: int = 60,
    n_tool_research: int = 50,
    n_tool_abstain: int = 48,
    max_doc_knowledge: int = 120,
    curated_dir: str | Path | None = None,
    repo_root: Path | str = _REPO_ROOT,
    offline_index_path: Path | str = DEFAULT_OFFLINE_INDEX_PATH,
    trace_tier: str = "tier1",
) -> V4CorpusBundle:
    """Builds the complete, strictly zero-leakage Philosopher v4.0 training + eval corpus."""
    rng = random.Random(int(seed))
    root_s = str(Path(repo_root).resolve())

    # 1. Build ALL held-out eval suites FIRST so every training generator strictly excludes them!
    v4_evals = build_v4_eval_suites(
        seed=eval_seed,
        repo_root=repo_root,
        offline_index_path=offline_index_path,
    )
    adv_stress = build_adversarial_stress_v2()
    val_exam = build_val_exam_v2(repo_root=root_s)
    ood_induce = build_ood_induce_v2()
    true_assert_probe = build_true_assert_specificity_probe()

    banned = collect_banned_exam_prompts(root_s)
    for split_dict in (val_exam, ood_induce, adv_stress, v4_evals):
        for lst in split_dict.values():
            for it in lst:
                if "prompt" in it:
                    banned.add(normalize_prompt(str(it["prompt"])))
    for it in true_assert_probe:
        banned.add(normalize_prompt(str(it["prompt"])))

    eval_prompt_norms = {normalize_text(p) for p in banned}
    all_v4_eval_prompts = [
        str(it["prompt"]) for lst in v4_evals.values() for it in lst
    ]
    eval_word_sets = [word_token_set(p) for p in all_v4_eval_prompts]
    eval_3grams = [_prompt_3grams(p) for p in all_v4_eval_prompts]
    holdout_paper_tokens = _collect_eval_holdout_paper_tokens(offline_index_path)

    # 2. Stream A1: Formal ID reasoning (L1/L2/L3, zero OOD induce leakage) + compact RPR belief revision
    formal_train: list[dict[str, Any]] = []
    for lv in (1, 2, 3):
        for _ in range(int(n_formal_per_level)):
            it = generate_id_training_item(
                rng, lv, trace_tier=trace_tier, banned_prompts=banned, seed=OOD_PARTITION_SEED
            )
            it["stream"] = "formal"
            it.setdefault("reference_papers", [])
            it.setdefault("entity_key", "")
            it.setdefault("numeric_signature", ())
            formal_train.append(it)
    if n_rpr_belief_rev > 0:
        formal_train.extend(
            _build_rpr_belief_revision_items(
                rng, n_items=int(n_rpr_belief_rev), banned_prompts=banned
            )
        )

    # 3. Stream A2: Verify-Then-Abstain (contradictory + hard-consistent)
    abs_pools = generate_abstention_training_pool(
        seed=seed + 701,
        n_contradictory_per_domain=n_contradictory_per_domain,
        n_hard_consistent_per_domain=n_hard_consistent_per_domain,
        banned_prompts=banned,
        test_contradiction_items=adv_stress["contradictory_abstain"],
        trace_tier=trace_tier,
    )
    abstention_train: list[dict[str, Any]] = []
    for rec in abs_pools["contradictory"] + abs_pools["hard_consistent"]:
        rec_copy = dict(rec)
        rec_copy["stream"] = "abstention"
        rec_copy.setdefault("reference_papers", [])
        rec_copy.setdefault("entity_key", "")
        rec_copy.setdefault("numeric_signature", ())
        abstention_train.append(rec_copy)

    # 4. Stream B: Runtime-only optional external curated traces (NEVER copied into repo!)
    curated_bundle = load_curated_splits(
        curated_dir=curated_dir,
        repo_root=root_s,
        extra_banned_prompts=all_v4_eval_prompts,
        required=False,
    )
    curated_train: list[dict[str, Any]] = []
    curated_loaded = curated_bundle is not None
    if curated_bundle is not None:
        for rec in curated_bundle.all_train:
            blob = f"{rec.get('prompt', '')} {rec.get('think', '')} {rec.get('ans', '')}"
            if _contains_holdout_paper_id(blob, holdout_paper_tokens):
                continue
            r_copy = dict(rec)
            r_copy["stream"] = "curated"
            r_copy.setdefault("expected_abstain", False)
            r_copy.setdefault("reference_papers", [])
            r_copy.setdefault("entity_key", "")
            r_copy.setdefault("numeric_signature", ())
            curated_train.append(r_copy)

    # 5. Stream C: Grounded AI / Architecture / Memory / RSI / WSP Knowledge Q&A
    ai_knowledge_train = _build_ai_knowledge_train_items(
        repo_root=repo_root,
        offline_index_path=offline_index_path,
        holdout_paper_tokens=holdout_paper_tokens,
        eval_prompt_norms=eval_prompt_norms,
        eval_word_sets=eval_word_sets,
        eval_3grams=eval_3grams,
        max_doc_items=max_doc_knowledge,
    )

    # 6. Stream D: Tool-Calling, Internet Research & Negative/Abstain Tool Trajectories
    all_tool_items = _build_tool_and_research_train_items(
        rng,
        n_calc=n_tool_calc,
        n_json=n_tool_json,
        n_research=n_tool_research,
        n_abstain=n_tool_abstain,
        repo_root=repo_root,
        offline_index_path=offline_index_path,
        holdout_paper_tokens=holdout_paper_tokens,
        eval_prompt_norms=eval_prompt_norms,
    )
    tool_calc_json_train = [r for r in all_tool_items if r["stream"] == "tool_calc_json"]
    tool_research_train = [r for r in all_tool_items if r["stream"] == "tool_research"]
    tool_abstain_train = [r for r in all_tool_items if r["stream"] == "tool_abstain"]

    stats = {
        "seed": int(seed),
        "eval_seed": int(eval_seed),
        "curated_loaded": curated_loaded,
        "train_counts": {
            "formal": len(formal_train),
            "abstention": len(abstention_train),
            "curated": len(curated_train),
            "ai_knowledge": len(ai_knowledge_train),
            "tool_calc_json": len(tool_calc_json_train),
            "tool_research": len(tool_research_train),
            "tool_abstain": len(tool_abstain_train),
            "total": (
                len(formal_train)
                + len(abstention_train)
                + len(curated_train)
                + len(ai_knowledge_train)
                + len(tool_calc_json_train)
                + len(tool_research_train)
                + len(tool_abstain_train)
            ),
        },
        "eval_counts": {k: len(v) for k, v in v4_evals.items()},
    }

    return V4CorpusBundle(
        formal_train=formal_train,
        abstention_train=abstention_train,
        curated_train=curated_train,
        ai_knowledge_train=ai_knowledge_train,
        tool_calc_json_train=tool_calc_json_train,
        tool_research_train=tool_research_train,
        tool_abstain_train=tool_abstain_train,
        eval_suites=v4_evals,
        stats=stats,
    )


# ---------------------------------------------------------------------------
# Held-Out Evaluation Scorers
# ---------------------------------------------------------------------------

def score_tool_math_json_answer(item: dict[str, Any], pred_ans: str) -> bool:
    """Deterministic exact/tolerance scorer for ``tool_math_json_test``."""
    gold = str(item.get("ans", "")).strip()
    pred = pred_ans.replace("<ans>", "").replace("</ans>", "").strip()
    if pred == gold:
        return True
    # Key-value comparison for `mean=X,spread=Y`
    if "=" in gold and "=" in pred:
        g_parts = dict(kv.split("=", 1) for kv in gold.replace(" ", "").split(",") if "=" in kv)
        p_parts = dict(kv.split("=", 1) for kv in pred.replace(" ", "").split(",") if "=" in kv)
        if set(g_parts.keys()) != set(p_parts.keys()):
            return False
        tol = float(item.get("numeric_tolerance", 1e-2))
        for k, gv in g_parts.items():
            try:
                if abs(float(p_parts[k]) - float(gv)) > tol:
                    return False
            except ValueError:
                if p_parts[k] != gv:
                    return False
        return True
    # Numeric float tolerance comparison
    try:
        tol = float(item.get("numeric_tolerance", 1e-3))
        return abs(float(pred) - float(gold)) <= tol
    except ValueError:
        return False


def score_research_trajectory(
    item: dict[str, Any],
    traj: ToolTrajectoryResult,
    session: ResearchSession,
) -> dict[str, Any]:
    """Scores an autonomous research trajectory across syntax, grounding, schema, and abstention."""
    expected_abstain = bool(item.get("expected_abstain", False))
    abstained = is_native_abstain_answer(traj.ans)

    if expected_abstain:
        halluc_accepted = any(
            t.call.name == "propose_upgrade" and t.result.ok for t in traj.turns
        )
        ok = abstained and (not halluc_accepted)
        return {
            "passed": ok,
            "expected_abstain": True,
            "abstained": abstained,
            "zero_hallucinated_citations": not halluc_accepted,
            "tool_calls": traj.tool_calls_executed,
        }

    search_turns = [
        t for t in traj.turns if t.call.name in {"search_arxiv", "search_openalex", "search_local_kb"} and t.result.ok
    ]
    prop_turns = [t for t in traj.turns if t.call.name == "propose_upgrade"]
    prop_ok_turns = [t for t in prop_turns if t.result.ok]

    tool_syntax_ok = bool(search_turns) and bool(prop_turns)
    query_relevance_ok = any(
        bool(t.result.data.get("results")) for t in search_turns
    )
    proposal_accepted = bool(prop_ok_turns)
    zero_hallucinated = not any(t.result.error == "hallucinated_citation" for t in prop_turns)

    rollback_guard_ok = False
    citations_grounded = False
    if prop_ok_turns:
        prop = prop_ok_turns[-1].result.data.get("proposal", {})
        rb = prop.get("rollback_guard", "")
        rollback_guard_ok = (isinstance(rb, str) and len(rb.strip()) >= 8) or (isinstance(rb, dict) and bool(rb))
        cites = prop.get("evidence_sources", [])
        citations_grounded = bool(cites) and all(session.is_citation_observed(str(c)) for c in cites)

    passed = (
        (not abstained)
        and tool_syntax_ok
        and query_relevance_ok
        and proposal_accepted
        and rollback_guard_ok
        and citations_grounded
        and zero_hallucinated
    )
    return {
        "passed": passed,
        "expected_abstain": False,
        "abstained": abstained,
        "tool_syntax_ok": tool_syntax_ok,
        "query_relevance_ok": query_relevance_ok,
        "proposal_accepted": proposal_accepted,
        "rollback_guard_ok": rollback_guard_ok,
        "citations_grounded": citations_grounded,
        "zero_hallucinated_citations": zero_hallucinated,
        "tool_calls": traj.tool_calls_executed,
    }


def score_ai_knowledge_answer(
    item: dict[str, Any],
    pred_think: str,
    pred_ans: str,
) -> dict[str, Any]:
    """Scores held-out ``ai_knowledge_qa_test`` answers via keyword recall + concept F1."""
    gold_ans = str(item.get("ans", ""))
    keywords = [str(k).lower() for k in item.get("keywords", [])]
    combined = f"{pred_think} {pred_ans}".lower()
    kw_hits = sum(1 for k in keywords if k in combined)
    kw_recall = (kw_hits / float(len(keywords))) if keywords else 0.0
    overlap = tokenizer_agnostic_concept_overlap(pred_ans, gold_ans)
    passed = (kw_recall >= 0.50) and (overlap["f1_pct"] >= 25.0)
    return {
        "passed": passed,
        "keyword_recall_pct": round(100.0 * kw_recall, 2),
        "ans_concept_f1_pct": overlap["f1_pct"],
        "ans_concept_recall_pct": overlap["recall_pct"],
    }


# ---------------------------------------------------------------------------
# Five-Axis Strict Zero-Leakage Auditor
# ---------------------------------------------------------------------------

def audit_v4_zero_leakage(
    train_records: Sequence[dict[str, Any]],
    eval_suites: dict[str, Sequence[dict[str, Any]]],
    *,
    offline_index_path: Path | str = DEFAULT_OFFLINE_INDEX_PATH,
    word_jaccard_threshold: float = 0.65,
    shingle_3gram_threshold: float = 0.60,
    partition_seed: int = OOD_PARTITION_SEED,
) -> dict[str, Any]:
    """Audits all 5 zero-leakage invariants across v4.0 training and evaluation splits."""
    base_rep = audit_zero_leakage(train_records, eval_suites, partition_seed=partition_seed)

    holdout_tokens = _collect_eval_holdout_paper_tokens(offline_index_path)
    eval_entities = set(EVAL_CALC_ENTITIES) | set(EVAL_JSON_ENTITIES)

    def _is_formal_syntax(prompt: str) -> bool:
        low_p = prompt.strip().lower()
        return low_p.startswith(("py:", "story:", "induce:", "revise:"))

    eval_nl_prompts: list[str] = []
    eval_num_sigs: set[tuple[Any, ...]] = set()
    for lst in eval_suites.values():
        for it in lst:
            p = str(it.get("prompt", ""))
            if p and not _is_formal_syntax(p):
                eval_nl_prompts.append(p)
            ns = it.get("numeric_signature")
            if ns:
                eval_num_sigs.add(tuple(ns))

    eval_ws = [word_token_set(p) for p in eval_nl_prompts]
    eval_sg = [_prompt_3grams(p) for p in eval_nl_prompts]

    near_dup_word_hits = 0
    near_dup_3gram_hits = 0
    max_word_jacc = 0.0
    max_3gram_jacc = 0.0
    holdout_paper_leaks = 0
    eval_entity_leaks = 0
    numeric_sig_leaks = 0

    for rec in train_records:
        p = str(rec.get("prompt", ""))
        th = str(rec.get("think", ""))
        an = str(rec.get("ans", ""))
        blob = f"{p} {th} {an}"

        if _contains_holdout_paper_id(blob, holdout_tokens):
            holdout_paper_leaks += 1

        low_blob = blob.lower()
        if any(ent in low_blob for ent in eval_entities):
            eval_entity_leaks += 1

        ns = rec.get("numeric_signature")
        if ns and tuple(ns) in eval_num_sigs:
            numeric_sig_leaks += 1

        if not _is_formal_syntax(p):
            ws = word_token_set(p)
            hit_w = False
            for ew in eval_ws:
                jw = jaccard_similarity(ws, ew)
                if jw > max_word_jacc:
                    max_word_jacc = jw
                if jw >= word_jaccard_threshold:
                    hit_w = True
            if hit_w:
                near_dup_word_hits += 1

            sg = _prompt_3grams(p)
            hit_g = False
            for eg in eval_sg:
                jg = _shingle_jaccard(sg, eg)
                if jg > max_3gram_jacc:
                    max_3gram_jacc = jg
                if jg >= shingle_3gram_threshold:
                    hit_g = True
            if hit_g:
                near_dup_3gram_hits += 1

    clean = (
        base_rep.clean
        and near_dup_word_hits == 0
        and near_dup_3gram_hits == 0
        and holdout_paper_leaks == 0
        and eval_entity_leaks == 0
        and numeric_sig_leaks == 0
    )
    return {
        "clean": bool(clean),
        "exact_prompt_overlaps": base_rep.exact_prompt_overlaps,
        "normalized_prompt_overlaps": base_rep.normalized_prompt_overlaps,
        "ood_induce_class_leaks": base_rep.ood_induce_class_leaks,
        "near_dup_word_hits": near_dup_word_hits,
        "near_dup_3gram_hits": near_dup_3gram_hits,
        "max_word_jaccard": round(max_word_jacc, 4),
        "max_3gram_jaccard": round(max_3gram_jacc, 4),
        "holdout_paper_leaks": holdout_paper_leaks,
        "eval_entity_leaks": eval_entity_leaks,
        "numeric_signature_leaks": numeric_sig_leaks,
        "details": base_rep.details,
    }
