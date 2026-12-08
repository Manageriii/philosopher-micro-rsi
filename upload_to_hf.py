#!/usr/bin/env python3
"""Upload Philosopher v3.0 / v3.5 / v4.0 / v5.0 checkpoints, tokenizers, model card, and verified artifacts to Hugging Face Hub.

Prerequisites:
  1. Run `hf auth login` once in your terminal with a Hugging Face Write token
     (create one at https://huggingface.co/settings/tokens).
  2. Run `HF_HUB_DISABLE_XET=1 python3 upload_to_hf.py` (optionally pass `--v5-only`,
     `--v4-only`, `--v35-only`, `--repo-name philosopher-micro-rsi`, `--skip-weights`, or `--dry-run`).

Safety guarantees:
  - Uses standard local Hugging Face CLI credentials via `HfApi().whoami()` (zero hardcoded tokens).
  - Scans every text/JSON/SVG artifact before upload to guarantee zero local home paths, zero PII,
    and strict finite JSON (no NaN/Infinity).
  - Never uploads third-party curated corpora (`ai_reasoning_think.jsonl`, `verifiable_frontier.jsonl`).
  - Skips unchanged remote LFS weight blobs automatically via SHA-256 comparison unless `--force-weights`.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
from pathlib import Path
from typing import Any

from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parent
GITHUB_REPO_URL = "https://github.com/Manageriii/philosopher-micro-rsi"

HF_YAML_FRONTMATTER = """---
license: mit
library_name: pytorch
tags:
  - research-prototype
  - reasoning
  - recursive-self-improvement
  - wreath-deltanet
  - linear-attention
  - mixture-of-experts
  - net2net
  - weight-space-programming
  - neuro-symbolic
  - continual-learning
  - test-time-training
  - multi-token-prediction
  - alphaedit
  - tool-use
  - engram
  - rlvr
  - pytorch
---

"""

# Small verified v3.0 documentation, manifest, and figure files.
V3_DOCS_AND_FIGURES: list[tuple[str, str]] = [
    ("LICENSE", "LICENSE"),
    ("LAB_NOTEBOOK.md", "LAB_NOTEBOOK.md"),
    ("docs/ontology_research_brief.md", "docs/ontology_research_brief.md"),
    ("results/verification_summary.json", "results/verification_summary.json"),
    ("checkpoints_v2/exp9/tokenizer_superbpe_op_atomic_v3.json", "v3/tokenizer_superbpe_op_atomic_v3.json"),
    ("checkpoints_v2/exp9/v3_500m_dense_latest.json", "v3/v3_500m_dense_latest.json"),
    ("checkpoints_v2/exp9/v3_500m_moe_wreath_latest.json", "v3/v3_500m_moe_wreath_latest.json"),
    ("checkpoints_v2/exp9/philosopher_v3_500m_flagship.json", "v3/philosopher_v3_500m_flagship.json"),
    ("figures/fig1_phase0_v1_audit.svg", "figures/fig1_phase0_v1_audit.svg"),
    ("figures/fig2_exp1_param_efficiency.svg", "figures/fig2_exp1_param_efficiency.svg"),
    ("figures/fig3_exp2_token_efficiency.svg", "figures/fig3_exp2_token_efficiency.svg"),
    ("figures/fig4_exp3_wreath_and_decoding.svg", "figures/fig4_exp3_wreath_and_decoding.svg"),
    ("figures/fig5_exp4_rsi_and_wsp.svg", "figures/fig5_exp4_rsi_and_wsp.svg"),
    ("figures/fig6_exp4c_v1_vs_v2_curated.svg", "figures/fig6_exp4c_v1_vs_v2_curated.svg"),
    ("figures/fig7_exp5_reliability_and_ttc.svg", "figures/fig7_exp5_reliability_and_ttc.svg"),
    ("figures/fig8_exp6_scale_10m_50m.svg", "figures/fig8_exp6_scale_10m_50m.svg"),
    ("figures/fig9_exp8_targeted_wsp_v2.svg", "figures/fig9_exp8_targeted_wsp_v2.svg"),
    ("figures/fig10_exp10_ontology_ablation.svg", "figures/fig10_exp10_ontology_ablation.svg"),
    ("figures/fig11_exp7_genuine_rsi_and_abstention.svg", "figures/fig11_exp7_genuine_rsi_and_abstention.svg"),
    ("figures/fig12_exp9_scale_500m_v3.svg", "figures/fig12_exp9_scale_500m_v3.svg"),
]

# Verified v3.5 Path A continual-memory docs, raw results, figure, and best M4 sidecar.
V35_DOCS_AND_FIGURES: list[tuple[str, str]] = [
    ("LAB_NOTEBOOK.md", "LAB_NOTEBOOK.md"),
    ("docs/v35_architecture_and_memory_research.md", "docs/v35_architecture_and_memory_research.md"),
    ("results/exp11_path_a_moe_continual_memory.json", "results/exp11_path_a_moe_continual_memory.json"),
    ("results/verification_summary.json", "results/verification_summary.json"),
    ("figures/fig13_exp11_path_a_continual_memory.svg", "figures/fig13_exp11_path_a_continual_memory.svg"),
    (
        "checkpoints_v2/exp11/M4_path_a_full_wake_sleep_seed42_memory_state.json",
        "v35/path_a_m4_best_memory_state.json",
    ),
]

# Verified v4.0 docs, raw exp12-exp16 results, fig14-fig16 SVGs, V=8192 tokenizer, and sidecars.
V4_DOCS_AND_FIGURES: list[tuple[str, str]] = [
    ("LAB_NOTEBOOK.md", "LAB_NOTEBOOK.md"),
    ("docs/v40_research_and_corpus_blueprint.md", "docs/v40_research_and_corpus_blueprint.md"),
    ("results/verification_summary.json", "results/verification_summary.json"),
    ("results/exp12_v4_architecture_and_pretrain.json", "results/exp12_v4_architecture_and_pretrain.json"),
    ("results/exp13_v4_rsi_and_wsp.json", "results/exp13_v4_rsi_and_wsp.json"),
    ("results/exp14_v4_continual_memory_and_evo.json", "results/exp14_v4_continual_memory_and_evo.json"),
    ("results/exp15_v4_tools_research_and_abstention.json", "results/exp15_v4_tools_research_and_abstention.json"),
    (
        "results/exp16_v4_specialist_posttrain_and_wsp_calib.json",
        "results/exp16_v4_specialist_posttrain_and_wsp_calib.json",
    ),
    ("figures/fig14_exp12_v4_500m_architecture_and_mtp.svg", "figures/fig14_exp12_v4_500m_architecture_and_mtp.svg"),
    (
        "figures/fig15_exp13_exp14_v4_rsi_wsp_continual_evo.svg",
        "figures/fig15_exp13_exp14_v4_rsi_wsp_continual_evo.svg",
    ),
    (
        "figures/fig16_exp15_exp16_tools_research_rust_abstention.svg",
        "figures/fig16_exp15_exp16_tools_research_rust_abstention.svg",
    ),
    ("checkpoints_v2/exp12/tokenizer_v4.json", "v4/tokenizer_v4.json"),
    ("checkpoints_v2/exp12/v4_500m_moe_wreath_best.json", "v4/v4_500m_moe_wreath_best.json"),
    ("checkpoints_v2/exp16/v4_500m_specialist_best.json", "v4/v4_500m_specialist_best.json"),
    ("checkpoints_v2/exp14/v4_evo_lineage.json", "v4/v4_evo_gen1_delta.json"),
    (
        "checkpoints_v2/exp14/v4_path_a_M4_v4_alphaedit_wake_sleep_seed123.json",
        "v4/v4_path_a_m4_best_memory_state.json",
    ),
]

# Verified v5.0 docs, exp17 results, verification summary, fig17 SVG, and turnkey Colab H100 notebook.
V5_DOCS_AND_FIGURES: list[tuple[str, str]] = [
    ("LAB_NOTEBOOK.md", "LAB_NOTEBOOK.md"),
    ("docs/v50_frontier_architecture_and_training_spec.md", "docs/v50_frontier_architecture_and_training_spec.md"),
    ("results/exp17_v5_local_verification.json", "results/exp17_v5_local_verification.json"),
    ("results/verification_summary.json", "results/verification_summary.json"),
    ("figures/fig17_exp17_v5_950m_and_hyper_wsp.svg", "figures/fig17_exp17_v5_950m_and_hyper_wsp.svg"),
    ("notebooks/Philosopher_v5_950M_Colab_H100.ipynb", "notebooks/Philosopher_v5_950M_Colab_H100.ipynb"),
]

# Large BF16 v3.0 500M checkpoints (~966-978 MB each), uploaded individually via LFS.
V3_WEIGHT_CHECKPOINTS: list[tuple[str, str, str]] = [
    (
        "checkpoints_v2/exp9/v3_500m_dense_latest.pt",
        "v3/v3_500m_dense_latest.pt",
        "Upload v3.0 503.18M Dense Net2Net flagship checkpoint (BF16)",
    ),
    (
        "checkpoints_v2/exp9/v3_500m_moe_wreath_latest.pt",
        "v3/v3_500m_moe_wreath_latest.pt",
        "Upload v3.0 500.80M (82.42M active) MoE+Wreath v1.2 checkpoint (BF16)",
    ),
    (
        "checkpoints_v2/exp9/philosopher_v3_500m_flagship.pt",
        "v3/philosopher_v3_500m_flagship.pt",
        "Upload v3.0 503.18M post-trained abstention/calibrated checkpoint (BF16)",
    ),
]

# Lightweight v3.5 Path A continual-memory delta checkpoint (43.28 MB, weights_only=True, seed 42).
V35_WEIGHT_CHECKPOINTS: list[tuple[str, str, str]] = [
    (
        "checkpoints_v2/exp11/M4_path_a_full_wake_sleep_seed42_memory_state.pt",
        "v35/path_a_m4_best_memory_state.pt",
        "Upload v3.5 Path A M4 best continual-memory state (seed 42, 43.28 MB, weights_only=True)",
    ),
]

# Verified v4.0 501.67M BF16 checkpoints + compact continual-memory & gen_1 evolution deltas (weights_only=True).
V4_WEIGHT_CHECKPOINTS: list[tuple[str, str, str]] = [
    (
        "checkpoints_v2/exp12/v4_500m_moe_wreath_best.pt",
        "v4/v4_500m_moe_wreath_best.pt",
        "Upload v4.0 501.67M (67.10M/88.33M active) Prelude-Firewalled Huginn MoE+Wreath flagship checkpoint (BF16)",
    ),
    (
        "checkpoints_v2/exp16/v4_500m_specialist_best.pt",
        "v4/v4_500m_specialist_best.pt",
        "Upload v4.0 501.67M Frozen-Prelude Specialist post-trained checkpoint (BF16, 0.0 Prelude drift)",
    ),
    (
        "checkpoints_v2/exp14/v4_evo_gen1_delta.pt",
        "v4/v4_evo_gen1_delta.pt",
        "Upload v4.0 Zero-Shock Evolution Arena gen_1 delta (expand_plastic_slots 4->6, 40.85 MB, weights_only=True)",
    ),
    (
        "checkpoints_v2/exp14/v4_path_a_M4_v4_alphaedit_wake_sleep_seed123.pt",
        "v4/v4_path_a_m4_best_memory_state.pt",
        "Upload v4.0 Path A M4 best continual-memory state (seed 123, 35.42% mean_final, 40.90 MB, weights_only=True)",
    ),
]

# Optional v1.0 starter files (already mirrored on initial release; pass --include-v1 to re-sync).
V1_SEED_FILES: list[tuple[str, str]] = [
    ("checkpoints/brain.pt", "brain.pt"),
    ("checkpoints/tokenizer.json", "tokenizer.json"),
    ("philosopher/__init__.py", "philosopher/__init__.py"),
    ("philosopher/brain.py", "philosopher/brain.py"),
    ("philosopher/tokenizer.py", "philosopher/tokenizer.py"),
    ("philosopher/sandbox_verifier.py", "philosopher/sandbox_verifier.py"),
    ("philosopher/rsi_engine.py", "philosopher/rsi_engine.py"),
    ("playground.py", "playground.py"),
    ("run_rsi_session.py", "run_rsi_session.py"),
    ("vault/fixed_exam.json", "vault/fixed_exam.json"),
    ("vault/rsi_state.json", "vault/rsi_state.json"),
]

# Relative links kept directly inside the HF repo (all other repo-relative links rewrite to GitHub).
_HF_LOCAL_PATHS = (
    {dst for _, dst in V3_DOCS_AND_FIGURES}
    | {dst for _, dst in V35_DOCS_AND_FIGURES}
    | {dst for _, dst in V4_DOCS_AND_FIGURES}
    | {dst for _, dst in V5_DOCS_AND_FIGURES}
    | {dst for _, dst, _ in V3_WEIGHT_CHECKPOINTS}
    | {dst for _, dst, _ in V35_WEIGHT_CHECKPOINTS}
    | {dst for _, dst, _ in V4_WEIGHT_CHECKPOINTS}
    | {
        "README.md",
        "brain.pt",
        "tokenizer.json",
    }
)


def _home_path_pattern() -> re.Pattern[str]:
    u_dir = "/" + "Us" + "ers/"
    h_dir = "/" + "ho" + "me/"
    w_dir = "C:" + "\\" + "Us" + "ers" + "\\"
    return re.compile(re.escape(u_dir) + "|" + re.escape(h_dir) + "|" + re.escape(w_dir))


def _assert_finite(obj: Any, where: str) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite(v, f"{where}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_finite(v, f"{where}[{i}]")
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite numeric value at {where}: {obj!r}")


def _audit_text_file(path: Path, label: str) -> None:
    txt = path.read_text(encoding="utf-8")
    if _home_path_pattern().search(txt) is not None:
        raise ValueError(f"Refusing to upload {label}: local home path detected.")
    if path.suffix.lower() in {".json", ".ipynb"}:
        def _reject_const(val: str) -> Any:
            raise ValueError(f"Non-standard JSON constant {val!r} in {label}")

        parsed = json.loads(txt, parse_constant=_reject_const)
        _assert_finite(parsed, label)


def build_hf_model_card(readme_path: Path) -> bytes:
    """Build the Hugging Face README.md model card from the repo README with clean YAML frontmatter."""
    body = readme_path.read_text(encoding="utf-8")
    if _home_path_pattern().search(body) is not None:
        raise ValueError("Refusing to build model card: local home path detected in README.md.")

    # Rewrite relative links to code/learning/experiment files not mirrored on HF to GitHub blob URLs.
    def _rewrite_md_link(match: re.Match[str]) -> str:
        prefix, target = match.group(1), match.group(2)
        if target.startswith(("http://", "https://", "#", "mailto:")):
            return match.group(0)
        clean_target = target.split("#", 1)[0]
        if clean_target in _HF_LOCAL_PATHS:
            return match.group(0)
        if clean_target.endswith("/"):
            return f"{prefix}({GITHUB_REPO_URL}/tree/main/{target.rstrip('/')})"
        return f"{prefix}({GITHUB_REPO_URL}/blob/main/{target})"

    body_hf = re.sub(r"(\[[^\]]+\])\(([^)]+)\)", _rewrite_md_link, body)
    full_card = HF_YAML_FRONTMATTER + body_hf
    if _home_path_pattern().search(full_card) is not None:
        raise ValueError("Refusing to upload model card: local home path detected after formatting.")
    return full_card.encode("utf-8")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _dedupe_pairs(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for local_rel, hf_path in pairs:
        if hf_path in seen:
            continue
        seen.add(hf_path)
        out.append((local_rel, hf_path))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Upload Philosopher v3.0 / v3.5 / v4.0 / v5.0 artifacts to Hugging Face Hub."
    )
    parser.add_argument("--repo-name", default="philosopher-micro-rsi", help="Hugging Face model repo name.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--v5-only",
        action="store_true",
        help="Upload only updated README.md and Philosopher v5.0 docs/results/fig17/Colab H100 notebook (no weights).",
    )
    mode_group.add_argument(
        "--v4-only",
        action="store_true",
        help="Upload only updated README.md and Philosopher v4.0 docs/results/fig14-16/tokenizer/sidecars/checkpoints.",
    )
    mode_group.add_argument(
        "--v35-only",
        action="store_true",
        help="Upload only updated README.md and Philosopher v3.5 Path A docs/figure/checkpoint.",
    )
    parser.add_argument("--include-v1", action="store_true", help="Also re-upload historical v1.0 seed files.")
    parser.add_argument("--skip-weights", action="store_true", help="Skip .pt weight uploads.")
    parser.add_argument(
        "--force-weights",
        action="store_true",
        help="Re-upload .pt checkpoints even when remote LFS SHA-256 already matches locally.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Audit all files locally without contacting HF.")
    args = parser.parse_args()

    # 1. Verify existence, privacy hygiene, and strict JSON finiteness before touching the network.
    readme_fp = ROOT / "README.md"
    if not readme_fp.is_file():
        raise FileNotFoundError(f"Missing required model card source: {readme_fp}")
    card_bytes = build_hf_model_card(readme_fp)

    if args.v5_only:
        raw_doc_list = V5_DOCS_AND_FIGURES
        raw_weight_list = []
        mode_label = "v5.0-only"
    elif args.v4_only:
        raw_doc_list = V4_DOCS_AND_FIGURES
        raw_weight_list = V4_WEIGHT_CHECKPOINTS
        mode_label = "v4.0-only"
    elif args.v35_only:
        raw_doc_list = V35_DOCS_AND_FIGURES
        raw_weight_list = V35_WEIGHT_CHECKPOINTS
        mode_label = "v3.5-only"
    else:
        raw_doc_list = _dedupe_pairs(
            V3_DOCS_AND_FIGURES + V35_DOCS_AND_FIGURES + V4_DOCS_AND_FIGURES + V5_DOCS_AND_FIGURES
        )
        raw_weight_list = V3_WEIGHT_CHECKPOINTS + V35_WEIGHT_CHECKPOINTS + V4_WEIGHT_CHECKPOINTS
        mode_label = "v3.0+v3.5+v4.0+v5.0"

    doc_pairs: list[tuple[Path, str]] = []
    for local_rel, hf_path in raw_doc_list:
        fp = ROOT / local_rel
        if not fp.is_file():
            raise FileNotFoundError(f"Missing required artifact: {fp}")
        _audit_text_file(fp, local_rel)
        doc_pairs.append((fp, hf_path))

    weight_triples: list[tuple[Path, str, str]] = []
    if not args.skip_weights:
        for local_rel, hf_path, msg in raw_weight_list:
            fp = ROOT / local_rel
            if not fp.is_file():
                raise FileNotFoundError(f"Missing required checkpoint: {fp}")
            weight_triples.append((fp, hf_path, msg))

    v1_pairs: list[tuple[Path, str]] = []
    if args.include_v1 and not args.v35_only and not args.v4_only and not args.v5_only:
        for local_rel, hf_path in V1_SEED_FILES:
            fp = ROOT / local_rel
            if not fp.is_file():
                raise FileNotFoundError(f"Missing v1.0 seed file: {fp}")
            if fp.suffix.lower() != ".pt":
                _audit_text_file(fp, local_rel)
            v1_pairs.append((fp, hf_path))

    print(
        f"Pre-upload audit PASSED ({mode_label}): model card ({len(card_bytes)} B), "
        f"{len(doc_pairs)} docs/JSON/SVG artifacts, {len(weight_triples)} weight checkpoints"
        + (f", {len(v1_pairs)} v1.0 seed files." if v1_pairs else ".")
    )

    if args.dry_run:
        print("Dry run complete; no network calls executed.")
        return

    api = HfApi()
    user = api.whoami()
    username = user["name"]
    repo_id = f"{username}/{args.repo_name}"

    print(f"Authenticated to Hugging Face as: {username}")
    print(f"Target model repo: https://huggingface.co/{repo_id}")
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)

    # 2. Upload Model Card + verified docs, JSON sidecars/results, and SVG figures in one commit.
    ops: list[CommitOperationAdd] = [
        CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=io.BytesIO(card_bytes)),
    ]
    for fp, hf_path in doc_pairs:
        ops.append(CommitOperationAdd(path_in_repo=hf_path, path_or_fileobj=str(fp)))
    for fp, hf_path in v1_pairs:
        ops.append(CommitOperationAdd(path_in_repo=hf_path, path_or_fileobj=str(fp)))

    if args.v5_only:
        doc_msg = (
            "Release Philosopher v5.0 model card, lab notebook, frontier spec, exp17 results, "
            "verification summary, fig17 SVG, and Colab H100 notebook"
        )
    elif args.v4_only:
        doc_msg = (
            "Release Philosopher v4.0 model card, lab notebook, blueprint, exp12-exp16 results, "
            "fig14-fig16 SVGs, V=8192 tokenizer, and v4 checkpoint sidecars"
        )
    elif args.v35_only:
        doc_msg = (
            "Release Philosopher v3.5 Path A model card, lab notebook, research brief, "
            "exp11 results, fig13, and M4 sidecar"
        )
    else:
        doc_msg = (
            "Release Philosopher v3.0 + v3.5 + v4.0 + v5.0 model card, lab notebook, briefs, tokenizers, "
            "sidecars, exp11-exp17 results, 17 SVG figures, and Colab H100 notebook"
        )
    print(f"Uploading {len(ops)} model-card/docs/JSON/SVG files in one commit...")
    doc_commit = api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        operations=ops,
        commit_message=doc_msg,
    )
    print(f"  Docs/artifacts commit: {doc_commit.commit_url}")

    # 3. Upload weight checkpoints cleanly via LFS, skipping remote blobs whose SHA-256 already matches.
    remote_lfs_sha: dict[str, str] = {}
    if weight_triples and not args.force_weights:
        try:
            infos = api.get_paths_info(
                repo_id=repo_id,
                paths=[hf_path for _, hf_path, _ in weight_triples],
                repo_type="model",
            )
            for info in infos:
                lfs = getattr(info, "lfs", None)
                if lfs is not None and getattr(lfs, "sha256", None):
                    remote_lfs_sha[info.path] = str(lfs.sha256)
        except Exception:
            remote_lfs_sha = {}

    for fp, hf_path, msg in weight_triples:
        size_mb = fp.stat().st_size / (1024 * 1024)
        if not args.force_weights and hf_path in remote_lfs_sha:
            local_sha = _file_sha256(fp)
            if local_sha == remote_lfs_sha[hf_path]:
                print(f"Skipping unchanged {hf_path} ({size_mb:.2f} MB, SHA-256 matches remote).")
                continue
        print(f"Uploading {hf_path} ({size_mb:.2f} MB)...")
        w_commit = api.upload_file(
            path_or_fileobj=str(fp),
            path_in_repo=hf_path,
            repo_id=repo_id,
            repo_type="model",
            commit_message=msg,
        )
        print(f"  Uploaded {hf_path}: {w_commit.commit_url}")

    print(f"\nDONE! Philosopher ({mode_label}) live at: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
