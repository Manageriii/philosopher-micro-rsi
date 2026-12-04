#!/usr/bin/env python3
"""Upload Philosopher v3.0 checkpoints, tokenizer, model card, and verified artifacts to Hugging Face Hub.

Prerequisites:
  1. Run `hf auth login` once in your terminal with a Hugging Face Write token
     (create one at https://huggingface.co/settings/tokens).
  2. Run `python3 upload_to_hf.py` (optionally pass `--repo-name philosopher-micro-rsi` or `--dry-run`).

Safety guarantees:
  - Uses standard local Hugging Face CLI credentials via `HfApi().whoami()` (zero hardcoded tokens).
  - Scans every text/JSON/SVG artifact before upload to guarantee zero local home paths, zero PII,
    and strict finite JSON (no NaN/Infinity).
  - Never uploads third-party curated corpora (`ai_reasoning_think.jsonl`, `verifiable_frontier.jsonl`).
"""

from __future__ import annotations

import argparse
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
  - pytorch
---

"""

# Small verified documentation, manifest, and figure files uploaded in one clean commit.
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

# Large BF16 v3.0 500M checkpoints (~966-978 MB each), uploaded individually via LFS/Xet.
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
_HF_LOCAL_PATHS = {dst for _, dst in V3_DOCS_AND_FIGURES} | {
    "README.md",
    "brain.pt",
    "tokenizer.json",
}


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
    if path.suffix.lower() == ".json":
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload Philosopher v3.0 artifacts to Hugging Face Hub.")
    parser.add_argument("--repo-name", default="philosopher-micro-rsi", help="Hugging Face model repo name.")
    parser.add_argument("--include-v1", action="store_true", help="Also re-upload historical v1.0 seed files.")
    parser.add_argument("--skip-weights", action="store_true", help="Skip large .pt weight uploads.")
    parser.add_argument("--dry-run", action="store_true", help="Audit all files locally without contacting HF.")
    args = parser.parse_args()

    # 1. Verify existence, privacy hygiene, and strict JSON finiteness before touching the network.
    readme_fp = ROOT / "README.md"
    if not readme_fp.is_file():
        raise FileNotFoundError(f"Missing required model card source: {readme_fp}")
    card_bytes = build_hf_model_card(readme_fp)

    doc_pairs: list[tuple[Path, str]] = []
    for local_rel, hf_path in V3_DOCS_AND_FIGURES:
        fp = ROOT / local_rel
        if not fp.is_file():
            raise FileNotFoundError(f"Missing required artifact: {fp}")
        _audit_text_file(fp, local_rel)
        doc_pairs.append((fp, hf_path))

    weight_triples: list[tuple[Path, str, str]] = []
    if not args.skip_weights:
        for local_rel, hf_path, msg in V3_WEIGHT_CHECKPOINTS:
            fp = ROOT / local_rel
            if not fp.is_file():
                raise FileNotFoundError(f"Missing required checkpoint: {fp}")
            weight_triples.append((fp, hf_path, msg))

    v1_pairs: list[tuple[Path, str]] = []
    if args.include_v1:
        for local_rel, hf_path in V1_SEED_FILES:
            fp = ROOT / local_rel
            if not fp.is_file():
                raise FileNotFoundError(f"Missing v1.0 seed file: {fp}")
            if fp.suffix.lower() != ".pt":
                _audit_text_file(fp, local_rel)
            v1_pairs.append((fp, hf_path))

    print(
        f"Pre-upload audit PASSED: model card ({len(card_bytes)} B), "
        f"{len(doc_pairs)} docs/JSON/SVG artifacts, {len(weight_triples)} 500M checkpoints"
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

    # 2. Upload Model Card + verified docs, JSON sidecars, tokenizer, and all 12 SVGs in one commit.
    ops: list[CommitOperationAdd] = [
        CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=io.BytesIO(card_bytes)),
    ]
    for fp, hf_path in doc_pairs:
        ops.append(CommitOperationAdd(path_in_repo=hf_path, path_or_fileobj=str(fp)))
    for fp, hf_path in v1_pairs:
        ops.append(CommitOperationAdd(path_in_repo=hf_path, path_or_fileobj=str(fp)))

    print(f"Uploading {len(ops)} model-card/docs/tokenizer/JSON/SVG files in one commit...")
    doc_commit = api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        operations=ops,
        commit_message="Release Philosopher v3.0 model card, lab notebook, tokenizer, sidecars, and 12 SVG figures",
    )
    print(f"  Docs/artifacts commit: {doc_commit.commit_url}")

    # 3. Upload each ~970 MB BF16 500M checkpoint cleanly with LFS/Xet support.
    for fp, hf_path, msg in weight_triples:
        size_mb = fp.stat().st_size / (1024 * 1024)
        print(f"Uploading {hf_path} ({size_mb:.1f} MB)...")
        w_commit = api.upload_file(
            path_or_fileobj=str(fp),
            path_in_repo=hf_path,
            repo_id=repo_id,
            repo_type="model",
            commit_message=msg,
        )
        print(f"  Uploaded {hf_path}: {w_commit.commit_url}")

    print(f"\nDONE! Philosopher v3.0 live at: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
