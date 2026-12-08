"""Phase 0 Safety & Hygiene Suite: privacy scan, git/weight hygiene, AST verifier safety, and JSON strictness."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest


_REPO_ROOT = Path(__file__).resolve().parents[1]
_BRAIN_V1_PATH = _REPO_ROOT / "checkpoints" / "brain.pt"
_TOKENIZER_V1_PATH = _REPO_ROOT / "checkpoints" / "tokenizer.json"
_EXPECTED_BRAIN_V1_SHA256 = "89ff83c1b6c836cba3458cb759e004321409c3da0699d3fa3d275c55214ab1a5"
_EXPECTED_GIT_USER = "Manageriii"
_EXPECTED_GIT_EMAIL = "333952706+Manageriii@users.noreply.github.com"
_EXPECTED_REMOTE = "https://github.com/Manageriii/philosopher-micro-rsi.git"

# Only pre-existing MIT license copyright line is allowlisted for personal_id_or_loc.
_PERSONAL_ID_ALLOWLIST = frozenset({"LICENSE"})

# Disallowed third-party curated corpus filenames that must never be copied into the repo.
_FORBIDDEN_CURATED_FILES = frozenset(
    {
        "ai_reasoning_think.jsonl",
        "verifiable_frontier.jsonl",
        "curation_report.json",
    }
)


def _dynamic_privacy_patterns() -> dict[str, re.Pattern[str]]:
    u_dir = "/" + "Us" + "ers/"
    h_dir = "/" + "ho" + "me/"
    w_dir = "C:" + "\\" + "Us" + "ers" + "\\"
    local_id = "mar" + "kus"
    country = "fin" + "land"
    cities = ("hel" + "sinki", "es" + "poo", "tam" + "pere", "tur" + "ku", "ou" + "lu")
    domains = "|".join(
        [
            "gm" + "ail\\.com",
            "ya" + "hoo\\.com",
            "ic" + "loud\\.com",
            "hot" + "mail\\.com",
            "out" + "look\\.com",
            "pro" + "ton\\.me",
            "pro" + "tonmail\\.com",
        ]
    )
    return {
        "home_path": re.compile(re.escape(u_dir) + "|" + re.escape(h_dir) + "|" + re.escape(w_dir)),
        "personal_email": re.compile(rf"[A-Za-z0-9._%+-]+@(?:{domains})", re.IGNORECASE),
        "all_email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
        "phone": re.compile(
            r"(?<!\d)(?:\+(?:358|1|44|49|46|47)[-\s]?\d{2,4}[-\s]?\d{3,4}[-\s]?\d{2,4})(?!\d)"
        ),
        "ipv4": re.compile(
            r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|1?\d\d?)\b"
        ),
        "personal_id_or_loc": re.compile(
            rf"\b(?:{local_id}|{country}|{'|'.join(cities)})\b",
            re.IGNORECASE,
        ),
        "private_conv_uuid": re.compile(
            r"brain/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
            re.IGNORECASE,
        ),
    }


def _iter_repo_text_files() -> list[Path]:
    skip_dirs = {".git", "__pycache__", ".pytest_cache", ".venv", "checkpoints_v2"}
    binary_exts = {".pt", ".safetensors", ".npz", ".gguf", ".png", ".jpg", ".jpeg", ".pyc", ".pyo"}
    out: list[Path] = []
    for p in sorted(_REPO_ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(_REPO_ROOT)
        if any(part in skip_dirs for part in rel.parts):
            continue
        if p.suffix.lower() in binary_exts:
            continue
        out.append(p)
    return out


def _run_git(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=_REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


def _load_json_strict(path: Path) -> Any:
    def _reject_const(val: str) -> Any:
        raise ValueError(f"Non-standard JSON constant {val!r} in {path}")

    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh, parse_constant=_reject_const)


def _assert_all_numeric_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_numeric_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_all_numeric_finite(v, f"{path}[{idx}]")
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        assert math.isfinite(float(obj)), f"Non-finite number at {path}: {obj!r}"


def test_repository_privacy_and_no_push_scripts() -> None:
    pats = _dynamic_privacy_patterns()
    push_cmd = "git " + "push"
    zenodo_api = "zeno" + "do.org/api"

    text_files = _iter_repo_text_files()
    assert len(text_files) > 0

    for p in text_files:
        rel = p.relative_to(_REPO_ROOT).as_posix()
        txt = p.read_text(encoding="utf-8", errors="ignore")

        assert pats["home_path"].search(txt) is None, f"Home path literal found in {rel}"
        assert pats["personal_email"].search(txt) is None, f"Personal email found in {rel}"
        assert pats["phone"].search(txt) is None, f"Phone number pattern found in {rel}"
        assert pats["ipv4"].search(txt) is None, f"IPv4 literal found in {rel}"
        assert pats["private_conv_uuid"].search(txt) is None, (
            f"Private conversation UUID path found in {rel}"
        )

        for em in pats["all_email"].findall(txt):
            assert em == _EXPECTED_GIT_EMAIL, f"Unexpected email {em!r} in {rel}"

        if rel not in _PERSONAL_ID_ALLOWLIST:
            assert pats["personal_id_or_loc"].search(txt) is None, (
                f"Personal identifier/location found in {rel}"
            )

        if p.suffix in {".py", ".sh"} and not rel.startswith("tests/"):
            lower_txt = txt.lower()
            assert push_cmd not in lower_txt, f"Disallowed push command literal in {rel}"
            assert zenodo_api not in lower_txt, f"Disallowed Zenodo upload literal in {rel}"


def test_v1_checkpoint_immutability_sha256() -> None:
    assert _BRAIN_V1_PATH.is_file(), "Missing v1.0 baseline checkpoints/brain.pt"
    assert _TOKENIZER_V1_PATH.is_file(), "Missing v1.0 checkpoints/tokenizer.json"

    digest = hashlib.sha256(_BRAIN_V1_PATH.read_bytes()).hexdigest()
    assert digest == _EXPECTED_BRAIN_V1_SHA256, (
        f"checkpoints/brain.pt SHA-256 changed! expected={_EXPECTED_BRAIN_V1_SHA256}, got={digest}"
    )


def test_gitignore_weight_protection_and_local_only_git() -> None:
    gi_path = _REPO_ROOT / ".gitignore"
    assert gi_path.is_file(), "Missing .gitignore"
    gi = gi_path.read_text(encoding="utf-8")

    for required in (
        "__pycache__/",
        ".pytest_cache/",
        "checkpoints_v2/",
        "*.pt",
        "!checkpoints/brain.pt",
        "data/",
        "vault/knowledge_vault.jsonl",
    ):
        assert required in gi, f"Missing {required!r} in .gitignore"

    # Verify git check-ignore behavior on synthetic paths (no files created on disk)
    for should_ignore in (
        "checkpoints_v2/exp1_seed42.pt",
        "checkpoints/extra_weights.pt",
        "weights.pt",
        "vault/knowledge_vault.jsonl",
        "data/philosopher_curated/ai_reasoning_think.jsonl",
        ".pytest_cache/README.md",
        "philosopher/__pycache__/brain.cpython-315.pyc",
    ):
        res = _run_git(["check-ignore", "-q", should_ignore])
        assert res.returncode == 0, f"Expected git to ignore {should_ignore!r}"

    # Verify tracked v1.0 baseline brain.pt is NOT ignored
    brain_ign = _run_git(["check-ignore", "-q", "checkpoints/brain.pt"])
    assert brain_ign.returncode == 1, "checkpoints/brain.pt must not be ignored by .gitignore"

    # Verify local git identity, single remote, zero tags, and zero extra weight files tracked
    name = _run_git(["config", "--local", "user.name"])
    email = _run_git(["config", "--local", "user.email"])
    remotes = _run_git(["remote", "-v"])
    tags = _run_git(["tag", "-l"])
    ls_files = _run_git(["ls-files"])

    assert name.returncode == 0 and name.stdout.strip() == _EXPECTED_GIT_USER
    assert email.returncode == 0 and email.stdout.strip() == _EXPECTED_GIT_EMAIL
    assert remotes.returncode == 0 and _EXPECTED_REMOTE in remotes.stdout
    remote_names = {ln.split()[0] for ln in remotes.stdout.strip().splitlines() if ln.strip()}
    assert remote_names == {"origin"}

    tag_list = [ln.strip() for ln in tags.stdout.splitlines() if ln.strip()]
    assert tag_list == [], f"Unexpected git tags created locally: {tag_list}"

    tracked = [ln.strip() for ln in ls_files.stdout.splitlines() if ln.strip()]
    tracked_weights = [
        f for f in tracked if f.endswith((".pt", ".safetensors", ".npz", ".gguf"))
    ]
    assert tracked_weights == ["checkpoints/brain.pt"], (
        f"Unexpected tracked weight files: {tracked_weights}"
    )
    assert not any(f.startswith(("checkpoints_v2/", "data/")) for f in tracked)
    assert "vault/knowledge_vault.jsonl" not in tracked


def test_zero_eval_or_exec_in_verifier_modules() -> None:
    banned_calls = {"eval", "exec", "compile", "__import__"}
    banned_attrs = {("os", "system"), ("os", "popen"), ("subprocess", "Popen"), ("subprocess", "run")}

    verifier_files = sorted(
        {
            p
            for pat in (
                "*verifier*.py",
                "*sandbox*.py",
                "research_tools.py",
                "abstention_router.py",
                "v4_corpus.py",
                "rust_rsi_module.py",
                "v4_model.py",
                "v4_continual_and_evo.py",
                "v5_model.py",
                "v5_memory_wsp_evo.py",
                "v5_data_stream.py",
                "v5_rust_azr_verifier.py",
                "v5_train_h100.py",
                "v5_rlvr_and_wsp_train.py",
                "v5_benchmark_eval.py",
                "philosopher_chat.py",
                "exp12_v4_architecture_and_pretrain.py",
                "exp13_v4_rsi_and_wsp.py",
                "exp14_v4_continual_memory_and_evo.py",
                "exp15_v4_tools_research_and_abstention.py",
                "exp16_v4_specialist_posttrain_and_wsp_calib.py",
                "exp17_v5_local_verification.py",
            )
            for p in _REPO_ROOT.rglob(pat)
            if ".git" not in p.parts and not p.relative_to(_REPO_ROOT).as_posix().startswith("tests/")
        }
    )
    assert any(p.name == "sandbox_verifier.py" for p in verifier_files), (
        "Expected philosopher/sandbox_verifier.py to be audited"
    )

    for vf in verifier_files:
        rel = vf.relative_to(_REPO_ROOT).as_posix()
        tree = ast.parse(vf.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in banned_calls:
                    pytest.fail(f"Forbidden dynamic call {node.func.id}() in {rel}:{node.lineno}")
                if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                    pair = (node.func.value.id, node.func.attr)
                    if pair in banned_attrs:
                        pytest.fail(f"Forbidden shell call {pair[0]}.{pair[1]}() in {rel}:{node.lineno}")


def test_no_third_party_curated_corpora_copied_into_repo() -> None:
    data_dir = _REPO_ROOT / "data"
    if data_dir.exists():
        copied_files = [p for p in data_dir.rglob("*") if p.is_file()]
        assert copied_files == [], f"Third-party data files found inside repo/data/: {copied_files}"

    for p in _REPO_ROOT.rglob("*"):
        if ".git" in p.parts:
            continue
        if p.is_file() and p.name in _FORBIDDEN_CURATED_FILES:
            pytest.fail(f"Forbidden curated corpus file copied into repo: {p.relative_to(_REPO_ROOT)}")


def test_repo_json_files_are_strict_and_finite() -> None:
    json_files = [
        p
        for p in _iter_repo_text_files()
        if p.suffix.lower() == ".json"
    ]
    assert len(json_files) >= 3  # tokenizer.json, fixed_exam.json, rsi_state.json

    for jf in json_files:
        obj = _load_json_strict(jf)
        _assert_all_numeric_finite(obj, jf.relative_to(_REPO_ROOT).as_posix())


def test_verification_summary_manifest_integrity() -> None:
    vs_path = _REPO_ROOT / "results" / "verification_summary.json"
    assert vs_path.is_file(), "Missing results/verification_summary.json"
    vs = _load_json_strict(vs_path)
    _assert_all_numeric_finite(vs, "results/verification_summary.json")

    assert vs["verification_status"] == "PASS"
    assert vs["v30_released_to_github_and_hf"] is True
    assert vs["v35_released_to_github_and_hf"] is True
    assert vs["v35_strictly_local"] is False
    assert vs["v40_released_to_github_and_hf"] is True
    assert vs["v40_strictly_local"] is False
    assert vs["v50_released_to_github_and_hf"] is True
    assert vs["v50_strictly_local"] is False

    gh = vs["git_and_hygiene"]
    assert gh["v1_checkpoint_sha256"] == _EXPECTED_BRAIN_V1_SHA256
    assert gh["v1_checkpoint_unchanged"] is True
    assert gh["checkpoints_v2_gitignored"] is True
    assert gh["v35_release_approved_by_user"] is True
    assert gh["v35_git_pushes_executed"] == 1
    assert gh["v35_hf_uploads_executed"] == 1
    assert gh["v40_release_approved_by_user"] is True
    assert gh["v40_git_pushes_executed"] == 1
    assert gh["v40_hf_uploads_executed"] == 1
    assert gh["v50_release_approved_by_user"] is True
    assert gh["v50_git_pushes_executed"] == 1
    assert gh["v50_hf_uploads_executed"] == 1
    assert gh["git_tags_created"] == []
    assert gh["zero_eval_or_exec_in_verifiers"] is True
    assert gh["zero_third_party_corpora_copied"] is True
    assert gh["zero_pii_or_home_paths"] is True

    # Confirm every experiment artifact, figure, notebook, and learning guide listed in manifest exists on disk
    for req_exp in (
        "exp12_v4_architecture_and_pretrain",
        "exp13_v4_rsi_and_wsp",
        "exp14_v4_continual_memory_and_evo",
        "exp15_v4_tools_research_and_abstention",
        "exp16_v4_specialist_posttrain_and_wsp_calib",
        "exp17_v5_local_verification",
    ):
        assert req_exp in vs["experiments"], f"Missing manifest entry {req_exp}"
    for exp_key, exp_info in vs["experiments"].items():
        art = _REPO_ROOT / exp_info["artifact"]
        assert art.is_file(), f"Missing artifact for {exp_key}: {exp_info['artifact']}"
        assert exp_info["status"] == "VERIFIED"

    inv_scripts = vs["repository_inventory"]["scripts"]
    assert "scripts/v5_benchmark_eval.py" in inv_scripts
    for spath in inv_scripts:
        assert (_REPO_ROOT / spath).is_file(), f"Missing script {spath}"

    nb_meta = vs["documentation_and_education_audit"]["colab_h100_notebook"]
    assert (_REPO_ROOT / nb_meta["path"]).is_file(), f"Missing Colab notebook {nb_meta['path']}"
    assert nb_meta["zero_secrets_or_pii"] is True

    figs = vs["documentation_and_education_audit"]["figures"]
    dom = figs["chrome_headless_dom_audit"]
    assert dom["text_overlaps"] == 0
    assert dom["clipped_labels"] == 0
    assert len(dom["per_figure"]) == figs["svg_count"] == 17
    for fname in dom["per_figure"]:
        assert (_REPO_ROOT / "figures" / fname).is_file(), f"Missing figure {fname}"

    guides = vs["documentation_and_education_audit"]["learning_guides"]
    assert guides["cpu_snippets_executed"] == guides["cpu_snippets_byte_exact_pass"] == 39
    assert guides["broken_links"] == 0
    bare_k = next(k for k in guides if k.startswith("bare_dollar_count"))
    assert guides[bare_k] == 0
    assert len(guides["guides"]) == guides["guide_count"] == 15
    for gpath in guides["guides"]:
        assert (_REPO_ROOT / gpath).is_file(), f"Missing learning guide {gpath}"

    ps = vs["pytest_suite"]
    assert ps["failed"] == 0 and ps["skipped"] == 0
    assert ps["passed"] == ps["total_tests"] == 292
    assert len(list((_REPO_ROOT / "tests").glob("test_*.py"))) == ps["test_files"] == 30

