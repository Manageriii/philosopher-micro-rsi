#!/usr/bin/env python3
"""Opt-In Isolated ``rustc`` Compile & Unit-Test Runner for Philosopher v5.0 AZR-Rust RLVR.

Placed strictly under ``scripts/`` (keeping ``philosopher_v2/v5_*.py`` 100% pure Python with
ZERO ``subprocess`` calls!) and hardened with defense-in-depth isolation:

  1. **Mandatory Pre-Flight Static Safety Gate FIRST:** Runs
     ``v5_rust_azr_verifier.check_rust_azr_safety`` (which enforces
     ``rust_rsi_module.check_rust_snippet(code)["rsi_safe"]`` plus compile-time macro/FFI
     blocks banning ``unsafe``, ``extern``, ``std::process``, ``std::fs``, ``std::net``,
     ``std::env``, ``std::os``, ``std::ffi``, ``std::io``, ``std::thread``, ``asm!``,
     ``include!``, ``include_str!``, ``include_bytes!``, ``env!``, ``option_env!``,
     ``#[link]``, ``#[no_mangle]``, ``.unwrap()``, ``.expect()``, and ``panic!``) BEFORE
     ``rustc`` ever sees a single byte of code.
  2. **Defense-in-Depth Compiler Flag:** Prepends ``#![forbid(unsafe_code)]`` to the temporary
     source file before compilation.
  3. **Strict Subprocess Isolation:** List-arg invocation ONLY (NEVER ``shell=True``), isolated
     ``tempfile.TemporaryDirectory``, minimal sanitized environment (no user secrets),
     POSIX ``RLIMIT`` CPU/file-size/core bounds, hard wall timeouts (default ``10s`` compile,
     ``3s`` unit-test execution), and strict ``64 KB`` output cap with temporary-path scrubbing.
  4. **Graceful Unavailable Fallback:** Checks ``shutil.which("rustc")`` and falls back cleanly
     to pure-Python ``check_rust_azr_safety`` when ``rustc`` is not installed.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import resource
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from philosopher_v2.rust_rsi_module import _strip_code_fences
from philosopher_v2.v5_rust_azr_verifier import check_rust_azr_safety

MAX_OUTPUT_BYTES = 64 * 1024  # 64 KB hard output cap
DEFAULT_COMPILE_TIMEOUT_S = 10.0
DEFAULT_TEST_TIMEOUT_S = 3.0
DEFAULT_MAX_FILE_BYTES = 32 * 1024 * 1024  # 32 MB temp artifact cap for rustc compilation
DEFAULT_TEST_MAX_FILE_BYTES = 256 * 1024  # 256 KB strict output-file cap for test execution
DEFAULT_LINUX_MEM_BYTES = 512 * 1024 * 1024  # 512 MB test-binary address-space cap on Linux

_RUSTC_ERR_CODE_RE = re.compile(r"\bE\d{4}\b")


def _cap_and_scrub(raw: bytes | str | None, scrub_prefixes: tuple[str, ...]) -> str:
    """Caps captured output strictly to 64 KB and scrubs temporary filesystem paths."""
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        text = raw[:MAX_OUTPUT_BYTES].decode("utf-8", errors="replace")
    else:
        encoded = raw.encode("utf-8", errors="replace")[:MAX_OUTPUT_BYTES]
        text = encoded.decode("utf-8", errors="replace")
    for pref in scrub_prefixes:
        if pref:
            text = text.replace(pref, "<sandbox>")
    return text.strip()


def _make_rlimit_preexec(
    cpu_seconds: int,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    apply_linux_as_limit: bool = False,
    linux_as_bytes: int = DEFAULT_LINUX_MEM_BYTES,
) -> Callable[[], None]:
    """Builds a POSIX ``preexec_fn`` enforcing CPU, file-size, core-dump, and memory bounds."""
    cpu_lim = max(1, int(cpu_seconds))

    def _apply_limits() -> None:
        for res_key, limits in (
            (resource.RLIMIT_CPU, (cpu_lim, cpu_lim + 1)),
            (resource.RLIMIT_FSIZE, (max_file_bytes, max_file_bytes)),
            (resource.RLIMIT_CORE, (0, 0)),
        ):
            try:
                soft_cur, hard_cur = resource.getrlimit(res_key)
                s_lim = limits[0] if hard_cur == resource.RLIM_INFINITY else min(limits[0], hard_cur)
                h_lim = limits[1] if hard_cur == resource.RLIM_INFINITY else min(limits[1], hard_cur)
                if s_lim > h_lim:
                    s_lim = h_lim
                resource.setrlimit(res_key, (s_lim, h_lim))
            except (OSError, ValueError):
                pass
        if apply_linux_as_limit and platform.system().lower() == "linux":
            try:
                _, hard_as = resource.getrlimit(resource.RLIMIT_AS)
                lim = linux_as_bytes if hard_as == resource.RLIM_INFINITY else min(linux_as_bytes, hard_as)
                resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
            except (OSError, ValueError):
                pass

    return _apply_limits


def _build_minimal_env(tmpdir: str, rustc_path: str) -> dict[str, str]:
    """Constructs a minimal clean environment (no user secrets or ambient env vars)."""
    path_parts = [str(Path(rustc_path).resolve().parent), "/usr/bin", "/bin"]
    if os.path.isdir("/opt/homebrew/bin"):
        path_parts.insert(1, "/opt/homebrew/bin")
    # Preserve standard toolchain lookup without exposing personal user variables
    dedup_path = ":".join(dict.fromkeys(p for p in path_parts if p))
    return {
        "PATH": dedup_path,
        "HOME": tmpdir,
        "TMPDIR": tmpdir,
        "RUST_BACKTRACE": "0",
        "LANG": "C",
    }


def _prepend_forbid_unsafe(code: str) -> str:
    stripped = code.lstrip()
    if stripped.startswith("#![forbid(unsafe_code)]"):
        return code
    return "#![forbid(unsafe_code)]\n" + code


def run_rustc_compile_check(
    code: str,
    test_harness: str | None = None,
    *,
    compile_timeout_s: float = DEFAULT_COMPILE_TIMEOUT_S,
    test_timeout_s: float = DEFAULT_TEST_TIMEOUT_S,
    deny_warnings: bool = False,
    rustc_bin: str | None = None,
) -> dict[str, Any]:
    """Safely compiles (and optionally unit-tests) a Rust snippet in an isolated temp directory.

    Always enforces ``check_rust_azr_safety`` FIRST before ever touching ``rustc``.
    Returns a strictly JSON-serializable dict with keys:
      ``available``, ``compiled``, ``tests_passed``, ``static_ok``, ``stderr_excerpt``,
      ``error_codes``, ``rsi_safe``, ``rustc_invoked``, ``timed_out``, ``mode``.
    """
    raw_code = _strip_code_fences(str(code or ""))
    pre = check_rust_azr_safety(raw_code)

    # Resolve rustc binary (explicit empty string forces clean unavailable fallback for tests!)
    resolved_rustc = shutil.which("rustc") if rustc_bin is None else (rustc_bin.strip() or None)
    rustc_available = bool(resolved_rustc and os.path.isfile(resolved_rustc))

    # 1. Hard Pre-Flight RSI Safety & Static Gate:
    # Enforce check_rust_snippet(code)["rsi_safe"] + compile-time macro/FFI checks BEFORE rustc!
    if not pre["rsi_safe"]:
        return {
            "available": rustc_available,
            "compiled": False,
            "tests_passed": False,
            "static_ok": bool(pre["ok"]),
            "stderr_excerpt": f"Blocked pre-flight by RSI safety check: {pre['summary']}",
            "error_codes": list(pre["error_codes"]),
            "rsi_safe": False,
            "rustc_invoked": False,
            "timed_out": False,
            "mode": "blocked_preflight_safety" if pre["safety_violation"] else "blocked_preflight_static",
        }

    # Also validate optional test harness through the exact same pre-flight safety gate!
    clean_harness: str | None = None
    if test_harness is not None and str(test_harness).strip():
        clean_harness = _strip_code_fences(str(test_harness))
        h_pre = check_rust_azr_safety(clean_harness)
        if not h_pre["rsi_safe"]:
            return {
                "available": rustc_available,
                "compiled": False,
                "tests_passed": False,
                "static_ok": False,
                "stderr_excerpt": f"Blocked pre-flight: unsafe/invalid test harness ({h_pre['summary']})",
                "error_codes": list(h_pre["error_codes"]),
                "rsi_safe": False,
                "rustc_invoked": False,
                "timed_out": False,
                "mode": "blocked_preflight_harness",
            }

    # 2. Graceful fallback when rustc is NOT installed
    if not rustc_available or resolved_rustc is None:
        return {
            "available": False,
            "compiled": False,
            "tests_passed": False,
            "static_ok": bool(pre["ok"]),
            "stderr_excerpt": "rustc not installed; fell back to pure-Python static check_rust_snippet.",
            "error_codes": list(pre["error_codes"]),
            "rsi_safe": bool(pre["rsi_safe"]),
            "rustc_invoked": False,
            "timed_out": False,
            "mode": "static_fallback",
        }

    # 3. Isolated temporary-directory compilation (+ optional unit test execution)
    has_tests = clean_harness is not None
    full_source = _prepend_forbid_unsafe(raw_code)
    if clean_harness is not None:
        full_source = full_source + "\n\n" + clean_harness + "\n"

    with tempfile.TemporaryDirectory(prefix="phil_v5_rs_") as tmpdir:
        tmp_path = Path(tmpdir)
        resolved_tmp = str(tmp_path.resolve())
        scrub_prefixes = (resolved_tmp, tmpdir)
        src_file = tmp_path / "snippet.rs"
        src_file.write_text(full_source, encoding="utf-8")
        env = _build_minimal_env(resolved_tmp, resolved_rustc)

        if has_tests:
            out_bin = tmp_path / "snippet_tests"
            cmd = [
                resolved_rustc,
                "--edition",
                "2021",
                "--test",
                "-A",
                "dead_code",
                "-o",
                str(out_bin),
                str(src_file),
            ]
        else:
            out_lib = tmp_path / "libsnippet.rlib"
            cmd = [
                resolved_rustc,
                "--edition",
                "2021",
                "--crate-type",
                "lib",
                "-A",
                "dead_code",
                "-o",
                str(out_lib),
                str(src_file),
            ]
        if deny_warnings:
            cmd.insert(3, "-D")
            cmd.insert(4, "warnings")

        comp_log_path = tmp_path / "rustc_compile.log"
        try:
            with comp_log_path.open("wb") as comp_fh:
                comp = subprocess.run(
                    cmd,
                    shell=False,
                    cwd=resolved_tmp,
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=comp_fh,
                    timeout=float(compile_timeout_s),
                    check=False,
                    preexec_fn=_make_rlimit_preexec(
                        max(2, int(compile_timeout_s) + 1),
                        max_file_bytes=DEFAULT_MAX_FILE_BYTES,
                        apply_linux_as_limit=False,
                    ),
                )
        except subprocess.TimeoutExpired:
            return {
                "available": True,
                "compiled": False,
                "tests_passed": False,
                "static_ok": bool(pre["ok"]),
                "stderr_excerpt": f"rustc compile timed out after {compile_timeout_s:.1f}s",
                "error_codes": ["RUSTC_COMPILE_TIMEOUT"],
                "rsi_safe": bool(pre["rsi_safe"]),
                "rustc_invoked": True,
                "timed_out": True,
                "mode": "rustc_test" if has_tests else "rustc_lib",
            }

        with comp_log_path.open("rb") as comp_rf:
            comp_raw = comp_rf.read(MAX_OUTPUT_BYTES)
        comp_stderr = _cap_and_scrub(comp_raw, scrub_prefixes)
        rustc_codes = sorted(set(_RUSTC_ERR_CODE_RE.findall(comp_stderr)))

        if comp.returncode != 0:
            merged_codes = list(dict.fromkeys(rustc_codes + list(pre["error_codes"])))
            if not merged_codes:
                merged_codes = ["RUSTC_COMPILE_ERROR"]
            return {
                "available": True,
                "compiled": False,
                "tests_passed": False,
                "static_ok": bool(pre["ok"]),
                "stderr_excerpt": comp_stderr[:2048],
                "error_codes": merged_codes,
                "rsi_safe": bool(pre["rsi_safe"]),
                "rustc_invoked": True,
                "timed_out": False,
                "mode": "rustc_test" if has_tests else "rustc_lib",
            }

        if not has_tests:
            return {
                "available": True,
                "compiled": True,
                "tests_passed": True,
                "static_ok": bool(pre["ok"]),
                "stderr_excerpt": comp_stderr[:2048],
                "error_codes": [],
                "rsi_safe": bool(pre["rsi_safe"]),
                "rustc_invoked": True,
                "timed_out": False,
                "mode": "rustc_lib",
            }

        # Execute compiled unit-test binary redirecting stdout+stderr to a bounded temp file
        # with tight 256 KB RLIMIT_FSIZE (blocks unbounded pipe RAM buffering under println! flood!).
        test_log_path = tmp_path / "test_output.log"
        try:
            with test_log_path.open("wb") as out_fh:
                test_proc = subprocess.run(
                    [str(out_bin), "--test-threads=1"],
                    shell=False,
                    cwd=resolved_tmp,
                    env=env,
                    stdout=out_fh,
                    stderr=subprocess.STDOUT,
                    timeout=float(test_timeout_s),
                    check=False,
                    preexec_fn=_make_rlimit_preexec(
                        max(1, int(test_timeout_s) + 1),
                        max_file_bytes=DEFAULT_TEST_MAX_FILE_BYTES,
                        apply_linux_as_limit=True,
                    ),
                )
        except subprocess.TimeoutExpired:
            return {
                "available": True,
                "compiled": True,
                "tests_passed": False,
                "static_ok": bool(pre["ok"]),
                "stderr_excerpt": f"Unit-test execution timed out after {test_timeout_s:.1f}s",
                "error_codes": ["RUSTC_TEST_TIMEOUT"],
                "rsi_safe": bool(pre["rsi_safe"]),
                "rustc_invoked": True,
                "timed_out": True,
                "mode": "rustc_test",
            }

        with test_log_path.open("rb") as out_rf:
            test_raw = out_rf.read(MAX_OUTPUT_BYTES)
        test_out = _cap_and_scrub(test_raw, scrub_prefixes)
        tests_ok = test_proc.returncode == 0
        return {
            "available": True,
            "compiled": True,
            "tests_passed": tests_ok,
            "static_ok": bool(pre["ok"]),
            "stderr_excerpt": "" if tests_ok else test_out[:2048],
            "error_codes": [] if tests_ok else ["RUSTC_TEST_FAILED"],
            "rsi_safe": bool(pre["rsi_safe"]),
            "rustc_invoked": True,
            "timed_out": False,
            "mode": "rustc_test",
        }


def make_rustc_compile_hook(
    *,
    compile_timeout_s: float = DEFAULT_COMPILE_TIMEOUT_S,
    test_timeout_s: float = DEFAULT_TEST_TIMEOUT_S,
    deny_warnings: bool = False,
    rustc_bin: str | None = None,
) -> Callable[[str, str | None], dict[str, Any]]:
    """Returns a pluggable ``rustc_compile_fn`` hook for ``v5_rust_azr_verifier.AZRRewardOracle``."""

    def _hook(code: str, test_harness: str | None = None) -> dict[str, Any]:
        return run_rustc_compile_check(
            code,
            test_harness=test_harness,
            compile_timeout_s=compile_timeout_s,
            test_timeout_s=test_timeout_s,
            deny_warnings=deny_warnings,
            rustc_bin=rustc_bin,
        )

    return _hook


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Isolated pre-flight-checked rustc compile/test runner for Philosopher v5.0."
    )
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--code", type=str, help="Inline Rust source code snippet.")
    src_group.add_argument("--file", type=str, help="Path to a .rs file to check.")
    parser.add_argument("--test-harness", type=str, default=None, help="Optional #[cfg(test)] harness.")
    parser.add_argument("--timeout", type=float, default=DEFAULT_COMPILE_TIMEOUT_S, help="Compile timeout (s).")
    parser.add_argument("--test-timeout", type=float, default=DEFAULT_TEST_TIMEOUT_S, help="Test run timeout (s).")
    parser.add_argument("--deny-warnings", action="store_true", help="Pass -D warnings to rustc.")
    args = parser.parse_args(argv)

    code_text = Path(args.file).read_text(encoding="utf-8") if args.file else str(args.code)
    res = run_rustc_compile_check(
        code_text,
        test_harness=args.test_harness,
        compile_timeout_s=args.timeout,
        test_timeout_s=args.test_timeout,
        deny_warnings=args.deny_warnings,
    )
    print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False))
    return 0 if (res["rsi_safe"] and (res["compiled"] or not res["available"] and res["static_ok"])) else 1


if __name__ == "__main__":
    raise SystemExit(_main())
