# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Consistency of patches/ with vendor/ and with the recorded upstream hashes.

These tests need only Python and the POSIX ``patch`` tool (no torch, no network):
each vendored module, with its provenance notice removed, must turn back into the
pristine upstream file (identified by sha256) when its patch is applied in reverse.
"""

import hashlib
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

CASES = [
    # vendored file, patch, sha256 of the as-run file, sha256 of pristine upstream
    (
        "vendor/coremltools/k_means.py",
        "patches/coremltools-8.3.0-k_means-weighted-fast-path.patch",
        "5b1e94f8f9551f97abd5eacaf1e5a729ae97a7c69e4ba9b3cad34607831efb4f",
        "554c8368328434d01a050a38c314cfea3a5b1017b499c0270c4f5409dfba84a3",
    ),
    (
        "vendor/transformers/modeling_qwen3.py",
        "patches/transformers-4.52.4-qwen3-three-way-head.patch",
        "1b569d6fade58441370fa80a35b9b7c3425cd8130207a2720de623d45a8cbab4",
        "69d13b8f2ea9fae48ce595c90b00df7a3df478a9a66fbcdf970f964a4e2bc462",
    ),
    (
        "vendor/transformers/modeling_qwen3_ext.py",
        "patches/transformers-4.52.4-qwen3-three-way-head-per-head-qkv.patch",
        "6c7f68a8c8792f88e61cf7b8aacc6ffd23e4d5af5f705dd5c3b8af705b302ef9",
        "69d13b8f2ea9fae48ce595c90b00df7a3df478a9a66fbcdf970f964a4e2bc462",
    ),
]


def strip_notice(text: str) -> str:
    """Remove the 'MODIFIED COPY' block inserted after the licence header."""
    lines = text.splitlines(keepends=True)
    rule = [i for i, line in enumerate(lines) if line.lstrip("# ").startswith("-" * 60)]
    assert len(rule) == 2, "expected exactly one notice block delimited by two rules"
    start, end = rule[0] - 1, rule[1]  # the bare comment line before the first rule
    assert lines[start].strip() == "#"
    assert any("MODIFIED COPY" in line for line in lines[start : end + 1])
    return "".join(lines[:start] + lines[end + 1 :])


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("vendored,patch,as_run_sha,upstream_sha", CASES)
def test_vendored_matches_as_run_file(vendored, patch, as_run_sha, upstream_sha):
    as_run = strip_notice((ROOT / vendored).read_text())
    assert sha256(as_run.encode()) == as_run_sha


@pytest.mark.parametrize("vendored,patch,as_run_sha,upstream_sha", CASES)
def test_reverse_patch_gives_pristine_upstream(tmp_path, vendored, patch, as_run_sha, upstream_sha):
    if shutil.which("patch") is None:
        pytest.skip("the 'patch' tool is not available")
    work = tmp_path / "file.py"
    work.write_text(strip_notice((ROOT / vendored).read_text()))
    subprocess.run(
        ["patch", "--reverse", "--silent", str(work), str(ROOT / patch)],
        check=True,
        capture_output=True,
    )
    assert sha256(work.read_bytes()) == upstream_sha


def test_vendored_modules_keep_upstream_licence_headers():
    assert "BSD-3-clause license" in (ROOT / "vendor/coremltools/k_means.py").read_text()[:400]
    for name in ("modeling_qwen3.py", "modeling_qwen3_ext.py"):
        head = (ROOT / "vendor/transformers" / name).read_text()[:2000]
        assert 'Licensed under the Apache License, Version 2.0 (the "License")' in head
    assert (ROOT / "vendor/coremltools/LICENSE.txt").exists()
    assert (ROOT / "vendor/transformers/LICENSE").exists()
