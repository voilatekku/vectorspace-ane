#!/usr/bin/env python3
# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Import the author's original measurement notes into data/raw/.

This is the tool that produced data/raw/ from the private source repositories.
It is kept for transparency; the private repositories are NOT part of this
release, so the script cannot be re-run from a fresh clone.

Rules implemented here (see data/raw/README.md):

* Note files are copied byte-for-byte unless an elision is required.
* An elision replaces a whole line by a marker ``[elided: <reason>]`` so that
  LINE NUMBERS NEVER SHIFT: line N of a file in data/raw/ is line N of the
  original file at the stated commit.
* Absolute local paths inside excerpts are replaced by
  ``[elided: absolute local path]/<last path component>``.
* The script refuses to write any file that still matches a secret, e-mail,
  identifier or absolute-path pattern.
* Git is only ever invoked read-only, with explicit ``--format`` strings that
  contain no author name or e-mail.

Standard library only.

Usage:
    python3 import_raw.py SRC_ROOT DATA_DIR
where SRC_ROOT contains the private checkouts AneFactory/, vscoreml/, VSQuant/,
VectorSpace/, VSModelTester/ and VectorSpaceAppScreenshots/.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import subprocess
import sys

PATH_RE = re.compile(r"(?:/Users|/Volumes)/[^\"'\n]*")
FORBIDDEN = {
    "token": re.compile(r"(ghp_|github_pat_|gho_|hf_)[A-Za-z0-9_]{8,}"),
    "home path": re.compile(r"/Users/"),
    "volume path": re.compile(r"/Volumes/"),
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[A-Za-z]{2,}"),
    "udid": re.compile(r"\b[0-9A-Fa-f]{8}-[0-9A-Fa-f]{16}\b"),
    "uuid": re.compile(r"\b[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}\b"),
    "created-by header": re.compile(r"Created by "),
}
MARK_PATH = "[elided: absolute local path]"


def git(repo: str, *args: str) -> str:
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, check=True).stdout


def scrub_paths(text: str) -> str:
    def repl(match: re.Match) -> str:
        tail = match.group(0).rstrip("/").split("/")[-1]
        return f"{MARK_PATH}/{tail}"

    return PATH_RE.sub(repl, text)


def assert_clean(text: str, label: str) -> None:
    for name, pattern in FORBIDDEN.items():
        if pattern.search(text):
            raise SystemExit(f"REFUSING TO WRITE {label}: {name} pattern present")


def write(path: str, data: bytes, label: str) -> str:
    assert_clean(data.decode("utf-8"), label)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(data)
    return hashlib.sha256(data).hexdigest()


def file_history(repo: str, path: str, rev: str = "HEAD"):
    log = git(repo, "log", "--format=%h %ad", "--date=iso-strict", rev, "--", path).strip().split("\n")
    last_hash, last_date = log[0].split()
    first_hash, first_date = log[-1].split()
    return last_hash, last_date, first_hash, first_date, len(log)


# (repo, path, revision, {line_number: reason}) -- line numbers are 1-based.
NOTE_FILES = [
    ("AneFactory", "speedTest.md", "HEAD", {}),
    ("AneFactory", "speedTest2.md", "HEAD", {}),
    (
        "AneFactory",
        "speedTestP.md",
        "HEAD",
        {
            n: "coding-assistant prompt text written by the author, not measurement data"
            for n in range(29, 34)
        },
    ),
    ("AneFactory", "temp.md", "HEAD", {}),
    ("AneFactory", "perplexity.md", "HEAD", {}),
    ("VectorSpaceAppScreenshots", "speeddata.md", "HEAD", {}),
    # Superseded versions that contain measurements later deleted from the notes.
    ("AneFactory", "perplexity.md", "f485faa", {}),
    ("AneFactory", "speedTest.md", "1a357a7", {}),
    ("AneFactory", "speedTest2.md", "5093d11", {}),
]

# (label, repo, path, revision, first_line, last_line)
EXCERPTS = [
    ("converter-seqlen-comment", "AneFactory", "converter.py", "HEAD", 11, 18),
    ("converter-seqlen-comment-july-snapshot", "vscoreml", "converter.py", "HEAD", 11, 18),
    ("palettizer-calibration-config", "AneFactory", "converter.py", "HEAD", 292, 313),
    ("calibration-dataset-loader", "AneFactory", "wa8a.py", "HEAD", 169, 173),
    ("perplexity-data-loading", "AneFactory", "perplexity_evaluator.py", "HEAD", 30, 46),
    ("perplexity-swift-logits", "AneFactory", "perplexity_evaluator.py", "HEAD", 109, 115),
    ("perplexity-evaluate", "AneFactory", "perplexity_evaluator.py", "HEAD", 137, 172),
    ("vstimer-current", "VectorSpace", "Sources/VectorSpace/VSTimer.swift", "HEAD", 29, 50),
    ("vstimer-before-2025-11-10", "VectorSpace", "Sources/VectorSpace/VSTimer.swift", "b712fad", 29, 40),
    ("timer-at-2025-07-30", "VectorSpace", "Sources/VectorSpace/Timer.swift", "3567ea9", 29, 40),
    ("package-test-print-at-2025-07-30", "VectorSpace", "Tests/VectorSpaceTests/VectorSpaceTests.swift", "3567ea9", 7, 41),
    ("package-test-meta-at-2025-07-29", "VectorSpace", "Tests/VectorSpaceTests/extensions.swift", "528ad69", 12, 14),
    ("package-test-meta-at-2025-07-28", "VectorSpace", "Tests/VectorSpaceTests/extensions.swift", "ac7db82", 12, 14),
    ("load-error-minus-14", "VectorSpace", "Sources/VectorSpace/ModelLoader.swift", "HEAD", 301, 312),
    ("tester-timing-ms", "VSModelTester", "test/MLModelViewModel.swift", "HEAD", 228, 252),
    ("tester-timing-label", "VSModelTester", "test/SingleModelView.swift", "HEAD", 84, 88),
    ("tester-pressure-load", "VSModelTester", "test/MLModelViewModel.swift", "HEAD", 93, 160),
    ("tester-pressure-stepper", "VSModelTester", "test/PressureTestView.swift", "HEAD", 35, 41),
    ("pinned-coremltools-version", "vscoreml", "requirements.txt", "HEAD", 19, 19),
    ("perplexity-evaluate-at-2025-08-30", "AneFactory", "perplexity_evaluator.py", "8b35081", 221, 260),
    ("perplexity-swift-timeout-at-2025-08-30", "AneFactory", "perplexity_evaluator.py", "8b35081", 275, 300),
    ("package-test-meta-at-2025-08-26", "VectorSpace", "Tests/VectorSpaceTests/extensions.swift", "7410260", 12, 12),
]


def import_notes(src_root: str, raw_dir: str) -> list[dict]:
    rows = []
    for repo, path, rev, elisions in NOTE_FILES:
        repo_dir = os.path.join(src_root, repo)
        data = subprocess.run(
            ["git", "-C", repo_dir, "show", f"{rev}:{path}"], capture_output=True, check=True
        ).stdout
        resolved = git(repo_dir, "rev-parse", "--short=7", rev).strip()
        last_hash, last_date, first_hash, first_date, n_commits = file_history(repo_dir, path, rev)
        if rev == "HEAD":
            out_rel = f"{repo}/{path}"
        else:
            out_rel = f"{repo}/history/{path}@{resolved}"
        edits = "none (byte-identical)"
        if elisions:
            lines = data.decode("utf-8").split("\n")
            for number, reason in elisions.items():
                lines[number - 1] = f"[elided: {reason}]"
            data = "\n".join(lines).encode("utf-8")
            numbers = sorted(elisions)
            edits = f"lines {numbers[0]}-{numbers[-1]} elided ({elisions[numbers[0]]})"
        digest = write(os.path.join(raw_dir, out_rel), data, out_rel)
        rows.append(
            {
                "raw_file": out_rel,
                "source_repo": repo,
                "source_path": path,
                "copied_at_commit": resolved,
                "last_modifying_commit": last_hash,
                "last_modifying_commit_date": last_date,
                "first_commit": first_hash,
                "first_commit_date": first_date,
                "commits_touching_file": n_commits,
                "lines": len(data.decode("utf-8").split("\n")) - (1 if data.endswith(b"\n") else 0),
                "sha256_of_raw_file": digest,
                "edits": edits,
            }
        )
    return rows


def import_excerpts(src_root: str, raw_dir: str) -> list[dict]:
    out = [
        "# Source-code excerpts used as evidence for units, definitions and decodings",
        "",
        "Each block is a verbatim excerpt of the stated file at the stated commit of the",
        "author's original (private) repository.  `Lnnn:` prefixes are the ORIGINAL line",
        "numbers.  Absolute local paths are replaced by",
        "`[elided: absolute local path]/<last component>`; nothing else is changed.",
        "These excerpts are evidence only; the released code lives elsewhere in this",
        "repository and may have different line numbers.",
        "",
    ]
    rows = []
    for label, repo, path, rev, first, last in EXCERPTS:
        repo_dir = os.path.join(src_root, repo)
        text = git(repo_dir, "show", f"{rev}:{path}")
        resolved = git(repo_dir, "rev-parse", "--short=7", rev).strip()
        last_hash, last_date, _fh, _fd, _n = file_history(repo_dir, path, rev)
        lines = text.split("\n")[first - 1 : last]
        out.append(f"## {label}")
        out.append("")
        out.append(f"`{repo}/{path}` lines {first}-{last} at commit `{resolved}` "
                   f"(file last modified by `{last_hash}`, {last_date[:10]})")
        out.append("")
        out.append("```")
        for offset, line in enumerate(lines):
            out.append(f"L{first + offset}: {scrub_paths(line)}")
        out.append("```")
        out.append("")
        rows.append(
            {
                "raw_file": f"excerpts.md#{label}",
                "source_repo": repo,
                "source_path": path,
                "copied_at_commit": resolved,
                "last_modifying_commit": last_hash,
                "last_modifying_commit_date": last_date,
                "first_commit": "",
                "first_commit_date": "",
                "commits_touching_file": "",
                "lines": f"{first}-{last}",
                "sha256_of_raw_file": "",
                "edits": "excerpt; absolute paths elided",
            }
        )
    write(os.path.join(raw_dir, "excerpts.md"), "\n".join(out).encode("utf-8"), "excerpts.md")
    return rows


def notebook_outputs(src_root: str, raw_dir: str, repo: str, path: str, out_name: str, title: str) -> dict:
    """Dump code-cell sources and text outputs of every committed version of a notebook."""
    repo_dir = os.path.join(src_root, repo)
    log = git(repo_dir, "log", "--format=%h %ad", "--date=iso-strict", "--", path).strip().split("\n")
    out = [
        f"# {title}",
        "",
        f"Machine-recorded cell outputs of `{repo}/{path}`, extracted from EVERY committed",
        "version of the notebook (oldest first).  For each code cell: the Jupyter execution",
        "counter, the cell source, and its text outputs.  Edits: absolute local paths are",
        "replaced by `[elided: absolute local path]/<last component>`; runs of more than three",
        "consecutive output lines that are identical after path elision, progress bars and",
        "library warnings are collapsed into one `[elided: ...]` line; markdown cells, images",
        "and cells without source are omitted; a cell whose source, execution counter and output",
        "are identical to an earlier commit is replaced by a one-line back-reference.  Numbers",
        "are untouched.",
        "",
        "Caution: a notebook stores the output of the LAST execution of each cell.  When",
        "`execution_count` is `None` the source was edited or cleared after the output was",
        "produced, so source and output may not belong together.",
        "",
    ]
    noise = re.compile(r"it/s\]|s/it\]|\d+%\|| warn|Warning|not supported|has not been tested|deprecated|"
                       r"TOKENIZERS_PARALLELISM|tokenizers. before the fork|disable this warning|"
                       r"process just got forked|notebook_tqdm|Disabling parallelism", re.I)
    seen: dict[tuple, str] = {}
    for entry in reversed(log):
        commit, date = entry.split()
        try:
            notebook = json.loads(git(repo_dir, "show", f"{commit}:{path}"))
        except json.JSONDecodeError:
            out += [f"## commit `{commit}` ({date})", "", "(notebook not parseable at this commit)", ""]
            continue
        out += [f"## commit `{commit}` ({date})", ""]
        for index, cell in enumerate(notebook.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            source = scrub_paths("".join(cell.get("source", [])))
            if not source.strip():
                continue
            header = f"### cell {index}, execution_count={cell.get('execution_count')}"
            body = ["", "```python"] + source.rstrip("\n").split("\n") + ["```"]
            texts = []
            for output in cell.get("outputs", []):
                kind = output.get("output_type")
                if "text" in output:
                    text = "".join(output["text"])
                elif "data" in output and "text/plain" in output["data"]:
                    text = "".join(output["data"]["text/plain"])
                elif kind == "error":
                    text = f"[error: {output.get('ename', '')}]"
                else:
                    continue
                texts.extend(scrub_paths(text).rstrip("\n").split("\n"))
            kept, dropped_noise = [], 0
            for line in texts:
                if noise.search(line) or not line.strip():
                    dropped_noise += 1
                    continue
                kept.append(line.rstrip())
            collapsed, run = [], 0
            for i, line in enumerate(kept):
                if i and line == kept[i - 1]:
                    run += 1
                    if run >= 3:
                        continue
                else:
                    if run >= 3:
                        collapsed.append(f"[elided: {run - 2} more identical lines]")
                    run = 0
                collapsed.append(line)
            if run >= 3:
                collapsed.append(f"[elided: {run - 2} more identical lines]")
            if collapsed or dropped_noise:
                body += ["", "output:", "", "```"] + collapsed
                if dropped_noise:
                    body.append(f"[elided: {dropped_noise} progress-bar / warning / blank lines]")
                body.append("```")
            key = (cell.get("execution_count"), tuple(body))
            if key in seen and len(body) > 12:
                out.append(header + f" -- source and output identical to {seen[key]}; not repeated")
            else:
                seen.setdefault(key, f"commit `{commit}` cell {index}")
                out.append(header)
                out.extend(body)
            out.append("")
    write(os.path.join(raw_dir, out_name), "\n".join(out).encode("utf-8"), out_name)
    last_hash, last_date, first_hash, first_date, n_commits = file_history(repo_dir, path)
    return {
        "raw_file": out_name,
        "source_repo": repo,
        "source_path": path,
        "copied_at_commit": "all commits",
        "last_modifying_commit": last_hash,
        "last_modifying_commit_date": last_date,
        "first_commit": first_hash,
        "first_commit_date": first_date,
        "commits_touching_file": n_commits,
        "lines": "",
        "sha256_of_raw_file": "",
        "edits": "extracted outputs; absolute paths elided; repetitive lines collapsed",
    }


def blame_dates(src_root: str, raw_dir: str) -> None:
    """Per-line commit (git blame) for the note files: when each line was last written."""
    rows = []
    for repo, path in (
        ("AneFactory", "speedTest.md"),
        ("AneFactory", "speedTest2.md"),
        ("AneFactory", "speedTestP.md"),
        ("AneFactory", "temp.md"),
        ("AneFactory", "perplexity.md"),
        ("VectorSpaceAppScreenshots", "speeddata.md"),
    ):
        repo_dir = os.path.join(src_root, repo)
        text = git(repo_dir, "blame", "--line-porcelain", "HEAD", "--", path)
        current = {}
        per_line = []
        for line in text.split("\n"):
            parts = line.split(" ")
            if len(parts) >= 3 and re.fullmatch(r"[0-9a-f]{40}", parts[0]):
                current = {"commit": parts[0][:7], "line": int(parts[2])}
            elif line.startswith("author-time "):
                current["time"] = int(line.split()[1])
            elif line.startswith("author-tz "):
                current["tz"] = line.split()[1]
            elif line.startswith("\t"):
                tz = current["tz"]
                offset = (int(tz[1:3]) * 3600 + int(tz[3:5]) * 60) * (1 if tz[0] == "+" else -1)
                import datetime

                stamp = datetime.datetime.fromtimestamp(current["time"] + offset, datetime.timezone.utc)
                per_line.append((current["line"], current["commit"], stamp.strftime("%Y-%m-%d")))
        start = None
        for i, (number, commit, date) in enumerate(per_line):
            if start is None:
                start = number
            nxt = per_line[i + 1] if i + 1 < len(per_line) else None
            if nxt is None or nxt[1] != commit:
                rows.append({"raw_file": f"{repo}/{path}", "first_line": start, "last_line": number,
                             "commit": commit, "commit_date": date})
                start = None
    with open(os.path.join(raw_dir, "LINE_DATES.csv"), "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    src_root, data_dir = argv[1], argv[2]
    raw_dir = os.path.join(data_dir, "raw")
    rows = import_notes(src_root, raw_dir)
    rows += import_excerpts(src_root, raw_dir)
    rows.append(
        notebook_outputs(
            src_root, raw_dir, "AneFactory", "perplexity.ipynb",
            "AneFactory/perplexity.ipynb.outputs.md",
            "Recorded outputs of perplexity.ipynb across its git history",
        )
    )
    rows.append(
        notebook_outputs(
            src_root, raw_dir, "AneFactory", "benchmark.ipynb",
            "AneFactory/benchmark.ipynb.outputs.md",
            "Recorded outputs of benchmark.ipynb (MMLU run without a recorded score) across its git history",
        )
    )
    blame_dates(src_root, raw_dir)
    with open(os.path.join(raw_dir, "PROVENANCE.csv"), "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} provenance rows")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
