#!/usr/bin/env python3
# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Independent consistency checks for the evidence ledger in data/.

Run:  python3 data/scripts/validate_ledger.py [--forbidden-file FILE]

Exit status 0 means every check passed.  Standard library only.  The script
shares no code with build_tidy.py / build_claims.py on purpose.

Checks
  1. tidy rows     every row of tidy/*.csv: unique id; allowed certainty labels;
                   the author's value string (`value_raw`) is literally present on
                   the cited line of the copy in raw/; the normalised `value`
                   has the same digits as `value_raw`.
  2. coverage      every line of the five note files that contains a digit is
                   either cited by a tidy row or is on the reviewed list of
                   heading / code-context lines below.
  3. screenshots   files match screenshots/MANIFEST.csv (sha256, size); the
                   values in tidy/end_to_end.csv equal the manifest columns.
  4. perf reports  files match perf-reports/MANIFEST.csv; the identifying
                   fields are elided.
  5. claims        claims.json: allowed status / strength; every evidence id
                   exists; every value equals the tidy row; do-not-quote has a
                   reason; the conflicts that must be encoded are present.
  6. swift log     100 rows, 94 scored.
  7. privacy       no token, absolute home / volume path, e-mail address,
                   UUID / UDID, .DS_Store, xcuserdata or configuration profile
                   anywhere under data/ (gzip members and PNG bytes included);
                   optional extra strings from --forbidden-file (one per line,
                   never printed).
"""
from __future__ import annotations

import csv
import glob
import gzip
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, ".."))

NOTE_FILES = [
    "AneFactory/speedTest.md", "AneFactory/speedTest2.md", "AneFactory/speedTestP.md",
    "AneFactory/perplexity.md", "VectorSpaceAppScreenshots/speeddata.md",
]

# Lines that contain digits but no measurement (headings, code context), reviewed by hand.
CONTEXT_ONLY = {
    "AneFactory/speedTest.md": {1, 16, 18, 24, 36, 38, 39, 40, 45, 46, 47, 48, 55, 65, 66, 71, 76, 77, 78, 79, 80,
                                81, 82, 95, 96, 97, 98, 99, 100, 101, 112, 118, 125, 126, 132, 133, 135, 137, 149,
                                150, 166, 171, 185, 190, 198, 202, 207, 211, 217, 229, 231, 238, 246, 248},
    "AneFactory/speedTest2.md": {11, 17, 23, 29, 40, 48, 53, 57, 58, 66, 73, 82, 100, 112, 126, 131, 148},
    "AneFactory/speedTestP.md": {1, 13, 17},
    "AneFactory/perplexity.md": {1, 3, 7, 8, 9, 13, 14, 15, 21, 22, 23, 27, 35, 39},
    "VectorSpaceAppScreenshots/speeddata.md": {6, 10},
}

REQUIRED_CLAIMS = {
    "e2e-mac-4b-vs-conflict": "do-not-quote",
    "limits-iphone-sequence-ceiling-conflict": "do-not-quote",
    "limits-mac-16834-typo": "do-not-quote",
    "context-length-table": "quotable-with-caveat",
    "perplexity-no-held-out": "do-not-quote",
    "metric-ttft-definition": "quotable",
    "metric-tps-definition": "quotable",
    "metric-mlx-different-clock": "quotable-with-caveat",
    "absent-energy": "quotable",
    "absent-iphone-ane-end-to-end": "quotable",
}

FORBIDDEN = [
    ("GitHub token", re.compile(rb"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}")),
    ("Hugging Face token", re.compile(rb"hf_[A-Za-z0-9]{20,}")),
    ("home path", re.compile(rb"/Users/[A-Za-z0-9._-]+|\\/Users\\/|/home/[a-z][a-z0-9._-]+/")),
    ("volume path", re.compile(rb"/Volumes/|\\/Volumes\\/")),
    ("e-mail address", re.compile(rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}")),
    ("UUID", re.compile(rb"[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}")),
    ("device UDID", re.compile(rb"\b[0-9A-Fa-f]{8}-[0-9A-Fa-f]{16}\b|\b[0-9a-f]{40}\b")),
]
EMAIL_ALLOWED = (b"noreply@", b"@example.")
FORBIDDEN_NAMES = (".DS_Store", "xcuserdata", ".mobileconfig", "speakerDict.json", "Speaker.json")

errors: list[str] = []


def fail(message: str) -> None:
    errors.append(message)


def read_lines(path: str) -> list[str]:
    with open(path, encoding="utf-8") as handle:
        return handle.read().split("\n")


def number_in(raw: str) -> float:
    """First number in an author value string: '133,226,496', '95,1' (decimal comma), '.44', '225k', ': >=4'."""
    match = re.search(r"\d{1,3}(?:,\d{3})+|\d+,\d+|\d*\.\d+|\d+", raw)
    token = match.group(0)
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+", token):
        number = float(token.replace(",", ""))
    else:
        number = float(token.replace(",", "."))
    if raw.strip().endswith("k"):
        number *= 1000
    return number


def check_tidy() -> dict[str, dict]:
    rows: dict[str, dict] = {}
    cited: dict[str, set[int]] = {}
    cache: dict[str, list[str]] = {}
    for path in sorted(glob.glob(os.path.join(DATA, "tidy", "*.csv"))):
        name = os.path.basename(path)
        with open(path, encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if "value_raw" not in row:          # perplexity_swift_run_log.csv has its own schema
                    continue
                rid = row["id"]
                if rid in rows:
                    fail(f"{name}: duplicate id {rid}")
                rows[rid] = row
                for field in ("unit_certainty", "device_certainty"):
                    if row[field] not in ("stated", "inferred", "unknown", ""):
                        fail(f"{rid}: {field}={row[field]!r}")
                for field in ("table", "metric", "source_file", "source_lines", "raw_copy", "commit_date", "strength"):
                    if not row[field]:
                        fail(f"{rid}: empty {field}")
                copy = row["raw_copy"]
                if copy.startswith("data/raw/"):
                    rel, _, where = copy[len("data/raw/"):].rpartition(":")
                    line = int(re.split(r"[,-]", where)[-1])
                    full = os.path.join(DATA, "raw", rel)
                    if full not in cache:
                        cache[full] = read_lines(full)
                    if not 1 <= line <= len(cache[full]):
                        fail(f"{rid}: line {line} outside {rel}")
                        continue
                    if row["value_raw"] not in cache[full][line - 1]:
                        fail(f"{rid}: {row['value_raw']!r} is not on {copy}")
                    cited.setdefault(rel, set()).add(line)
                elif not os.path.exists(os.path.join(DATA, copy[len("data/"):])):
                    fail(f"{rid}: missing file {copy}")
                value, raw = row["value"], row["value_raw"]
                if value and row["table"] not in ("sequence_ceiling", "e2e_screenshot"):
                    if float(value) != number_in(raw):
                        fail(f"{rid}: value {value!r} does not match value_raw {raw!r}")
    for rel in NOTE_FILES:
        for number, text in enumerate(read_lines(os.path.join(DATA, "raw", rel)), 1):
            if not re.search(r"\d", text) or text.startswith("[elided:"):
                continue
            if number not in cited.get(rel, set()) and number not in CONTEXT_ONLY[rel]:
                fail(f"coverage: {rel}:{number} has digits but no tidy row: {text[:60]!r}")
    print(f"1-2. tidy: {len(rows)} measurement rows checked against raw/; note coverage complete")
    return rows


def sha256(path: str) -> str:
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def check_screenshots(rows: dict[str, dict]) -> None:
    folder = os.path.join(DATA, "screenshots")
    with open(os.path.join(folder, "MANIFEST.csv"), encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))
    listed = {m["file"] for m in manifest}
    present = {f for f in os.listdir(folder) if f.lower().endswith(".png")}
    if listed != present:
        fail(f"screenshots: manifest and folder differ: {sorted(listed ^ present)}")
    for m in manifest:
        path = os.path.join(folder, m["file"])
        if not os.path.exists(path):
            continue
        if sha256(path) != m["sha256"] or os.path.getsize(path) != int(m["bytes"]):
            fail(f"screenshots: {m['file']} does not match the manifest")
        stem = m["file"].rsplit(".", 1)[0]
        if m["tokens_per_s_shown"]:
            for suffix, column in (("tps", "tokens_per_s_shown"), ("ttft", "ttft_s_shown")):
                row = rows.get(f"SHOT-{stem}-{suffix}")
                if row is None or row["value"] != m[column]:
                    fail(f"screenshots: tidy row SHOT-{stem}-{suffix} disagrees with the manifest")
    print(f"3. screenshots: {len(manifest)} files match the manifest")


def check_perf_reports() -> None:
    folder = os.path.join(DATA, "perf-reports")
    with open(os.path.join(folder, "MANIFEST.csv"), encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))
    for m in manifest:
        path = os.path.join(folder, m["file"])
        with gzip.open(path, "rb") as handle:
            body = handle.read()
        if hashlib.sha256(body).hexdigest() != m["sha256_of_sanitised_json"]:
            fail(f"perf-reports: {m['file']} does not match the manifest")
        doc = json.loads(body)
        info = doc.get("deviceInfo", {})
        for key in ("deviceID", "serialNumber", "displayName"):
            if key in info and not str(info[key]).startswith("[elided:"):
                fail(f"perf-reports: {m['file']}: deviceInfo.{key} is not elided")
        url = doc.get("modelMetadata", {}).get("modelUrl", "")
        if url and not url.startswith("[elided:"):
            fail(f"perf-reports: {m['file']}: modelUrl is not elided")
    if len(manifest) != 15:
        fail(f"perf-reports: expected 15 reports, found {len(manifest)}")
    print(f"4. perf-reports: {len(manifest)} reports match the manifest; identifying fields elided")


def check_claims(rows: dict[str, dict]) -> None:
    with open(os.path.join(DATA, "claims.json"), encoding="utf-8") as handle:
        document = json.load(handle)
    claims = document["claims"]
    seen = {}
    for c in claims:
        cid = c["id"]
        if cid in seen:
            fail(f"claims: duplicate id {cid}")
        seen[cid] = c
        if c["status"] not in ("quotable", "quotable-with-caveat", "do-not-quote"):
            fail(f"claims: {cid}: status {c['status']!r}")
        if c["strength"] not in ("machine-recorded", "hand-recorded", "screenshot"):
            fail(f"claims: {cid}: strength {c['strength']!r}")
        if c["status"] == "do-not-quote" and not c["reason"]:
            fail(f"claims: {cid}: do-not-quote without reason")
        if c["status"] == "quotable-with-caveat" and not c["caveats"]:
            fail(f"claims: {cid}: no caveats")
        if "{" in c["statement"] or any("{" in text for text in c["caveats"]):
            fail(f"claims: {cid}: unfilled placeholder")
        if not c["evidence"]["tidy_ids"] and not c["evidence"]["raw"]:
            fail(f"claims: {cid}: no evidence")
        for tid in c["evidence"]["tidy_ids"]:
            if tid not in rows:
                fail(f"claims: {cid}: unknown evidence id {tid}")
        for value in c["values"]:
            row = rows.get(value["evidence_id"])
            if row is None or row["value"] != value["value"] or row["value_raw"] != value["value_raw"]:
                fail(f"claims: {cid}: value of {value['evidence_id']} differs from the tidy table")
        for ref in c["evidence"]["raw"]:
            match = re.match(r"^(data/[^\s:(]+)", ref)
            if match and not os.path.exists(os.path.join(DATA, match.group(1)[len("data/"):])):
                fail(f"claims: {cid}: evidence file {match.group(1)} does not exist")
    for cid, status in REQUIRED_CLAIMS.items():
        if cid not in seen:
            fail(f"claims: required claim {cid} is missing")
        elif seen[cid]["status"] != status:
            fail(f"claims: {cid} must be {status}, is {seen[cid]['status']}")
    with open(os.path.join(DATA, "LEDGER.md"), encoding="utf-8") as handle:
        ledger = handle.read()
    for cid in seen:
        if f"### {cid}\n" not in ledger:
            fail(f"LEDGER.md: claim {cid} missing")
    print(f"5. claims: {len(claims)} claims consistent with the tidy tables; LEDGER.md lists all of them")


def check_swift_log() -> None:
    with open(os.path.join(DATA, "tidy", "perplexity_swift_run_log.csv"), encoding="utf-8") as handle:
        log = list(csv.DictReader(handle))
    scored = [r for r in log if r["scored_in_pair"] == "yes"]
    if len(log) != 100 or len(scored) != 94:
        fail(f"swift log: {len(log)} rows / {len(scored)} scored (expected 100 / 94)")
    if any(r["tokens"] != r["swift_logit_rows"] for r in scored):
        fail("swift log: token count mismatch in a scored row")
    print(f"6. swift log: {len(log)} conversations, {len(scored)} scored")


def check_privacy(extra: list[bytes]) -> None:
    count = 0
    for root, dirs, files in os.walk(DATA):
        for name in dirs + files:
            if any(bad in name for bad in FORBIDDEN_NAMES):
                fail(f"privacy: forbidden file name {os.path.relpath(os.path.join(root, name), DATA)}")
        for name in files:
            path = os.path.join(root, name)
            rel = os.path.relpath(path, DATA)
            with open(path, "rb") as handle:
                blob = handle.read()
            blobs = [blob]
            if name.endswith(".gz"):
                blobs.append(gzip.decompress(blob))
            count += 1
            is_script = rel.startswith("scripts" + os.sep)
            for body in blobs:
                for label, pattern in FORBIDDEN:
                    for match in pattern.finditer(body):
                        text = match.group(0)
                        if label == "e-mail address" and any(ok in text for ok in EMAIL_ALLOWED):
                            continue
                        if is_script and label in ("home path", "volume path") and text in (
                                b"/Users/", b"/Volumes/", b"\\/Users\\/", b"\\/Volumes\\/"):
                            continue              # the pattern definitions in the sanitising scripts
                        fail(f"privacy: {label} in {rel}")
                        break
                lowered = body.lower()
                for needle in extra:
                    if needle and needle.lower() in lowered:
                        fail(f"privacy: an entry of the forbidden-strings file occurs in {rel}")
    print(f"7. privacy: {count} files scanned ({len(extra)} extra forbidden strings)")


def main(argv: list[str]) -> int:
    extra: list[bytes] = []
    if "--forbidden-file" in argv:
        with open(argv[argv.index("--forbidden-file") + 1], "rb") as handle:
            extra = [line.strip() for line in handle.read().split(b"\n") if len(line.strip()) >= 4]
    rows = check_tidy()
    check_screenshots(rows)
    check_perf_reports()
    check_claims(rows)
    check_swift_log()
    check_privacy(extra)
    if errors:
        print(f"\nFAILED: {len(errors)} problem(s)")
        for message in errors[:80]:
            print("  -", message)
        return 1
    print("\nOK: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
