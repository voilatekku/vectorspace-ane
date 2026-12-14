#!/usr/bin/env python3
# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Sanitise Xcode Core ML performance reports (``*.mlperf/report.json``).

This is the tool that produced ``data/perf-reports/**/report.json.gz`` from the
author's original, private report files.  It is kept for transparency; the
original (unsanitised) inputs are NOT part of this repository, so the script
cannot be re-run from a fresh clone.

What it does, for every ``report.json`` found under SRC_ROOT:

1. Parses the JSON.
2. Replaces the three device-identifying fields of ``deviceInfo`` with an
   elision marker:
       deviceID      (device UDID)
       serialNumber  (hardware serial number)
       displayName   (user-assigned device name)
3. Replaces ``modelMetadata.modelUrl`` (an absolute local path) with an elision
   marker followed by the file's base name.
4. Walks every remaining string in the document and aborts if any of them still
   looks like an absolute user/volume path, a file URL, a UDID/UUID, an e-mail
   address or an access token.
5. Writes the result as compact, key-sorted JSON, gzip-compressed with a zero
   timestamp (so the output is byte-reproducible) to
   DST_ROOT/<same relative directory>/report.json.gz.

Nothing else is changed: all timing samples, the run configuration, the device
model name, OS version, storage capacity string, model metadata and the complete
per-operation model structure (compute-device support, preferred device, cost
weights) are preserved value-for-value.  Key order and whitespace of the
original files are not preserved (the originals are pretty-printed with an
arbitrary key order; a 250 MB corpus compresses to about 1.5 MB this way).

Standard library only.

Usage:
    python3 sanitize_perf_reports.py SRC_ROOT DST_ROOT
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import sys

ELIDED_DEVICE_FIELDS = ("deviceID", "serialNumber", "displayName")
MARK_DEVICE = "[elided: device identifier]"
MARK_PATH = "[elided: absolute local path]"

# Patterns that must not survive anywhere in a sanitised report.
FORBIDDEN = {
    "home path": re.compile(r"/Users/|\\/Users\\/"),
    "volume path": re.compile(r"/Volumes/|\\/Volumes\\/"),
    "private path": re.compile(r"/private/var|/var/mobile|/var/folders"),
    "file url": re.compile(r"file://"),
    "uuid": re.compile(
        r"\b[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}\b"
    ),
    "udid": re.compile(r"\b[0-9A-Fa-f]{8}-[0-9A-Fa-f]{16}\b"),
    "udid40": re.compile(r"\b[0-9a-f]{40}\b"),
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[A-Za-z]{2,}"),
    "token": re.compile(r"\b(ghp_|github_pat_|gho_|hf_)[A-Za-z0-9_]{8,}"),
}


def walk_strings(node, path=""):
    """Yield (json_path, string) for every string value and key."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield f"{path}/{key}#key", key
            yield from walk_strings(value, f"{path}/{key}")
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from walk_strings(value, f"{path}[{index}]")
    elif isinstance(node, str):
        yield path, node


def sanitise(doc: dict) -> tuple[dict, list[str]]:
    elided = []
    info = doc.get("deviceInfo", {})
    for field in ELIDED_DEVICE_FIELDS:
        if field in info:
            info[field] = MARK_DEVICE
            elided.append(f"deviceInfo.{field}")
    meta = doc.get("modelMetadata", {})
    if isinstance(meta.get("modelUrl"), str):
        base = meta["modelUrl"].rstrip("/").split("/")[-1]
        meta["modelUrl"] = f"{MARK_PATH}/{base}"
        elided.append("modelMetadata.modelUrl")
    return doc, elided


def check_clean(doc: dict, label: str) -> None:
    problems = []
    for where, text in walk_strings(doc):
        for name, pattern in FORBIDDEN.items():
            if pattern.search(text):
                # Never echo the offending value itself.
                problems.append(f"{label}: {name} pattern at {where}")
    if problems:
        raise SystemExit("REFUSING TO WRITE, identifiers remain:\n" + "\n".join(problems))


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    src_root, dst_root = argv[1], argv[2]
    rows = []
    for dirpath, _dirnames, filenames in sorted(os.walk(src_root)):
        if "report.json" not in filenames:
            continue
        src = os.path.join(dirpath, "report.json")
        rel_dir = os.path.relpath(dirpath, src_root)
        with open(src, "r", encoding="utf-8") as handle:
            doc = json.load(handle)
        doc, elided = sanitise(doc)
        check_clean(doc, rel_dir)
        payload = json.dumps(
            doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        dst_dir = os.path.join(dst_root, rel_dir)
        os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, "report.json.gz")
        with open(dst, "wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as gz:
                gz.write(payload)
        rows.append(
            (
                f"{rel_dir}/report.json.gz",
                len(payload),
                os.path.getsize(dst),
                hashlib.sha256(payload).hexdigest(),
                ";".join(elided),
            )
        )
    manifest = os.path.join(dst_root, "MANIFEST.csv")
    with open(manifest, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("file,sanitised_json_bytes,gzip_bytes,sha256_of_sanitised_json,elided_fields\n")
        for row in sorted(rows):
            handle.write(",".join(str(item) for item in row) + "\n")
    print(f"wrote {len(rows)} sanitised reports and {manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
