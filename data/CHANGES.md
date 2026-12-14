# CHANGES — data/

This directory contains records, not algorithms, so there are no behaviour changes. This file lists every way in
which the published copies differ from the originals in the author's private repositories.

| # | Where | Before | After | Reason |
|---|---|---|---|---|
| 1 | `perf-reports/**/report.json.gz` (15 files) | `deviceInfo.deviceID`, `deviceInfo.serialNumber`, `deviceInfo.displayName` held the device's identifiers and name | each replaced by `"[elided: device identifier]"` | privacy |
| 2 | `perf-reports/**/report.json.gz` (15 files) | `modelMetadata.modelUrl` held an absolute local path | `"[elided: absolute local path]/<file name>"` | privacy |
| 3 | `perf-reports/**/report.json.gz` | pretty-printed JSON, about 250 MB in total | compact key-sorted JSON, gzip, about 1.4 MB in total; content otherwise identical | repository size |
| 4 | `raw/AneFactory/speedTestP.md` lines 29-33 | five lines of prompt text the author had written for a coding assistant | each line replaced by `[elided: coding-assistant prompt text written by the author, not measurement data]` | not measurement data |
| 5 | `raw/AneFactory/*.ipynb.outputs.md` | notebooks (JSON with outputs, images, absolute paths) | extracted cell sources and text outputs for every commit; absolute paths replaced by `[elided: absolute local path]/<last component>`; progress bars, library warnings and runs of identical lines collapsed into `[elided: ...]` lines; identical cells in later commits replaced by a back-reference | privacy, size; numbers untouched |
| 6 | `raw/excerpts.md` | whole source files | labelled line ranges with original line numbers; absolute paths elided | only the lines that define a metric, procedure or limit are needed here |
| 7 | `screenshots/*.png` | file names with spaces, `.PNG` | hyphenated names, `.png`; bytes identical | portability |

Not changed: `raw/AneFactory/speedTest.md`, `speedTest2.md`, `temp.md`, `perplexity.md`, the three files in
`raw/AneFactory/history/` and `raw/VectorSpaceAppScreenshots/speeddata.md` are byte-identical to the originals
(spelling mistakes included).

Deliberately not published: a marketing draft, a patent draft, notebooks containing credentials, a configuration
profile and voice-profile files that exist in the private repositories.

## Ledger corrections after review (2026-12-14)

These change claim text, not recorded values; `build_claims.py` was edited and `claims.json` / `LEDGER.md`
regenerated, and `validate_ledger.py` passes.

| Claim or file | Before | After | Reason |
|---|---|---|---|
| `metric-ttft-definition`, README M1 | "first generated (decode-phase) token" | first token delivered to the consumer, i.e. the token produced by the prefill pass | the timer stamps every delivered token in the token iterator, the first (prefill) token included, in the 2025 history (VectorSpace `5d1b72a`, 2025-07-30, and `15e4783`, 2025-11-10) and in the release |
| `absent-repetitions`, README Limitations 1 | "no raw log" without exception | names the stored outputs of the paired perplexity run as the one per-conversation log | consistency with "How the measurements were made" |
| `load-enumerated-shapes-instance-count`, `memory-pressure-*` | no caveat on the tester's state handling | caveat: no `MLState` was retained per loaded copy before 2025-08-18, and copies were loaded with `reshapeFrequency=.frequent` | tester history (PROVENANCE.md 3.2, rows of 2025-07-20 and 2025-08-18) |
| README Limitations 2 | "357 hand-recorded numeric rows, 297 inferred, 21 unknown (37 stated)" (did not sum) | 357 rows with a value: 297 inferred, 21 unknown, 37 stated, 2 none | recount of `tidy/*.csv` |
| `scripts/*.py` | no license header | `Copyright 2025-2026 VoilaTech K.K.` and `SPDX-License-Identifier: Apache-2.0` added (comment only) | consistent license headers |

## Second review round (2026-12-14)

Claim text only; no recorded value changed. `build_claims.py` was edited, `claims.json` / `LEDGER.md`
regenerated (only this statement differs), and `validate_ledger.py` passes.

| Claim | Before | After | Reason |
|---|---|---|---|
| `absent-repetitions` | "Outside the 15 Xcode reports no measurement was repeated" | "no measurement was repeated as an experiment; the notes hold only incidental duplicates (two compile times with five enumerated shapes, 1474 and 1577; two pressure counts under one label, 3 and 1)", the rest unchanged | the two duplicates are quoted elsewhere in the ledger (`load-enumerated-shapes-compile-time`, `memory-pressure-chunk-instances`), so "never repeated" overstated the absence |
