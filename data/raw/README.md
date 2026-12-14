# raw/ — the author's records, as written

Generated from `PROVENANCE.csv` (which `scripts/import_raw.py` wrote while copying). Line numbers in these copies are
identical to the originals: where text was removed, each removed line is replaced by one `[elided: reason]` line.

Repositories are the author's private development repositories under the GitHub organisation `voilatekku`; they are
not published. Commit hashes are abbreviated; dates are committer dates with the original time zone (+09:00).

## Measurement notes (verbatim)

| File here | Original repository / path | Copied at commit | Last modified by commit | Date of that commit | First commit | Commits | Lines | Edits |
|---|---|---|---|---|---|---|---|---|
| `AneFactory/speedTest.md` | AneFactory / `speedTest.md` | `c10fd50` | `df068e5` | 2025-08-29T21:08:35+09:00 | `3e41243` 2025-07-18 | 14 | 282 | none (byte-identical) |
| `AneFactory/speedTest2.md` | AneFactory / `speedTest2.md` | `c10fd50` | `0f974d1` | 2025-08-11T21:10:33+09:00 | `4f555ff` 2025-08-05 | 11 | 198 | none (byte-identical) |
| `AneFactory/speedTestP.md` | AneFactory / `speedTestP.md` | `c10fd50` | `263d323` | 2025-08-10T22:31:53+09:00 | `145e279` 2025-08-10 | 3 | 33 | lines 29-33 elided (coding-assistant prompt text written by the author, not measurement data) |
| `AneFactory/temp.md` | AneFactory / `temp.md` | `c10fd50` | `56e0763` | 2025-07-28T14:07:09+09:00 | `9dfa439` 2025-07-06 | 5 | 149 | none (byte-identical) |
| `AneFactory/perplexity.md` | AneFactory / `perplexity.md` | `c10fd50` | `16640e0` | 2025-09-07T13:34:57+09:00 | `f485faa` 2025-08-23 | 5 | 41 | none (byte-identical) |
| `VectorSpaceAppScreenshots/speeddata.md` | VectorSpaceAppScreenshots / `speeddata.md` | `1d93da4` | `1d93da4` | 2026-08-29T22:46:05+09:00 | `1d93da4` 2026-08-29 | 1 | 14 | none (byte-identical) |

`speedTest.md`, `speedTest2.md`, `speedTestP.md`, `perplexity.md` and `speeddata.md` hold measurements. `temp.md` holds no
measurement: it is a dump of the Core ML program of one decoder layer and is kept because it documents the operator
graph (log-domain RMSNorm, state update, matmul attention, three-way LM head) that the timings refer to.

`speeddata.md` comes from a repository that was archived in a single commit on 2026-08-29; that date is not the date
of the measurements (the screenshots stored next to it are dated 2025-10-28).

The date of each individual line is in `LINE_DATES.csv` (from `git blame`: the commit that last changed the line).

## Superseded versions (verbatim, from git history)

Lines that the author later deleted or overwrote but that contain measurements.

| File here | Original repository / path | Commit | Date | Lines | Edits | What it adds |
|---|---|---|---|---|---|---|
| `AneFactory/history/perplexity.md@f485faa` | AneFactory / `perplexity.md` | `f485faa` | 2025-08-23T22:52:50+09:00 | 42 | none (byte-identical) | the earlier OpenAssistant perplexities (superseded method) |
| `AneFactory/history/speedTest.md@1a357a7` | AneFactory / `speedTest.md` | `1a357a7` | 2025-07-29T14:41:22+09:00 | 260 | none (byte-identical) | lines 256-260: 'S127. Fits 13 in memory.' and 'Compilation 715' |
| `AneFactory/history/speedTest2.md@5093d11` | AneFactory / `speedTest2.md` | `5093d11` | 2025-08-09T17:53:36+09:00 | 171 | none (byte-identical) | lines 170-171: 'toy / fixed shape: 24,854,528' |

## Notebook outputs (extracted)

Text outputs stored in the notebooks, for every committed version, oldest first. These are the only machine-recorded
quality numbers. Cell sources are included so that each output can be matched to the code that printed it.

| File here | Original | Last notebook commit | Date | Edits |
|---|---|---|---|---|
| `AneFactory/perplexity.ipynb.outputs.md` | AneFactory / `perplexity.ipynb` (all commits) | `16640e0` | 2025-09-07T13:34:57+09:00 | extracted outputs; absolute paths elided; repetitive lines collapsed |
| `AneFactory/benchmark.ipynb.outputs.md` | AneFactory / `benchmark.ipynb` (all commits) | `2913cf5` | 2025-09-09T00:39:00+09:00 | extracted outputs; absolute paths elided; repetitive lines collapsed |

The notebooks themselves are not copied: they embed absolute paths, and sibling notebooks contain credentials.

## Source-code excerpts (`excerpts.md`)

Short labelled excerpts of the author's own code that define a metric, a procedure or a limit. Each excerpt keeps
the original line numbers (`L<n>:`).

| Section in `excerpts.md` | Original repository / path | Lines | At commit | File last modified by | Date |
|---|---|---|---|---|---|
| `converter-seqlen-comment` | AneFactory / `converter.py` | 11-18 | `c10fd50` | `c10fd50` | 2026-08-29 |
| `converter-seqlen-comment-july-snapshot` | vscoreml / `converter.py` | 11-18 | `2422c1c` | `7d39d21` | 2025-07-05 |
| `palettizer-calibration-config` | AneFactory / `converter.py` | 292-313 | `c10fd50` | `c10fd50` | 2026-08-29 |
| `calibration-dataset-loader` | AneFactory / `wa8a.py` | 169-173 | `c10fd50` | `9dfa439` | 2025-07-06 |
| `perplexity-data-loading` | AneFactory / `perplexity_evaluator.py` | 30-46 | `c10fd50` | `18633f4` | 2025-09-06 |
| `perplexity-swift-logits` | AneFactory / `perplexity_evaluator.py` | 109-115 | `c10fd50` | `18633f4` | 2025-09-06 |
| `perplexity-evaluate` | AneFactory / `perplexity_evaluator.py` | 137-172 | `c10fd50` | `18633f4` | 2025-09-06 |
| `vstimer-current` | VectorSpace / `Sources/VectorSpace/VSTimer.swift` | 29-50 | `129f7ba` | `3cd7a1e` | 2025-11-10 |
| `vstimer-before-2025-11-10` | VectorSpace / `Sources/VectorSpace/VSTimer.swift` | 29-40 | `b712fad` | `b712fad` | 2025-08-20 |
| `timer-at-2025-07-30` | VectorSpace / `Sources/VectorSpace/Timer.swift` | 29-40 | `3567ea9` | `e5804ca` | 2025-05-04 |
| `package-test-print-at-2025-07-30` | VectorSpace / `Tests/VectorSpaceTests/VectorSpaceTests.swift` | 7-41 | `3567ea9` | `ac7db82` | 2025-07-28 |
| `package-test-meta-at-2025-07-29` | VectorSpace / `Tests/VectorSpaceTests/extensions.swift` | 12-14 | `528ad69` | `528ad69` | 2025-07-29 |
| `package-test-meta-at-2025-07-28` | VectorSpace / `Tests/VectorSpaceTests/extensions.swift` | 12-14 | `ac7db82` | `ac7db82` | 2025-07-28 |
| `load-error-minus-14` | VectorSpace / `Sources/VectorSpace/ModelLoader.swift` | 301-312 | `129f7ba` | `cc378e6` | 2025-09-09 |
| `tester-timing-ms` | VSModelTester / `test/MLModelViewModel.swift` | 228-252 | `495627e` | `495627e` | 2026-08-29 |
| `tester-timing-label` | VSModelTester / `test/SingleModelView.swift` | 84-88 | `495627e` | `9ef55fc` | 2025-08-06 |
| `tester-pressure-load` | VSModelTester / `test/MLModelViewModel.swift` | 93-160 | `495627e` | `495627e` | 2026-08-29 |
| `tester-pressure-stepper` | VSModelTester / `test/PressureTestView.swift` | 35-41 | `495627e` | `f476ba1` | 2025-07-20 |
| `pinned-coremltools-version` | vscoreml / `requirements.txt` | 19-19 | `2422c1c` | `a2bb8ce` | 2025-07-05 |
| `perplexity-evaluate-at-2025-08-30` | AneFactory / `perplexity_evaluator.py` | 221-260 | `8b35081` | `19ecc53` | 2025-08-30 |
| `perplexity-swift-timeout-at-2025-08-30` | AneFactory / `perplexity_evaluator.py` | 275-300 | `8b35081` | `19ecc53` | 2025-08-30 |
| `package-test-meta-at-2025-08-26` | VectorSpace / `Tests/VectorSpaceTests/extensions.swift` | 12-12 | `7410260` | `7410260` | 2025-08-26 |

Where the last-modifying commit is dated 2026-08-29 the file was touched by an archival commit; the excerpted lines are
older (the converter comment, for example, is already present in the 2025-07-05 snapshot `converter-seqlen-comment-july-snapshot`).

## Not copied, on purpose

- `VectorSpaceAppScreenshots/nominations.md` (marketing draft) and `patent.md` (patent draft): not measurement records.
  Two assertions of the marketing draft that have no measurement behind them are recorded as do-not-quote claims.
- Calibration notebooks in the quantization repository: they contain committed credentials. Facts taken from them are
  described in words in `../README.md` and marked as not reproducible from this directory.
- The chat application's repository was not available; statements about it are marked as unverified.

## Integrity

`PROVENANCE.csv` holds the SHA-256 of every copied file as written. `scripts/validate_ledger.py` checks that
every value in `../tidy/` is literally present on the line it cites here.
