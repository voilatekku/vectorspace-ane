# `provenance/`: tools, logs and commit maps behind the dated development record

[`../PROVENANCE.md`](../PROVENANCE.md) is the document for readers: where the code comes from, when each
technique first appears in the 2025 development history, how the histories were scrubbed, and what the
record does and does not prove. This directory holds everything that document is generated from and
checked against, **except the scrubbed repositories themselves**, which are distributed separately as git
bundles ([BUNDLES.md](BUNDLES.md)).

> **Starting point.** The conversion work began from a copy of the ANEMLL Llama converter (MIT licence)
> and ran ANEMLL's conversion script in its first commit (2025-03-22). See the note at the top of
> `../PROVENANCE.md`. Private git timestamps establish a detailed record of independent development; they
> do not establish public priority.

## Contents

| Path | What it is |
|---|---|
| `tools/scrub_history.py` | Makes a scrubbed copy of one private repository with git-filter-repo. Contains no secret and no personal data: every sensitive literal (names, e-mail addresses, serial numbers, device identifiers, the voice-profile signature) is derived from the private original at run time and is never written out. Credentials are matched by generic token patterns. |
| `tools/verify_history.py` | Compares a scrubbed copy with its original (commit counts, dates, parent links, identities, fsck, a 21-pattern search of the full patch history, gitleaks). Prints counts only, never values. |
| `tools/milestones.py` | The milestone list of `../PROVENANCE.md`; checks each row against the original and the scrubbed history, or, with `--scrubbed-only`, against the scrubbed history alone (for readers). |
| `tools/gen_provenance.py` | Writes `../PROVENANCE.md` from git and from the logs below. Nothing in that file is typed by hand; see "Second review round" below for how far this was checked without the private repositories. |
| `tools/scan_masked.py` | Exploratory scanner used before the scrub rules were written; prints pattern classes, paths and counts, never values. |
| `tools/gitleaks-allowlist.toml` | gitleaks configuration for the histories: default rules plus three examined false positives (below). |
| `verification/<repo>.scrub-summary.json` | Replacement counts and deleted paths of the scrub run. |
| `verification/<repo>.verify.json` | Output of `verify_history.py`. |
| `verification/milestones.json` | Output of `milestones.py` against the original and the scrubbed history (47 rows, all `"ok": true`). |
| `verification/milestones-scrubbed-only.json` | Output of `milestones.py --scrubbed-only` (all 54 rows, all `"ok": true`); the seven rows not in `milestones.json` are marked \* in `../PROVENANCE.md`. |
| `commit-maps/<repo>.commit-map.txt` | Original commit hash, then scrubbed commit hash, one line per commit (written by git-filter-repo; one-to-one). |
| `BUNDLES.md` | File names, sizes, SHA-256 digests and branch heads of the five bundles, and the checks made on them. |

The five repositories: **AneFactory** (conversion workspace; branches `main` and `old-main`, the latter
holding the work from 2025-03-22 to 2025-07-06), **VectorSpace** (Swift runtime), **vscoreml** (converter
snapshot of 2025-07-05), **VSQuant** (quantization experiments), **VSModelTester** (on-device test app).

## Publishing the histories

**Nothing has been published, and the decision is the author's.** The release repository can be
published without the histories; `../PROVENANCE.md` then documents a record that readers cannot inspect.
Publishing them makes every hash in `../PROVENANCE.md` and in the paper checkable.

Recommended form, if the author decides to publish:

1. **An archival deposit** (for example Zenodo, which assigns a DOI and keeps files unchanged) containing
   the five `.bundle` files, `BUNDLES.md`, `../PROVENANCE.md`, `../LICENSE` and `../NOTICE`, with the
   release repository's URL in the metadata. A deposit is the durable form: the files and their SHA-256
   digests cannot change after publication, and the DOI can be cited in the paper next to the scrubbed
   hashes. The `NOTICE` file must travel with the bundles because the AneFactory history contains
   third-party files (ANEMLL MIT, Hugging Face Apache-2.0, coremltools BSD-3-Clause; see `../NOTICE`).
2. **Optionally, read-only archive repositories** (for example `voilatekku/AneFactory-history` and so on)
   pushed from the bundles and marked archived, so that a scrubbed hash can be opened in a browser. Such
   repositories can be changed or deleted later, so they complement the deposit rather than replace it.
   Push from a clone of the bundle, never from the private originals:

   ```sh
   git clone --bare AneFactory.bundle AneFactory.git
   git -C AneFactory.git push --mirror <archive-repository-url>    # pushes main and old-main
   ```

Recommended order: deposit first, then make the release repository public, then submit the paper, so that
every citation resolves on the day it appears.
Whatever is chosen, **the credentials committed to the private repositories must be revoked first**; the
scrub removed them from the copies, but they were pushed to the private remote and must be treated as
exposed.

Never publish the private original repositories, and never push from them: only the scrubbed copies (or
clones of the bundles) were cleaned.

## What a reader can and cannot verify

| With the bundles alone | Needs the private originals (author only) |
|---|---|
| Every row of the evidence table: the quoted line is introduced by the scrubbed commit, with the printed author date (`tools/milestones.py --scrubbed-only`) | That the scrubbed commit corresponds to the original commit (commit maps are published, but the originals are not) |
| The SHA-256 digests of key files at each head (section 4 of `../PROVENANCE.md`) | Whether a file is byte-identical to the original |
| Commit counts, dates, branch structure, the absence of secrets (gitleaks) | Commit counts and dates of the originals; the scrub summaries |

No check, by anyone, can prove the dates themselves: git timestamps are set by the author's computer.
`../PROVENANCE.md`, section 1, explains which external records could corroborate them.

## Regenerating everything (author)

```sh
SRC=/path/to/the/private/repositories          # read-only; never modified
OUT=/some/empty/dir                            # receives <repo>.git
for r in AneFactory VectorSpace vscoreml VSQuant VSModelTester; do
  python3 provenance/tools/scrub_history.py  "$SRC/$r" "$OUT/$r.git" > "provenance/verification/$r.scrub-summary.json"
  python3 provenance/tools/verify_history.py "$SRC/$r" "$OUT/$r.git" \
          --gitleaks-config provenance/tools/gitleaks-allowlist.toml > "provenance/verification/$r.verify.json"
  cp "$OUT/$r.git/filter-repo/commit-map" "provenance/commit-maps/$r.commit-map.txt"
done
python3 provenance/tools/milestones.py     "$SRC" "$OUT" > provenance/verification/milestones.json
python3 provenance/tools/milestones.py --scrubbed-only "$OUT" > provenance/verification/milestones-scrubbed-only.json
python3 provenance/tools/gen_provenance.py "$SRC" "$OUT" provenance PROVENANCE.md
```

`scrub_history.py` refuses to overwrite an existing output directory. Verifying AneFactory takes a few
minutes because its complete patch history is about 660 MB of text. Tool versions used: git 2.50.1,
git-filter-repo a40bce548d2c, gitleaks 8.30.1, Python 3. The scrub is deterministic (checked by running
it twice on every repository). **Changing a rule changes every hash**: if `scrub_history.py` is edited,
rerun all steps so that the commit maps, the logs, `../PROVENANCE.md`, the bundles and `BUNDLES.md` agree
again, and update every hash cited in the paper.

### Re-run after moving the tools here (2026-12-14)

The tools were moved from the local working area into this directory. Two options were added
(`milestones.py --scrubbed-only` and `--commit-maps`, `verify_history.py --commit-map`) and
`gen_provenance.py` now takes the scrubbed-repository directory and this directory as separate arguments;
the scrub rules are unchanged. With the moved tools, against the unchanged scrubbed repositories:

- `verify_history.py`: all five repositories `ALL_CHECKS_PASSED: true`. The outputs for VectorSpace,
  vscoreml, VSQuant and VSModelTester are byte-identical to the logs in `verification/`; for AneFactory
  the only difference is the order of two keys in the per-file breakdown of the default-rule gitleaks
  findings (same files, same counts: 6 findings with default rules, 0 with the allowlist).
- `milestones.py` (original and scrubbed side): 47 milestones, 0 failed; output byte-identical to
  `verification/milestones.json`.
- `gen_provenance.py`: the only changes to `../PROVENANCE.md` are the new paths, the pointer to the
  bundles, the ANEMLL note at the top and the reader's check in section 7.

The checks on the bundles are listed in [BUNDLES.md](BUNDLES.md).

### Second review round (2026-12-14)

- Two milestone rows were added (`stateenum-nb`, 2025-07-30, and `stateenum-conv`, 2025-07-31: the first
  decoder that reads a Core ML state and has enumerated context shapes, in a notebook and in the converter),
  and the description of the 2025-06-15 row now says that the cache was a model input at that commit.
  `milestones.py --scrubbed-only` against the scrubbed repositories: 54 milestones, 0 failed; the output
  is committed as `verification/milestones-scrubbed-only.json`. The original side of the seven rows
  added after the first full check (`milestones.py` with the private repositories) is still to be checked
  by the author; `verification/milestones.json` is unchanged (47 rows).
- Text that had been added to `../PROVENANCE.md` by hand in the first review round (the explanation of the
  \* rows, the notes on the bucket hop and the tester app's state, the summary row of the four late
  milestones, the corrected 2025-07-20 description) is now produced by `gen_provenance.py`, which reads
  every row from `milestones-scrubbed-only.json` and marks the rows absent from `milestones.json`. The
  placeholder e-mail address of the scrubbed commits is no longer written in the prose; it appears only
  where the code needs it (`NEUTRAL_EMAIL` in `tools/scrub_history.py`) and in the commits themselves.
- `gen_provenance.py` needs the private repositories for section 4 ("identical to original"), so it could
  not be run in full here. A run in a scratch copy with section 4 taken verbatim from the committed file
  produced `../PROVENANCE.md` exactly; the full regeneration with the private repositories is still to be
  run by the author.
- The five scripts in `tools/` and `tools/gitleaks-allowlist.toml` now carry the copyright and SPDX
  header used elsewhere in the release (comment-only; behaviour unchanged).

## gitleaks false positives

gitleaks with its default rules reports 13 findings over the five scrubbed histories (AneFactory 6,
VSQuant 5, VectorSpace 2). All come from the `generic-api-key` rule and were read one by one:

| Fragment | Where | Why it is not a secret |
|---|---|---|
| `AutoTokenizer, Qwen3ForCausalLM` and `Qwen2Tokenizer, Qwen3ForCausalLM` | `modeling_qwen3.py`, `modeling_qwen3_ext.py`, `w8a8New.ipynb`, `ptq.ipynb` | A Python import of two class names. The rule fires on the word "Token" followed by a long identifier. |
| `…key_cast_fp16', 'var_195_cast_fp16'` | output cell of `w8a8three.ipynb` | Names of Core ML MIL operations printed by a notebook. |
| `uniqueKeysWithValues: expectedC1Dict.map` (and `C2`) | `Tests/VectorSpaceTests/TokenizerComparisonTest.swift` | The label of a Swift `Dictionary` initialiser. |

With these allow-listed, every repository scans clean. The token-specific gitleaks rules (GitHub
fine-grained token, Hugging Face access token), which fired on the original repositories, report nothing
on the scrubbed ones. The release tree itself is scanned with `../.gitleaks.toml`, which has the same
allowlist.

## Things a maintainer should know

- **Revoke the credentials regardless.** Two Hugging Face tokens and one GitHub fine-grained token were
  committed to the private repositories and pushed to their private remote. Scrubbing the copies does not
  undo that.
- **Third-party code in the histories**, kept with its headers: `llama3ne/anemll.py` (ANEMLL, MIT,
  AneFactory `old-main` only), `llama3ne/modeling_llama.py` (Hugging Face, Apache-2.0),
  `modeling_qwen3*.py` (Hugging Face, Apache-2.0), `k_means.py` (Apple coremltools, BSD-3-Clause).
  `llama3ne/originals.py` is derived from Hugging Face Llama code and has no header in the history (the
  release copy in `../converter/experiments/` has one). Removed from all history: the vendored Llama 3.2
  tokenizer and configuration files of the Swift package (Meta licence).
- **Kept after checking:** `speakerDict.json` in the Swift package equals the OuteTTS default speaker
  `EN-FEMALE-1-NEUTRAL` as printed by the library in the author's notebooks. It was not compared with the
  upstream file, and the licence of that asset was not checked.
- **Left in place, for the author to judge:** the bundle identifier prefix in the tester app's Xcode
  project; a draft announcement with a TestFlight invitation link (`reddit.md`, AneFactory `old-main`);
  the names of the author's model files; notebook outputs in general, which are long and were scanned by
  pattern, not read in full; commit messages in Chinese and Japanese and commit time-zone offsets.
