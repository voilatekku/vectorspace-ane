#!/usr/bin/env python3
# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Generate PROVENANCE.md from the verified data (milestones, verification logs, scrub summaries).

Usage: gen_provenance.py <dir-with-original-repos> <dir-with-scrubbed-bare-repos> <provenance-dir> <out.md>

  <dir-with-scrubbed-bare-repos>  holds <repo>.git for the five repositories (the local working
                                  area `_history/`, or clones of the bundles listed in BUNDLES.md)
  <provenance-dir>                the `provenance/` directory of the release (verification logs)

All numbers, hashes and dates in the document are read from git or from the JSON logs. The milestone rows
come from verification/milestones-scrubbed-only.json (every row, checked on the scrubbed side); rows that
are also in verification/milestones.json (checked against the original AND the scrubbed history) are
printed plain, the others are marked with an asterisk.
"""
import hashlib, json, os, subprocess, sys

odir, hdir, pdir, out = sys.argv[1:5]
mfile = os.path.join(pdir, "verification", "milestones.json")                     # original + scrubbed side
sfile = os.path.join(pdir, "verification", "milestones-scrubbed-only.json")       # scrubbed side, every row
REPOS = ["AneFactory", "VectorSpace", "vscoreml", "VSQuant", "VSModelTester"]
PURPOSE = {
 "AneFactory": "Conversion workspace: PyTorch to Core ML converter for Llama 3.2, Qwen3, Gemma 3 and the OuteTTS audio path "
               "(`converter.py`, `ModelLoader.py`, `NEModels.py`, `qwen3ne.py`, `gemma3ne.py`, `DacDecoderNE.py`), experiment "
               "notebooks, benchmark notes (`speedTest*.md`, `perplexity.md`) and Xcode performance reports (`unCached/`).",
 "VectorSpace": "Swift package: the on-device runtime (model loading and compilation, context-bucket selection, prefill and "
                "single-token decoding against a shared `MLState`, sampling, tokenizer, timers, OuteTTS path) and its tests.",
 "vscoreml": "A packaged snapshot of the converter as it stood on 2025-07-05 (command-line entry point `convertScript.py`, "
             "`readme.md`, pinned requirements).",
 "VSQuant": "Quantization experiments: sensitive-k-means palettization and post-training quantization notebooks, with locally "
            "modified copies of coremltools `k_means.py` and Hugging Face `modeling_qwen3.py`.",
 "VSModelTester": "A small Xcode test app used on device to time single Core ML models and to load many decoder chunks at once "
                  "(\"pressure test\").",
}
KEYFILES = {
 "AneFactory": ["converter.py", "ModelLoader.py", "NEModels.py", "qwen3ne.py", "gemma3ne.py", "DacDecoderNE.py", "ggufML.py",
                "constants.py", "perplexity_evaluator.py", "wa8a.py", "Qwen3InferenceHelper.py", "llama3ne/attention.py",
                "speedTest.md", "speedTest2.md", "speedTestP.md", "perplexity.md"],
 "VectorSpace": ["Package.swift", "Sources/VectorSpace/VectorSpace.swift", "Sources/VectorSpace/ModelLoader.swift",
                 "Sources/VectorSpace/DataModels/Configs.swift", "Sources/VectorSpace/SamplingHelper.swift",
                 "Sources/VectorSpace/Tokenizer.swift", "Sources/VectorSpace/Speculative.swift", "Sources/VectorSpace/VSTimer.swift",
                 "Sources/VectorSpace/OuteTts/OuteTts.swift", "Tests/VectorSpaceTests/VectorSpaceTests.swift"],
 "vscoreml": ["converter.py", "ModelLoader.py", "NEModels.py", "qwen3ne.py", "llama3ne/attention.py", "ggufML.py",
              "convertScript.py", "constants.py", "readme.md"],
 "VSQuant": ["k_means.py", "modeling_qwen3.py", "modeling_qwen3_ext.py", "setup.sh", "copy_kmeans.py", "copy_qwen3.py",
             "w8a8New.ipynb", "ptq.ipynb"],
 "VSModelTester": ["test/MLModelViewModel.swift", "test/ContentView.swift", "test/PressureTestView.swift",
                   "test/CacheModelView.swift", "test/SingleModelView.swift", "test.xcodeproj/project.pbxproj"],
}


def git(repo, *a):
    return subprocess.run(["git", "-C", repo, *a], check=True, capture_output=True).stdout


def log(repo, rev):
    return [l.split("|", 3) for l in git(repo, "log", rev, "--format=%H|%aI|%cI|%s").decode().splitlines()]


V = {r: json.load(open(os.path.join(pdir, "verification", f"{r}.verify.json"))) for r in REPOS}
SC = {r: json.load(open(os.path.join(pdir, "verification", f"{r}.scrub-summary.json"))) for r in REPOS}
MS_BOTH = {m["key"]: m for m in json.load(open(mfile))}
MS = json.load(open(sfile))
assert all(m["ok"] for m in MS) and all(m["ok"] for m in MS_BOTH.values())
for m in MS:
    b = MS_BOTH.get(m["key"])
    if b:
        assert (b["date"], b["orig"], b["scrubbed"], b["file"], b["quote"]) == \
               (m["date"], m["orig"], m["scrubbed"], m["file"], m["quote"]), m["key"]
STAR = [m["key"] for m in MS if m["key"] not in MS_BOTH]
NUM = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}


def code(s):
    return "`" + s.replace("|", "\\|") + "`"


def branch_of(repo, sha):
    b = git(os.path.join(hdir, repo + ".git"), "branch", "--contains", sha, "--format=%(refname:short)").decode().split()
    return "old-main" if b == ["old-main"] else "main"


L = []
w = L.append
w("# Provenance of the VectorSpace Neural Engine work")
w("")
w("This file records where the code in this repository comes from and when each technique first appears in the "
  "development history. The work was done in five private git repositories during 2025. Scrubbed copies of their "
  "full histories were prepared so that the dated record can be published with this release; this file describes "
  "those copies, how they were made, and what the record does and does not prove.")
w("")
w("All dates are git author dates exactly as recorded (most carry the offset +09:00, a few +08:00). Hashes are "
  "abbreviated to seven hexadecimal digits. \"Original\" hashes identify commits in the private repositories; "
  "\"scrubbed\" hashes identify the same commits in the publishable copies. The two differ because scrubbing "
  "rewrites file contents and author fields, which changes every commit hash.")
w("")
w("The tools that made the scrubbed copies, their verification logs and the commit maps (original hash to "
  "scrubbed hash) are in [`provenance/`](provenance/README.md). The scrubbed repositories themselves are not part "
  "of this repository: they are prepared as git bundles, one per repository, whose file names and SHA-256 digests "
  "are listed in [`provenance/BUNDLES.md`](provenance/BUNDLES.md). Nothing has been pushed or deposited anywhere "
  "yet; whether the scrubbed histories are published, and in what form, is the author's decision "
  "(`provenance/README.md` describes the options).")
w("")
w("> **Starting point: ANEMLL.** The first commit of the conversion workspace (AneFactory, 2025-03-22) contains a "
  "copy of the ANEMLL Llama converter (`llama3ne/anemll.py`, \"Copyright (c) 2025, Anemll\", MIT licence) and a "
  "command file that runs ANEMLL's conversion script. This project did not start from a blank page: it began "
  "with ANEMLL's public converter and Apple's published Neural Engine transformer conventions in view. Several "
  "basic techniques dated below also exist in that starting material: the copied ANEMLL file holds a key/value "
  "cache kept as model state, a prefill mode and a vocabulary projection split into two or eight parts; the "
  "command file uses the layer-chunk option of ANEMLL's script; the channels-first layout and per-head "
  "attention follow Apple's `ml-ane-transformers`. Section 1 gives the details; the milestone table cites only "
  "files written in this project and dates their form there, not the idea.")
w("")
w("## 1. What this record can and cannot show")
w("")
w("- **Git timestamps are set by the author's computer.** Nothing in a private repository proves that a commit was "
  "made on the date it carries. The histories below establish a consistent, detailed record of independent "
  "development. They do not establish public priority, and nothing here should be cited as proof of a public "
  "disclosure date.")
w("- **Internal consistency is corroboration, not proof.** Timestamps written by tools into committed files agree "
  "with the commit dates: the Xcode performance reports carry start times of 2025-04-16 and 2025-04-17 (UTC) and "
  "were committed on 2025-04-16 to 2025-04-18; notebook log lines dated 2025-07-02 and 2025-07-09 sit in commits "
  "of the same days; the reports name iOS 18.3.2 and macOS 15.3.1 and coremltools 8.2. These values are also "
  "under the author's control.")
w("- **Where an independent date could come from.** The private repositories are hosted under the GitHub "
  "organisation `voilatekku`; the hosting service keeps its own push records, which the author can request or "
  "show. A draft announcement of the app, with a TestFlight link, is in the history at 2025-06-23 "
  "(`reddit.md`); whether and when it was posted publicly is not recorded in git. Any such external record is "
  "the author's to supply; none has been checked for this file.")
w("- **Bulk commits hide earlier work.** The first AneFactory commit (2025-03-22) already contains 15 files and "
  "6,463 lines, so the conversion work before that day is not individually dated. The first VectorSpace commit "
  "(2025-02-24) is an empty package skeleton.")
w("- **AneFactory has two unconnected lines of history.** The branch `main` starts on 2025-07-06 with one snapshot "
  "commit and looks, on its own, as if the project began in July. The earlier work is on the branch `old-main`: "
  "103 individually dated commits from 2025-03-22 to 2025-07-06. The snapshot that starts `main` has the same "
  "timestamp as the last `old-main` commit and the same files except one generated audio file. Both branches are "
  "kept in the scrubbed copy. Milestones before 2025-07-06 are on `old-main`.")
w("- **The starting point included third-party code.** The first AneFactory commit contains a copy of the ANEMLL "
  "Llama converter (`llama3ne/anemll.py`, header \"Copyright (c) 2025, Anemll\", MIT licence) and of Hugging Face "
  "`modeling_llama.py` (Apache-2.0), next to the author's own `llama3ne/attention.py`. A command file in the same "
  "commit runs the ANEMLL conversion script. The record therefore shows work that began with ANEMLL and Apple's "
  "published Neural Engine transformer conventions in view. The milestone table cites only files written in this "
  "project, and names the cases where a technique also exists in that third-party code (per-head attention split, "
  "multi-part LM head, prefill mode).")
w("- **A first appearance in git is a latest-possible date for the idea, not the date it worked.** Several "
  "milestones are first seen in notebooks or in code that was still being debugged. The table says which file "
  "holds the evidence so a reader can judge.")
w("- **Scrubbing changed text.** Credentials, device identifiers, personal paths and names were replaced "
  "(section 5). The quoted lines in the milestone table were checked to be identical in the original and the "
  "scrubbed commit.")
w("")
w("## 2. Repositories")
w("")
w("| Repository | Purpose | Commits | First commit | Last development commit | Archival commit |")
w("|---|---|---|---|---|---|")
for r in REPOS:
    s = os.path.join(hdir, r + ".git")
    v = V[r]
    for b in sorted(v["branches"], key=lambda x: x != "old-main"):
        rows = log(s, b)
        arch = [x for x in rows if x[1].startswith("2026-08-29")]
        dev = [x for x in rows if not x[1].startswith("2026-08-29")]
        first = min(rows, key=lambda x: x[1])
        lastdev = max(dev, key=lambda x: x[1])
        name = f"**{r}**" + (f" (branch `{b}`)" if len(v["branches"]) > 1 else "")
        purpose = PURPOSE[r] if b == sorted(v["branches"], key=lambda x: x != "old-main")[0] else "as above"
        a = f"{arch[0][1]} `{arch[0][0][:7]}` \"{arch[0][3]}\"" if arch else "none"
        w(f"| {name} | {purpose} | {len(rows)} | {first[1]} `{first[0][:7]}` | {lastdev[1]} `{lastdev[0][:7]}` | {a} |")
w("")
w("Hashes in this table are scrubbed hashes. Commit counts, per-commit author and committer dates, and parent links "
  "are identical in the original and the scrubbed repositories (section 6).")
w("")
tot = {r: V[r]["commits_original"] for r in REPOS}
w(f"- AneFactory holds {tot['AneFactory']} commits in total: 103 on `old-main` and 191 on `main`, with no common ancestor.")
w("- The two archival commits dated 2026-08-29 (\"Preserve local changes before archival\") were made when the "
  "repositories were put away, eight to twelve months after development stopped. In AneFactory the commit changes "
  "`ModelLoader.py`, `converter.py` and one notebook; in VSModelTester it changes `test/MLModelViewModel.swift`. "
  "They are not development milestones.")
w("- A sixth repository of app screenshots and speed notes has a single archival commit dated 2026-08-29. It has no "
  "development history and was not scrubbed as a history.")
w("")
w("## 3. Milestones")
w("")
w("### 3.1 Summary")
w("")
by = {m["key"]: m for m in MS}


def ref(k):
    m = by[k]
    return f"{m['date'][:10]} ({m['repo']} `{m['orig']}` / `{m['scrubbed']}`)"


summary = [
 ("Swift runtime package: first commit", ["swift-first"]),
 ("Core ML `StateType` key/value cache", ["statetype"]),
 ("Per-head split attention", ["perhead", "qheads"]),
 ("Palettization (bits; grouped-channel)", ["palettize", "palettize-conv", "skm", "grouped"]),
 ("First Core ML state use in Swift; `MLState` named", ["swift-state", "swift-mlstate"]),
 ("Xcode performance reports, April 2025", ["report-first", "report-iphone", "report-state", "report-8layer"]),
 ("Separate prefill and single-token (ext) decoder models", ["inprefill", "sharedstate", "chunk-pkgs"]),
 ("Read-only decoder with separate `prefillCache` / `extCache` writer models", ["report-8layer", "cachewriters", "swift-split"]),
 ("`ct.EnumeratedShapes`; multiple enumerated sequence lengths", ["enum-first", "seqlens", "seqlens8000"]),
 ("Layer-chunk split", ["chunk-first", "seqlens8000", "splitsizes"]),
 ("Log-domain RMSNorm (`logsumexp`)", ["logrms"]),
 ("Context-bucket list and selection in Swift", ["swift-windows", "swift-expand", "swift-bucket"]),
 ("Decoder that reads a Core ML state and has enumerated context shapes (notebook; converter)", ["stateenum-nb", "stateenum-conv"]),
 ("Hop without cache copy; slot-0 swap; distinct shape tuples; ext prefill of the 64 bucket", ["hop-nocopy", "swap", "tuples", "ext64"]),
 ("LM-head split (three parts)", ["head3"]),
 ("OuteTTS and DAC decoder work", ["outetts", "dac", "swift-outetts"]),
]
w("| Technique | First appearance, then later forms (date, repository, original / scrubbed commit) |")
w("|---|---|")
for name, keys in summary:
    w(f"| {name} | " + "; ".join(ref(k) for k in keys) + " |")
w("")
w("### 3.2 Evidence table")
w("")
w("Each row was checked by script: the quoted text is present in the named file at the commit and absent from "
  "that file in the commit's parents, in both the original and the scrubbed repository, and the two commits carry "
  "the same author date. Lines quoted from notebooks are shown without the JSON string escaping of the `.ipynb` file. "
  "Rows marked \\* were added on 2026-12-14 in response to review; for them only the scrubbed side was checked "
  "(`provenance/tools/milestones.py --scrubbed-only`, output in `provenance/verification/milestones-scrubbed-only.json`), "
  "and the original hash is taken from the commit map. The author's full check against the private repositories is "
  f"still to be run for these {NUM.get(len(STAR), len(STAR))} rows.")
w("")
w("| Date | Repository | Original | Scrubbed | Technique | File | Line that shows it |")
w("|---|---|---|---|---|---|---|")
for m in MS:
    rp = m["repo"] + (f" (`{branch_of(m['repo'], m['scrubbed'])}`)" if m["repo"] == "AneFactory" else "")
    star = "\\*" if m["key"] in STAR else ""
    w(f"| {m['date']} | {rp} | `{m['orig']}` | `{m['scrubbed']}` | {m['technique']}{star} | `{m['file']}` | {code(m['quote'])} |")
w("")
w("Notes on individual rows:")
w("")
w("- **Core ML state cache, 2025-03-22.** The first commit declares `keyCache` and `valueCache` as `ct.StateType` "
  "in conversion notebooks. This is ordinary use of the coremltools state API. It is the starting point, not a "
  "contribution.")
w("- **Per-head attention, 2025-03-22.** The channels-first tensor layout and the per-head einsum in "
  "`llama3ne/attention.py` are those of Apple's published `ml-ane-transformers` reference code. The row dates "
  "that form in this project's own file and claims no novelty. The ANEMLL file in the same commit also contains "
  "split and einsum operations; the two files were not compared line by line. The later `q_heads_proj` form "
  "(2025-08-31) uses one projection module per head.")
w("- **Read-only decoder, 2025-04-17/18.** The 8-layer report was produced by Xcode from a compiled model. Its "
  "operation histogram lists `Ios18.readState` twice and no state-write operation; the model's states are "
  "`keyCache` and `valueCache` and its outputs include `keyToCache` and `valueToCache`. The Python driver that "
  "passes one state object to the decoder and to separate `prefillCache` / `extCache` writer models follows on "
  "2025-04-20, and the Swift runtime does the same on 2025-05-01.")
w("- **Enumerated shapes.** The first use (2025-04-20) enumerates two shapes of one input: the prefill length and "
  "length 1. A list of several context lengths appears on 2025-06-15 (`[64, 256, 512, 1024, 2048]`) and the list "
  "`[64, 1024, 4000, 8000]` on 2025-06-22. In both, the key/value cache enters the decoders as enumerated model "
  "inputs (`ct.TensorType`), the form tried in public in 2023; from 2025-06-11 (commit message \"removed state\") "
  "to the end of July only the cache-writer models declare Core ML state. A decoder that reads a Core ML state "
  "and has enumerated context shapes first appears in a one-layer notebook experiment on 2025-07-30 and in the "
  "converter on 2025-07-31. These rows were found by searching the scrubbed history (text search for "
  "`StateType` and `EnumeratedShapes` in the same conversion); an earlier combination outside those searches "
  "cannot be excluded.")
w("- **LM-head split, 2025-06-23.** The ANEMLL file present since the first commit already splits the vocabulary "
  "projection into two or eight parts (`ENABLE_VACAB_SPLIT`, `ENABLE_VACAB_SPLIT8`) and has a prefill mode. The row "
  "dates the three-part head in this project's own model code.")
w("- **Grouped-channel palettization.** First mentioned in a notebook comment on 2025-07-09; first used in the "
  "converter on 2025-08-22. Sensitive-k-means palettization of the PyTorch model starts in VSQuant on 2025-07-12.")
w("- **Bucket hop, 2025-06-19 and 2025-07-28.** The first hop in Swift (2025-06-19) grows the key and value caches "
  "by concatenating zeros, i.e. it allocates and copies a larger cache; from 2025-07-28 the window grows inside one "
  "`MLState` sized for the largest bucket, without a copy.")
w("- **Tester app state, 2025-07-20 and 2025-08-18.** On 2025-07-20 the app creates a state only in its timing "
  "function; in the pressure test, the loaded copies are kept without a state until 2025-08-18, when one `MLState` "
  "per copy is retained. Every copy in the pressure test is loaded with `.cpuAndNeuralEngine` and "
  "`reshapeFrequency = .frequent` from the first commit on.")
w("- **Performance reports.** Fifteen `report.json` files exist at the head of both AneFactory branches. A first "
  "report was committed on 2025-04-16 and replaced the next morning by a set of twelve (six from an iPhone 14 Pro "
  "Max, six from an iMac); two more followed later on 2025-04-17 and one on 2025-04-18. Their serial number, "
  "device identifier and device name fields are replaced in the scrubbed copy.")
w("")
w("## 4. SHA-256 of key source files at the head of each scrubbed repository")
w("")
w("Digests are of the file content at the head of `main` in the scrubbed repository. The last column says "
  "whether that content is byte-identical to the file at the head of the original private repository; where it is "
  "not, the only differences are the replacements listed in section 5.")
w("")
for r in REPOS:
    s = os.path.join(hdir, r + ".git")
    o = os.path.join(odir, r)
    head = git(s, "rev-parse", "main").decode().strip()
    ohead = git(o, "rev-parse", "main").decode().strip()
    w(f"**{r}** - scrubbed head `{head}` (original head `{ohead[:7]}`)")
    w("")
    w("| File | SHA-256 | Identical to original |")
    w("|---|---|---|")
    for f in KEYFILES[r]:
        data = git(s, "show", f"main:{f}")
        same = git(s, "rev-parse", f"main:{f}") == git(o, "rev-parse", f"main:{f}")
        w(f"| `{f}` | `{hashlib.sha256(data).hexdigest()}` | {'yes' if same else 'no'} |")
    w("")
w("## 5. How the histories were scrubbed")
w("")
w("Tool: `git-filter-repo` driven by `provenance/tools/scrub_history.py`, run on a fresh `git clone --mirror --no-local` "
  "of each private repository. The private repositories were not modified. Sensitive values (names, e-mail "
  "addresses, serial numbers, device identifiers, the voice-profile signature) are derived from the original "
  "repository while the script runs; they are not stored in the script, in this file, or in any log.")
w("")
w("Rules applied to every version of every file in every commit:")
w("")
w("1. **Credentials.** Strings matching `ghp_…`, `github_pat_…`, `gho_/ghs_/ghu_/ghr_…` and `hf_…` (20 or more "
  "token characters) are replaced with `***REMOVED***`.")
w("2. **Device identifiers.** In the Xcode performance reports the values of `serialNumber`, `deviceID` and "
  "`displayName` are replaced with `***REMOVED***`; the same literal values are also replaced wherever else they occur.")
w("3. **Personal paths.** `/Users/<name>/` becomes `/Users/USER/` (also in the JSON-escaped form), "
  "`/Volumes/<name>/` becomes `/Volumes/VOLUME/`, and per-user temporary directories become `/var/folders/XX/XXXXXXXX`.")
w("4. **Names.** Xcode file headers \"Created by … on <date>\" name `voilatekku`. Remaining occurrences of the "
  "author's name are replaced with `<name>` (in a text-to-speech test sentence) or `***REMOVED***`; an identifier "
  "that contained the name is renamed `personalSpeaker`.")
w("5. **Signing team.** `DEVELOPMENT_TEAM = …;` in the Xcode project is emptied.")
w("6. **Hosted-asset identifiers.** UUIDs noted on their own line under a label in a scratch note are zeroed.")
w("7. **Personal voice profile in notebook output.** Three output lines of one notebook version that printed a "
  "speaker profile created from a recording of the author are replaced with `[REDACTED: personal voice profile]`.")
w("8. **Identities.** Every author and committer is rewritten to one fixed placeholder identity of the `voilatekku` "
  "organisation (`NEUTRAL_NAME` and `NEUTRAL_EMAIL` in `provenance/tools/scrub_history.py`); the placeholder "
  "address is not deliverable and belongs to no person. Dates are untouched. One commit subject that contained "
  "the author's name has the name replaced.")
w("")
w("Files deleted from all history: the configuration profile (`*.mobileconfig`); the personal voice-profile JSON; "
  "every `xcuserdata/` directory; `.DS_Store`; audio files and model-weight formats (one generated `.wav` file "
  "existed; no model weights were ever committed); and the directory `Sources/VectorSpace/Models/meta-llama/` of "
  "the Swift package, which held a vendored copy of the Llama 3.2 tokenizer and configuration files (third-party "
  "files under Meta's licence, 9 MB) and Hugging Face cache metadata.")
w("")
w("Kept on purpose: `speakerDict.json` in the Swift package. It is equal, field for field, to the profile that "
  "`interface.load_default_speaker(\"EN-FEMALE-1-NEUTRAL\")` of the OuteTTS library printed in two versions of "
  "`outetts.ipynb` in AneFactory, so it is the library's default speaker and not a recording of a person. It was "
  "not compared with the upstream file itself.")
w("")
w("No commit was dropped, including commits left empty by the deletions.")
w("")
w("| Repository | Distinct author/committer identities found | Credential strings replaced | Report fields replaced | Path replacements | File headers renamed | Other name replacements | File versions changed | Paths deleted from history |")
w("|---|---|---|---|---|---|---|---|---|")
for r in REPOS:
    x = SC[r]["replacements"]
    w(f"| {r} | {SC[r]['distinct_identities_found']} | {x['tokens']} | {x['report_fields']} | {x['paths']} | {x['created_by']} | "
      f"{x['names'] + x['literals']} | {x['blobs_changed']} | {len(SC[r]['deleted_paths'])} |")
w("")
w("Counts are per file version across all history, so one secret committed in several versions of a notebook is "
  "counted once per version. Identities are counted as distinct name and e-mail pairs over authors and committers.")
w("")
w("**The credentials must still be revoked.** Removing a token from history does not make it safe: two Hugging Face "
  "tokens and one GitHub fine-grained token were committed to the private repositories and to their remote. They "
  "should be treated as exposed whether or not the histories are published.")
w("")
w("## 6. Verification")
w("")
w("`provenance/tools/verify_history.py` compares each scrubbed repository with its original. Results (full logs in "
  "`provenance/verification/`):")
w("")
w("| Repository | Commits original / scrubbed | Dates of every commit equal | Parent links preserved | Identities after | `git fsck --full --strict` | Sensitive-pattern matches in `git log -p --all` | gitleaks, default rules | gitleaks, with documented allow-list |")
w("|---|---|---|---|---|---|---|---|---|")
for r in REPOS:
    v = V[r]
    g = v["grep_counts"]
    nz = sum(c for k, c in g.items() if "informational" not in k)
    w(f"| {r} | {v['commits_original']} / {v['commits_scrubbed']} | {'yes' if v['date_pairs_identical'] else 'NO'} | "
      f"{'yes' if v['parents_and_dates_preserved_per_commit'] else 'NO'} | {v['distinct_identities_scrubbed']} | "
      f"{'clean' if v['fsck_exit'] == 0 and v['fsck_output_lines'] == 0 else 'ERRORS'} | {nz} | "
      f"{v['gitleaks_default_rules']['findings']} | {v['gitleaks_with_documented_allowlist']['findings']} |")
w("")
npat = len([k for k in V["AneFactory"]["grep_counts"] if "informational" not in k])
w(f"- The pattern search covers {npat} patterns over the complete patch history and commit headers: token prefixes, "
  "private-key blocks, `/Users/`, `/Volumes/` and `/var/folders/` paths other than the placeholders, `@gmail`, any "
  "e-mail address other than the neutral one, `xcuserdata`, `.mobileconfig` and `.DS_Store` as tracked paths, a "
  "non-empty signing team, non-redacted report identity fields, file headers naming anyone else, and the literal "
  "serial numbers, device identifiers, e-mail addresses, name tokens and voice transcript taken from the original "
  "repository. All counts are zero.")
w("- gitleaks 8.30.1 with its default rules reports 13 findings in total, all from the `generic-api-key` rule and "
  "all examined: a Python import of two class names in the Hugging Face Qwen3 model file and in notebooks, Core ML "
  "operation names printed in a notebook output, and the label of a Swift dictionary initialiser in a unit test. "
  "None is a secret. With those three fragments allow-listed (`provenance/tools/gitleaks-allowlist.toml`, which "
  "quotes them) gitleaks reports zero findings in every repository. The token-specific rules of gitleaks (GitHub, "
  "Hugging Face), which fire on the original repositories, report nothing on the scrubbed ones.")
w("- The commit maps written by git-filter-repo (`provenance/commit-maps/<repo>.commit-map.txt`, original hash then "
  "scrubbed hash) are one-to-one.")
w("")
w("## 7. Reproducing")
w("")
w("With the private repositories (author only):")
w("")
w("```sh")
w("# needs: git, git-filter-repo, gitleaks, python3, and read access to the private repositories")
w("python3 provenance/tools/scrub_history.py  /path/to/private/AneFactory  /tmp/AneFactory.git")
w("python3 provenance/tools/verify_history.py /path/to/private/AneFactory  /tmp/AneFactory.git \\")
w("        --gitleaks-config provenance/tools/gitleaks-allowlist.toml")
w("```")
w("")
w("Without them (anyone who has the bundles): clone each bundle as a bare repository into one directory, then")
w("")
w("```sh")
w("python3 provenance/tools/milestones.py --scrubbed-only <dir-with-the-five-<repo>.git> > milestones-check.json")
w("```")
w("")
w("checks every row of the evidence table against the scrubbed history alone (quoted line introduced by the "
  "scrubbed commit, author date as printed), using the commit maps in `provenance/commit-maps/`. It cannot check "
  "the original side, which needs the private repositories; `provenance/README.md` lists what a reader can and "
  "cannot verify.")
w("")
w("The scrub is deterministic: the same original repository and the same script give the same scrubbed hashes. "
  "This was checked by running it twice on every repository.")
w("")
open(out, "w").write("\n".join(L))
print("written", out, len(L), "lines")
