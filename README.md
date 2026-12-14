# vectorspace-ane

Research code from a 2025 project ("VectorSpace") that targeted the Apple Neural Engine (ANE) with
decoder-only transformer language models through the public Core ML APIs of iOS 18 / macOS 15 (Core ML
was asked for the CPU and Neural Engine compute units; no placement record exists for the final 2025
models), together with the
records needed to judge it: an evidence ledger of what was measured in 2025, a dated provenance record of
the development histories, and the results of a functional re-test made in December 2026.

> **Status.** This is 2025 research code, published as a record and a reference design. It was tested
> functionally in December 2026 (macOS 26.5.2, Apple M5) on a tiny randomly initialised model: does it
> convert, does it run, does the output match a reference. It was not re-measured, it has not been run
> on a trained model since 2025, and it is not a production runtime. On iOS 27 and later, Apple's Core AI
> framework provides an official path for running such models on the Neural Engine and supersedes this
> code there. The Core ML path documented here remains relevant for iOS 18 to 26 and as a worked example
> of the Neural Engine's constraints. Read [Known defects](#known-defects-and-release-defaults) before
> using any part of it.

## What the design does

The converter turns a Hugging Face checkpoint (Qwen3 architecture; Gemma 3 experimentally) into a set of
Core ML models that the Swift runtime drives with the Neural Engine requested:

- **several context lengths ("buckets") in one model**, through `ct.EnumeratedShapes`; the runtime picks
  the smallest bucket that fits and moves to the next one when it fills, without recomputing anything;
- **separate prefill and "ext" models** for each chunk of layers: the prefill models process prompts of
  64 tokens or more, the ext models single-token steps and shorter prompts;
- **a key/value cache held as Core ML state that the decoders only read**; small separate cache-writer
  models (`prefillCache`, `extCache`) share the same state object and write the new entries;
- RMSNorm evaluated in the log domain (fp16-safe), a three-way split LM head, and look-up-table
  palettization of the weights.

The work started from a copy of ANEMLL's converter and from Apple's published Neural Engine transformer
conventions (`ml-ane-transformers`); several of the basic techniques above also exist there.
[PROVENANCE.md](PROVENANCE.md) says which, and dates the forms written in this project.

## Repository map

| Path | What it is | Start with |
|---|---|---|
| [`converter/`](converter/) | `anefactory`, the PyTorch to Core ML conversion pipeline (Python), its tests, the author's notebooks and the July 2025 snapshot | [README](converter/README.md), [TESTED_VERSIONS](converter/TESTED_VERSIONS.md), [CHANGES](converter/CHANGES.md) |
| [`runtime/`](runtime/) | `VectorSpace`, the Swift package that loads the models and generates text (manifest: [`Package.swift`](Package.swift) at the root) | [README](runtime/README.md), [CHANGES](runtime/CHANGES.md) |
| [`quantization/`](quantization/) | Torch-side palettization experiments (sensitive k-means) and the two library patches they need | [README](quantization/README.md) |
| [`tools/model-tester/`](tools/model-tester/) | SwiftUI app used on device to time single models and to count how many load side by side | [README](tools/model-tester/README.md) |
| [`data/`](data/) | Evidence ledger: every number recorded in 2025, with its source line, strength and caveats | [README](data/README.md), [LEDGER](data/LEDGER.md), `claims.json` |
| [`provenance/`](provenance/) | Tools, logs and commit maps behind the dated development record; the histories themselves are distributed as git bundles | [README](provenance/README.md), [BUNDLES](provenance/BUNDLES.md) |
| [`PROVENANCE.md`](PROVENANCE.md) | Where the code comes from and when each technique first appears in git | |
| [`paper/`](paper/) | Sources of the [Zenodo preprint](https://doi.org/10.5281/zenodo.25184046) | [README](paper/README.md) |

Each component's `CHANGES.md` lists every difference from the author's private 2025 sources, with the
reason; each `THIRD_PARTY.md` lists code taken or derived from other projects (summary in [NOTICE](NOTICE)).

## Quick start

Requirements: a Mac with Apple silicon and macOS 15 or newer (Core ML state needs iOS 18 / macOS 15),
Xcode with Swift 6.0 or newer, and Python 3.11. Nothing below downloads model weights. The `Makefile`
runs the CI test jobs (`make secrets-scan citation-check` runs the CI hygiene job) and keeps all build
products in a git-ignored directory; it uses [uv](https://docs.astral.sh/uv/) for the virtual
environments when it is installed, and `python3.11 -m venv` otherwise:

```sh
make test                  # converter fast tests, swift build + test, quantization tests, ledger check
make help                  # all targets; BUILD_DIR=<dir> puts virtual environments and builds elsewhere
```

Or component by component, each block starting from the repository root:

```sh
# converter (Python 3.11)
cd converter
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
# with uv instead: uv venv --python 3.11 .venv && source .venv/bin/activate
#                  uv pip install -r requirements.txt && uv pip install -e .
pytest -m "not slow"       # PyTorch / numpy only, about a minute
pytest                     # also converts and runs Core ML models on a tiny random Qwen3 (several minutes)
# A single failing Core ML comparison that passes when the session is rerun is the known sporadic defect
# described in converter/TESTED_VERSIONS.md ("Reliability of the test session"): report it, do not treat
# it as a regression.
deactivate && cd ..

# runtime (repository root; the manifest is Package.swift)
swift build
swift test                 # pure-logic suites; suites that need a converted model are skipped

# quantization (its own environment: the tests need two patched library files)
cd quantization
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
python scripts/apply_patches.py apply
python -m pytest tests -m "not slow"
deactivate && cd ..

# evidence ledger (standard library only; rebuilding it is described in data/README.md)
python3 data/scripts/validate_ledger.py

# paper (tectonic) and its figures
cd paper && make check && make figures && cd ..
```

Converting a real checkpoint and running it from Swift are described in
[converter/README.md](converter/README.md#quick-start) and [runtime/README.md](runtime/README.md#usage).

## Known defects and release defaults

The December 2026 audit found defects in the 2025 code. The release fixes some, changes defaults for
others, and keeps a switch that restores the 2025 behaviour exactly. Details and evidence are in the
component READMEs and `CHANGES.md` files.

| Item | 2025 code | This release |
|---|---|---|
| Prefill attention mask | The author's generator is not an exact permutation of the causal mask (prompt tokens 1 to N-2 cannot attend token 0, token 0 attends later tokens, a one-token prompt gives NaN). **The 2025 Core ML accuracy numbers were, by inference from the code history, produced with it.** | Default `maskVariant="permuted"` (exact). The original is `--mask-variant original`. |
| Per-token cache writer | `slice_update` with a runtime start index on a Core ML state. On macOS 26.5.2 it writes every token to slot 0; whether this happened on iOS 18 / macOS 15, where the 2025 runs were made, is not known. | Default `extCacheVariant="auto"`: a probe at conversion uses the author's writer when it works on that machine, otherwise a `where`-based writer. |
| Exact 2025 graph | | `--reproduce-2025` (or `reproduce2025=True`) restores the original mask, the `slice_update` writer and float16, and prints a warning naming the defects. |
| Swift sampler | Three sampling paths with top-p / min-p picked uniformly among the tokens that survived filtering instead of in proportion to probability. | Fixed ([runtime/CHANGES.md](runtime/CHANGES.md)). |
| Quantization calibration | Non-causal forward pass and labels shifted twice; the evaluated perplexity conversations are the first rows of the calibration split (how many samples calibrated the evaluated checkpoints is not recorded). | Reproduced by default with a notice; `--corrected-calibration` fixes the first two. The overlap is a property of the recorded results and cannot be fixed after the fact. |
| coremltools hand-edit | Required by the July 2025 readme. | Not needed by the final design (checked on every conversion); kept as an in-memory patch for the legacy converter. |

Other limitations found in the audit: sporadic, non-reproducible wrong Core ML results in three of the
seven complete test sessions, cause not found ([converter/TESTED_VERSIONS.md](converter/TESTED_VERSIONS.md));
speculative decoding never worked; the Gemma 3 path is not equivalent to the reference with its default
local/global layer pattern; the OuteTTS text-to-speech path was not run end to end.

With the corrected mask and the `where` writer, the Core ML logits match the float32 Hugging Face
reference model to within 0.18 (logits spanning about ±6) on the tiny test model, contexts up to 256,
across buckets and bucket hops, on CPU and with the Neural Engine requested. The numbers, the test model and the environment are in
[converter/TESTED_VERSIONS.md](converter/TESTED_VERSIONS.md). This shows that the design computes the
right function; it says nothing about speed or about quality on a trained model.

## What was measured in 2025, and what was not

No measurement of any kind was made for this release. Everything the project measured is in
[`data/`](data/): 636 recorded values, each traced to the line where the author wrote it down, and 71
claims graded `quotable`, `quotable-with-caveat` or `do-not-quote`. The records are development notes:
single runs typed by hand, without repetitions or variance, apart from 15 Xcode performance reports.

Two examples, with the caveats the ledger attaches to them:

- Three records put Qwen3-0.6B on the Mac at roughly 120 to 127 tokens/s with a short context (127.2 t/s
  in a screenshot, 120 in a note, 127 at context 127 in a table) (`e2e-mac-06b-three-records-agree`).
  Caveats: three single runs made months apart with different builds; the table's device is not stated;
  the bit width of the model is not recorded; the Mac is identified as an M3 iMac only by a screenshot.
- In the same setting the recorded MLX rate is 55.0 t/s (screenshot) and 60.3 (note), against 127.2 and
  120 for VectorSpace (`e2e-mac-06b-vs-vs-mlx`). Caveats: the MLX figures come from a different timing
  code path, neither model's bit width is recorded, one short prompt, one run, screenshots from different
  sessions; the two numbers should be read side by side, not as a measured speed-up.

What does not exist: no end-to-end tokens/s or time-to-first-token of the VectorSpace runtime on any
iPhone (`absent-iphone-ane-end-to-end`), no energy measurement (`absent-energy`), no repetitions outside
the Xcode reports (`absent-repetitions`), no task-accuracy score (`absent-accuracy-benchmark`). The two
4B records on the Mac contradict each other, so neither is reported. The paired perplexity run is on
conversations from the calibration dataset, not on held-out data.

## Provenance

[PROVENANCE.md](PROVENANCE.md) dates each technique to its first commit in the five private development
repositories (2025-02-24 to 2025-12-28) and explains how scrubbed copies of the full histories were made
and verified. Two points matter for anyone citing it:

- **Starting point.** The first commit of the conversion workspace contains a copy of ANEMLL's Llama
  converter (MIT) and runs ANEMLL's conversion script.
- **Private timestamps establish independent development, not public priority.** Git dates are set by
  the author's computer. The repositories were private; a draft announcement and a TestFlight beta link
  exist in the history (June 2025), but whether either was ever public is not recorded, so this release
  treats the 2025 work as unpublished.

The scrubbed histories are prepared as git bundles for an archival deposit ([provenance/](provenance/));
they have not been deposited yet, so the milestone rows cannot yet be checked by others.

## How to cite

Citation metadata are in [CITATION.cff](CITATION.cff) (GitHub shows a "Cite this repository" button). To cite the
design, provenance or 2025 measurements, use the preprint below.

> Ziqian Wang. *Context Buckets for LLM Decoding on the Apple Neural Engine through Public Core ML
> APIs: An Experience Report and a Functional Audit.* Zenodo, 14 December 2026. [doi:10.5281/zenodo.25184046](https://doi.org/10.5281/zenodo.25184046).

Release location: <https://github.com/voilatekku/vectorspace-ane>.

## Licence

Apache License 2.0 ([LICENSE](LICENSE)); copyright 2025-2026 VoilaTech K.K. ([NOTICE](NOTICE)). Files
copied or derived from other projects keep their own licences (coremltools BSD-3-Clause, Hugging Face
transformers Apache-2.0, OuteTTS Apache-2.0, Descript Audio Codec MIT); they are listed in the
`THIRD_PARTY.md` file of each directory. No model weights, tokenizers of real models, datasets or voice
profiles are included; models you convert are subject to their own licences.

Contributions: see [CONTRIBUTING.md](CONTRIBUTING.md). Contact: ziqian.wang@voilatech.co.jp.
