# Tested versions and results

Everything in this file was produced by running `pytest` in `converter/`. These are functional checks (does
it convert, does it run, does the output match a reference). No timing, throughput, memory or energy was
measured.

Two runs are recorded:

* **Run of 2026-12-14 (current code, release defaults)**: 160 tests, 156 pass, 4 are expected failures
  that document platform problems. See "Run of 2026-12-14" below for what changed and what was checked.
  Two later review sessions of the same suite on the same machine each had one wrong Core ML result
  ("Reliability of the test session", sessions C and D). A further canary added afterwards
  (`tests/test_state_write_probe.py`, two cases) was run on its own; see section 4.
* **Run of December 2026 before the default change** (sessions 1-7 in "Reliability of the test session"):
  140 tests, 136 pass, 4 expected failures, with the author's mask and cache writer as defaults and the
  exact configuration selected explicitly.

Every number in sections 1-5 was produced again by the 2026-12-14 run. Of the 100 records of the last
clean session of the earlier run, 99 are identical; the 100th is a compute-plan count that changed with
the exported cache writer (see below). **Read "Reliability of the test session" before relying on a
single run**: several sessions on the same machine did not complete cleanly, for reasons that were not
found.

## Environment of the test run (December 2026)

| Component | Version |
| --- | --- |
| Hardware | Apple M5 (arm64) |
| macOS | 26.5.2 (25F84) |
| Xcode (for `xcrun coremlcompiler`) | 26.6 (17F113) |
| Python | CPython 3.11.18 (virtual environment made with uv 0.13.14) |
| coremltools | 8.3.0 |
| torch | 2.7.1 |
| transformers | 4.53.2 |
| numpy | 2.2.6 |
| safetensors | 0.5.3 |
| scikit-learn | 1.5.1 |
| accelerate | 1.8.1 |
| tokenizers / huggingface-hub | 0.21.4 / 0.36.2 |
| pytest | 9.2.0 |

`requirements.txt` pins the direct dependencies to exactly these versions (tokenizers and huggingface-hub
come in as dependencies of transformers). Transitive dependencies are not pinned there; the complete
package list of the environment of the 2026-12-14 sessions (40 packages besides `anefactory`, for example
protobuf 7.37.0, scipy 1.17.1, sympy 1.14.0) is in `requirements.lock`. Installing from that file and running
`pytest -m "not slow"` was checked in a review run (2026-12-14); the slow suite was not run from it.

## The author's toolchain (last recorded)

| Source | Versions |
| --- | --- |
| `legacy/vscoreml-2025-07/requirements.txt` (2025-07-05) | coremltools 8.3.0, torch 2.7.1, transformers 4.53.1, numpy 2.3.1, safetensors 0.5.3, Python 3.11 |
| Notebook outputs, July to November 2025 | coremltools 8.3.0, torch 2.7.1 |
| `experiments/notebooks/condSeq.ipynb` (last conversion, committed 2026-08-29) | coremltools warning names torch 2.9.1; other versions not recorded |
| Target OS | iOS 18 / macOS 15 (`minimum_deployment_target=ct.target.iOS18`); the OS versions the author ran on are not recorded in the converter sources |

Differences from the author's environment that matter:

* **numpy 2.3.1 does not work here** with coremltools 8.3.0 for the final ext decoder
  (`ValueError: dtype attribute is not a valid dtype instance` in the torch frontend's slice handling).
  The July pin predates the code that triggers it; which numpy the author used later is not recorded.
  numpy 2.2.6 works.
* **macOS 26.5.2 instead of macOS 15 / iOS 18.** Three behaviours below (cache writer, CPU-only prefill,
  single bucket) are properties of this OS build with these models; whether they exist on the author's OS
  versions could not be tested. The author's recorded on-device runs (`../data/`) used this cache writer,
  which suggests that it worked on the OS versions of that time; this could not be verified.
* torch 2.9.1 (the author's last run) was not tested.

## Run of 2026-12-14 (release defaults)

What changed in the code (CHANGES.md A19-A24): default `maskVariant="permuted"`, default
`extCacheVariant="auto"`, the new `reproduce2025` / `--reproduce-2025`, tokenizer files copied into the
output, more fields in `anefactory_meta.json`. What changed in the tests:

* The main artifact set is now converted with `Converter(...)` **without any variant argument**; the
  whole-pipeline comparison with Hugging Face (section 1), the separate-head, palettized and compiled
  variants (section 2), the shape checks, the CPU-only canary and the compute plan use it. It passes
  against Hugging Face without opting in.
* The author's configuration (section 3) is converted with `reproduce2025=True`; its mask deviation and
  the `slice_update` decode failure are pinned exactly as before (the decode test is an xfail where the
  probe shows the defect).
* New: `tests/test_defaults.py` (16 tests, no Core ML: release defaults, `reproduce2025` choices, warning
  and rejected conflicts, the `auto` decision with a stubbed probe that works / writes to slot 0 / cannot
  run, `slice_update` only if it works under both probe units, every variant selectable, tokenizer files
  copied or warned about); in `test_end_to_end.py` the `auto` choice against the real probe, the
  explicit variants and the `reproduce2025` set (metadata and exported graph: the `where` writer contains a
  `select` operation, `slice_update` does not), and the copied tokenizer files (byte-identical, loadable
  with `transformers.AutoTokenizer`); in `test_cli.py` `--print-meta` with the defaults and with
  `--reproduce-2025`, the printed warning, a rejected conflicting flag, and the printed `auto` choice.
  The tiny test checkpoint now carries a synthetic word-level tokenizer (not the tokenizer of any real
  model) so that the copying is exercised.

**`auto` on the test machine** (macOS 26.5.2, Apple M5): the probe of the author's `slice_update` writer
read back `[8, 0, 0, 0, 0, 0, 0, 0]` instead of `[1, 0, 3, 0, 0, 6, 0, 8]` under CPU_AND_NE and under
CPU_ONLY, so `where` was exported; the probe of `where` read back the expected values under both. The
choice and the four probe results are in `anefactory_meta.json` and were printed. Where the author's
writer works, `auto` exports it instead; that branch was exercised only with the stubbed probe, since no
such machine was available.

**Differences from the earlier run**: none in the records both runs make (section 1-5 numbers, canaries,
compute-plan counts; compared record by record with the last clean session of the earlier run), except
`extCache0` in the compute plan, which now has 13 operations, all preferring the CPU (12 with
`slice_update`), because the default set exports the `where` writer. New
records: the `auto` choice. No stream needed the one-time repeat (`SPORADIC_COREML_MISMATCH`) in the
sessions listed below.

Sessions of this run (same machine and environment as in the table above):

| # | Outcome | Notes |
| --- | --- | --- |
| A | 156 passed, 4 expected failures, 480 s | load average 4.5 at the start, up to about 12 during the run (other jobs on the machine); a few comment-only edits to two test files were saved while it ran (the collected tests were unchanged) |
| B | 156 passed, 4 expected failures, 529 s | final code; load average 6.5 at the start, 4.3 at the end; all 101 recorded values identical to session A |

`tests/results/audit_summary.csv` is generated by `tests/results/make_audit_summary.py` from the JSON
table that `ANEFACTORY_TEST_RESULTS=<file>` makes a session write (session B of the 2026-12-14 run; one row
per audit case: variant, compute unit, prompt tokens, steps, buckets, max abs logit error, forced / free
token agreement, and the reference compared with). The values of the paper's audit table (`tab:audit`, Section 8) can be
checked against it. A review session (D below) regenerated it identically except for its one sporadic row.

## Test model

Random weights, nothing downloaded: Qwen3 architecture, vocabulary 331, hidden 64, MLP 128, 4 layers,
4 attention heads, 2 key/value heads, head_dim 32, tied embeddings, `initializer_range=0.2` (so that
logits spread over about +-6), seed 0. Converted with `seqLens=[64, 128, 256]`, `splitLayerSizes=[2, 2]`,
`integrateHead=True`, no compression unless stated. Reference: `transformers.Qwen3ForCausalLM` in float32
on the full unpadded sequence. "Forced" = the reference's greedy tokens are fed (teacher forcing) and the
logits of every step are compared; "free" = the Core ML pipeline feeds back its own greedy tokens.
"CPU" = decode models under CPU_ONLY (prefill decoders under CPU_AND_NE, see limitation 2);
"NE" = CPU_AND_NE requested for decoders, caches and head, as the Swift runtime does. A request is not
proof of where a layer ran; see "Compute plan" below.

## 1. Whole pipeline vs Hugging Face, release defaults (exact mask + working cache writer)

Converted with the release defaults: `maskVariant="permuted"`, `extCacheVariant="auto"`, which exported
`where` on this machine (in the earlier run the same graphs were selected explicitly). Maximum absolute
logit error over all steps and the whole vocabulary; greedy-token agreement.

| Prompt tokens | Steps | Buckets used | CPU: max err | CPU: forced / free | NE: max err | NE: forced / free | Smallest reference top-1/top-2 margin |
| ---: | ---: | --- | ---: | --- | ---: | --- | ---: |
| 5 | 8 | 64 | 0.0516 | 8/8, 8/8 | 0.0970 | 7/8, 3/8 | 0.0017 |
| 40 | 8 | 64 | 0.0671 | 8/8, 8/8 | 0.0695 | 8/8, 8/8 | 0.3095 |
| 70 | 8 | 128 | 0.0625 | 8/8, 8/8 | 0.0807 | 8/8, 8/8 | 0.0316 |
| 150 | 8 | 256 | 0.1755 | 8/8, 8/8 | 0.1755 | 8/8, 8/8 | 0.0336 |
| 60 | 10 | 64 -> 128 (hop) | 0.0670 | 10/10, 10/10 | 0.0985 | 10/10, 10/10 | 0.0789 |
| 124 | 10 | 128 -> 256 (hop) | 0.0677 | 10/10, 10/10 | 0.0869 | 10/10, 10/10 | 0.1645 |

Totals: forced 52/52 (CPU), 51/52 (NE). The single NE difference is in the 5-token case, at a step where
the reference's two best logits differ by 0.0017, far below the fp16 error; the free run then continues
from a different token, which is why its count is 3/8. Reference logits span about -6.3 to +6.1. Test
tolerance: 0.3.

Float32 PyTorch emulation of the same protocol (`TorchBackend`) vs Hugging Face, same six cases:
0.0059, 0.0100, 0.0237, 0.0661, 0.0156, 0.0294; all tokens agree. So part of the 0.18 at 150 tokens is
already present in the float32 emulation, where the only half-precision quantity is the RoPE frequency table
(`inv_freq`, rounded to fp16 in the module itself); the error grows with position, which is consistent with
that rounding, but the cause was not isolated further. The rest is fp16 arithmetic in Core ML.

## 2. Variants (NE requested, release defaults: exact mask + working cache writer)

| Configuration | Case | Max abs logit err | Forced tokens |
| --- | --- | ---: | --- |
| Separate `head` model, one chunk of 4 layers | 40 tokens, bucket 64 | 0.0707 | 8/8 |
| | 70 tokens, bucket 128 | 0.0817 | 8/8 |
| | 60 tokens, hop 64 -> 128 | 0.0975 | 10/10 |
| 8-bit palettization after conversion (Route A) | 40 tokens, bucket 64 | 0.2769 | 8/8 |
| | 60 tokens, hop 64 -> 128 | 0.2937 | 10/10 |
| Compiled `.mlmodelc` (11 models, `xcrun coremlcompiler`) | 60 tokens, hop 64 -> 128 | 0.0985 | 10/10 |
| Command line, `--seq-lens 64 128`, one chunk, `--palettize 8 --compile` | 60 tokens, hop | 0.2937 | 8/8 |
| | 100 tokens, bucket 128 (fixed-shape prefill model) | 0.1971 | 6/6 |

The palettization rows compare an 8-bit model with the *uncompressed* reference on random weights; they
show that the route works, not what 8 bits cost on a trained model.

## 3. The author's 2025 configuration (`reproduce2025=True`; the defaults before 2026-12-14)

**Prefill** (`maskVariant="original"`, `extCacheVariant="slice_update"`, first generated token) against the PyTorch emulation of the same
algorithm: max abs logit error 0.023, 0.036, 0.056, 0.162 (CPU) and 0.040, 0.041, 0.056, 0.162 (NE) for
prompts of 5, 40, 70, 150 tokens. The converter reproduces the author's PyTorch modules.

**Original mask vs the reference model** (`maskVariant="original"`, `extCacheVariant="where"`):

| Prompt tokens | Buckets | Core ML vs emulation (CPU / NE) | Core ML vs Hugging Face (CPU / NE) | Tokens equal to Hugging Face (CPU / NE) |
| ---: | --- | --- | --- | --- |
| 5 | 64 | 0.057 / 0.076 | 4.82 / 4.85 | 3/8, 3/8 |
| 40 | 64 | 0.069 / 0.084 | 3.28 / 3.28 | 3/8, 3/8 |
| 70 | 128 | 0.058 / 0.081 | 1.84 / 1.81 | 5/8, 5/8 |
| 150 | 256 | 0.162 / 0.162 | 1.94 / 1.98 | 5/8, 4/8 |
| 60 | 64 -> 128 | 0.056 / 0.087 | 1.56 / 1.55 | 7/10, 7/10 |
| 124 | 128 -> 256 | 0.059 / 0.077 | 1.47 / 1.45 | 6/10, 6/10 |

The float32 emulation with the original mask shows the same deviation from Hugging Face (3.28 at 40
tokens, 1.82 at 70), so this is the algorithm (README, numerical risk 1), not the conversion. It is a
statement about a tiny random model; the effect on a trained model was not measured.

**Decode with the author's cache writer** (`reproduce2025=True`, i.e. `extCacheVariant="slice_update"`):
expected failure on this machine. Per-step max abs logit error against the emulation for a 40-token prompt:
0.036, 0.038, 0.608, 2.216, 1.139, 2.384, 3.536, 2.689 (CPU; the NE run is within 0.02 of these). The first two
steps are right because the first decoded token is written to slot 0 by mistake only after it was needed.
The probe that isolates the cause wrote `p + 1` to slots 0, 2, 5, 7 of an 8-slot state and read back
`[8, 0, 0, 0, 0, 0, 0, 0]` instead of `[1, 0, 3, 0, 0, 6, 0, 8]`.

## 4. Expected failures kept as canaries

They are `xfail` with the reason in the test, so a future OS or coremltools that fixes them shows up as
an unexpected pass.

| Test | Observed on macOS 26.5.2 |
| --- | --- |
| `test_author_configuration_decode[cpu]`, `[ne]` | `extCache` (`slice_update` on a state with a runtime start index, exported by `reproduce2025=True`) writes to slot 0 for every position |
| `test_prefill_decoder_cpu_only_canary` | a subprocess that runs `decoderPrefill0` under CPU_ONLY dies with signal 5 (SIGTRAP) in `libBNNS` |
| `test_cli_single_bucket_defaults_and_env` (its last part) | `decoderExt0` of a `[64]`-only set: "Failed to build the model execution plan ... error code: -14" under CPU_AND_NE; the CPU_ONLY part of the test passes |
| `test_in_graph_state_write_at_runtime_index[CPU_ONLY]`, `[CPU_AND_NE]` (added 2026-12-14 after review, run on its own: 2 xfailed) | ONE stateful model that writes `kvCache[:, position]` in its own graph at a runtime `position` and returns the state: after writes at 0, 2, 5, 7 it reads `[8, 0, 0, 0, 0, 0, 0, 0]` instead of `[1, 0, 3, 0, 0, 6, 0, 8]`, the same slot-0 failure as the separate writer. The defect therefore does not come from splitting reads and writes into separate models. A begin index derived from shapes (as in `prefillCache`) is a different case and works (sections 1 and 3). |

## 5. Building blocks

* **RMSNorm, float32**: the log-domain form equals the float64 formula (relative error below 2e-4 for
  input standard deviations 1 to 10000; at 1e-3 the `1e-5` clamp is visible and pinned).
* **RMSNorm, fp16** (hidden 1024, max relative error against float64):

  | Input std | log-domain, PyTorch half | log-domain, Core ML fp16 | plain formula |
  | ---: | ---: | ---: | --- |
  | 0.001 | 0.0040 | 0.0040 | |
  | 1 | 0.0015 | 0.0016 | correct (Core ML) |
  | 30 | 0.0022 | 0.0022 | |
  | 300 | 0.0043 | 0.0043 | 99.73 % of outputs wrong (PyTorch half) |
  | 3000 | 0.0037 | 0.0037 | 99.73 % wrong (PyTorch half and Core ML) |
  | 10000 | 0.0061 | 0.0061 | 99.73 % wrong (PyTorch half) |

  "Wrong" = not finite, or off by more than 50 %. The Core ML numbers are identical under CPU_ONLY and
  CPU_AND_NE; for such a small graph that most likely means both ran on the CPU, so this demonstrates the
  fp16 arithmetic argument, not Neural Engine behaviour.
* **Attention**: stacked-head (decode) vs per-head-split (prefill) forms differ by at most 1.2e-7 for
  (heads, KV heads) = (4,2), (4,4), (4,1), (8,2) and sequence lengths 1, 7, 64; the cached decode form
  reproduces the full-sequence result; both match `transformers` Qwen3 attention to 2.0e-4.
* **Masks**: the Core ML `maskPrefill` / `maskPrefill64` models return exactly what the PyTorch generator
  returns; the generator's behaviour is pinned element by element.
* **Enumerated shapes**: stock coremltools 8.3.0 reduces a July-style table `[(1,4),(1,4),(1,8)]` to two
  shapes; with the runtime patch four entries are stored (coremltools also writes the default shape first);
  the final-design tables for `[64,128,256]`, `[64,2500,4500]`, `[64,500,1000,2000,4000]` and
  `[64,1024,4000,8000]` contain no duplicates, and the exported models carry exactly the requested tables
  without any patch.
* **Compute plan** (`MLComputePlan`, CPU_AND_NE requested, preferred device per operation):
  `decoderExt0` 241/241 operations Neural Engine, `decoderExt1` 259/259, `decoderPrefill0` 241/241,
  `decoderPrefill1` 259/259; `prefillCache0` (15), `extCache0` (13 with the default `where` writer; 12
  with `slice_update` in the earlier run) and `emb` (2) CPU. This is Core ML's
  stated preference for the tiny model, not a trace of execution.
* **Gemma 3 modules (PyTorch only)**: equal to `transformers` when all layers are global-attention layers
  (0.0004 at 5 tokens, 0.0065 at 70); max abs logit error 1.99 with the default local/global pattern.
* **Vendored patches**: split-head model equals the stock model (1e-6); the k-means patch is inactive
  without importance weights, stays within 5 % of the stock weighted reconstruction error when active, and
  is active inside spawned worker processes.

## Reliability of the test session

Complete `pytest` sessions run on the test machine while this release was prepared, in order (sessions
1-7 with the code before the default change; the sessions of the 2026-12-14 run are listed above as A, B):

| # | Outcome | Notes |
| --- | --- | --- |
| 1, 2 | 136 passed, 4 expected failures | the numbers in this file |
| 3 | session died after 49 s | segmentation fault inside the Python interpreter (in `os.unlink` during pytest's temporary-directory set-up), less than a minute after the single-bucket Neural Engine failure (section 4) had happened inside the test process. Cause and effect not established; that canary now runs in a subprocess. |
| 4 | 136 passed, 4 expected failures | all 100 recorded numbers identical to sessions 1 and 2 |
| 5 | 135 passed, **1 failed** | 150-token case on the "CPU" configuration: max abs logit error 7.43 and 4/8 tokens in the teacher-forced stream; the free-running stream of the same test, run immediately afterwards on the same loaded models, was correct (8/8). After this session the one-time repeat, which until then covered only the Neural Engine runs, was extended to every Core ML stream. |
| 6 | 130 passed, **6 failed** | ran while other programs kept the machine at a load average of about 25 with swap in use. Five streams of the "CPU" configuration were wrong at the first attempt (errors 5.2 to 7.5); the repeat was wrong again for four of them and within tolerance, but not at its usual value (0.18 instead of 0.07), for the fifth. The CPU_ONLY mask model returned a wrong mask at its first prediction after loading in both mask tests. Every stream with the Neural Engine requested was correct in this session. |
| 7 | 136 passed, 4 expected failures | same code as session 6; identical numbers; no repeat was needed |

Two independent review sessions of the 2026-12-14 code (release defaults, 160 tests), same machine and
environment, run after sessions A and B:

| # | Outcome | Notes |
| --- | --- | --- |
| C | 155 passed, **1 failed**, 4 expected failures, 368 s | run through `make converter-test-slow` while other light commands and one short `xcodebuild` ran (load not recorded). The failure was `tests/test_masks.py::test_coreml_mask_models_equal_torch[permuted]`, a CPU_ONLY bit-exact comparison of the mask model (assertion text not captured); it passed in 5 of 5 isolated reruns afterwards. This test has no one-time repeat. |
| D | 155 passed, **1 failed**, 4 expected failures, 337 s | plain `pytest` with `ANEFACTORY_TEST_RESULTS`; load average 4.84 at the start, 4.02 at the end. `SPORADIC_COREML_MISMATCH case=bucket64_long units=cpu first_attempt_max_abs_logit_err=6.7499`; the one-time repeat was wrong again (6.8202, forced 4/8, free 1/8), so the test failed. Every other recorded number equals `tests/results/audit_summary.csv`. |

Across all recorded complete sessions, 6 of 11 were clean (1, 2, 4, 7, A, B); of the four with the release
defaults, two (the author's) were clean. A single failing Core ML comparison that passes when the session is
rerun is this known sporadic defect; report it rather than treat it as a regression.

Earlier, during development, three process runs (out of roughly 40 that converted and then ran models)
had shown single wrong streams, once with all-zero hidden states from the embedding model.

Attempts to reproduce the wrong results outside the test session all failed to do so: 24 fresh processes
that each loaded a copy of the artifact set and ran three streams (72 streams, "CPU" and Neural Engine
configurations); 60 fresh loads of the CPU_ONLY mask model with five predictions each (at a load average of
about 19); five processes that converted the set and then ran 12 streams each, and five that only loaded
it; about 1000 streams during development, 549 of them in one process.

What can and cannot be concluded:

* The wrong results are not deterministic properties of the converted packages: the same packages, and in
  session 5 the same loaded model objects, also produce the correct result.
* They occurred with CPU-executed models as well as with the Neural Engine requested, so they are not
  specific to the Neural Engine.
* Whether the cause is Core ML on this OS build, the Python binding of coremltools 8.3.0 (for example
  object lifetimes), memory pressure, or the test harness itself is not known. The crash of session 3 and
  the wrong numbers may or may not have the same cause.
* Nothing was learned about the Swift runtime, on this or any other OS version.

Core ML keeps compiled Neural Engine bundles in a persistent per-process cache outside the build
directory (`~/Library/Caches/<process name>/com.apple.e5rt.e5bundlecache/<OS build>/`), which `make clean`
does not remove. During test sessions Core ML also prints E5RT messages on stderr (for example that a
bundle resource is missing and must be recompiled, or that a tensor buffer has known strides while the
model has flexible shape information); the tests pass with them. Whether the sessions above started with
a warm or a cold cache was not recorded, and whether the sporadic failures depend on this cache was not
tested. To start from a cold cache, remove that directory before a session.

## Not tested

* Any real checkpoint (Qwen3-0.6B, OuteTTS, Gemma) and therefore any bucket above 256 or any chunk larger
  than 4 layers; conversion time and memory at real size.
* Route B with a real pre-palettized checkpoint (only the loader's handling of the metadata keys and a
  plain checkpoint through `--palettize pre`).
* iOS, and macOS 15; the Swift runtime together with models produced by this package (the Python
  `TokenStream` is a port of the runtime logic, not the runtime). In particular, whether the author's
  `slice_update` writer works on iOS 18 / macOS 15, and therefore what `auto` would choose there.
* The `auto` branch that exports `slice_update` with a real (not stubbed) probe.
* The copied tokenizer files with the Swift runtime (only loaded with `transformers` in Python), and with
  a real checkpoint's tokenizer.
* Core ML conversion of Gemma 3; the perplexity harness end to end; the DAC decoder.
