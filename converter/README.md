# anefactory: the conversion pipeline

`anefactory` converts a Hugging Face decoder-only transformer checkpoint (Qwen3 architecture; Gemma 3
experimentally) into the set of Core ML models that the VectorSpace Swift runtime (`../runtime/`) runs on
the Apple Neural Engine (ANE). It is the organised, installable form of the author's private 2025
conversion code ("AneFactory"), final design only:

* several context lengths ("buckets") in one model through `ct.EnumeratedShapes`;
* separate **prefill** and **decode ("ext")** models per layer chunk;
* a Core ML **state** KV cache that the decoder only *reads*; separate small **cache-writer** models write it;
* RMSNorm evaluated in the log domain; a 3-way split LM head; look-up-table (LUT) palettization.

Algorithms, class names and numerics are the author's. Where the code had to change, the change is listed
in [CHANGES.md](CHANGES.md) with before / after / reason. What was verified by running, and with which
versions, is in [TESTED_VERSIONS.md](TESTED_VERSIONS.md). Third-party code is listed in
[THIRD_PARTY.md](THIRD_PARTY.md).

**Release defaults differ from the author's 2025 code in two graph choices** (see
[Release defaults and `--reproduce-2025`](#release-defaults-and---reproduce-2025)): the prefill mask is the
exact causal mask (`maskVariant="permuted"`), and the per-token cache writer is chosen by a probe of the
conversion machine (`extCacheVariant="auto"`). `--reproduce-2025` restores the author's choices exactly.
Read [Known limitations](#known-limitations) before converting on a current macOS: on the test machine
(macOS 26.5.2) the original cache writer does not write to the requested slot, and two more platform
problems were found.

## Install

Python 3.11 (3.10 to 3.12 accepted). macOS 15 or newer is needed to *run* the converted models (Core ML
state); the compile step needs Xcode.

```sh
cd converter
uv venv --python 3.11 .venv && source .venv/bin/activate     # or python -m venv
uv pip install -r requirements.txt                            # exact tested versions
uv pip install -e .                                           # the package itself
```

`requirements.txt` pins what the test-suite was run with; `pyproject.toml` carries ranges. coremltools
8.3.0 is the author's version. **numpy 2.3.1 breaks conversion** with coremltools 8.3.0 (see limitations); 2.2.6 works, and no other 2.3-series version was tried, so `requirements.txt` pins below 2.3.

## Quick start

```sh
# The author's OuteTTS configuration (condSeq.ipynb): three buckets, one 28-layer chunk,
# integrated head, 8-bit palettization after conversion, then compile to .mlmodelc.
# Release defaults: exact causal mask, cache writer chosen by the probe.
python -m anefactory.convert --model <checkpoint_dir> --out <out_dir> --arch qwen3 \
    --seq-lens 64 2500 4500 --split 28 --integrated-head --palettize 8 --compile

# The same with the author's exact 2025 graph choices (known defects; prints a warning)
python -m anefactory.convert --model <checkpoint_dir> --out <out_dir> --arch qwen3 \
    --seq-lens 64 2500 4500 --split 28 --integrated-head --palettize 8 --compile --reproduce-2025
```

`--model` / `--out` fall back to `$ANEFACTORY_MODEL` / `$ANEFACTORY_OUT`. Other options:
`--palettize {N|pre|none}`, `--mask-variant {permuted|original}` (default `permuted`),
`--ext-cache-variant {auto|slice_update|where}` (default `auto`), `--reproduce-2025`,
`--precision {float16|float32}`, `--only emb decoders caches masks head`, `--print-meta`.
`tokenizer.json` and `tokenizer_config.json`, the two files the Swift runtime loads besides the models,
are copied from the checkpoint directory into the output directory (with `special_tokens_map.json`,
`chat_template.jinja` and `chat_template.json` when present); a warning is printed if the checkpoint lacks
one of the two. The original converter did not copy them.

The same from Python (the first seven parameters are the original signature):

```python
from anefactory import Converter
Converter(out_dir, checkpoint_dir, convertModel="qwen3",
          seqLens=[64, 2500, 4500], splitLayerSizes=[28],
          integrateHead=True, ptq=True).toMLModelCs()
# author's 2025 graph choices: Converter(..., reproduce2025=True)
```

Driving the converted models from Python exactly as the Swift runtime does (prefill, cache write,
token-by-token decode, bucket hop):

```python
from anefactory.inference import CoreMLBackend, TokenStream
backend = CoreMLBackend(out_dir)                 # emb/masks on CPU, the rest CPU_AND_NE, like the runtime
stream = TokenStream(backend, prompt_token_ids)
tokens, logits = stream.generate(max_new_tokens=32)
```

`TorchBackend` runs the same protocol on the float32 PyTorch modules that the converter traces; the tests
compare the two with each other and with the Hugging Face reference model.

## Configurations the author actually ran

Only these are recorded in the original repositories. Dates are commit dates of the files that hold the
call; notebook cells carry no run timestamps.

| Source | Call | Recorded environment |
| --- | --- | --- |
| `experiments/notebooks/condSeq.ipynb` cell 0 (last committed 2026-08-29, "Preserve local changes before archival") | `Converter(<out>, <OuteTTS-1.0-0.6B>, convertModel="qwen3", seqLens=[64, 2500, 4500], splitLayerSizes=[28], integrateHead=True, ptq=True).toMLModelCs()`; output shows the seven packages `emb, maskPrefill, maskPrefill64, decoderPrefill0, decoderExt0, prefillCache0, extCache0` compiled | coremltools warning names torch 2.9.1 |
| `experiments/notebooks/stride.ipynb` cell 5 (file last changed 2025-11-11) | `Converter(<out>, <0.6BP4UnevenGroups>, convertModel="qwen3", seqLens=[64, 500, 1000, 2000, 4000], splitLayerSizes=[28], integrateHead=True).toMLModelCs()` (`ptq=False`: a checkpoint palettized beforehand in PyTorch, see `../quantization/`) | torch 2.7.1 |
| `experiments/notebooks/outetts.ipynb` cell 16 (file last changed 2025-08-22) | `Converter(<out>, <OuteTTS-1.0-0.6B>, convertModel="qwen3", seqLens=[200, 2000], splitLayerSizes=[28], integrateHead=True)`; an earlier revision of the converter (the final code requires the first bucket to be 64) | torch 2.7.1 |
| `legacy/vscoreml-2025-07/` (2025-07-05) | `python convertScript.py <save_path> <hf_model_path> qwen3 4`; defaults `seqLens=[64, 1024, 4000, 8000]`, `divideTo` equal layer groups, 6-bit palettization; superseded architecture | coremltools 8.3.0, torch 2.7.1, transformers 4.53.1, numpy 2.3.1 (`requirements.txt`) |

To re-run one of these exactly as the author did, add `--reproduce-2025` (`reproduce2025=True`); the
release defaults export a different mask model and possibly a different cache writer.

The author's notes on bucket limits are kept in the `Converter` docstring ("For Mac: appears to have a top
limit for ane. During test, 16000 Ok, 16834 not OK ..."). Measurements are in `../data/`; none were made
for this release.

## The artifact set

`N` = number of decoder chunks (`len(splitLayerSizes)`), `L_i` = layers in chunk `i`, `H` = hidden size,
`nKv` = `num_key_value_heads`, `hd` = `head_dim`, `W_0 = 64 < W_1 < ... < W_k` the buckets, `W_max` the
largest, `V` = vocabulary. All models target iOS 18 / macOS 15. Floating-point inputs, outputs and the
state are float16 in the model description (checked in the exported specs); token ids, `seq_len`, `index`
and `position` are int32.

| Model | Inputs (enumerated shapes) | Outputs | State |
| --- | --- | --- | --- |
| `emb` | `inputIds` int32: `(1,1)`, `(1,W_0)`, ..., `(1,W_k)` | `hiddenStates` fp16 `(1,S,H)` | none |
| `maskPrefill` | `seq_len` int32 `(1,)`, `index` int32 `(1,)` | `mask` `(1,1,n,n)` | none |
| `maskPrefill64` | same | `mask` `(1,1,n,n+1)`, column 0 all `-inf` | none |
| `decoderPrefill{i}` | `x`: `(1,W_j,H)`; `mask`: `(1,1,W_j,W_j)`; `posIds`: `(W_j,1)`, for `j = 1..k` | see below; `kvs` `(2,L_i,W_j,nKv,hd)` | none |
| `decoderExt{i}` | entry 0 (64-token prefill): `x (1,64,H)`, `mask (1,1,64,65)`, `posIds (64,1)`; then for bucket index `j = 0..k` (one token): `x (1,1,H+j)`, `mask (1,1,1,W_j)`, `posIds (1,j+1)` | see below; `kvs` `(2,L_i,S,nKv,hd)` | `kvCache` `(2,L_i,W_max,nKv,hd)`, read only |
| `prefillCache{i}` | `new_kv`: `(2,L_i,W_j,nKv,hd)` for `j = 0..k` | 1-element dummy | `kvCache`, writes slots `0..W_j-1` |
| `extCache{i}` | `new_kv` `(2,L_i,1,nKv,hd)`, `position` int32 `(1,)` | 1-element dummy | `kvCache`, writes slot `position` |
| `head` (only without `integrateHead`) | `lastEmb`: `(1,1,H)`, `(1,64,H)` | `logits0`, `logits1`, `logits2` | none |
| `anefactory_meta.json` | description of the set (buckets, chunk sizes, head mode, variants requested and exported, the cache-writer probe result, `reproduce2025`, copied tokenizer files, tool versions); new in this release | | |
| `tokenizer.json`, `tokenizer_config.json` | copied from the checkpoint; loaded by the Swift runtime (`Tokenizer(folderURL:)`) | | |

Decoder outputs: chunks before the last return `hiddenStates` `(1,S,H)` (all slots) and `kvs`. The last
chunk returns, after the final norm, either `hiddenStates` (`integrateHead=False`) or `logits0`, `logits1`,
`logits2` (`integrateHead=True`; vocabulary split in thirds, `V//3`, `V//3`, `V - 2*(V//3)`) for **slot 0
only** in the ext model (`(1,1,.)`) and for **slots 0..63** in the prefill model (`(1,64,.)`; the runtime
reads slot 0). `kvs[0]` are the keys (after q/k-norm and RoPE), `kvs[1]` the values.

Two conventions make this work and are easy to miss:

* **The "index game".** Core ML enumerated shapes are per input. To give every bucket a distinct shape in
  *every* input of the ext model, `x` carries `j` extra channels and `posIds` `j` extra columns for bucket
  `j`; the graph slices them off first (`x[:, :, 0:H]`, `posIds[:, 0:1]`). The shape tables therefore
  contain no duplicates (this is why the coremltools hand-edit of July 2025 is no longer needed, see below).
* **Slot 0 is the output slot.** The prompt is zero-padded to the bucket and the last real token is
  swapped into slot 0, with position ids and mask permuted to match, so the next-token logits are always
  at index 0 regardless of the prompt length.

### How the runtime drives the set (`inference.TokenStream`, port of `VectorSpace.swift`)

1. Bucket = first `W_j` strictly larger than the prompt length `N`.
2. Prefill: token ids padded with 0 to `W`, slots `0` and `N-1` swapped; `posIds = 0..W-1` with the same
   swap; mask from `maskPrefill64` (`W == 64`, run through `decoderExt`) or `maskPrefill` (larger buckets,
   run through `decoderPrefill`) with `seq_len = W`, `index = N-1`. For each chunk: decoder, then
   `prefillCache{i}(new_kv = kvs)` on the chunk's `MLState` (created by `prefillCache{i}.makeState()` and
   shared with `decoderExt{i}` and `extCache{i}`). Logits are read at slot 0.
3. Decode, one token at position `p` (0-based): `x` = embedding padded with `j` zero channels; `posIds` =
   `[p, 0, ...]` (`j+1` columns); mask `(1,1,1,W)` is 0 for cache slots `< p` and for the last column (the
   new token itself), `-inf` in between; per chunk `decoderExt{i}`, then `extCache{i}(kvs, position = p)`.
4. When the sequence fills the bucket (`length == W`) the stream hops to the next bucket; the state
   already has `W_max` slots, so nothing is recomputed.

Because of the swap, cache slot `N-1` holds token 0 and slot 0 holds token `N-1` after a prefill; decode
never depends on the slot order, only on which slots are unmasked.

## Weight compression

`--palettize N` / `ptq=True` (Route A): convert dense, then `ct.optimize.coreml.palettize_weights` with
per-tensor k-means LUTs (`nbits=N`, `weight_threshold=512`; embedding without threshold). `N = 8` in the
final commit, 6 in July 2025.

`--palettize pre` / `ptq=False` (Route B, the constructor default): the checkpoint was palettized in
PyTorch beforehand (`../quantization/`; 4-bit, per-grouped-channel); the loader re-attaches the `_COREML_`
LUT metadata so `ct.convert` emits palettized constants. With an ordinary checkpoint nothing is compressed
except that the embedding goes through `mode="unique"` palettization.

`--palettize none`: dense fp16 (new; used by the tests).

`anefactory.vendor` holds importable replacements for the two "copy a file over site-packages" steps of
the original Route B workflow: `qwen3_split_head.Qwen3ForCausalLMSplitHead` and the runtime patch
`kmeans_weighted_fast_path.weighted_fast_kmeans()`. The full modified upstream files and diffs are in
`../quantization/`.

## The coremltools hand-edit is not needed any more

The July 2025 readme required editing coremltools by hand (`if list(shape) not in shapes_added_so_far:`
to `if True:` in `models/neural_network/flexible_shape_utils.py`). That line drops a shape that already
occurs in the *same input's* enumerated list. The July design used one model for prefill and decode, so
shapes repeated inside an input and the lists of different inputs were shortened by different amounts.

**In the final design every input's shape list is duplicate-free by construction, so the branch cannot
fire: unmodified coremltools 8.3.0 writes exactly the requested tables.** This is checked on every
conversion (`assert_enumerated_shapes_preserved`) and the whole artifact set is converted and run with
stock coremltools in the tests. For anyone re-running the legacy converter,
`anefactory.coreml_patches.keep_duplicate_enumerated_shapes()` applies the same edit in memory,
version-checked, without touching site-packages.

Why the author needed aligned lists is not recorded. On macOS 26.5.2 a small two-input model accepted
every cross combination of its inputs' enumerated shapes with and without the edit, so "enumerated shapes
are paired by position" should be read as the author's working assumption, not as an established Core ML
property.

## Release defaults and `--reproduce-2025`

| Option | Release default (since 2026-12-14) | Author's 2025 choice (`--reproduce-2025`) | Why the default differs |
| --- | --- | --- | --- |
| `maskVariant` / `--mask-variant` | `permuted`: exact permutation of the causal mask | `original` | the original generator is not an exact permutation (numerical risk 1); with it the pipeline does not reproduce the reference model |
| `extCacheVariant` / `--ext-cache-variant` | `auto`: probe the author's `slice_update` writer on the conversion machine; export it if it writes the requested slots under CPU_AND_NE and CPU_ONLY, else export `where` (also when the probe cannot run) | `slice_update` | on macOS 26.5.2 `slice_update` writes every token to slot 0 (limitation 1) |
| `computePrecision` / `--precision` | float16 | float16 | (same) |

* `auto` prints the probe results and the choice (`extCache writer: 'where' - auto: ...`) and records them
  in `anefactory_meta.json` (`extCacheVariantRequested`, `extCacheVariant`, `extCacheSelection`,
  `extCacheProbe`). The exported variant is probed as well and a warning is printed if it does not work.
* **The probe tests the conversion machine, not the device the models will run on.** If you convert on a
  Mac where `slice_update` works and deploy to an OS that has the defect, decoding on the device will be
  wrong. (The other way round only costs the author's graph: `where` is exported and works.) `where` does
  not depend on that behaviour; pass
  `--ext-cache-variant where` when in doubt. Its cost (it rewrites the whole state per token) was not
  measured.
* `--reproduce-2025` / `reproduce2025=True` exports the author's choices from the table and prints a
  warning that lists the known defects; `anefactory_meta.json` has `"reproduce2025": true` and a
  `knownDefects` list. A conflicting explicit `--mask-variant`, `--ext-cache-variant` or `--precision`
  is rejected. The positional constructor defaults and `nbits=8` were never changed, so they need no
  override (July 2025 used 6-bit Route A; pass `--palettize 6` for that). The mode does **not** undo the
  release's bug fixes (CHANGES.md, A1-A18), which do not change the numerics of a conversion that worked
  in the original code.
* Every variant stays selectable explicitly. The Swift runtime works unchanged with any combination
  (identical model names, inputs, outputs and shapes).

## Known numerical risks

Kept exactly as the author wrote them; listed so that nobody is surprised.

1. **The original prefill mask is not an exact permutation of the causal mask** (`masks.py`,
   `maskVariant="original"`; the author's default, now selected only explicitly or by `--reproduce-2025`). It copies row/column `N-1` into row/column 0 but does not move
   the original row/column 0 to `N-1`. Consequences for a prompt of `N >= 3` tokens: the output slot (slot
   0) attends correctly; tokens `1..N-2` cannot attend to token 0; token 0 itself (held in slot `N-1`)
   attends to the later tokens `1..N-2`. In a single layer the output row is right, but from the second
   layer on the output depends on hidden states computed with the wrong mask, so the prefill logits differ from the reference
   model. On the tiny test model the difference is large (max abs logit error 1.4 to 4.8 on logits
   spanning about +-6, 3/8 to 7/10 greedy tokens equal); with the exact mask (`maskVariant="permuted"`,
   the release default, not the author's code) the same pipeline matches the reference within fp16 error. The size of
   the effect on a trained model was not measured here. The cache written by the prefill is affected too.
2. **A one-token prompt** (`index = 0`) gives an all-`-inf` row 0 with the original mask, hence NaN after
   softmax. The permuted mask has no such row (for `index = 0` it is the plain causal mask).
3. **Masks are true `-inf`**, not a large negative number. Any row that is fully masked yields NaN.
4. **Log-domain RMSNorm has no epsilon**; the only floor is `clamp(|x|, min=1e-5)`. Entries smaller than
   1e-5 are treated as +-1e-5 (tests pin this).
5. **RoPE frequencies are cast to fp16** (`inv_freq`), and **position ids are fp16** in the model and in
   the runtime: integers above 2048 are not all representable in fp16, so distinct positions can collide
   beyond that. With the tiny model the float32 emulation's error against the reference grows with
   position (0.006 at 5 tokens, 0.066 at 150), consistent with the rounded frequencies (not isolated further). Buckets up to 16000 were used by the author; the effect on
   output quality at such lengths is not characterised anywhere.
6. **Padding id is the literal 0** and padded slots are computed like real tokens (they are masked for
   real tokens with either mask variant).
7. **Gemma 3** (experimental): one global RoPE frequency set and no sliding-window mask. Tiny-model test:
   equal to the reference when every layer is global, not equal (max abs logit error 2.0) with Gemma's
   default local/global layer pattern, even for a 20-token prompt.

## Known limitations

Found on the test machine: Apple M5, macOS 26.5.2 (25F84), Xcode 26.6, coremltools 8.3.0. The author
developed for iOS 18 / macOS 15; none of the following could be tested there.

1. **`extCache` writes to slot 0 whatever `position` is.** The author's writer
   (`kvCache[:, :, position:position+1] = new_kv`, i.e. `read_state -> slice_update(begin = runtime value)
   -> coreml_update_state`) lands every write in slot 0, under CPU_ONLY and CPU_AND_NE. The MIL program is
   correct and the same `slice_update` on an ordinary tensor works, so this is the OS's execution of a
   state update with a runtime slice start. Token-by-token decoding is then wrong from the third generated
   token on. The converter probes this with a miniature model; with the release default
   `extCacheVariant="auto"` it then exports `where` (`where(slot == position, new_kv, kvCache)`), a
   functionally identical writer that works on this OS but is not the author's graph and rewrites the
   whole state per token (cost not measured). An explicit `slice_update` (or `--reproduce-2025`) is
   exported as asked, with a warning. The probe covers only the conversion machine (see
   [Release defaults](#release-defaults-and---reproduce-2025)). `prefillCache` is unaffected.
2. **`decoderPrefill{i}` crashes under `CPU_ONLY`**: the process dies with SIGTRAP inside
   `libBNNS` (`BNNSGraphContextExecute_v2`) at the first prediction. The same package runs under
   CPU_AND_NE, CPU_AND_GPU and ALL; which part of the graph triggers the crash is not documented here.
   The runtime uses `.cpuAndNeuralEngine`, so the app is not affected; a CPU-only debugging run needs
   `CoreMLBackend(..., prefill_compute_units="CPU_AND_NE")`. A test keeps a subprocess canary for it.
3. **A single-bucket set (`seqLens=[64]`) does not run under CPU_AND_NE**: `decoderExt0` fails at the
   first prediction with "Failed to build the model execution plan ... error code: -14" (fine under
   CPU_ONLY and CPU_AND_GPU). Use at least two buckets. (The original code could not convert `[64]` at
   all, although it is the constructor default.)
4. **Unreliable results in the Python test process, cause unknown.** While this release was prepared,
   some Python processes produced Core ML results that were plainly wrong (logits off by several units,
   once all-zero hidden states, once a wrong output of the tiny mask model), although the identical call
   gave the correct result when repeated on the same loaded models or in another process, and one
   `pytest` session died with a segmentation fault inside the Python interpreter. Of seven complete
   sessions before the default change, four were clean with identical numbers and three were not; the two
   author sessions of the 2026-12-14 run were clean and gave the same numbers, and two later review
   sessions of the same code each had one wrong result; details are in TESTED_VERSIONS.md
   ("Reliability of the test session"). What is known: it happened with models executed on the CPU as
   well as with the Neural Engine requested; it was most frequent in a session that ran while other
   programs kept the machine under heavy load with swap in use; targeted probes
   (fresh processes that only load and run the models; convert-then-run in one process; repeated loading
   of the mask model) never reproduced it. What is not known: whether the cause is Core ML on this OS
   build, the Python binding of coremltools 8.3.0, memory pressure, or the test harness. The same model
   packages give correct, bit-identical results in the clean sessions, so nothing points at the converted
   models, but that has not been excluded. The Swift runtime was not examined for it. The tests repeat a
   mismatching stream once and report every repeat (a warning and a `SPORADIC_COREML_MISMATCH` line in the
   results table); they do not hide it.
5. **coremltools 8.3.0 with numpy 2.3.1 (the only 2.3-series version tried) cannot convert the ext decoder**
   (`ValueError: dtype attribute is not a valid dtype instance`, torch frontend slice handling of the
   dynamic `kvCache[..., :shapeDiff]`). Pin `numpy < 2.3`.
6. `ct.EnumeratedShapes` needs at least two shapes; with exactly two buckets the prefill family is
   exported with a fixed shape (handled).
7. The `MLState` object of coremltools 8.3.0 exposes no way to read a state back, so tests verify the cache
   through a reader model that shares the state, not directly.
8. Not covered by this package: conversion of the chat template (the runtime's template is hard-coded;
   template files are only copied when present), the OuteTTS DAC decoder (`experiments/dac_decoder/`),
   multifunction packaging, and anything about speed.

## Tests

```sh
uv pip install pytest
pytest                      # everything (several minutes: converts and runs Core ML models)
pytest -m "not slow"        # pure PyTorch / numpy part only
```

A single failing Core ML comparison that passes when the session is rerun is the known sporadic defect
described in TESTED_VERSIONS.md ("Reliability of the test session"); report it, do not treat it as a
regression.

Nothing is downloaded; the model is a randomly initialised 4-layer Qwen3 (hidden 64, 4 heads, 2 KV heads,
head_dim 32, vocab 331, seed 0). Set `ANEFACTORY_TEST_WORKDIR` to choose where the temporary Core ML
packages go (removed after the session unless `ANEFACTORY_TEST_KEEP` is set; without the variable pytest's
temporary directory and its own retention rule are used). `ANEFACTORY_TEST_RESULTS=<file.json>` writes the
table of measured errors that is also printed at the end of the session; `tests/results/audit_summary.csv`
is that table for the 2026-12-14 run, one row per audit case (`tests/results/make_audit_summary.py` rebuilds it).

| File | What it proves |
| --- | --- |
| `test_rmsnorm.py` | log-domain RMSNorm equals the float64 formula (fp32); stays within 0.7 % for inputs with standard deviation up to 1e4 in fp16 (PyTorch half and converted Core ML graphs), where the plain formula is wrong for 99.7 % of the outputs |
| `test_attention.py` | "stack" (ext) and per-head-split (prefill) attention agree to 1e-7, with and without cache, for four GQA layouts; both equal Hugging Face Qwen3 attention to 2e-4; slot permutation equivariance |
| `test_masks.py` | exact pinned behaviour of the original mask generator, exactness of the permuted variant, bucket selection, pad-and-swap, position ids, decode mask; Core ML mask models equal PyTorch bit for bit |
| `test_coreml_patch.py` | stock coremltools drops duplicate shapes; the runtime patch reproduces the hand-edit and restores itself; the final shape tables have no duplicates |
| `test_end_to_end.py` | real `Converter` run with the release defaults (buckets 64/128/256, two chunks), every exported shape, copied tokenizer files, then prefill, cache write, token-by-token decode and bucket hops against the Hugging Face model and the PyTorch emulation, on CPU and with the ANE requested; the `auto` choice against the real probe; explicit variants and `reproduce2025` (metadata and exported graph); separate-head, 8-bit palettized and compiled `.mlmodelc` variants; compute-plan placement; the author's configuration (mask deviation pinned, decode with `slice_update` an xfail where the probe shows the defect); canaries for the platform problems |
| `test_cli.py` | the command line as a subprocess: two-bucket palettized + compiled set with the release defaults, single bucket, `--print-meta` with the defaults and with `--reproduce-2025` |
| `test_defaults.py` | release defaults, `reproduce2025` (choices, warning, rejected conflicts), the `auto` decision for a working / broken / unavailable probe (probe stubbed), every variant selectable, tokenizer files copied or warned about |
| `test_vendor.py` | split-head model equals the stock model and feeds the loader; k-means patch behaviour, including inside spawned worker processes |
| `test_gemma3_torch.py` | Gemma 3 modules in PyTorch only (see risk 7) |
| `test_perplexity_unit.py` | pure functions of the perplexity harness |

Headline result (from the clean sessions; details, all numbers and the sessions that were not clean are
in TESTED_VERSIONS.md): with the **release defaults** (`maskVariant="permuted"`, `extCacheVariant="auto"`,
which exported `where` on the test machine), Core ML next-token logits match the float32 Hugging Face
model with a maximum absolute error of 0.18 (logit range about -6 to +6) over 52 steps in six scenarios,
including two bucket hops, on CPU and with the ANE requested; greedy tokens agree 52/52 on CPU and 51/52
with the ANE requested under teacher forcing (the one difference is at a step whose top-two reference
logits differ by 0.0017). With the author's 2025 configuration (`--reproduce-2025`) the prefill step
matches the PyTorch emulation of the same algorithm, and the two defects above (mask, cache writer on this
OS) show up exactly as described.

## Layout

```
src/anefactory/
  ne_models.py        NeRmsNorm, NeRotaryEmbedding, NeAttention (stack / per-head split), NeMlp,
                      NeDecoderLayer, NeModel, NeWordEmbedding, NeHead, OutputMode
  qwen3ne.py          Qwen3 modules            gemma3ne.py   Gemma 3 modules (experimental)
  model_loader.py     ModelLoader, ShapeLoader, EmbShapes, AttentionShapes
  safetensor_loader.py  safetensors reading and re-attachment of palettization metadata
  cache_models.py     PrefillKVCacheModule, ExtKVCacheModule (+ workaround variant and OS probe)
  masks.py            TriangularMaskGenerator and Python mirrors of the runtime's mask/swap helpers
  palettization.py    compression routes       coreml_patches.py   enumerated-shape patch and checks
  converter.py        Converter                convert.py    command line
  inference.py        CoreMLBackend, TorchBackend, TokenStream (reference inference)
  perplexity_evaluator.py   the author's perplexity harness, paths as arguments (not re-run)
  vendor/             importable replacements for site-packages overwrites (third-party derived)
tests/                see above
legacy/               July 2025 snapshot and the unmodified final sources, scrubbed (legacy/README.md)
experiments/          notebooks and experimental scripts, scrubbed and indexed (experiments/README.md)
```

Docstrings explain why each ANE-specific choice exists and cite the author's notes; where the sources give
no reason they say "reason not recorded".
