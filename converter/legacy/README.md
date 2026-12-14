# legacy/

Historical sources, kept **as they were** apart from scrubbing (paths, identifiers, tokens; see
`../CHANGES.md`, last section). Nothing here is imported by the `anefactory` package and nothing here was
run for this release. Hard-coded placeholders such as `<VOLUME>/...` are where the author's machine paths
used to be, so the scripts do not run unmodified.

## `vscoreml-2025-07/`: the July 2025 converter snapshot (superseded)

The complete content of the author's `vscoreml` repository: four commits, all dated 2025-07-05. It is a
packaged copy of the converter as it stood that day (command-line entry point `convertScript.py`,
`readme.md`, pinned `requirements.txt`: coremltools 8.3.0, torch 2.7.1, transformers 4.53.1, numpy 2.3.1).

Why it is kept: it is dated evidence of the first multi-bucket design, and it is the code the
coremltools hand-edit belonged to.

| Aspect | July 2025 snapshot | Final design (`../src/anefactory/`) |
| --- | --- | --- |
| Buckets | `Converter(..., seqLens=[64, 1024, 4000, 8000], divideTo=2)` (`converter.py:19`); every model input gets `ct.EnumeratedShapes` built from the list (`ModelLoader.py:253-287`) | same idea, `seqLens` list, first bucket 64 |
| Prefill and decode | **one** decoder model per layer group serves both: its shape tables are the prefill shapes followed by the decode shapes (`PhaseType.COMBINED`, `ModelLoader.py:263-268`) | separate `decoderPrefill{i}` and `decoderExt{i}` |
| Layers | 1x1 `nn.Conv2d` projections on `(B, C, 1, S)` tensors and `einsum` attention, one head at a time (`qwen3ne.py:14-17`, `NEModels.py:203,226`): the "ml-ane-transformers" recipe | `nn.Linear` on `(B, S, C)`; stacked-head attention for decode, per-head split for prefill |
| RoPE | separate `rotaryEmb` model produces `cos` / `sin`, which are decoder inputs (`converter.py:93`) | computed inside the decoder from `posIds` |
| KV cache | **model inputs and outputs** (`keyCache`, `valueCache` in; `keyToCache`, `valueToCache` out, `converter.py:148-153`); the runtime carried the cache. A state-based cache model exists (`convertCache`, `converter.py:347`) but its call is commented out (`converter.py:44`) | Core ML state, read by the decoder, written by `prefillCache{i}` / `extCache{i}` |
| Layer split | `divideTo` equal groups | `splitLayerSizes`, explicit sizes |
| Head | separate `head` model, three-way split | integrated into the last chunk (optional) |
| RMSNorm | log-domain form already present (`NEModels.py:90`), next to a clamped plain form | log-domain only |
| Compression | 6-bit k-means palettization after conversion (`converter.py:88,164,193`) | 8-bit (final commit) or pre-palettized 4-bit checkpoint |
| coremltools | **hand-edit required** (`readme.md`, step 2) | not required |

**The hand-edit.** In prefill mode the cache inputs have the same shape for every bucket
(`keyCache: (1, 1, layers, dim)`, `ModelLoader.py:200-201`), so the combined enumerated list of that input
contains the same shape several times. coremltools drops repeated shapes of an input
(`if list(shape) not in shapes_added_so_far:`), which makes the lists of different inputs differ in
length; the author's instruction was to change that line to `if True:`. What exactly failed without the
edit is not recorded. `anefactory.coreml_patches.keep_duplicate_enumerated_shapes()` applies the same
change in memory for anyone who wants to re-run this snapshot; the final design does not need it (see
`../README.md`).

**Dates of the multi-bucket design** (from the repository histories; hashes and full table in
`../../PROVENANCE.md`):

* 2025-06-15: first list of several context lengths turned into enumerated shapes
  (`seqLens=[64, 256, 512, 1024, 2048]`, AneFactory `ModelLoader.py`).
* 2025-06-19: list of context windows, selection of the smallest window larger than the prompt, and growth
  to the next window during decoding, in the Swift runtime.
* 2025-06-22: converter signature with `seqLens=[64, 1024, 4000, 8000]` and `divideTo`.
* 2025-07-05: this snapshot; `seqLens` is present from its first commit.
* 2025-08-07: `splitLayerSizes` and the integrated head, i.e. the start of the final design.

Files: `converter.py`, `convertScript.py`, `ModelLoader.py`, `NEModels.py`, `qwen3ne.py`,
`llama3ne/attention.py`, `ggufML.py` (GGUF / safetensors readers), `constants.py`, `readme.md`,
`requirements.in`, `requirements.txt`.

## `anefactory-final-original/`: the final sources before reorganisation

The files of the author's `AneFactory` repository (last commit 2026-08-29) from which `src/anefactory/`
was made, for traceability: every entry of `../CHANGES.md` can be checked by diffing against them.

| File | Became |
| --- | --- |
| `converter.py` | `converter.py`, `cache_models.py`, `masks.py`, `palettization.py` (the `registerOps` custom ops were dropped from the package and remain only here) |
| `ModelLoader.py` | `model_loader.py` |
| `NEModels.py`, `qwen3ne.py`, `gemma3ne.py` | `ne_models.py`, `qwen3ne.py`, `gemma3ne.py` |
| `ggufML.py` | `safetensor_loader.py` (safetensors part only) |
| `perplexity_evaluator.py` | `perplexity_evaluator.py` |
| `constants.py` | removed (paths are arguments now) |
| `Qwen3InferenceHelper.py` | replaced by `inference.py`; it drives an older model interface |
| `test_pytest.py` | the author's own tests, which target that older interface and hard-coded model paths; replaced by `../tests/` |
