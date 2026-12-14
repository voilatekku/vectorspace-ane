# Changes relative to the original conversion code

Baseline: the author's `AneFactory` repository at its last commit (2026-08-29, "Preserve local changes
before archival"). A scrubbed, otherwise unmodified copy of the baseline files is in
`legacy/anefactory-final-original/`, so every statement below can be checked by diffing.

The author's algorithms are preserved. Section A lists everything that changes what the code *does*;
section B lists refactoring that does not; section C lists what was added. Entries A1-A18 do not change the
numerics of a conversion that worked in the original code. Entries A19-A24 (release defaults, 2026-12-14)
do: with the defaults the exported mask models and, on machines where the probe fails, the per-token cache
writer differ from the author's. `reproduce2025=True` / `--reproduce-2025` (A21) restores the author's
graph choices exactly; it does not undo A1-A18.

## A. Behaviour changes

| # | Where | Before | After | Reason |
| --- | --- | --- | --- | --- |
| A1 | `Converter.convertAll` | Converted `emb`, decoders, caches, masks. `convertHead()` existed but was never called. | Also calls `convertHead()` when `integrateHead=False`, and writes `anefactory_meta.json`. | With a separate head the runtime loads `head`; the set was incomplete. |
| A2 | `Converter.convertHead` | `lastEmb` fixed shape `(1, 1, hidden)`. | Enumerated `(1, 1, hidden)` and `(1, 64, hidden)`. | A `LAST`-mode prefill decoder returns 64 slots, which the runtime's prefill path hands to the head; the fixed shape could not accept them. Verified by `test_separate_head_single_chunk`. |
| A3 | `ModelLoader.loadHeadFromSafeTensors` | Required pre-split **and** pre-palettized head keys (`lm_head_{1,2,3}.weight` plus `_COREML_` LUT buffers); the branch for ordinary checkpoints was disabled with `if False:`. | Uses pre-split keys if present, else splits `lm_head.weight`, else `model.embed_tokens.weight`; attaches LUT buffers only if all of them exist. | Needed for A1 with ordinary checkpoints. |
| A4 | `ModelLoader.loadTorchModel`, integrated head | `try: pre-split keys / except: model.embed_tokens.weight` (bare `except`); `lm_head.weight` was never considered. | Explicit key checks in the order pre-split keys, `lm_head.weight`, `model.embed_tokens.weight`. | For an *untied* checkpoint the original would have used the embedding matrix as the LM head. No change for tied checkpoints (Qwen3-0.6B) or pre-split ones. The second bare `except` (LUT buffers) became an explicit check as well; the message "head no LUT, ptq needed." is kept. |
| A5 | `ModelLoader.loadTorchModel` | `load_state_dict(strict=False)`, result ignored. | Raises `ValueError` if any key is missing or unexpected, except the unused `head.*` of non-integrated chunks. | Norm weights are initialised with `torch.rand`; a silently missing key would produce a wrong model without any message. |
| A6 | Config class | `LlamaConfig.from_pretrained` in `Converter.__init__`, `loadEmbFromSafeTensors`, `loadHeadFromSafeTensors`; `Qwen3Config` / `Gemma3Config` in `loadTorchModel`. | `load_config()`: `Qwen3Config` for qwen3, `Gemma3Config` for gemma3, everywhere. | Removes the "model of type qwen3 to instantiate a model of type llama" mismatch. The fields read are identical. |
| A7 | Single bucket, `seqLens=[64]` (the constructor default) | Conversion failed: `ct.EnumeratedShapes` needs two shapes (empty prefill table, one-entry `prefillCache` table). | Prefill decoders are skipped (a message is printed) and `prefillCache` gets a fixed shape. | Makes the default convertible. Note README limitation 3: such a set runs on CPU/GPU but not under CPU_AND_NE on macOS 26.5.2. |
| A8 | Two buckets, `seqLens=[64, L]` | Conversion failed for the same reason (one-entry prefill table). | The prefill decoder is exported with the fixed shape for `L`. | Verified by `test_cli_two_buckets_palettized_and_compiled`. |
| A9 | `Converter.convertExtCache`, trace example | `example_position = torch.tensor(100)`. | `100` if the largest bucket is above 100, else `maxSeqLen - 1`. | Tracing indexed slot 100 of the state, which fails for a largest bucket of 100 or less. The value is only a trace example. |
| A10 | After every conversion with enumerated shapes | No check. | `assert_enumerated_shapes_preserved` raises if the shape tables in the saved spec differ from the requested ones. | Guards the assumption that replaced the coremltools hand-edit (README). Never fires for the final design. |
| A11 | `Converter.convertExtCache` | No check. | Runs `check_ext_cache_write` once (a miniature probe model) and prints a warning if the chosen cache-writer variant does not write to the requested slot on the conversion machine. | README limitation 1. Output files are unaffected. (Since A20 the same probe also decides the default `auto`.) |
| A12 | Custom torch ops | `registerOps()` (about 260 lines registering `voila::*` ops with torch and coremltools) was called from `convertDecoders` and `convertCaches`. | Not called; the code is not part of the package. | None of the ops is used by the final Qwen3/Gemma graphs (plain tensor slicing since August 2025). They remain in `legacy/anefactory-final-original/converter.py`; the DAC decoder experiment still needs them. |
| A13 | Console output | Debug prints in conversion and loading. | A subset is kept (`convertEmb`, `Trace Completed`, compile messages). | Noise only. |
| A14 | Paths | `constants.py` and several functions contained absolute paths of the author's machine. | No paths in the package; CLI arguments and environment variables (`ANEFACTORY_MODEL`, `ANEFACTORY_OUT`, and the `ANEFACTORY_*` variables of the perplexity harness). | Release requirement. |
| A15 | `perplexity_evaluator.py` | Paths hard-coded; `datasets`, `tqdm`, model classes imported at module import; `logits.view(...)`. | Paths as arguments / environment variables; lazy imports; `reshape` instead of `view`; the pure parts split out as functions (`calculate_perplexity`, `swift_logits_from_json`, `DataProcessor.prepare`). | Importable without the evaluation extras; same arithmetic. Not re-run (see its docstring). |
| A16 | numpy | July requirements pinned 2.3.1. | `numpy < 2.3` (2.2.6 tested). | coremltools 8.3.0 cannot convert the ext decoder with numpy 2.3 (README limitation 5). |
| A17 | `convertModel="llama"` | `ModelLoader` still had a Llama 3 branch that imported `llama3ne.attention` (modules written for the superseded Conv2d interface; whether that branch still worked with the final converter is not known, no run is recorded). | `ValueError("unsupported model ...")`; supported: `qwen3`, `gemma3`. | The Llama 3 modules belong to the superseded design and are kept in `experiments/llama3_old_path/`. |
| A18 | Argument checks | `assert first_seqLen==64` and the `splitLayerSizes` sum check only. | Additionally: duplicate entries in `seqLens` raise `ValueError` (duplicates would produce duplicate enumerated shapes); unknown values for the new options raise `ValueError`. | Fail early with a message. |
| A19 | Default prefill mask (`Converter(maskVariant=...)`, `--mask-variant`, also `TorchBackend` and `TriangularMaskGenerator`) | `"original"`: the author's generator, which is not an exact permutation of the causal mask (tokens `1..N-2` cannot attend token 0, token 0 attends later tokens, NaN for a one-token prompt). | `"permuted"`: the exact transposition `(0 N-1)` of the causal mask. `"original"` stays selectable and is selected by `reproduce2025`. | With the original mask the pipeline does not reproduce the reference model (max abs logit error 1.4-4.8 on the tiny test model, TESTED_VERSIONS.md section 3); with the exact mask it does (section 1). Model names, inputs, outputs and shapes are identical, so the runtime is unaffected. |
| A20 | Default per-token cache writer (`extCacheVariant`, `--ext-cache-variant`) | `"slice_update"`: the author's writer, exported unconditionally; a probe only printed a warning (A11). | `"auto"`: when the cache writers are converted, the probe (`check_ext_cache_write`) runs the author's writer on the conversion machine under CPU_AND_NE and CPU_ONLY; `slice_update` is exported if it wrote the requested slots under both, otherwise (or if the probe cannot run) `where`. The exported variant is probed too. Choice and probe results are printed and stored in `anefactory_meta.json`. `"slice_update"` and `"where"` stay selectable. | On macOS 26.5.2 the author's writer stores every token in slot 0, so token-by-token decoding is wrong from the third token. `auto` keeps the author's graph wherever it works. Caveat: the probe tests the conversion machine, not the target device (README). |
| A21 | New `reproduce2025` argument / `--reproduce-2025` flag | (none) | Exports the author's 2025 graph choices: `maskVariant="original"`, `extCacheVariant="slice_update"`, float16; prints a warning listing the known defects to stderr; metadata `"reproduce2025": true` plus `knownDefects`. A conflicting explicit variant or precision raises `ValueError` (CLI: exit with an error). The other constructor defaults never changed and need no override; `nbits` is not touched (8, as in the final commit). | Faithful reproduction of the 2025 runs (`../data/`) while the defaults are correct. |
| A22 | Tokenizer files | Not copied; the July readme told the user to copy `tokenizer.json` by hand, and the runtime documentation said "the original converter does not copy them". | `convertAll()` (and the CLI, also with `--only`) copies `tokenizer.json` and `tokenizer_config.json` from the checkpoint into the output directory, plus `special_tokens_map.json`, `chat_template.jinja`, `chat_template.json` when present; prints a warning if one of the two required files is missing; lists the copied files in the metadata. | These are the files the Swift runtime loads besides the models (`runtime/Sources/VectorSpace/ModelLoader.swift`, `Tokenizer.swift`). |
| A23 | `anefactory_meta.json` | Fields `maskVariant`, `extCacheVariant` = the constructor arguments. | `extCacheVariant` is the variant actually exported (`null` until the cache writers were converted, e.g. with `--print-meta` or `--only emb masks`); new `extCacheVariantRequested`, `extCacheSelection`, `extCacheProbe`, `reproduce2025`, `knownDefects`, `tokenizerFiles`, `tools.anefactory`. | Records what was exported and why. The Swift runtime does not read this file. |
| A24 | Console output after a CLI conversion | `artifact set written to <dir>`. | Additionally one line with the mask variant, the exported cache writer and the reason. | The choice of `auto` must be visible. |

## B. Refactoring without behaviour change

* Flat scripts became the package `anefactory` (src layout): `NEModels.py` -> `ne_models.py`,
  `ModelLoader.py` -> `model_loader.py`, `converter.py` -> `converter.py` + `cache_models.py` + `masks.py`
  + `palettization.py`; the safetensors reader was extracted from `ggufML.py` into
  `safetensor_loader.py` (the GGUF importer itself stays in `legacy/`).
* The cache-writer modules and the mask generator were local classes inside converter methods; they are
  module-level classes now, with the same `forward` bodies.
* Removed code that the final path never executes: the unused matmul `RotaryEmbedding`; in
  `Qwen3NEAttention` the per-head projection modules `q_heads_proj / k_heads_proj / v_heads_proj`, the
  `elif False:` branch that used them, and the loader helpers that filled them
  (`_split_attention_weights_to_heads`, `_split_attention_coreml_compression`); the July "combined" shape
  tables (`PhaseType`), `convertRotaryEmb`, `palettize_torch_model`, `convertCache`,
  `combineMultifunctions`. The unused modules were never part of a traced graph, so
  exported models are unchanged.
* `Converter.compile_mlpackages` now returns the list of compiled paths (it returned nothing).
* The compression blocks of `convertEmb / convertDecoder / convertHead` moved to `palettization.py` with
  unchanged parameters (Route A: `nbits=8`, `weight_threshold=512`; embedding `nbits=8` without threshold;
  Route B embedding: `mode="unique"`, `granularity="per_grouped_channel"`).
* Head weights are cast to float32 when read.
* Docstrings and comments were added throughout; they cite the author's notes for the reasons and say
  "reason not recorded" where there is none.

## C. Additions (not in the original)

* `Converter` keyword arguments: `nbits` (Route A bit width, default 8 as in the original),
  `compression` (`"ptq"`, `"pre"`, `"none"`; `"none"` = dense fp16, used by the tests; default derived from
  `ptq` as in the original), `maskVariant` (`"permuted"` default since A19, `"original"`), `extCacheVariant`
  (`"auto"` default since A20, `"slice_update"`, `"where"` = workaround writer), `computePrecision`
  (default float16 as in the original), `reproduce2025` (A21).
* `anefactory_meta.json` next to the models.
* `convert.py` (command line), `inference.py` (Python port of the Swift runtime's prefill / decode /
  bucket-hop protocol with a Core ML and a PyTorch backend; it replaces `Qwen3InferenceHelper.py`, which
  drove an older model interface), `coreml_patches.py`, `vendor/` (see THIRD_PARTY.md), the test-suite.
* `masks.py`: Python mirrors of the runtime helpers (`select_context_window_index`,
  `pad_and_swap_token_ids`, `swapped_position_ids`, `ext_mask`).

## Deliberately NOT changed

`-inf` masks; the original mask generator itself (including its deviation from a permuted causal mask and
the NaN row for one-token prompts; it is no longer the default, A19, but is kept verbatim and selectable);
the author's `extCache` graph itself (no longer exported unconditionally, A20); the `1e-5` clamp and
missing epsilon in the log-domain RMSNorm; fp16 `inv_freq` and fp16 position ids; the literal padding id 0;
the 64-slot prefill output; Gemma 3 without local-attention handling. All are documented under "Known
numerical risks" / "Known limitations" in the README and pinned by tests.

## Scrubbing of copied material (`legacy/`, `experiments/`)

Applied mechanically to every copied file: access tokens -> `<REDACTED_TOKEN>`; home-directory paths ->
`<HOME>`; external-volume paths -> `<VOLUME>`; per-user temporary directories -> `<TMPDIR>`; UUIDs -> `<UUID>`;
device identifiers -> `<DEVICE_ID>`; e-mail addresses -> `<EMAIL>`; the author's name -> `author`; a
personal Hugging Face namespace -> `<HF_USER>`. Notebook outputs were kept except: three outputs of
`outetts.ipynb` that contained voice-profile data derived from a recording of a real person (replaced by
a one-line note), widget views, and HTML renderings (the `text/plain` form is kept). Notebook metadata was
reduced to a generic kernel spec. Not copied at all: the voice-profile JSON, the configuration profile,
the device performance reports with identifiers, `temp.ipynb` (an unrelated personal file utility), the
empty `gguf.ipynb`, and the two third-party files that `../quantization/vendor/` already carries
(`k_means.py`, `modeling_qwen3.py`).

## License headers (2026-12-14, after review)

Comment-only change; no code changed. Every first-party source file in `src/`, `tests/` and `experiments/` (not `legacy/`) now begins with
`Copyright 2025-2026 VoilaTech K.K.` and `SPDX-License-Identifier: Apache-2.0` (after a shebang or a
`swift-tools-version` line, which must stay first). Files that carried `Copyright 2025 voilatekku`
now name VoilaTech K.K., the holder given in `NOTICE`. Files copied or derived from other projects
keep their upstream headers and are listed in `THIRD_PARTY.md`.


## Documentation after review (2026-12-14)

* `requirements.lock` (new): the complete package list of the environment in which the 2026-12-14 test
  sessions ran. Nothing installs from it automatically; `requirements.txt` is unchanged. Installing from it
  and running `pytest -m "not slow"` was checked in a review run (2026-12-14); the slow suite was not run
  from it.
* `TESTED_VERSIONS.md`: notes on the transitive dependencies and on Core ML's persistent e5rt bundle
  cache and its stderr messages.


## Second review round (2026-12-14)

* `tests/test_state_write_probe.py` (new, slow): a functional canary that converts one stateful model
  writing into its own state at a runtime index and reads the state back (CPU_ONLY and CPU_AND_NE). On
  macOS 26.5.2 both cases are explicit xfails: the writes land in slot 0, as with the separate
  `slice_update` writer. No converter code changed; the release defaults are unchanged.
* `tests/results/make_audit_summary.py` and `tests/results/audit_summary.csv`: the header comment says
  "generated by make_audit_summary.py" instead of "transcribed from" (the file is generated); values
  unchanged.
* `TESTED_VERSIONS.md`: review sessions C and D (one sporadic wrong result each), the new canary, the
  description of `audit_summary.csv`; `README.md`: how to read a single sporadic failure, and the numpy
  note narrowed to the one version tried (2.3.1).
