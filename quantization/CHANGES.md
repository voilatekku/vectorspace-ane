# Changes relative to the original experiment repository

Source: the private repository "VSQuant" at its last commit (2025-09-05). The goal was to
change nothing about the algorithms. Every difference is listed here with before, after and
reason. "As run" means: what the experiments executed.

## File map

| Original | Here | Notes |
| --- | --- | --- |
| `k_means.py` | `vendor/coremltools/k_means.py`, `patches/coremltools-8.3.0-...patch` | Change 1 |
| `modeling_qwen3.py` | `vendor/transformers/modeling_qwen3.py`, `patches/transformers-4.52.4-qwen3-three-way-head.patch` | Change 1 |
| `modeling_qwen3_ext.py` | `vendor/transformers/modeling_qwen3_ext.py`, `patches/...-per-head-qkv.patch` | Change 1 |
| `copy_kmeans.py`, `copy_qwen3.py`, `setup.sh` | `scripts/apply_patches.py` | Change 2 |
| `commands.md` | removed | Change 3 |
| `w8a8New.ipynb` | `notebooks/w8a8New.ipynb` (scrubbed), `scripts/palettize_skm.py`, `scripts/inspect_checkpoint.py` | Changes 4, 5, 7 |
| `ptq.ipynb` | `notebooks/ptq.ipynb` (scrubbed), `scripts/palettize_ptq.py` | Changes 4, 6 |
| `requirements.in`, `requirements.txt` | same names | Unchanged, byte-identical |
| `.python-version` (`3.11.8`), `.gitignore` (`venv`) | not carried over | Python version is stated in the README; new `.gitignore` |
| (none) | `tests/`, `README.md`, `THIRD_PARTY.md`, `CHANGES.md` | New |
| (none) | `.gitleaks.toml` | New. Default gitleaks rules plus one allowlist entry for a false positive (the class name `Qwen3ForCausalLM` after the word "Tokenizer"). It applies when this directory is the scan target; a scan started at the repository root needs the same entry in a root-level configuration. |

## Behaviour changes

### 1. Vendored library files carry a provenance notice

* Before: `k_means.py`, `modeling_qwen3.py`, `modeling_qwen3_ext.py` were bare modified copies of
  upstream files.
* After: the same files with a comment block ("MODIFIED COPY ...") inserted directly after the
  upstream licence header. Nothing else differs; `tests/test_patches.py` checks that removing
  the block gives back the original bytes (sha256 recorded there).
* Reason: licence hygiene (Apache-2.0 section 4(b), BSD attribution) and traceability.
* Effect on behaviour: none (comments only). The three debug `print` calls in `k_means.py`
  are deliberately kept.

### 2. Installing the patches: `apply_patches.py` instead of copy scripts

* Before: `setup.sh` ran `pip install -U transformers==4.53.2 accelerate coremltools
  datasets==4.0.0` and then `copy_qwen3.py` / `copy_kmeans.py`, which copied the two files over
  the installed ones unconditionally, with no backup.
* After: dependencies are installed from `requirements.txt` by the user; `scripts/apply_patches.py
  apply` copies the vendored files to the same two destinations. Additions: a `.orig` backup of
  the file being replaced (first time only), a `revert` command, a `status` command that
  identifies the installed files by hash, a choice of the model-file variant
  (`--qwen3-variant three-way-head | per-head-qkv`), and a refusal to run when the installed
  package version is not coremltools 8.3.x or transformers 4.52.x / 4.53.x unless `--force`.
* Reason: make the step reversible and explicit; avoid overwriting a file of an incompatible
  library version.
* Effect on behaviour: the installed files end up identical to the as-run ones apart from the
  notice of change 1. New failure mode: version check.

### 3. `commands.md` removed

* Before: three lines: `chmod +x setup.sh`, `./setup.sh`, and a GitHub personal access token.
* After: file dropped; the two commands are superseded by change 2.
* Reason: the file's only remaining content was a credential.

### 4. Notebooks scrubbed

`notebooks/w8a8New.ipynb`:

* Cell 0 (empty markdown cell): now holds a release note.
* Cell 1: before, cloned the private repository with a personal access token embedded in the
  URL and ran `setup.sh`; after, a comment describing that and the equivalent steps. Its one
  saved output (a `git clone` error message) was dropped together with the command.
* Cell 5: Hugging Face token passed to `login(...)` removed (now `login()` with a comment); the
  account name in the upload target replaced by `<hf-user>`.
* Cells 3, 6, 8, 10: the external-volume model directory replaced by `<MODELS_DIR>`.
* Everything else, including the unrelated last cell, is unchanged. The notebook had no other
  saved outputs in its last commit.

`notebooks/ptq.ipynb`:

* A release-note markdown cell inserted at the top (cell numbers shift by one).
* Model directory replaced by `<MODELS_DIR>`, virtual-environment path by `<VENV>`, in sources
  and outputs (including the final traceback).
* 198 stdout outputs consisted only of two debug lines repeated once per clustered block
  (`elif (block_weight_flatten.dtype == _np.float16) or (` / `config.enable_fast_kmeans_mode`),
  10,752 pairs in total. Each such output was replaced by a one-entry placeholder stating how
  many repetitions it contained. File size goes from 1.25 MB to 0.15 MB.
* All log lines (timestamps, layer names, block counts, progress) and the error are unchanged.

Reason: credentials and personal identifiers must not be published; the repeated debug lines
carried no information beyond their count.

### 5. `palettize_skm.py` versus `w8a8New.ipynb` (cells 2, 3, 4, 6)

The functions `loadHeadsweight`, `loadAttentionHeadWeight`, `DecoderDataIterator`, `loss_fn`
and the palettizer configuration are transcribed without functional change, including the
behaviour listed under "Known issues" in the README. Differences:

| # | Before (notebook) | After (script) | Reason |
| --- | --- | --- | --- |
| a | Constants in cells (`SAMPLE_N`, `N_BITS`, `MAX_SEQ_LEN`, `SENSITIVITY_WORKDER_N`, `K_MEAN_N`), group sizes 32 / 35 / 46 inline, `device_map="auto"` inline | Command-line options with the same defaults | No hard-coded settings |
| b | `HF_MODEL` set twice, the second time to a path on an external volume; output saved to another hard-coded path | `--model` and `--output` are required arguments | No hard-coded paths |
| c | Tokenizer loaded from the global `HF_MODEL` | Loaded from `--model` | Same value, no global |
| d | A missing transformers patch surfaced as `AttributeError` on `lm_head_1`; a missing coremltools patch was silent | `check_patches()` stops with an explanatory message in both cases; `--allow-unpatched-kmeans` downgrades the second to a warning | Without the k-means patch the result differs (un-rounded, much slower path); it should not happen unnoticed |
| e | (none) | A one-paragraph notice on stderr in default mode pointing at the known issues | Honesty towards users of the as-run mode |
| f | (none) | `--corrected-calibration` (off by default): loads the model with `attn_implementation="eager"` and uses a loss with explicit next-token alignment | Optional remedy for known issues 1 and 2; new code, not what the experiments ran |
| g | Call to `loadAttentionHeadWeight` commented out | `--per-head-qkv` (off by default) performs that call | Keeps the parked experiment reachable without editing code |
| h | Commented-out padding code, commented-out `attention_mask`, the helper `add_attention_proj_config` (only referenced from commented-out code) and the unused locals `all_input_ids = []`, `all_labels = []` | Removed | Dead code; still visible in the notebook |
| i | `calibration_data` always built from the dataset | `palettize_model(..., calibration_data=...)` accepts any iterable of items | Lets the tests run without network; default unchanged |
| j | Cells 5, 7, 11 (upload to the Hugging Face Hub, display of the state dict, an unrelated speculative-decoding snippet) | Not ported | Not part of the route |

### 6. `palettize_ptq.py` versus `ptq.ipynb`

| # | Before (notebook) | After (script) | Reason |
| --- | --- | --- | --- |
| a | Model and output paths hard-coded; `n_bits=6`, `group_size=32`, `device_map="cpu"` inline | `--model`, `--output` required; the rest are options with the same defaults | No hard-coded paths |
| b | `headConfig = ModulePostTrainingPalettizerConfig(n_bits=6)` created but never used | Not created (a comment records it) | Dead code |
| c | Unused imports (`torch`, `Qwen2Tokenizer`, the SKM classes, `torch.nn.functional`) | Removed | Dead code |
| d | A missing transformers patch surfaced as `AttributeError` | Stops with an explanatory message | Usability |
| e | Last cell reads `lm_head_1._COREML_/weight/lut` from the saved file (and failed with file-not-found in the saved run) | Not ported; use `inspect_checkpoint.py` | That key cannot exist with this configuration (heads are excluded) |

### 7. `inspect_checkpoint.py` versus the inspection cells of `w8a8New.ipynb` (cells 8 to 10)

* Before: three cells printing all keys, the keys starting with `lm`, and the rank/shape of one
  projection's weight and LUT, for hard-coded files; cell 8 imported `constants` from another
  repository without using it.
* After: one script that lists every palettized weight with weight shape, LUT shape and
  compression type, with `--prefix` filtering. `--verify` is new: it counts distinct weight
  values per LUT group.

## Things deliberately not changed

* The patched `k_means.py` logic, including its debug prints and trailing whitespace.
* The modified Hugging Face model files, including the commented-out attention dispatch.
* The calibration data handling and loss (default mode), including `think=False`,
  `is_causual=True`, the 13-token trim, the ineffective length check and the doubly shifted
  labels.
* `loadHeadsweight` differs between the two notebooks (views in `w8a8New`, clones in `ptq`);
  each script keeps its notebook's version.
* The dependency pins.

## License headers (2026-12-14, after review)

Comment-only change; no code changed. Every first-party source file in `scripts/` and `tests/` (not `vendor/`) now begins with
`Copyright 2025-2026 VoilaTech K.K.` and `SPDX-License-Identifier: Apache-2.0` (after a shebang or a
`swift-tools-version` line, which must stay first). Files that carried `Copyright 2025 voilatekku`
now name VoilaTech K.K., the holder given in `NOTICE`. Files copied or derived from other projects
keep their upstream headers and are listed in `THIRD_PARTY.md`.

