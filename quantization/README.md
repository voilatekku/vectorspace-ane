# Quantization experiments: torch-side palettization for the ANE

This directory holds the weight-compression experiments that fed the converter: look-up-table
(LUT) palettization of Qwen3-architecture checkpoints **in PyTorch, before Core ML conversion**,
using coremltools' torch-side palettizers with a small patch. It is a cleaned-up copy of a
private experiment repository ("VSQuant", 24 commits, 2025-07-12 to 2025-09-05).

It is published as a record of what was tried, with the code needed to re-run it. It is not a
polished library, and two defects found while preparing the release are documented rather than
silently fixed (see [Known issues](#known-issues-in-the-as-run-pipeline)).

No model weights, no calibration data and no new measurements are included.

## Contents

| Path | What it is |
| --- | --- |
| `scripts/palettize_skm.py` | Sensitive k-means (SKM) palettization, the main route. Script form of `notebooks/w8a8New.ipynb`. |
| `scripts/palettize_ptq.py` | Data-free k-means palettization. Script form of `notebooks/ptq.ipynb`. |
| `scripts/inspect_checkpoint.py` | Lists the Core ML compression metadata stored in a palettized `model.safetensors`. |
| `scripts/apply_patches.py` | Installs / reports / reverts the two library patches (replaces the original copy scripts). |
| `patches/` | The library modifications as unified diffs against the exact upstream versions. |
| `vendor/` | The same modifications as complete modules, with upstream licence headers and licence texts. |
| `notebooks/` | The two original notebooks, scrubbed of credentials and local paths. |
| `tests/` | Offline consistency and smoke tests (tiny random models; no pretrained weights). |
| `requirements.in`, `requirements.txt` | The original dependency list and its `pip-compile` lock (Python 3.11). |
| `CHANGES.md`, `THIRD_PARTY.md` | Every difference from the original files; origin and licence of third-party code. |

## Two palettization routes, and where this one sits

The converter (`../converter/`) can produce palettized Core ML models in two ways, selected by its
`ptq` flag:

* **Route A, `ptq=True`: palettize after conversion.** The model is converted in fp16 and then
  `coremltools.optimize.coreml.palettize_weights` clusters each weight tensor (per-tensor k-means;
  8-bit in the final code, 6-bit earlier). Nothing in this directory is involved.
* **Route B, `ptq=False`: palettize in PyTorch first.** The checkpoint is palettized here, saved
  as safetensors with Core ML compression metadata, and the converter's loader re-attaches that
  metadata so that `coremltools.convert` emits already-palettized constants. This directory is
  the first half of Route B.

Which route produced the models that were tested on device or shipped is not recorded anywhere in
the original repositories.

## Route B, step by step

1. **Patch the model class** so the LM head exists as three `nn.Linear` pieces
   (`lm_head_1/2/3`, the vocabulary split in thirds). The converter exports the head as three
   pieces, so they have to be separate modules to get their own LUTs.
2. **Load the checkpoint** with `Qwen3ForCausalLM.from_pretrained` and copy the rows of
   `lm_head.weight` into the three pieces (`loadHeadsweight`).
3. **Compute sensitivities**: for each calibration conversation, back-propagate the model's
   language-model loss; coremltools accumulates squared gradients per weight (a diagonal Fisher
   estimate) and normalises them.
4. **Cluster**: for every `Linear`/`Embedding` weight, for every group of `group_size` output
   channels, run 1-D k-means with `2**n_bits` centroids, each weight weighted by its
   sensitivity. This is where the coremltools patch matters (next section).
5. **Save** with `save_pretrained(..., safe_serialization=True)`. Each palettized module `M`
   now has, besides `M.weight` (already replaced by centroid values), the buffers
   `M._COREML_/weight/lut` and `M._COREML_/weight/compression_type`, and the model has
   `_COREML_/metadata_version`.

### Exact configuration (last committed state, 2025-09-05)

| Setting | Value | Source |
| --- | --- | --- |
| Palettizer | `coremltools.optimize.torch.palettization.SKMPalettizer` | notebook cell 4 |
| Bit width | 4 (`N_BITS = 4`), 16 LUT entries | cell 2 |
| Granularity, body | `per_grouped_channel`, `group_size=32`: one LUT per 32 output channels (rows) | cell 4 |
| Embedding (`model.embed_tokens`) | same global setting (4-bit, group 32); its exclusion is commented out | cell 4 |
| `lm_head_1`, `lm_head_2` | 4-bit, `per_grouped_channel`, `group_size=35` | cell 4 |
| `lm_head_3` | 4-bit, `per_grouped_channel`, `group_size=46` | cell 4 |
| `lm_head` (un-split) | excluded (`None`); unused by the patched `forward` | cell 4 |
| Calibration samples | 512 (`SAMPLE_N`), i.e. `train[:512]` of the calibration dataset | cells 2, 4 |
| `MAX_SEQ_LEN` | 512, but without effect (see known issues) | cells 2, 4 |
| Workers | 1 sensitivity worker, 10 k-means worker processes | cell 2 |
| Model | `Qwen3-1.7B` from a local directory (Qwen3-4B one commit earlier, Qwen3-0.6B before that) | cells 2, 3 |
| Device | `device_map="auto"` | cell 4 |
| Environment | Python 3.11.8; `transformers==4.53.2`, `datasets==4.0.0`, `coremltools` 8.3.0; torch 2.7.1 in the lock file, 2.8.0 in the logs from August and September 2025 | `requirements.txt`, notebook outputs |

Why 35 and 46: a group size must divide the number of rows. The vocabulary has 151,936 tokens;
151,936 // 3 = 50,645 = 35 x 1,447 rows for the first two pieces, and the third gets the
remainder, 50,646 = 46 x 1,101 rows. 32 divides neither. (Arithmetic checked; the reasoning is
ours, the notebook does not comment on it.) 32 does divide every body layer and the embedding
(151,936 = 32 x 4,748), and it lets the converter split a projection's LUTs along attention-head
boundaries (head dimension 128 = 4 groups of 32).

`scripts/palettize_skm.py` has these values as defaults.

### Timeline of committed configurations

Dates are git commit dates of the original repository unless stated otherwise. The notebook was
edited and re-run between commits, so the committed states lag the experiments; for instance a
checkpoint named `...-E4G32` was evaluated on 2025-08-31, before any commit palettized the
embedding in PyTorch.

| Date | State |
| --- | --- |
| 2025-07-11 | The coremltools `k_means.py` patch is first committed (in the converter's repository; byte-identical copy here from 2025-07-12 on). |
| 2025-07-12 | Repository created: patched `k_means.py`, `modeling_qwen3.py` with the three-way head (upstream attention dispatch), copy scripts, first SKM notebook. Committed config: Qwen3-0.6B, `N_BITS=3`, per-tensor LUTs, 1 calibration sample, 4 k-means workers, embedding and `lm_head` excluded. A saved output of that day shows a 4-bit per-tensor result: `q_proj.weight` `[2048, 1024]` with LUT shape `[1, 1, 16, 1]`. |
| 2025-08-18 | `ptq.ipynb` added (data-free route, OuteTTS 1.0 0.6B, 6-bit, group 32). The outputs kept in the notebook carry log timestamps 2025-08-19 20:47 to 20:49. |
| 2025-09-01 | `N_BITS=4`, 512 samples, body `per_grouped_channel` group 32; head pieces 3-bit per-tensor; embedding excluded. `modeling_qwen3.py` now forces eager attention. Saved output: an MPS out-of-memory error. |
| 2025-09-02 to 09-03 | Per-head Q/K/V projection variant is the active model file; a saved run (log time 2025-09-03 01:36) uses 1 sample and `MAX_SEQ_LEN=5`, and its saved output ends after the sensitivity pass. On 09-03 19:39 the per-head call is commented out and the variant is parked as `modeling_qwen3_ext.py`. |
| 2025-09-04 | `N_BITS=8`, 512 samples, 10 k-means workers; head pieces grouped (35 / 35 / 46); embedding no longer excluded. |
| 2025-09-05 | `N_BITS=4`; model switched to Qwen3-4B, then Qwen3-1.7B; a cell uploads the result to a private Hugging Face repository. Last commit. |

## What the "P4G32-H4-E4G32" names mean

Checkpoint directories and the perplexity notes use compact labels. The scheme is the author's
shorthand and is not documented in the original repositories; this is our reading, checked
against the configurations above:

| Token | Meaning |
| --- | --- |
| `P<n>` | **P**alettized body (the decoder layers' linear weights) with `n`-bit LUTs. |
| `G<k>` | Per-**g**rouped-channel granularity with group size `k`: one LUT per `k` output channels. Without `G`: one LUT per tensor. |
| `H<n>[G<k>]` | LM-**h**ead pieces at `n` bits, per-tensor or grouped. Older notes write `Head P3` (3-bit per-tensor heads, as in the 2025-09-01 commit). |
| `E<n>[G<k>]` | Token **e**mbedding at `n` bits. Older notes write `Emb P4 post` / `Emb P6 post`: the embedding was left alone in PyTorch and palettized *post*-conversion on the Core ML side. |
| `0.6B`, `0.6` | Qwen3-0.6B. |

So `0.6B-P4G32-H4-E4G32` is Qwen3-0.6B with a 4-bit, group-32 body, 4-bit per-tensor head pieces
and a 4-bit, group-32 embedding; `P8` is 8-bit.

Two labels cannot be matched to a committed configuration: `H4G32` (no committed configuration
uses group size 32 for the head pieces, and 32 does not divide their row counts; it may be loose
shorthand for the 35/35/46 grouping) and `0.6-P8 Torch` (it may be the `N_BITS=8` state of
2025-09-04, or Route A's 8-bit setting).

For reference, the entries of the author's perplexity notes that use these labels, verbatim
(median / mean per-conversation perplexity; entries added between 2025-08-30 and 2025-09-07; the
evaluation method belongs to the converter's documentation):

| Label as written | Median | Mean |
| --- | --- | --- |
| `0.6B torch` (unquantized) | 5.10917854309082 | 9.09541586379415 |
| `P4G32, Head P3, Emb P4 post` | 6.3273115158081055 | 12.116944713690847 |
| `P4G32, Head P3, Emb P6 post`, Swift | 6.364227294921875 | 12.382327155863985 |
| `P4G32, Head P3, Emb P6 post`, "In Pytorch" | 5.798782110214233 | 10.665303082466126 |
| `0.6B-P4G32-H4-E4G32`, Torch | 5.5485310554504395 | 9.803707110881806 |
| `0.6B-P4G32-H4-E4G32`, Swift | 5.823635101318359 | 10.894673600341335 |
| `0.6B-P4G32-H4G32-E4G32` | 5.484589099884033 | 9.802096053807423 |
| `0.6-P8 Torch` | 5.086905479431152 | 8.914860647134107 |

## Calibration data, and its overlap with the evaluation set

Calibration uses the Hugging Face dataset `neuralmagic/LLM_compression_calibration`, split
`train[:N]` with `N = SAMPLE_N` (512 in the committed configurations from 2025-09-01 on, 1 in
the earlier ones). Each conversation gets an empty user turn appended, is rendered with the
tokenizer's chat template, loses its last 13 tokens, and is fed whole (batch size 1).

**The perplexity evaluation uses the same data.** The evaluator takes the first 100 usable
conversations of the same `train` split. With the dataset as published at the time of this
release (10,000 rows) those are exactly rows 0 to 99, so every evaluated conversation is inside
the calibration set whenever `N >= 100`. The perplexity numbers of SKM-palettized checkpoints
therefore measure fit to data the palettizer's sensitivities were computed on, not held-out
quality, and should be presented with that caveat. Three qualifications:

* How many samples the *evaluated* checkpoints were calibrated with is not recorded (they predate
  the commit that set 512).
* The overlap does not affect the unquantized reference or anything palettized without
  calibration data (Route A, the data-free route).
* Even with full overlap, calibration only shapes the per-weight importance used by k-means; no
  weights are trained on the data.

For orientation, with today's dataset and the Qwen3-0.6B tokenizer the 512 calibration items
have 20 to 1,990 tokens (median 262.5; 102 of them longer than 512 tokens), and 99 of the 100
evaluation conversations pass the evaluator's 1,980-token limit. These are properties of the
data, computed while preparing the release; the dataset revision used in 2025 is not recorded.

## The two library patches

Route B needs one file replaced in each of two installed packages. The original repository did
this with copy scripts that overwrote the installed files; here the same change is available as
a diff (`patches/`), as a complete module (`vendor/`), and through `scripts/apply_patches.py`,
which copies the vendored module over the installed one, keeps a `.orig` backup and can undo it.

Why not patch at import time: coremltools runs k-means in worker processes started with the
`spawn` method. Workers import `coremltools.optimize.torch._utils.k_means` afresh from
site-packages, so an in-memory patch in the parent would silently not apply to them.

### coremltools: weighted fast path in `k_means.py`

* Upstream: coremltools **8.3.0** (git tag `8.3`), `coremltools/optimize/torch/_utils/k_means.py`.
  The wheel's file, the tag's file and the file at commit `1c0e5cb` (2025-06-12) are identical.
* Diff: `patches/coremltools-8.3.0-k_means-weighted-fast-path.patch`.
* What it does: upstream has a fast mode for *unweighted* 1-D k-means (cast to fp16, round to
  `rounding_precision` = 4 decimals, cluster only the unique values). The importance-weighted
  branch used by SKM lacked it and clustered every weight individually. The patch adds the
  same fast mode to the weighted branch, summing the importance of all weights that share a
  rounded value. Because of the fp16 cast and the rounding, results are not bit-identical to
  upstream's weighted path; on inputs that the cast and rounding leave unchanged the two reach
  the same weighted cost (tested).
* It also adds three debug `print` calls, all in the *unweighted* branches. They are kept so
  that the vendored file is exactly what was run. They do not fire in the SKM route; in the
  data-free route they print two lines per clustered block (10,752 pairs in `ptq.ipynb`).

### transformers: three-way LM head in `modeling_qwen3.py`

* Upstream: transformers **v4.52.4**, `src/transformers/models/qwen3/modeling_qwen3.py`
  (the file is byte-identical in v4.52.0 through v4.52.4).
* **Version mismatch, as run:** the setup script installed `transformers==4.53.2` and then
  overwrote that file with the patched 4.52-era file. 4.53 had rewritten the file (new masking
  utilities), so the diff does not apply to 4.53.2; the replacement as a whole does work there,
  which is what the tests exercise. `apply_patches.py` reproduces this.
* Diff: `patches/transformers-4.52.4-qwen3-three-way-head.patch`. Two changes:
  1. `Qwen3ForCausalLM` gains `lm_head_1/2/3` and returns the concatenation of their outputs
     in place of `lm_head`'s (the test checks exact weight slices and agreement of logits within float32 rounding error).
  2. The block that dispatches to non-eager attention implementations is commented out, so the
     eager attention function is always used. This has a side effect, see known issues.
* Variant: `patches/transformers-4.52.4-qwen3-three-way-head-per-head-qkv.patch` /
  `vendor/transformers/modeling_qwen3_ext.py` additionally gives every attention head its own
  `nn.Linear` for Q, K and V and keeps the upstream attention dispatch. Experimental, see below.

### Duplicated files

`k_means.py` and `modeling_qwen3.py` also exist in the converter's original repository. The
`k_means.py` copies are byte-identical. The `modeling_qwen3.py` copies differ in one respect:
the converter's copy keeps the upstream attention dispatch, this directory's copy comments it
out. If `../converter/` ships its own copies, the ones under `vendor/` here are the reference
for the experiments in this directory.

## Known issues in the as-run pipeline

Found by reading and by the tests in `tests/` while preparing this release. The default
behaviour of `palettize_skm.py` reproduces the experiments, including items 1 and 2, and prints
a notice saying so; `--corrected-calibration` switches both off. The corrected mode was written
for this release and has only been run on tiny random models.

1. **The calibration forward pass is not causal.** With the default attention implementation
   (`sdpa`), the 4.52-era model code builds no explicit causal mask and relies on
   `scaled_dot_product_attention(is_causal=True)`. The patch forces the eager attention
   function, which receives no mask and attends to future tokens. `is_causual=True` in the
   loss call is not an argument the model knows and has no effect. Consequence: sensitivities
   were computed with bidirectional attention. This applies to the committed state from
   2025-09-01 on (except 09-02 to 09-03, when the per-head variant with upstream dispatch was
   active). Whether the checkpoints evaluated on 2025-08-30/31 were made with this file or with
   the earlier, unaffected one cannot be determined. The converter repository's copy of the
   file keeps the upstream dispatch and is not affected; note that the perplexity evaluator's
   PyTorch reference path imports `modeling_qwen3` from the installed transformers package, so
   it ran with whichever copy was installed in that environment, which is not recorded.
2. **The loss targets are shifted twice.** The data iterator already yields
   `input_ids = tokens[:-1]`, `labels = tokens[1:]`, and the Hugging Face loss shifts labels
   once more, so position *t* is scored against token *t+2*.
3. **`think=False` does nothing.** The Qwen3 chat template's switch is `enable_thinking`. The
   calibration text therefore ends with a plain assistant prompt (no empty `<think>` block),
   and the fixed 13-token trim, which matches the evaluator's template tail exactly, here
   removes the 9 tail tokens plus the last 4 tokens of the real conversation (three content
   tokens and the closing `<|im_end|>`).
4. **`MAX_SEQ_LEN` is not applied.** The length test is `len(tensor)` on a `[1, T]` tensor,
   which is always 1; conversations are used at full length.
5. **Tied embeddings are assumed.** The un-split `lm_head` is excluded and unused. This only
   works because Qwen3 0.6B / 1.7B / 4B tie `lm_head.weight` to the embedding; with an untied
   head coremltools' sensitivity step fails on a missing gradient. A consequence of the tie:
   the embedding's sensitivities come from the input side only.
6. **The head pieces alias `lm_head.weight`** (views, not copies) in the SKM notebook; the
   data-free notebook clones them. Kept as found in each script.
7. **An unrecorded local edit existed.** A saved output of 2025-09-03 contains lines of the
   form `XXX <parameter name>` that no file in the repository prints, so the installed
   coremltools had at least one more debug edit that was never committed.
8. **Group sizes 35 / 35 / 46 are vocabulary-specific** (151,936 tokens). Other vocabularies
   need `--head-group-sizes`.

Issues 1 and 2 affect only the importance weights given to k-means, not the weights being
clustered; how much they change the resulting LUTs or model quality was not measured.

## What never left the experiment stage

* **Activation quantization (W8A8).** Despite the notebook name `w8a8New`, nothing in this
  directory quantizes activations. The only activation-quantization trial is a notebook in the
  converter's original repository: `coremltools.optimize.coreml.linear_quantize_activations`
  (`linear_symmetric`, uint8) applied to an MLP-only test package with input `[1, 64, 1024]`,
  calibrated on a single sample of random noise, followed by int8 weight quantization, and
  separately 4-bit palettization with an 8-bit-quantized LUT and threshold pruning. Its opening
  note records that the QAT APIs' FX tracing cannot trace a transformer of this kind. The
  measurement notes contain single-layer timings for these variants, no accuracy figures, and
  no end-to-end activation-quantized model was produced.
* **Per-head Q/K/V palettization** (`modeling_qwen3_ext.py`, `--per-head-qkv`): tried on
  2025-09-02/03 with a one-sample run, then commented out. The converter's loader has code
  that splits a projection's LUTs along head boundaries instead.
* **The data-free route on OuteTTS** (`ptq.ipynb`): the notebook's last cell fails to find the
  saved file, and nothing records that this checkpoint was converted or used.
* **Block-wise linear quantization, vector (`cluster_dim`) palettization**: a comment in the
  converter's loader says per-block quantization did not work on the ANE, and a measurement
  note says `cluster_dim` appeared unsupported on the ANE. Neither is implemented here.

## How this connects to `../converter/`

The hand-over is the safetensors file:

```
model.layers.0.self_attn.q_proj.weight                             [2048, 1024]   centroid values
model.layers.0.self_attn.q_proj._COREML_/weight/lut                [64, 1, 16, 1] one 16-entry LUT per 32 rows
model.layers.0.self_attn.q_proj._COREML_/weight/compression_type   [1]            value 2 = palettization
_COREML_/metadata_version                                          scalar
```

(shapes for Qwen3-0.6B at 4 bits, group 32). The converter does not use the Hugging Face model
class; it builds its own ANE-oriented modules. Its safetensors loader therefore looks, for every
weight it loads, for the matching `..._COREML_/weight/compression_type` and `.../lut` entries
(and an optional `.../palettization_scale`), requires compression type 2, and registers them as
buffers on its own module, plus `_COREML_/metadata_version` on the model. The three head pieces
are handled explicitly; when their LUTs are missing the loader prints "head no LUT, ptq needed."
With those buffers present, `coremltools.convert` writes the weight as a palettized constant
(`constexpr_lut_to_dense`) instead of a dense one, so no clustering happens at conversion time.
`tests/test_coreml_contract.py` checks exactly this mechanism on a single linear layer.

On the converter side, Route B (`ptq=False`) leaves the decoder untouched after conversion and
re-expresses the embedding with `mode="unique"` palettization. The loader then expects LUT
entries for the attention projections of the decode models, so a plain, non-palettized
checkpoint is not a valid input for `ptq=False`.

## Running it

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/apply_patches.py apply        # overwrites two files in site-packages, keeps .orig
python scripts/apply_patches.py status

# main route (downloads the calibration dataset; needs the model's tokenizer)
python scripts/palettize_skm.py --model Qwen/Qwen3-0.6B --output ./out-skm
python scripts/inspect_checkpoint.py ./out-skm/model.safetensors --prefix lm_head

# data-free route
python scripts/palettize_ptq.py --model <qwen3-architecture checkpoint> --output ./out-ptq

python scripts/apply_patches.py revert
```

Memory: the committed notebook recorded an MPS out-of-memory error for Qwen3-0.6B with 512
samples on the author's machine; `--device-map cpu` avoids the MPS limit at the cost of time.

Tests (a few minutes; no network, no pretrained weights):

```bash
pip install pytest
python -m pytest tests                 # add  -m "not slow"  to skip the full-vocabulary case
```

`tests/test_patches.py` needs only Python and `patch`. The others need the pinned environment
with the patches applied and are skipped otherwise.

## What was and was not verified for this release

Verified by running (transformers 4.53.2, coremltools 8.3.0, torch 2.7.1, Python 3.11, macOS,
CPU): the patches reverse-apply to files with the recorded upstream hashes; the three-way head
and the per-head variant reproduce the unmodified model's logits; both routes run end to end on
tiny randomly initialised models, including through the command line with the real tokenizer
and calibration dataset, with one and with two spawned k-means workers (identical results), and
produce the metadata described above; re-attached metadata converts to palettized constants;
issues 1 to 5 above.

Not verified: any run on real pretrained weights; MPS or CUDA execution; that the scripts
reproduce the author's checkpoints bit for bit (those checkpoints are not available); the
converter's consumption of a checkpoint produced here; anything about model quality, size or
speed.
