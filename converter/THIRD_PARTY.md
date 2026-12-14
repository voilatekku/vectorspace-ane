# Third-party code in `converter/`

The release is licensed under Apache-2.0. The files below are copies of, or are derived from, third-party
sources and stay under their original licences. Each carries its upstream licence header or, where the
author's copy had none, a notice added for this release that names the origin.

## In the package (`src/anefactory/`)

| File | Origin | Licence | Status |
| --- | --- | --- | --- |
| `vendor/kmeans_weighted_fast_path.py` | coremltools 8.3.0, `coremltools/optimize/torch/_utils/k_means.py`: `KMeans._cluster_weights_1d` and `ParallelKMeans._prepare_worker_processes`. Copyright (c) 2024, Apple Inc. | BSD-3-Clause | Modified: fast path for the importance-weighted branch (the author's change, originally applied by overwriting the installed file); worker target replaced so that the patch reaches spawned workers. Applied at run time, version- and hash-checked. |
| `vendor/LICENSE-coremltools.txt` | coremltools 8.3.0 wheel, `LICENSE.txt` | BSD-3-Clause | Verbatim licence text for the two entries from coremltools |
| `coreml_patches.py`, function `_add_enumeration_keep_duplicates` | coremltools 8.3.0, `coremltools/models/neural_network/flexible_shape_utils.py`: `_add_multiarray_ndshape_enumeration_for_feature`. Copyright (c) 2017, Apple Inc. | BSD-3-Clause | Modified: de-duplication condition removed (the July 2025 hand-edit). Applied at run time, version-checked. Not used by the final conversion path. |
| `vendor/qwen3_split_head.py` | Hugging Face transformers, `src/transformers/models/qwen3/modeling_qwen3.py`. Copyright 2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team. | Apache-2.0 | Derived: a subclass that reproduces the author's modification (three-way LM head) of that file; head construction and the logits lines of `forward` come from the modified upstream file. |
| `ne_models.py`, `qwen3ne.py`, `gemma3ne.py` | The author's re-implementations of the Qwen3 / Gemma 3 blocks. They follow the structure of the corresponding transformers modeling files (rotary embedding set-up through `ROPE_INIT_FUNCTIONS`, `apply_rotary_pos_emb`, MLP, decoder layer, scaled word embedding) and reuse a few of their comments. | Apache-2.0 (same as the release) | Re-implementation; imports transformers at run time |

The complete modified upstream files as the author used them (coremltools `k_means.py`, transformers
`modeling_qwen3.py`) and patch files against the upstream versions are in `../quantization/vendor/` and
`../quantization/patches/`; they are not duplicated here.

## In `experiments/`

| File | Origin | Licence | Status |
| --- | --- | --- | --- |
| `llama3_old_path/llama3ne/modeling_llama.py` | Hugging Face transformers, `src/transformers/models/llama/modeling_llama.py`. Copyright 2022 EleutherAI and the HuggingFace Inc. team. | Apache-2.0 | Working copy kept by the author; upstream version not recorded (differs from 4.53.2). Upstream header unchanged; a notice was added above it. |
| `llama3_old_path/llama3ne/originals.py` | Same upstream file: `rotate_half`, `apply_rotary_pos_emb`, `repeat_kv`, `eager_attention_forward`, `LlamaAttention` | Apache-2.0 | Copied by the author without a header; the upstream header was added for this release. |
| `dac_decoder/DacDecoderNE.py` | Re-implementation of the decoder of the Descript Audio Codec (`dac/model/dac.py`, `dac/nn/layers.py`; https://github.com/descriptinc/descript-audio-codec) | MIT (upstream) | Re-implementation for Core ML with a weight loader; a notice was added. The copyright line in the notice ("Copyright (c) 2023-present, Descript") was written from memory of the upstream LICENSE and should be checked against it before publication. |
| `notebooks/speculative_sampling_module.ipynb` | `_speculative_sampling` in Hugging Face transformers, `src/transformers/generation/utils.py` | Apache-2.0 | Adapted into `nn.Module` form; a notice cell was added. |
| `notebooks/*.ipynb` (outputs) | Saved cell outputs contain log lines, warnings and tracebacks printed by coremltools, transformers, PyTorch, OuteTTS, Whisper and lm-eval | respective licences | Output text, not source code |

## In `legacy/`

`legacy/vscoreml-2025-07/` and `legacy/anefactory-final-original/` are the author's code. The July
snapshot follows the Conv2d / einsum recipe published in Apple's `ml-ane-transformers`; no file of that
project was found copied in it (no licence headers, no `ane_transformers` imports). `requirements.txt`
there is a `pip-compile` lock listing third-party packages by name and version only.

## Dependencies (not vendored)

coremltools (BSD-3-Clause), PyTorch (BSD-3-Clause), transformers (Apache-2.0), numpy (BSD-3-Clause),
safetensors (Apache-2.0), scikit-learn (BSD-3-Clause), pytest (MIT, tests only). Optional for the
perplexity harness: datasets (Apache-2.0), tqdm (MPL-2.0 / MIT). Models, tokenizers and datasets are
downloaded by the user under their own licences; none is included.
