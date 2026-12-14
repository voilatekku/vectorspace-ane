# Third-party code in `quantization/`

The release as a whole is licensed under Apache-2.0. The files below are copies of, or are
derived from, third-party sources and remain under their original licences. Original licence
headers are kept in every file; each modified file carries a "MODIFIED COPY" notice directly
below its header.

| File | Origin | Licence | Status |
| --- | --- | --- | --- |
| `vendor/coremltools/k_means.py` | [coremltools](https://github.com/apple/coremltools) 8.3.0 (git tag `8.3`, commit `07ffd86005e385d8eddfd22072836cfb457f7350`), `coremltools/optimize/torch/_utils/k_means.py`. Copyright (c) 2024, Apple Inc. | BSD-3-Clause | Modified (weighted fast path, three debug prints, provenance notice) |
| `vendor/coremltools/LICENSE.txt` | coremltools 8.3.0, `LICENSE.txt` | BSD-3-Clause | Verbatim |
| `vendor/transformers/modeling_qwen3.py` | [transformers](https://github.com/huggingface/transformers) v4.52.4, `src/transformers/models/qwen3/modeling_qwen3.py`. Copyright 2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team. | Apache-2.0 | Modified (three-way LM head, attention dispatch commented out, provenance notice) |
| `vendor/transformers/modeling_qwen3_ext.py` | same upstream file | Apache-2.0 | Modified (three-way LM head, per-head Q/K/V projections, provenance notice) |
| `vendor/transformers/LICENSE` | transformers, `LICENSE` (taken from the 4.53.2 wheel) | Apache-2.0 | Verbatim |
| `patches/coremltools-8.3.0-k_means-weighted-fast-path.patch` | Unified diff against the coremltools file above; contains upstream context lines | BSD-3-Clause for the upstream lines | Derived |
| `patches/transformers-4.52.4-qwen3-three-way-head.patch` | Unified diff against the transformers file above; contains upstream context lines | Apache-2.0 | Derived |
| `patches/transformers-4.52.4-qwen3-three-way-head-per-head-qkv.patch` | Unified diff against the transformers file above; contains upstream context lines | Apache-2.0 | Derived |

## Identification of the upstream files

| Upstream file | sha256 |
| --- | --- |
| coremltools 8.3.0 `k_means.py` (PyPI wheel; identical at git tag `8.3`) | `554c8368328434d01a050a38c314cfea3a5b1017b499c0270c4f5409dfba84a3` |
| transformers v4.52.0 to v4.52.4 `modeling_qwen3.py` (identical in all five) | `69d13b8f2ea9fae48ce595c90b00df7a3df478a9a66fbcdf970f964a4e2bc462` |
| transformers 4.53.2 `modeling_qwen3.py` (the installed file that was overwritten; not vendored) | `c12b4c4a34a06e887f3df399b1b09e9966c12d2a19769c258b7379066e585ea4` |

`tests/test_patches.py` checks that each vendored module, minus its notice, turns into the file
with the hash above when its patch is applied in reverse.

## Not third-party code, but worth stating

* `scripts/*.py` and `tests/*.py` were written for this project (the scripts are ports of the
  experiment notebooks). They call the public APIs of coremltools, transformers, datasets,
  safetensors and PyTorch, which are dependencies (`requirements.txt`), not vendored.
* `notebooks/*.ipynb` contain saved log output produced by coremltools and transformers
  (log lines, warnings), not their source code.
* The calibration dataset `neuralmagic/LLM_compression_calibration`, the Qwen3 and OuteTTS
  checkpoints and their tokenizers are downloaded by the user under their own licences; none
  of them is included here.
* The vendored `k_means.py` imports `coremltools._deps._kmeans1d` (adapted by coremltools from
  the MIT-licensed `kmeans1d` project) from the installed coremltools; that code is not copied
  into this repository.
