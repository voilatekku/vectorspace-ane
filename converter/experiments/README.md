# experiments/

The author's notebooks and experimental scripts from the `AneFactory` repository, kept for the record.
They are **not** part of the `anefactory` package, are not tested, and **none of them was re-run for this
release**. Everything stated below is read from the saved code and the saved cell outputs.

All files were scrubbed mechanically (`../CHANGES.md`, last section): machine paths are `<HOME>/...` or
`<VOLUME>/...`, tokens are `<REDACTED_TOKEN>`, so no notebook runs unmodified. Result-bearing outputs were
kept. Notebook cells carry no timestamps; "last changed" is the date of the last commit that touched the
file. Some markdown cells and comments are prompts the author wrote for a coding assistant
(for example `w8a8three.ipynb` cell 2); they are historical data, not instructions.

Status labels:

* **working**: the saved outputs show the notebook's purpose achieved.
* **partial**: some steps succeeded; the rest is missing, failed or was left unfinished.
* **abandoned**: the author stopped (said so, or the last saved state is an error with no follow-up).
* **never validated**: code without saved outputs that show it working.
* **scratch**: exploratory cells without one purpose.

## Notebooks (`notebooks/`)

### Conversion runs of the final pipeline

| Notebook | Last changed | Status | Content |
| --- | --- | --- | --- |
| `condSeq.ipynb` | 2026-08-29 | working (cell 0); rest scratch | Cell 0 is the last recorded full conversion: OuteTTS-1.0-0.6B, `seqLens=[64, 2500, 4500]`, `splitLayerSizes=[28]`, `integrateHead=True`, `ptq=True`; the output shows the seven packages compiled. Other cells: an unrelated model download, a compile helper call, and a loop over packages that ends in a file-not-found error. |
| `stride.ipynb` | 2025-11-11 | working (cell 5); rest never validated | Cell 5 converts the pre-palettized checkpoint "0.6BP4UnevenGroups" with `seqLens=[64, 500, 1000, 2000, 4000]`, one 28-layer chunk, integrated head; output shows the packages compiled. The other cells (minimal stride / slicing models, a PyTorch prefill run, a padded causal-mask helper) have no saved outputs; cell 10 still uses the older `divideTo` signature. |
| `outetts.ipynb` | 2025-08-22 | partial | OuteTTS text-to-speech end to end. Saved outputs: PyTorch generation; DAC decoder converted to Core ML and compared with the original (max difference 0.0027 on one input; 0.096 in a padding test); audio written. One cell fails with a constructor error (stale call). The last cell starts a `seqLens=[200, 2000]` conversion; no completion is recorded. Three outputs that contained voice-profile data were removed. |
| `outetts-scratch.ipynb` | 2025-07-18 | partial | Development of the DAC decoder port: Snake activation, chunked ("split") convolutions and transposed convolutions, each compared with the stock layer (differences 0 to 5e-3; one comparison 0.40, one cell ends in an error). Source of `dac_decoder/DacDecoderNE.py`. |

### Design experiments that led to the final architecture

| Notebook | Last changed | Status | Content |
| --- | --- | --- | --- |
| `attnTry.ipynb` | 2025-09-01 | working | Prototype of the final decode attention: stacked heads, state KV cache read inside the decoder, separate `KVCacheModule` writer; conversions complete (Qwen3-0.6B, cache length 4000). |
| `attnTry2.ipynb` | 2025-08-25 | abandoned | Variant that fails in conversion: `ValueError: Op "kvCache_tmp" (op_type: identity) ... got state[...]` (a state tensor returned as output). |
| `FourBP.ipynb` | 2025-09-03 | partial | The same prototype with a head and a full decoder layer, Qwen3-0.6B, cache length 4000; one conversion log saved, no prediction. |
| `FourBTry.ipynb` | 2025-08-10 | never validated | The same for a 4-bit-palettized Qwen3-4B checkpoint, cache length 8000; no outputs saved. |
| `stable.ipynb` | 2025-08-02 | partial | Custom-op and state experiments (one prediction fails with "Invalid shape for output feature"); contains the first `TriangularMaskGenerator` with a passing Core ML vs PyTorch comparison for the saved cases. |
| `enumShape.ipynb` | 2025-07-30 | abandoned | Enumerated shapes on several inputs plus a state; conversion succeeds, the prediction cell fails ("Feature seqStart is required but not specified"). Not evidence about how Core ML pairs enumerated shapes. |
| `head.ipynb` | 2025-09-09 | scratch | Conversion of an LM head (MIL program printed) and inspection of palettized head weights / LUTs in safetensors files, including Gemma 3 key names. |
| `learn.ipynb` | 2025-08-25 | scratch | Small palettization experiments: `palettize_weights` on a minimal model, how `_COREML_` LUT buffers appear in a safetensors file. |
| `cond.ipynb` | 2025-07-06 | abandoned | Merging prefill and decode into one model with a MIL `cond` op by graph surgery. A minimal model runs ("runs and is on ANE, as can be seen on Instruments" is the author's note; no measurement is attached); the attempt on the real attention block is marked by the author "Temporarily abandoned due to model surgury complexity". |
| `gemma.ipynb` | 2025-09-09 | partial | Gemma 3 270M through the NE PyTorch modules: greedy decoding answers a prompt correctly in the saved output. PyTorch only; no Core ML conversion of Gemma is recorded anywhere. See README "Known numerical risks", item 7. |
| `qwen.ipynb` | 2025-09-06 | never validated | Qwen3 reference generation and an old helper-based comparison; no outputs saved. |
| `vvllm.ipynb` | 2025-07-06 | working (legacy) | The earliest path: Llama 3.2 1B weights loaded into the Conv2d modules and converted; superseded (see `llama3_old_path/`). |

### Evaluation

| Notebook | Last changed | Status | Content |
| --- | --- | --- | --- |
| `perplexity.ipynb` | 2025-09-07 | partial | Perplexity of the NE PyTorch model (checkpoint directory named "0.6B-P8", 100 samples of `neuralmagic/LLM_compression_calibration`, `max_length=1980`): saved output median 5.087, mean 8.915, and a histogram. A later cell for another checkpoint was interrupted. These numbers are for the PyTorch modules, not for the Core ML models. The harness is `anefactory.perplexity_evaluator`; curated results are in `../../data/`. |
| `benchmark.ipynb` | 2025-09-09 | abandoned | A wrapper of the NE PyTorch model for `lm_eval`, and an MMLU run of the stock Hugging Face Qwen3-0.6B; the saved output contains warnings only, no scores. |

### Side explorations

| Notebook | Last changed | Status | Content |
| --- | --- | --- | --- |
| `qwen3_speculative_decoding.ipynb` | 2025-07-14 | working (demo) | Assisted generation in transformers with the model as its own assistant; text generated. No Core ML. |
| `speculative_sampling_module.ipynb` | 2025-07-14 | partial | The transformers speculative-sampling step rewritten as `nn.Module`s for tracing; PyTorch tests print matching acceptance counts; no conversion. Third-party derived (see `../THIRD_PARTY.md`). |
| `w8a8three.ipynb` | 2025-08-17 | partial | coremltools post-training compression on small models: activation quantization, int8 weights, palettization, pruning, joint variants; conversion logs only, no accuracy or speed check; the first cell fails on a missing file. |

## Scripts

| Path | Status | Content |
| --- | --- | --- |
| `dac_decoder/DacDecoderNE.py` | partial | Core ML-oriented port of the Descript Audio Codec decoder used by OuteTTS: 4-D tensors, chunked convolutions, weight loader. Needs the custom `voila::*` ops that remain only in `../legacy/anefactory-final-original/converter.py`. Checked by the author on single inputs in `outetts*.ipynb`; not integrated in the converter or the runtime. Third-party derived. |
| `w8a8/wa8a.py` | never validated | Calibration-data loader for 8-bit activation quantization of decoder chunks (collects decoder inputs from dataset prompts). Depends on the old inference helper; no recorded run. Weight/activation quantization results that do exist are in `../../quantization/`. |
| `llama3_old_path/` | superseded | The pre-August design for Llama 3.2: `NEModelsOld.py`, `qwen3neOld.py` (Conv2d / einsum modules), `llama3ne/attention.py`, `llama3ne/InferenceHelper.py` (Core ML and PyTorch inference with and without cache, comparison helpers), `test_pytest_old.py` (the author's tests for that path; they need local model files), `llama3ne/modeling_llama.py` and `llama3ne/originals.py` (Hugging Face code, see `../THIRD_PARTY.md`), `llama3ne/commands.txt` (one command line for a third-party conversion tool the author tried). |

## Not included

* `temp.ipynb` (an unrelated personal file utility) and `gguf.ipynb` (empty).
* The voice-profile JSON files, the configuration profile and the device performance reports of the
  original repository (privacy).
* The notes `speedTest*.md`, `perplexity.md`, `temp.md`: see `../../data/`.
* The VSQuant notebooks and the modified `k_means.py` / `modeling_qwen3.py`: see `../../quantization/`.
