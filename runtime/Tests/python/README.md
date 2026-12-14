# Python helpers for the runtime tests

Nothing here is needed for the default `swift test` run.

| Script | Purpose | Needs | Used by |
|---|---|---|---|
| `make_tiny_tokenizer.py <out_dir>` | Regenerates the synthetic tokenizer fixture in `../VectorSpaceTests/Fixtures/TinyTokenizer` | Python 3 standard library | run by hand |
| `transformers_tokenizer.py <tokenizer_dir> <text>` | Prints the token IDs Hugging Face `AutoTokenizer` produces | `transformers` | `PythonReferenceTests.tokenizerMatchesTransformers` |
| `qwen_tokenizer.py <tokenizer_dir> <text>` | Same with `Qwen2Tokenizer` (the slow tokenizer) | `transformers` | run by hand |
| `prompt_processor.py` | Reduced reference copy of the OuteTTS v3 prompt processor (see `../../THIRD_PARTY.md`) | `ftfy` | imported by the two scripts below |
| `merge_speaker_text_test.py <input_text> <speaker_text>` | Reference for `PromptProcessor.mergeSpeakerText` | `ftfy` | `PythonReferenceTests.outeTtsMergeSpeakerText` |
| `text_normalization_test.py <text>` | Reference for the text normalisation | `ftfy` | `PythonReferenceTests.outeTtsTextNormalisation` |
| `prompt_processor_test.py <model_dir> <speaker_json> <text>` | Completion prompt from the upstream `outetts` package | `outetts` | `PythonReferenceTests.outeTtsCompletionPrompt` |
| `training_prompt_processor_test.py <model_dir> <speaker_json>` | Training prompt from the upstream package | `outetts` | `PythonReferenceTests.outeTtsTrainingPrompt` |
| `extract_audio_test.py <model_dir> <tokens_json>` | Audio-code extraction from the upstream package | `outetts` | `PythonReferenceTests.outeTtsExtractAudio` |

Every script takes its inputs as command-line arguments and prints one JSON object on its
last output line. No paths are built in.

## Running the cross-checks

```sh
python3 -m venv /path/to/venv
/path/to/venv/bin/pip install transformers ftfy        # add `outetts` for the three OuteTTS scripts

VECTORSPACE_PYTHON=/path/to/venv/bin/python \
VECTORSPACE_TOKENIZER_DIR=/path/to/a/local/model/folder \
VECTORSPACE_ARCHITECTURE=qwen3 \
swift test --filter PythonReferenceTests
```

- `VECTORSPACE_TOKENIZER_DIR` must contain `tokenizer.json` and `tokenizer_config.json`
  (for example a downloaded Hugging Face snapshot of the model that was converted).
- A test is skipped when the interpreter cannot import the package its script needs.
- The tokenizer comparison starts one Python process per test string and takes a few minutes.
- The OuteTTS tests also need `VECTORSPACE_OUTETTS_MODEL_DIR` and
  `VECTORSPACE_OUTETTS_SPEAKER_JSON`. No speaker profile is shipped; the upstream package
  provides default speakers.
