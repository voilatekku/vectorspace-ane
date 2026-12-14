# Test fixtures

| File | What it is |
|---|---|
| `TinyTokenizer/tokenizer.json`, `TinyTokenizer/tokenizer_config.json` | A **synthetic** byte-level BPE tokenizer (1 special token, 256 byte symbols, 9 merges) in the Hugging Face `tokenizers` JSON format. It is not the tokenizer of any real model. It lets the unit tests exercise `VectorSpace.Tokenizer` (which wraps swift-transformers) offline. Regenerate with `python3 ../../python/make_tiny_tokenizer.py TinyTokenizer` (standard library only). |
| `test_texts.json` | Sample strings used to compare Swift and Python tokenisation (`PythonReferenceTests`, opt-in). |
| `test_messages.json` | A short multi-turn conversation used by the opt-in model integration tests. |

No model weights, voice profiles or tokenizer files of real models are stored here.
