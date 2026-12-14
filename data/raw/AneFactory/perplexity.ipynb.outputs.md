# Recorded outputs of perplexity.ipynb across its git history

Machine-recorded cell outputs of `AneFactory/perplexity.ipynb`, extracted from EVERY committed
version of the notebook (oldest first).  For each code cell: the Jupyter execution
counter, the cell source, and its text outputs.  Edits: absolute local paths are
replaced by `[elided: absolute local path]/<last component>`; runs of more than three
consecutive output lines that are identical after path elision, progress bars and
library warnings are collapsed into one `[elided: ...]` line; markdown cells, images
and cells without source are omitted; a cell whose source, execution counter and output
are identical to an earlier commit is replaced by a one-line back-reference.  Numbers
are untouched.

Caution: a notebook stores the output of the LAST execution of each cell.  When
`execution_count` is `None` the source was edited or cleared after the output was
produced, so source and output may not belong together.

## commit `8b35081` (2025-08-30T14:37:45+09:00)

### cell 1, execution_count=1

```python
from transformers.models.qwen3 import modeling_qwen3
from transformers import AutoTokenizer
import torch
import numpy as np
import matplotlib.pyplot as plt
from perplexity_evaluator import PerplexityEvaluator
```

### cell 2, execution_count=2

```python
# Load model
qwen3_path = "[elided: absolute local path]/Qwen3-0.6B"
model = modeling_qwen3.Qwen3ForCausalLM.from_pretrained(qwen3_path)
tokenizer = AutoTokenizer.from_pretrained(qwen3_path)
model = model.eval()

evaluator = PerplexityEvaluator(model, tokenizer)
```

### cell 3, execution_count=3

```python
# Run evaluation
results = evaluator.run_evaluation("neuralmagic/LLM_compression_calibration", max_samples=100)
python_full_ppl = results['python_full_perplexities']
swift_full_ppl = results['swift_full_perplexities']

print(f"python Full Conversation Perplexity: {np.mean(python_full_ppl):.4f}, swift full perplexity: {np.mean(swift_full_ppl):.4f}")
```

output:

```
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test timed out after 60 seconds
swift size: torch.Size([1, 134, 151936])
python size: torch.Size([1, 643, 151936])
Error processing conversation 0: Expected input batch_size (134) to match target batch_size (643).
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test timed out after 60 seconds
swift size: torch.Size([1, 134, 151936])
python size: torch.Size([1, 499, 151936])
Error processing conversation 1: Expected input batch_size (134) to match target batch_size (499).
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test timed out after 60 seconds
swift size: torch.Size([1, 134, 151936])
python size: torch.Size([1, 555, 151936])
Error processing conversation 2: Expected input batch_size (134) to match target batch_size (555).
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:46:18.702.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:46:18.703.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:46:18.703.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:46:18.703.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
WeError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(40.0997029542923) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 45.199 seconds.
✔ Test run with 1 test passed after 45.199 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.13s)
swift size: torch.Size([1, 697, 151936])
python size: torch.Size([1, 697, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:47:16.474.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:47:16.475.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:47:16.475.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:47:16.475.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
WeError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(11.121196031570435) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 16.170 seconds.
✔ Test run with 1 test passed after 16.170 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.17s)
swift size: torch.Size([1, 198, 151936])
python size: torch.Size([1, 198, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:47:36.588.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:47:36.589.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:47:36.589.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:47:36.589.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
HereError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(33.817947030067444) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 38.104 seconds.
✔ Test run with 1 test passed after 38.104 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.13s)
swift size: torch.Size([1, 589, 151936])
python size: torch.Size([1, 589, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:48:24.788.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:48:24.789.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:48:24.789.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:48:24.789.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
TheError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(29.11728799343109) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 34.140 seconds.
✔ Test run with 1 test passed after 34.140 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.14s)
swift size: torch.Size([1, 511, 151936])
python size: torch.Size([1, 511, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:49:07.373.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:49:07.373.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:49:07.374.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:49:07.374.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
TheError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(10.906409978866577) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 15.879 seconds.
✔ Test run with 1 test passed after 15.879 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.13s)
swift size: torch.Size([1, 196, 151936])
python size: torch.Size([1, 196, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:49:27.024.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:49:27.025.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:49:27.025.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:49:27.025.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(11.338238000869751) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 15.662 seconds.
✔ Test run with 1 test passed after 15.662 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 207, 151936])
python size: torch.Size([1, 207, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:49:46.582.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:49:46.582.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:49:46.582.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:49:46.582.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
TheError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(5.563457012176514) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 9.822 seconds.
✔ Test run with 1 test passed after 9.822 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 90, 151936])
python size: torch.Size([1, 90, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:49:58.634.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:49:58.635.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:49:58.635.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:49:58.635.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
WhenError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(9.590988993644714) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 13.916 seconds.
✔ Test run with 1 test passed after 13.916 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.13s)
swift size: torch.Size([1, 171, 151936])
python size: torch.Size([1, 171, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:50:15.919.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:50:15.920.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:50:15.920.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:50:15.920.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(13.726769924163818) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 17.912 seconds.
✔ Test run with 1 test passed after 17.912 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 256, 151936])
python size: torch.Size([1, 256, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:50:38.452.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:50:38.453.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:50:38.453.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:50:38.453.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
WeError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(20.044124007225037) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 24.349 seconds.
✔ Test run with 1 test passed after 24.349 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 346, 151936])
python size: torch.Size([1, 346, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:51:09.065.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:51:09.066.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:51:09.066.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:51:09.066.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(11.647633910179138) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 16.729 seconds.
✔ Test run with 1 test passed after 16.729 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.13s)
swift size: torch.Size([1, 214, 151936])
python size: torch.Size([1, 214, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:51:29.822.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:51:29.823.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:51:29.823.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:51:29.823.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(14.401324987411499) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 18.750 seconds.
✔ Test run with 1 test passed after 18.750 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 269, 151936])
python size: torch.Size([1, 269, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:51:53.444.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:51:53.445.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:51:53.445.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:51:53.445.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
TheError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(9.018877983093262) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 13.285 seconds.
✔ Test run with 1 test passed after 13.285 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 162, 151936])
python size: torch.Size([1, 162, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:52:10.005.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:52:10.005.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:52:10.005.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:52:10.005.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(14.556166052818298) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 18.879 seconds.
✔ Test run with 1 test passed after 18.879 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 273, 151936])
python size: torch.Size([1, 273, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:52:33.770.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:52:33.771.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:52:33.771.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:52:33.771.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(12.842329978942871) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 17.134 seconds.
✔ Test run with 1 test passed after 17.134 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.13s)
swift size: torch.Size([1, 237, 151936])
python size: torch.Size([1, 237, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:52:55.248.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:52:55.249.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:52:55.249.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:52:55.249.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
TheError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(9.74158000946045) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 14.028 seconds.
✔ Test run with 1 test passed after 14.028 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 175, 151936])
python size: torch.Size([1, 175, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:53:12.723.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:53:12.724.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:53:12.724.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:53:12.724.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
CertainlyError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(35.486047983169556) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 39.788 seconds.
✔ Test run with 1 test passed after 39.788 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 645, 151936])
python size: torch.Size([1, 645, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:54:02.906.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:54:02.907.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:54:02.907.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:54:02.907.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
TheError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(7.966640949249268) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 13.187 seconds.
✔ Test run with 1 test passed after 13.187 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.13s)
swift size: torch.Size([1, 141, 151936])
python size: torch.Size([1, 141, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:54:19.036.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:54:19.036.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:54:19.036.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:54:19.036.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
CertainlyError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(13.558060050010681) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 17.861 seconds.
✔ Test run with 1 test passed after 17.861 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 251, 151936])
python size: torch.Size([1, 251, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:54:41.432.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:54:41.433.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:54:41.433.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:54:41.433.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(38.83449697494507) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 43.180 seconds.
✔ Test run with 1 test passed after 43.180 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 708, 151936])
python size: torch.Size([1, 708, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:55:36.294.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:55:36.295.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:55:36.295.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:55:36.295.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
HereError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(22.776666045188904) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 27.464 seconds.
✔ Test run with 1 test passed after 27.464 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.13s)
swift size: torch.Size([1, 414, 151936])
python size: torch.Size([1, 414, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:56:10.797.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:56:10.798.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:56:10.798.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:56:10.798.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
TheError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(9.755828976631165) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 14.623 seconds.
✔ Test run with 1 test passed after 14.623 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.13s)
swift size: torch.Size([1, 177, 151936])
python size: torch.Size([1, 177, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:56:28.874.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:56:28.875.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:56:28.875.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:56:28.875.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(19.33752202987671) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 23.554 seconds.
✔ Test run with 1 test passed after 23.554 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 346, 151936])
python size: torch.Size([1, 346, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:56:58.449.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:56:58.450.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:56:58.450.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:56:58.450.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
SinceError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(15.105103969573975) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 19.315 seconds.
✔ Test run with 1 test passed after 19.315 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 281, 151936])
python size: torch.Size([1, 281, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:57:22.795.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:57:22.796.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:57:22.796.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:57:22.796.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(8.309154033660889) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 12.496 seconds.
✔ Test run with 1 test passed after 12.497 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 147, 151936])
python size: torch.Size([1, 147, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:57:38.337.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:57:38.338.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:57:38.338.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:57:38.338.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
CertainlyError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(29.481316924095154) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 33.685 seconds.
✔ Test run with 1 test passed after 33.685 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 518, 151936])
python size: torch.Size([1, 518, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:58:20.516.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:58:20.517.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:58:20.517.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:58:20.517.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
TheError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(16.681313037872314) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 22.051 seconds.
✔ Test run with 1 test passed after 22.051 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.13s)
swift size: torch.Size([1, 286, 151936])
python size: torch.Size([1, 286, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:58:47.700.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:58:47.701.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:58:47.701.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:58:47.701.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
TheError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(17.577311038970947) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 22.273 seconds.
✔ Test run with 1 test passed after 22.274 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.13s)
swift size: torch.Size([1, 306, 151936])
python size: torch.Size([1, 306, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:59:15.395.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:59:15.396.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:59:15.396.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:59:15.396.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(13.56710398197174) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 18.017 seconds.
✔ Test run with 1 test passed after 18.017 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 252, 151936])
python size: torch.Size([1, 252, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 02:59:37.997.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 02:59:37.998.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 02:59:37.998.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 02:59:37.998.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
HereError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(31.522791028022766) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 35.798 seconds.
✔ Test run with 1 test passed after 35.798 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 557, 151936])
python size: torch.Size([1, 557, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:00:22.896.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:00:22.897.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:00:22.897.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:00:22.897.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
HereError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(43.42056405544281) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 48.619 seconds.
✔ Test run with 1 test passed after 48.619 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.13s)
swift size: torch.Size([1, 789, 151936])
python size: torch.Size([1, 789, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:01:24.561.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:01:24.562.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:01:24.562.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:01:24.562.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
TheError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(11.249379992485046) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 16.229 seconds.
✔ Test run with 1 test passed after 16.229 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.13s)
swift size: torch.Size([1, 207, 151936])
python size: torch.Size([1, 207, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:01:44.721.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:01:44.722.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:01:44.722.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:01:44.722.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
HereError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(30.92113208770752) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 35.243 seconds.
✔ Test run with 1 test passed after 35.243 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 565, 151936])
python size: torch.Size([1, 565, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:02:29.075.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:02:29.076.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:02:29.076.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:02:29.076.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
TheError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(6.914345026016235) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 11.782 seconds.
✔ Test run with 1 test passed after 11.782 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 119, 151936])
python size: torch.Size([1, 119, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:02:43.464.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:02:43.464.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:02:43.464.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:02:43.464.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
WeError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(40.70107305049896) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 44.928 seconds.
✔ Test run with 1 test passed after 44.929 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 744, 151936])
python size: torch.Size([1, 744, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:03:40.532.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:03:40.533.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:03:40.533.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:03:40.533.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
HereError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(19.88326108455658) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 24.840 seconds.
✔ Test run with 1 test passed after 24.841 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.13s)
swift size: torch.Size([1, 355, 151936])
python size: torch.Size([1, 355, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:04:11.432.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:04:11.433.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:04:11.433.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:04:11.433.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
TheError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(25.294363021850586) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 29.973 seconds.
✔ Test run with 1 test passed after 29.973 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 450, 151936])
python size: torch.Size([1, 450, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:04:48.935.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:04:48.936.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:04:48.936.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:04:48.936.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
WeError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(13.60170304775238) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 18.517 seconds.
✔ Test run with 1 test passed after 18.518 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.13s)
swift size: torch.Size([1, 252, 151936])
python size: torch.Size([1, 252, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:05:12.019.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:05:12.019.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:05:12.019.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:05:12.019.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
WeError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(10.04478895664215) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 14.268 seconds.
✔ Test run with 1 test passed after 14.268 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 181, 151936])
python size: torch.Size([1, 181, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:05:29.786.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:05:29.787.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:05:29.787.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:05:29.787.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(31.430452942848206) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 35.674 seconds.
✔ Test run with 1 test passed after 35.674 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 571, 151936])
python size: torch.Size([1, 571, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:06:14.711.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:06:14.712.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:06:14.712.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:06:14.712.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
TheError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(12.585222959518433) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 17.428 seconds.
✔ Test run with 1 test passed after 17.428 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.13s)
swift size: torch.Size([1, 222, 151936])
python size: torch.Size([1, 222, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:06:36.238.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:06:36.239.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:06:36.239.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:06:36.239.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(7.70989990234375) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 11.935 seconds.
✔ Test run with 1 test passed after 11.935 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 135, 151936])
python size: torch.Size([1, 135, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:06:50.978.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:06:50.979.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:06:50.979.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:06:50.979.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
TheError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(9.444368958473206) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 13.549 seconds.
✔ Test run with 1 test passed after 13.549 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 171, 151936])
python size: torch.Size([1, 171, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:07:07.895.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:07:07.896.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:07:07.896.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:07:07.896.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
WeError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(26.5107558965683) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 30.777 seconds.
✔ Test run with 1 test passed after 30.777 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 478, 151936])
python size: torch.Size([1, 478, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:07:46.557.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:07:46.558.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:07:46.558.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:07:46.558.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(30.68134105205536) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 35.857 seconds.
✔ Test run with 1 test passed after 35.857 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 546, 151936])
python size: torch.Size([1, 546, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:08:31.291.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:08:31.292.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:08:31.292.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:08:31.292.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(43.50677704811096) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 48.801 seconds.
✔ Test run with 1 test passed after 48.801 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 796, 151936])
python size: torch.Size([1, 796, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:09:33.087.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:09:33.087.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:09:33.088.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:09:33.088.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
WeError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(22.32014501094818) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 27.327 seconds.
✔ Test run with 1 test passed after 27.327 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.13s)
swift size: torch.Size([1, 392, 151936])
python size: torch.Size([1, 392, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:10:07.084.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:10:07.085.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:10:07.085.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:10:07.085.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
WeError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(14.285751938819885) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 18.952 seconds.
✔ Test run with 1 test passed after 18.952 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 269, 151936])
python size: torch.Size([1, 269, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:10:30.839.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:10:30.840.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:10:30.840.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:10:30.840.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(34.4403680562973) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 38.675 seconds.
✔ Test run with 1 test passed after 38.675 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 636, 151936])
python size: torch.Size([1, 636, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:11:19.764.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:11:19.765.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:11:19.765.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:11:19.765.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(37.618650913238525) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 42.494 seconds.
✔ Test run with 1 test passed after 42.494 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 669, 151936])
python size: torch.Size([1, 669, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test timed out after 60 seconds
swift size: torch.Size([1, 669, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test timed out after 60 seconds
swift size: torch.Size([1, 1986, 151936])
python size: torch.Size([1, 1079, 151936])
Error processing conversation 54: Expected input batch_size (1986) to match target batch_size (1079).
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:15:18.479.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:15:18.481.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:15:18.482.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:15:18.482.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.002) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
HereError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(49.3810750246048) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 54.680 seconds.
✔ Test run with 1 test passed after 54.680 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.18s)
swift size: torch.Size([1, 897, 151936])
python size: torch.Size([1, 897, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:16:27.624.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:16:27.625.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:16:27.625.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:16:27.625.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.002) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
AError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(7.115705966949463) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 12.101 seconds.
✔ Test run with 1 test passed after 12.102 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.13s)
swift size: torch.Size([1, 122, 151936])
python size: torch.Size([1, 122, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:16:42.421.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:16:42.421.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:16:42.422.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:16:42.422.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(21.106064915657043) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 25.384 seconds.
✔ Test run with 1 test passed after 25.384 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 382, 151936])
python size: torch.Size([1, 382, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:17:14.339.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:17:14.339.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:17:14.339.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:17:14.339.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(19.14883601665497) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 23.412 seconds.
✔ Test run with 1 test passed after 23.412 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 329, 151936])
python size: torch.Size([1, 329, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:17:43.519.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:17:43.519.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:17:43.519.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:17:43.519.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
TheError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(9.582031011581421) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 13.812 seconds.
✔ Test run with 1 test passed after 13.812 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 172, 151936])
python size: torch.Size([1, 172, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:18:00.728.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:18:00.729.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:18:00.729.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:18:00.729.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
TheError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(10.33127498626709) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 14.418 seconds.
✔ Test run with 1 test passed after 14.419 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 183, 151936])
python size: torch.Size([1, 183, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:18:18.737.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:18:18.738.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:18:18.738.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:18:18.738.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(25.235930919647217) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 29.473 seconds.
✔ Test run with 1 test passed after 29.473 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 451, 151936])
python size: torch.Size([1, 451, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:18:55.772.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:18:55.773.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:18:55.773.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:18:55.773.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
WeError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(40.43301701545715) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 44.659 seconds.
✔ Test run with 1 test passed after 44.659 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 770, 151936])
python size: torch.Size([1, 770, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:19:52.437.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:19:52.438.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:19:52.438.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:19:52.438.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
TheError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(11.689699053764343) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 15.874 seconds.
✔ Test run with 1 test passed after 15.874 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 214, 151936])
python size: torch.Size([1, 214, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:20:12.338.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:20:12.338.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:20:12.338.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:20:12.338.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(21.673390984535217) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 25.831 seconds.
✔ Test run with 1 test passed after 25.831 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 394, 151936])
python size: torch.Size([1, 394, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:20:45.109.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:20:45.110.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:20:45.110.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:20:45.110.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
WeError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(25.971960067749023) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 30.267 seconds.
✔ Test run with 1 test passed after 30.267 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.13s)
swift size: torch.Size([1, 462, 151936])
python size: torch.Size([1, 462, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:21:23.200.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:21:23.201.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:21:23.201.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:21:23.201.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(38.41133105754852) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 43.515 seconds.
✔ Test run with 1 test passed after 43.515 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.13s)
swift size: torch.Size([1, 690, 151936])
python size: torch.Size([1, 690, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:22:18.079.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:22:18.079.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:22:18.079.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:22:18.079.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
TheError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(8.945019960403442) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 13.914 seconds.
✔ Test run with 1 test passed after 13.914 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.13s)
swift size: torch.Size([1, 159, 151936])
python size: torch.Size([1, 159, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:22:35.238.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:22:35.239.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:22:35.239.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:22:35.239.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
TheError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(8.953508019447327) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 13.082 seconds.
✔ Test run with 1 test passed after 13.082 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 158, 151936])
python size: torch.Size([1, 158, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:22:51.526.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:22:51.527.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:22:51.527.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:22:51.527.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
GivenError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(5.238240003585815) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 9.448 seconds.
✔ Test run with 1 test passed after 9.448 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 83, 151936])
python size: torch.Size([1, 83, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:23:03.103.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:23:03.104.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:23:03.104.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:23:03.104.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
HereError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(32.68606400489807) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 36.870 seconds.
✔ Test run with 1 test passed after 36.871 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 608, 151936])
python size: torch.Size([1, 608, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:23:49.790.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:23:49.791.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:23:49.791.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:23:49.791.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(19.329028964042664) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 24.323 seconds.
✔ Test run with 1 test passed after 24.324 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.13s)
swift size: torch.Size([1, 344, 151936])
python size: torch.Size([1, 344, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:24:20.154.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:24:20.155.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:24:20.155.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:24:20.155.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
LetError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(24.137189030647278) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 28.832 seconds.
✔ Test run with 1 test passed after 28.833 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 438, 151936])
python size: torch.Size([1, 438, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:24:56.378.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:24:56.379.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:24:56.379.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:24:56.379.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(14.753443956375122) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 19.339 seconds.
✔ Test run with 1 test passed after 19.339 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 273, 151936])
python size: torch.Size([1, 273, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:25:20.644.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:25:20.645.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:25:20.645.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:25:20.645.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
MarError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(12.1530179977417) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 16.320 seconds.
✔ Test run with 1 test passed after 16.320 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 224, 151936])
python size: torch.Size([1, 224, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:25:41.108.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:25:41.109.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:25:41.109.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:25:41.109.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
TheError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(8.563162088394165) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 12.788 seconds.
✔ Test run with 1 test passed after 12.788 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 153, 151936])
python size: torch.Size([1, 153, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:25:57.048.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:25:57.049.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:25:57.049.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:25:57.049.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(14.669484972953796) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 18.782 seconds.
✔ Test run with 1 test passed after 18.782 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 268, 151936])
python size: torch.Size([1, 268, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:26:20.669.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:26:20.670.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:26:20.670.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:26:20.670.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(18.539297938346863) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 22.743 seconds.
✔ Test run with 1 test passed after 22.743 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 328, 151936])
python size: torch.Size([1, 328, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:26:49.193.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:26:49.194.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:26:49.194.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:26:49.194.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(18.050591945648193) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 22.221 seconds.
✔ Test run with 1 test passed after 22.221 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 320, 151936])
python size: torch.Size([1, 320, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:27:17.079.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:27:17.080.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:27:17.080.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:27:17.080.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
TheError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(10.546234965324402) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 14.765 seconds.
✔ Test run with 1 test passed after 14.765 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 192, 151936])
python size: torch.Size([1, 192, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:27:35.562.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:27:35.563.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:27:35.563.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:27:35.563.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
TheError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(9.82675302028656) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 14.056 seconds.
✔ Test run with 1 test passed after 14.056 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 178, 151936])
python size: torch.Size([1, 178, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:27:53.099.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:27:53.100.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:27:53.100.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:27:53.100.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
TheError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(14.307960033416748) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 18.423 seconds.
✔ Test run with 1 test passed after 18.423 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 267, 151936])
python size: torch.Size([1, 267, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:28:16.330.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:28:16.331.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:28:16.331.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:28:16.331.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
TheError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(7.0590139627456665) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 11.176 seconds.
✔ Test run with 1 test passed after 11.176 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 120, 151936])
python size: torch.Size([1, 120, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:28:30.163.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:28:30.164.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:28:30.164.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:28:30.164.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(10.186323046684265) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 14.423 seconds.
✔ Test run with 1 test passed after 14.423 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 185, 151936])
python size: torch.Size([1, 185, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:28:48.219.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:28:48.220.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:28:48.220.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:28:48.220.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(32.97450399398804) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 37.213 seconds.
✔ Test run with 1 test passed after 37.213 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 605, 151936])
python size: torch.Size([1, 605, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:29:35.240.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:29:35.240.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:29:35.240.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:29:35.240.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
LetError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(21.459245920181274) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 26.592 seconds.
✔ Test run with 1 test passed after 26.592 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.13s)
swift size: torch.Size([1, 384, 151936])
python size: torch.Size([1, 384, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test timed out after 60 seconds
swift size: torch.Size([1, 384, 151936])
python size: torch.Size([1, 1039, 151936])
Error processing conversation 86: Expected input batch_size (384) to match target batch_size (1039).
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:31:16.574.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:31:16.575.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:31:16.575.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:31:16.575.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
TheError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(12.50194501876831) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 18.012 seconds.
✔ Test run with 1 test passed after 18.012 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.13s)
swift size: torch.Size([1, 228, 151936])
python size: torch.Size([1, 228, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:31:38.823.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:31:38.824.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:31:38.824.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:31:38.824.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(12.847375988960266) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 17.023 seconds.
✔ Test run with 1 test passed after 17.023 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 238, 151936])
python size: torch.Size([1, 238, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:32:00.181.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:32:00.182.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:32:00.182.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:32:00.182.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
TheError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(20.10371994972229) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 24.293 seconds.
✔ Test run with 1 test passed after 24.293 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 363, 151936])
python size: torch.Size([1, 363, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:32:30.667.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:32:30.668.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:32:30.668.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:32:30.668.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
HereError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(54.69024300575256) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 59.017 seconds.
✔ Test run with 1 test passed after 59.017 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 1021, 151936])
python size: torch.Size([1, 1021, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:33:46.040.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:33:46.041.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:33:46.041.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:33:46.041.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
TheError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(17.08670401573181) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 22.258 seconds.
✔ Test run with 1 test passed after 22.258 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.13s)
swift size: torch.Size([1, 298, 151936])
python size: torch.Size([1, 298, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:34:13.568.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:34:13.568.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:34:13.568.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:34:13.568.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
TheError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(14.111483931541443) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 18.299 seconds.
✔ Test run with 1 test passed after 18.299 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 258, 151936])
python size: torch.Size([1, 258, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:34:36.521.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:34:36.522.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:34:36.522.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:34:36.522.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(24.078575015068054) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 28.299 seconds.
✔ Test run with 1 test passed after 28.299 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 438, 151936])
python size: torch.Size([1, 438, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:35:12.169.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:35:12.169.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:35:12.169.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:35:12.169.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
AError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(5.013077974319458) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 9.218 seconds.
✔ Test run with 1 test passed after 9.218 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 80, 151936])
python size: torch.Size([1, 80, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:35:23.421.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:35:23.421.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:35:23.421.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:35:23.421.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(31.42466700077057) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 35.654 seconds.
✔ Test run with 1 test passed after 35.655 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 592, 151936])
python size: torch.Size([1, 592, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:36:08.582.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:36:08.582.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:36:08.582.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:36:08.583.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
**Error in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(8.92394506931305) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 13.220 seconds.
✔ Test run with 1 test passed after 13.220 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 160, 151936])
python size: torch.Size([1, 160, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:36:25.019.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:36:25.020.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:36:25.020.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:36:25.020.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
```Error in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(21.274083018302917) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 25.385 seconds.
✔ Test run with 1 test passed after 25.385 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 385, 151936])
python size: torch.Size([1, 385, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:36:56.924.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:36:56.925.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:36:56.925.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:36:56.925.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
ToError in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(16.450233936309814) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 20.710 seconds.
✔ Test run with 1 test passed after 20.710 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 287, 151936])
python size: torch.Size([1, 287, 151936])
Message saved successfully to [elided: absolute local path]/test_messages.json
Swift test exit code: 0
STDOUT:
Test Suite 'Selected tests' started at 2025-08-30 03:37:22.735.
Test Suite 'VectorSpacePackageTests.xctest' started at 2025-08-30 03:37:22.736.
Test Suite 'VectorSpacePackageTests.xctest' passed at 2025-08-30 03:37:22.736.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.000) seconds
Test Suite 'Selected tests' passed at 2025-08-30 03:37:22.736.
	 Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
◇ Test run started.
↳ Testing Library Version: 124.4
↳ Target Platform: arm64e-apple-macos14.0
◇ Test jsonMessageTest() started.
loadModel progress: 0.0
loadModel progress: 0.94
loadModel progress: 0.96
loadModel progress: 0.98
loadModel progress: 1.0
loadPrefills progress: 0.0
loadPrefills progress: 1.0
**Error in word generation: predictionMaxLengthExceeded
Stream done. secondsToSecondToken Optional(7.673784971237183) TokenPersecond Optional(nan)
✔ Test jsonMessageTest() passed after 11.909 seconds.
✔ Test run with 1 test passed after 11.909 seconds.
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.12s)
swift size: torch.Size([1, 134, 151936])
python size: torch.Size([1, 134, 151936])
python Full Conversation Perplexity: 9.2823, swift full perplexity: 12.3823
[elided: 683 progress-bar / warning / blank lines]
```

### cell 4, execution_count=9

```python
print(np.median(python_full_ppl))
print(np.median(swift_full_ppl))
print(np.average(python_full_ppl))
print(np.average(swift_full_ppl))
```

output:

```
5.243567228317261
6.364227294921875
9.282349128672417
12.382327155863985
```

### cell 5, execution_count=7

```python
# Visualize
plt.figure(figsize=(6, 4))
plt.hist([python_full_ppl, swift_full_ppl], bins=15, alpha=0.7)
plt.title('Full Conversation Perplexity')
plt.tight_layout()
plt.show()
```

output:

```
<Figure size 600x400 with 1 Axes>
```

## commit `62c32b5` (2025-08-30T15:18:03+09:00)

### cell 1, execution_count=1

```python
from transformers.models.qwen3 import modeling_qwen3
from transformers import AutoTokenizer
import torch
import numpy as np
import matplotlib.pyplot as plt
from perplexity_evaluator import PerplexityEvaluator
```

### cell 2, execution_count=2

```python
# Load model
qwen3_path = "[elided: absolute local path]/Qwen3-0.6B"
model = modeling_qwen3.Qwen3ForCausalLM.from_pretrained(qwen3_path)
tokenizer = AutoTokenizer.from_pretrained(qwen3_path)
model = model.eval()

evaluator = PerplexityEvaluator(model, tokenizer)
```

### cell 3, execution_count=3 -- source and output identical to commit `8b35081` cell 3; not repeated

### cell 4, execution_count=9 -- source and output identical to commit `8b35081` cell 4; not repeated

### cell 5, execution_count=7 -- source and output identical to commit `8b35081` cell 5; not repeated

### cell 6, execution_count=None

```python
# Load model using ModelLoader
from ModelLoader import ModelLoader, OutputMode
from transformers import Qwen2Tokenizer

model_path = '[elided: absolute local path]/0.6B-P4G32HeadP3'
model_loader = ModelLoader(model="qwen3", path=model_path, ptq=True)
torch_model = model_loader.loadTorchModel(outputMode=OutputMode.INTEGRATED_HEAD, inPrefill=True)
tokenizer = Qwen2Tokenizer.from_pretrained('[elided: absolute local path]/Qwen3-0.6B')
embed_model = model_loader.loadEmbFromSafeTensors()
```

output:

```
Found 1 safetensor files in [elided: absolute local path]/0.6B-P4G32HeadP3
[elided: 2 progress-bar / warning / blank lines]
```

### cell 7, execution_count=None

```python
import torch

test_message = "Hello, how are you?"
messages = [{"role": "user", "content": test_message}]
token_ids = tokenizer.apply_chat_template(messages, return_tensors="pt")
x = embed_model(token_ids)
S = token_ids.shape[1]  # sequence length
mask = torch.triu(torch.ones(S, S), diagonal=1).bool()
mask = mask.unsqueeze(0).unsqueeze(0)  # Add batch and head dimensions
mask = mask.float() * -1e9  # Convert to attention mask values
posIds = torch.arange(S).unsqueeze(1)
model_inputs = {
    'x': x,
    'mask': mask, 
    'posIds': posIds
}
res = torch_model.forward(**model_inputs)
logits = torch.concat([res[0][0], res[0][1], res[0][2]], dim=-1) # [1, 11, 151936]
```

output:

```
Token IDs shape: torch.Size([1, 11])
Token IDs: tensor([[151644,    872,    198,   9707,     11,   1246,    525,    498,     30,
         151645,    198]])
Embedding model: <class 'NEModels.NeWordEmbedding'>
Embeddings shape: torch.Size([1, 11, 1024])
Attention mask shape: torch.Size([1, 1, 11, 11])
Position IDs shape: torch.Size([11, 1])
Position IDs: tensor([ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10])
Model inputs prepared with shapes: x=torch.Size([1, 11, 1024]), mask=torch.Size([1, 1, 11, 11]), posIds=torch.Size([11, 1])
[elided: 1 progress-bar / warning / blank lines]
```

## commit `4b0d756` (2025-08-30T17:06:30+09:00)

### cell 1, execution_count=1

```python
from transformers.models.qwen3 import modeling_qwen3
from transformers import AutoTokenizer
import torch
import numpy as np
import matplotlib.pyplot as plt
from perplexity_evaluator import PerplexityEvaluator
```

output:

```
[elided: absolute local path]/user_install.html
[elided: 1 progress-bar / warning / blank lines]
```

### cell 2, execution_count=2

```python
# Load model
qwen3_path = "[elided: absolute local path]/Qwen3-0.6B"
model = modeling_qwen3.Qwen3ForCausalLM.from_pretrained(qwen3_path)
tokenizer = AutoTokenizer.from_pretrained(qwen3_path)
model = model.eval()

evaluator = PerplexityEvaluator(model, tokenizer)
```

### cell 3, execution_count=7

```python
# Run evaluation
results = evaluator.run_evaluation("neuralmagic/LLM_compression_calibration", max_samples=3)
python_full_ppl = results['python_full_perplexities']
swift_full_ppl = results['swift_full_perplexities']

print(f"python Full Conversation Perplexity: {np.mean(python_full_ppl):.4f}, swift full perplexity: {np.mean(swift_full_ppl):.4f}")
```

output:

```
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.17s)
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/4] Write sources
[2/4] Write swift-version--58304C5D6DBC2206.txt
[4/6] Compiling VectorSpaceTests MLTensorPyTorchHelper.swift
[5/6] Emitting module VectorSpaceTests
Build complete! (0.62s)
STDERR:
[1/1] Compiling plugin GenerateManual
Building for debugging...
[1/3] Write swift-version--58304C5D6DBC2206.txt
Build complete! (0.15s)
python Full Conversation Perplexity: 872.2900, swift full perplexity: 3.8996
[elided: 14 progress-bar / warning / blank lines]
```

### cell 4, execution_count=9

```python
print(np.median(python_full_ppl))
print(np.median(swift_full_ppl))
print(np.average(python_full_ppl))
print(np.average(swift_full_ppl))
```

output:

```
340.96844482421875
4.651564598083496
872.2899602254232
3.899599234263102
```

### cell 5, execution_count=10

```python
# Visualize
plt.figure(figsize=(6, 4))
plt.hist([python_full_ppl, swift_full_ppl], bins=15, alpha=0.7)
plt.title('Full Conversation Perplexity')
plt.tight_layout()
plt.show()
```

output:

```
<Figure size 600x400 with 1 Axes>
```

### cell 6, execution_count=None -- source and output identical to commit `62c32b5` cell 6; not repeated

### cell 7, execution_count=None -- source and output identical to commit `62c32b5` cell 7; not repeated

## commit `3f2626e` (2025-08-30T17:39:59+09:00)

### cell 1, execution_count=1 -- source and output identical to commit `4b0d756` cell 1; not repeated

### cell 2, execution_count=2

```python
# Load model
qwen3_path = "[elided: absolute local path]/Qwen3-0.6B"
model = modeling_qwen3.Qwen3ForCausalLM.from_pretrained(qwen3_path)
tokenizer = AutoTokenizer.from_pretrained(qwen3_path)
model = model.eval()

evaluator = PerplexityEvaluator(model, tokenizer, calculation_modes=['python'])
```

### cell 3, execution_count=3

```python
# Run evaluation
results = evaluator.run_evaluation("neuralmagic/LLM_compression_calibration", max_samples=10)
python_full_ppl = results['python_full_perplexities']
# swift_full_ppl = results['swift_full_perplexities']
```

output:

```
[elided: 1 progress-bar / warning / blank lines]
```

### cell 4, execution_count=5

```python
print(np.median(python_full_ppl))
# print(np.median(swift_full_ppl))
print(np.average(python_full_ppl))
# print(np.average(swift_full_ppl))
```

output:

```
274.8639602661133
433.4161605834961
```

### cell 5, execution_count=7

```python
# Visualize
plt.figure(figsize=(6, 4))
plt.hist([python_full_ppl], bins=15, alpha=0.7)
plt.title('Full Conversation Perplexity')
plt.tight_layout()
plt.show()
```

output:

```
<Figure size 600x400 with 1 Axes>
```

### cell 6, execution_count=6

```python
# Load model using ModelLoader
from ModelLoader import ModelLoader, OutputMode
from transformers import Qwen2Tokenizer

model_path = '[elided: absolute local path]/0.6B-P4G32HeadP3'
model_loader = ModelLoader(model="qwen3", path=model_path, ptq=True)
torch_model = model_loader.loadTorchModel(outputMode=OutputMode.INTEGRATED_HEAD, inPrefill=True)
tokenizer = Qwen2Tokenizer.from_pretrained('[elided: absolute local path]/Qwen3-0.6B')
embed_model = model_loader.loadEmbFromSafeTensors()
```

output:

```
Found 1 safetensor files in [elided: absolute local path]/0.6B-P4G32HeadP3
[elided: 3 progress-bar / warning / blank lines]
```

### cell 7, execution_count=7

```python
import torch

test_message = "Hello, how are you?"
messages = [{"role": "user", "content": test_message}]
token_ids = tokenizer.apply_chat_template(messages, return_tensors="pt")
x = embed_model(token_ids)
S = token_ids.shape[1]  # sequence length
mask = torch.triu(torch.ones(S, S), diagonal=1).bool()
mask = mask.unsqueeze(0).unsqueeze(0)  # Add batch and head dimensions
mask = mask.float() * -1e9  # Convert to attention mask values
posIds = torch.arange(S).unsqueeze(1)
model_inputs = {
    'x': x,
    'mask': mask, 
    'posIds': posIds
}
res = torch_model.forward(**model_inputs)
logits = torch.concat([res[0][0], res[0][1], res[0][2]], dim=-1) # [1, 11, 151936]
```

## commit `3c5d32b` (2025-08-30T18:12:34+09:00)

### cell 1, execution_count=1 -- source and output identical to commit `4b0d756` cell 1; not repeated

### cell 2, execution_count=2

```python
# Load model
qwen3_path = "[elided: absolute local path]/Qwen3-0.6B"
model = modeling_qwen3.Qwen3ForCausalLM.from_pretrained(qwen3_path)
tokenizer = AutoTokenizer.from_pretrained(qwen3_path)
model = model.eval()

evaluator = PerplexityEvaluator(model, tokenizer, calculation_modes=['python'])
```

### cell 3, execution_count=3 -- source and output identical to commit `3f2626e` cell 3; not repeated

### cell 4, execution_count=4

```python
print(np.median(python_full_ppl))
# print(np.median(swift_full_ppl))
print(np.average(python_full_ppl))
# print(np.average(swift_full_ppl))
```

output:

```
3.785834550857544
7.801683712005615
```

### cell 5, execution_count=None

```python
# Visualize
plt.figure(figsize=(6, 4))
plt.hist([python_full_ppl], bins=15, alpha=0.7)
plt.title('Full Conversation Perplexity')
plt.tight_layout()
plt.show()
```

output:

```
<Figure size 600x400 with 1 Axes>
```

### cell 6, execution_count=None -- source and output identical to commit `62c32b5` cell 6; not repeated

### cell 7, execution_count=None

```python
import torch

test_message = "Hello, how are you?"
messages = [{"role": "user", "content": test_message}]
token_ids = tokenizer.apply_chat_template(messages, return_tensors="pt")
x = embed_model(token_ids)
S = token_ids.shape[1]  # sequence length
mask = torch.triu(torch.ones(S, S), diagonal=1).bool()
mask = mask.unsqueeze(0).unsqueeze(0)  # Add batch and head dimensions
mask = mask.float() * -1e9  # Convert to attention mask values
posIds = torch.arange(S).unsqueeze(1)
model_inputs = {
    'x': x,
    'mask': mask, 
    'posIds': posIds
}
res = torch_model.forward(**model_inputs)
logits = torch.concat([res[0][0], res[0][1], res[0][2]], dim=-1) # [1, 11, 151936]
```

## commit `c984226` (2025-08-30T19:01:18+09:00)

### cell 1, execution_count=1 -- source and output identical to commit `4b0d756` cell 1; not repeated

### cell 2, execution_count=2

```python
# Load model
qwen3_path = "[elided: absolute local path]/Qwen3-0.6B"
model = modeling_qwen3.Qwen3ForCausalLM.from_pretrained(qwen3_path)
tokenizer = AutoTokenizer.from_pretrained(qwen3_path)
model = model.eval()

evaluator = PerplexityEvaluator(model, tokenizer)
```

### cell 3, execution_count=3

```python
# Run evaluation
results = evaluator.evaluate(
    dataset_name="neuralmagic/LLM_compression_calibration", 
    max_samples=3,  # Using a small sample for demonstration
    modes=['python', "swift"] # Assuming Swift environment is not set up for this example
)
python_full_ppl = results['python']
swift_full_ppl = results['swift']
```

output:

```
[elided: 13 progress-bar / warning / blank lines]
```

### cell 4, execution_count=4

```python
print(np.median(python_full_ppl))
print(np.median(swift_full_ppl))
print(np.average(python_full_ppl))
print(np.average(swift_full_ppl))
```

output:

```
3.727587938308716
4.651564598083496
3.238175710042318
3.899599234263102
```

### cell 5, execution_count=7 -- source and output identical to commit `8b35081` cell 5; not repeated

### cell 6, execution_count=6

```python
# Load model using ModelLoader
from ModelLoader import ModelLoader, OutputMode
from transformers import Qwen2Tokenizer

model_path = '[elided: absolute local path]/0.6B-P4G32HeadP3'
model_loader = ModelLoader(model="qwen3", path=model_path, ptq=True)
torch_model = model_loader.loadTorchModel(outputMode=OutputMode.INTEGRATED_HEAD, inPrefill=True)
tokenizer = Qwen2Tokenizer.from_pretrained('[elided: absolute local path]/Qwen3-0.6B')
embed_model = model_loader.loadEmbFromSafeTensors()
```

output:

```
Found 1 safetensor files in [elided: absolute local path]/0.6B-P4G32HeadP3
[error: KeyboardInterrupt]
[elided: 2 progress-bar / warning / blank lines]
```

### cell 7, execution_count=None -- source and output identical to commit `3c5d32b` cell 7; not repeated

## commit `7093341` (2025-08-30T19:15:55+09:00)

### cell 1, execution_count=1 -- source and output identical to commit `4b0d756` cell 1; not repeated

### cell 2, execution_count=2

```python
evaluator = PerplexityEvaluator()
```

### cell 3, execution_count=3

```python
# Run evaluation
results = evaluator.evaluate(
    dataset_name="neuralmagic/LLM_compression_calibration", 
    max_samples=3, 
    modes=['python']
)
python_full_ppl = results['python']
# swift_full_ppl = results['swift']
```

output:

```
[elided: 1 progress-bar / warning / blank lines]
```

### cell 4, execution_count=4

```python
print(np.median(python_full_ppl))
print(np.median(swift_full_ppl))
print(np.average(python_full_ppl))
print(np.average(swift_full_ppl))
```

output:

```
3.727587938308716
[error: NameError]
```

### cell 5, execution_count=None

```python
# Visualize
plt.figure(figsize=(6, 4))
plt.hist([python_full_ppl, swift_full_ppl], bins=15, alpha=0.7)
plt.title('Full Conversation Perplexity')
plt.tight_layout()
plt.show()
```

output:

```
<Figure size 600x400 with 1 Axes>
```

### cell 6, execution_count=None

```python
# Load model using ModelLoader
from ModelLoader import ModelLoader, OutputMode
from transformers import Qwen2Tokenizer

model_path = '[elided: absolute local path]/0.6B-P4G32HeadP3'
model_loader = ModelLoader(model="qwen3", path=model_path, ptq=True)
torch_model = model_loader.loadTorchModel(outputMode=OutputMode.INTEGRATED_HEAD, inPrefill=True)
tokenizer = Qwen2Tokenizer.from_pretrained('[elided: absolute local path]/Qwen3-0.6B')
embed_model = model_loader.loadEmbFromSafeTensors()
```

output:

```
Found 1 safetensor files in [elided: absolute local path]/0.6B-P4G32HeadP3
[error: KeyboardInterrupt]
[elided: 2 progress-bar / warning / blank lines]
```

### cell 7, execution_count=None -- source and output identical to commit `3c5d32b` cell 7; not repeated

## commit `94900a8` (2025-08-31T01:24:15+09:00)

### cell 1, execution_count=1 -- source and output identical to commit `4b0d756` cell 1; not repeated

### cell 2, execution_count=2

```python
evaluator = PerplexityEvaluator(modes=["swift"])
```

### cell 3, execution_count=None

```python
# Run evaluation
results = evaluator.evaluate(
    dataset_name="neuralmagic/LLM_compression_calibration", 
    max_samples=100, 
)
python_full_ppl = results['swift']
# swift_full_ppl = results['swift']
```

output:

```
[elided: 5 progress-bar / warning / blank lines]
```

### cell 4, execution_count=None

```python
print(np.median(results['nemodel']))
print(np.average(results['nemodel']))
```

output:

```
5.5485310554504395
9.803707110881806
```

### cell 5, execution_count=None

```python
# Visualize
plt.figure(figsize=(6, 4))
plt.hist([results['nemodel']], bins=15, alpha=0.7)
plt.title('Full Conversation Perplexity')
plt.tight_layout()
plt.show()
```

output:

```
<Figure size 600x400 with 1 Axes>
```

### cell 6, execution_count=None -- source and output identical to commit `7093341` cell 6; not repeated

### cell 7, execution_count=None -- source and output identical to commit `3c5d32b` cell 7; not repeated

## commit `7d67641` (2025-08-31T11:40:18+09:00)

### cell 1, execution_count=1 -- source and output identical to commit `4b0d756` cell 1; not repeated

### cell 2, execution_count=2

```python
evaluator = PerplexityEvaluator(max_length=1900, modes=["swift"])
```

### cell 3, execution_count=None

```python
# Run evaluation
results = evaluator.evaluate(
    dataset_name="neuralmagic/LLM_compression_calibration", 
    max_samples=100, 
)
python_full_ppl = results['swift']
# swift_full_ppl = results['swift']
```

output:

```
[elided: 4 progress-bar / warning / blank lines]
```

### cell 4, execution_count=None

```python
print(np.median(results['nemodel']))
print(np.average(results['nemodel']))
```

output:

```
5.5485310554504395
9.803707110881806
```

### cell 5, execution_count=None -- source and output identical to commit `94900a8` cell 5; not repeated

### cell 6, execution_count=None -- source and output identical to commit `7093341` cell 6; not repeated

### cell 7, execution_count=None -- source and output identical to commit `3c5d32b` cell 7; not repeated

## commit `ec4eae1` (2025-08-31T23:49:53+09:00)

### cell 1, execution_count=1

```python
from transformers.models.qwen3 import modeling_qwen3
from transformers import AutoTokenizer
import torch
import numpy as np
import matplotlib.pyplot as plt
from perplexity_evaluator import PerplexityEvaluator
```

### cell 2, execution_count=2

```python
evaluator = PerplexityEvaluator(max_length=1980, modes=["nemodel"])
```

output:

```
Found 1 safetensor files in [elided: absolute local path]/0.6B-P4G32-H4G32-E4G32
[elided: 2 progress-bar / warning / blank lines]
```

### cell 3, execution_count=3

```python
# Run evaluation
results = evaluator.evaluate(
    dataset_name="neuralmagic/LLM_compression_calibration", 
    max_samples=100, 
)
ppl = results['nemodel']
```

output:

```
[elided: 1 progress-bar / warning / blank lines]
```

### cell 4, execution_count=4

```python
print(np.median(ppl))
print(np.average(ppl))
```

output:

```
5.484589099884033
9.802096053807423
```

### cell 5, execution_count=5

```python
# Visualize
plt.figure(figsize=(6, 4))
plt.hist([ppl], bins=15, alpha=0.7)
plt.title('Full Conversation Perplexity')
plt.tight_layout()
plt.show()
```

output:

```
<Figure size 600x400 with 1 Axes>
```

### cell 6, execution_count=None -- source and output identical to commit `7093341` cell 6; not repeated

### cell 7, execution_count=None -- source and output identical to commit `3c5d32b` cell 7; not repeated

## commit `3c28370` (2025-09-01T09:58:12+09:00)

### cell 1, execution_count=1

```python
from transformers.models.qwen3 import modeling_qwen3
from transformers import AutoTokenizer
import torch
import numpy as np
import matplotlib.pyplot as plt
from perplexity_evaluator import PerplexityEvaluator
```

### cell 2, execution_count=2

```python
evaluator = PerplexityEvaluator(max_length=1980, modes=["nemodel"])
```

output:

```
Found 1 safetensor files in [elided: absolute local path]/0.6B-P4G32-H4G32-E4G32
[elided: 2 progress-bar / warning / blank lines]
```

### cell 3, execution_count=3

```python
# Run evaluation
results = evaluator.evaluate(
    dataset_name="neuralmagic/LLM_compression_calibration", 
    max_samples=10, 
)
ppl = results['nemodel']
```

output:

```
[elided: 1 progress-bar / warning / blank lines]
```

### cell 4, execution_count=4

```python
print(np.median(ppl))
print(np.average(ppl))
```

output:

```
4.2409751415252686
8.497109055519104
```

### cell 5, execution_count=5 -- source and output identical to commit `ec4eae1` cell 5; not repeated

### cell 6, execution_count=None -- source and output identical to commit `7093341` cell 6; not repeated

### cell 7, execution_count=None -- source and output identical to commit `3c5d32b` cell 7; not repeated

## commit `c338591` (2025-09-05T22:18:28+09:00)

### cell 1, execution_count=1 -- source and output identical to commit `4b0d756` cell 1; not repeated

### cell 2, execution_count=2

```python
evaluator = PerplexityEvaluator(max_length=1980, modes=["nemodel"])
```

output:

```
Found 4 safetensor files in [elided: absolute local path]/4BP4
[elided: 2 progress-bar / warning / blank lines]
```

### cell 3, execution_count=None

```python
# Run evaluation
results = evaluator.evaluate(
    dataset_name="neuralmagic/LLM_compression_calibration", 
    max_samples=100, 
)
ppl = results['nemodel']
```

output:

```
[elided: 1 progress-bar / warning / blank lines]
```

### cell 4, execution_count=None

```python
print(np.median(ppl))
print(np.average(ppl))
```

output:

```
4.2409751415252686
8.497109055519104
```

### cell 5, execution_count=None

```python
# Visualize
plt.figure(figsize=(6, 4))
plt.hist([ppl], bins=15, alpha=0.7)
plt.title('Full Conversation Perplexity')
plt.tight_layout()
plt.show()
```

output:

```
<Figure size 600x400 with 1 Axes>
```

### cell 6, execution_count=None -- source and output identical to commit `7093341` cell 6; not repeated

### cell 7, execution_count=None -- source and output identical to commit `3c5d32b` cell 7; not repeated

## commit `1d5be90` (2025-09-07T13:33:06+09:00)

### cell 1, execution_count=1 -- source and output identical to commit `4b0d756` cell 1; not repeated

### cell 2, execution_count=2

```python
evaluator = PerplexityEvaluator(max_length=1980, modes=["nemodel"])
```

output:

```
Found 1 safetensor files in [elided: absolute local path]/0.6B-P4G32-H4G32-E4G32
[elided: 3 progress-bar / warning / blank lines]
```

### cell 3, execution_count=3 -- source and output identical to commit `ec4eae1` cell 3; not repeated

### cell 4, execution_count=4

```python
print(np.median(ppl))
print(np.average(ppl))
```

output:

```
5.484589099884033
9.802096053807423
```

### cell 5, execution_count=None -- source and output identical to commit `c338591` cell 5; not repeated

### cell 6, execution_count=None -- source and output identical to commit `7093341` cell 6; not repeated

### cell 7, execution_count=None -- source and output identical to commit `3c5d32b` cell 7; not repeated

## commit `16640e0` (2025-09-07T13:34:57+09:00)

### cell 1, execution_count=2

```python
from transformers.models.qwen3 import modeling_qwen3
from transformers import AutoTokenizer
import torch
import numpy as np
import matplotlib.pyplot as plt
from perplexity_evaluator import PerplexityEvaluator
```

### cell 2, execution_count=3

```python
evaluator = PerplexityEvaluator(max_length=1980, modes=["nemodel"])
```

output:

```
Found 1 safetensor files in [elided: absolute local path]/0.6B-P8
[elided: 3 progress-bar / warning / blank lines]
```

### cell 3, execution_count=4

```python
# Run evaluation
results = evaluator.evaluate(
    dataset_name="neuralmagic/LLM_compression_calibration", 
    max_samples=100, 
)
ppl = results['nemodel']
```

output:

```
[elided: 1 progress-bar / warning / blank lines]
```

### cell 4, execution_count=5

```python
print(np.median(ppl))
print(np.average(ppl))
```

output:

```
5.086905479431152
8.914860647134107
```

### cell 5, execution_count=6

```python
# Visualize
plt.figure(figsize=(6, 4))
plt.hist([ppl], bins=15, alpha=0.7)
plt.title('Full Conversation Perplexity')
plt.tight_layout()
plt.show()
```

output:

```
<Figure size 600x400 with 1 Axes>
```

### cell 6, execution_count=None -- source and output identical to commit `7093341` cell 6; not repeated

### cell 7, execution_count=None -- source and output identical to commit `3c5d32b` cell 7; not repeated
