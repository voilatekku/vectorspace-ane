# Recorded outputs of benchmark.ipynb (MMLU run without a recorded score) across its git history

Machine-recorded cell outputs of `AneFactory/benchmark.ipynb`, extracted from EVERY committed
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

## commit `18633f4` (2025-09-06T23:32:34+09:00)

### cell 0, execution_count=None

```python
import torch
import torch.nn as nn
from ModelLoader import ModelLoader, OutputMode


class QwenLanguageModel(nn.Module):
    def __init__(self, model_path='[elided: absolute local path]/0.6B-P4G32-H4G32-E4G32', ptq=True):
        super().__init__()
        model_loader = ModelLoader(model="qwen3", path=model_path, ptq=ptq)
        self.embed_model = model_loader.loadEmbFromSafeTensors()
        self.model = model_loader.loadTorchModel(outputMode=OutputMode.INTEGRATED_HEAD, inPrefill=True)
    
    def forward(self, token_ids):
        x = self.embed_model(token_ids)
        seq_len = token_ids.shape[1]
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
        mask = mask.unsqueeze(0).unsqueeze(0).float() * -1e9
        pos_ids = torch.arange(seq_len).unsqueeze(1)
        model_inputs = {'x': x, 'mask': mask, 'posIds': pos_ids}
        return self.model.forward(**model_inputs)
```

### cell 1, execution_count=None

```python
from lm_eval import evaluator
results = evaluator.simple_evaluate(
    model="hf", 
    model_args="pretrained=Qwen/Qwen3-0.6B", 
    tasks=["mmlu"],
    device="mps",
    )
print(results)
```

## commit `1d5be90` (2025-09-07T13:33:06+09:00)

### cell 0, execution_count=None

```python
import torch
import torch.nn as nn
from ModelLoader import ModelLoader, OutputMode
from transformers import Qwen3ForCausalLM


class QwenLanguageModel(nn.Module):
    def __init__(self, model_path='[elided: absolute local path]/0.6B-P4G32-H4G32-E4G32', ptq=True):
        super().__init__()
        model_loader = ModelLoader(model="qwen3", path=model_path, ptq=ptq)
        self.embed_model = model_loader.loadEmbFromSafeTensors()
        self.model = model_loader.loadTorchModel(outputMode=OutputMode.INTEGRATED_HEAD, inPrefill=True)
    
    def forward(self, token_ids):
        x = self.embed_model(token_ids)
        seq_len = token_ids.shape[1]
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
        mask = mask.unsqueeze(0).unsqueeze(0).float() * -1e9
        pos_ids = torch.arange(seq_len).unsqueeze(1)
        model_inputs = {'x': x, 'mask': mask, 'posIds': pos_ids}
        return self.model.forward(**model_inputs)
```

### cell 1, execution_count=None

```python
from lm_eval import evaluator
results = evaluator.simple_evaluate(
    model="hf", 
    model_args="pretrained=Qwen/Qwen3-0.6B", 
    tasks=["mmlu"],
    device="mps",
    )
print(results)
```

## commit `2913cf5` (2025-09-09T00:39:00+09:00)

### cell 0, execution_count=None -- source and output identical to commit `1d5be90` cell 0; not repeated

### cell 1, execution_count=1

```python
from lm_eval import evaluator
results = evaluator.simple_evaluate(
    model="hf", 
    model_args="pretrained=Qwen/Qwen3-0.6B", 
    tasks=["mmlu"],
    device="mps",
    )
```

output:

```
[elided: absolute local path]/user_install.html
[elided: 104 progress-bar / warning / blank lines]
```

### cell 2, execution_count=4

```python
import json
with open("mmluResults.json", "w") as file:
    json.dump(results, file, default=str)  # indent=4 makes it pretty-printed
```
