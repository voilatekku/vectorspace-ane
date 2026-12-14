# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Perplexity harness used for the figures in the author's ``perplexity.md``.

Origin: ``AneFactory/perplexity_evaluator.py`` (commit "refactor perplexity",
2025-08-30).  The algorithm is unchanged; the hard-coded machine paths were
replaced by constructor arguments with environment-variable fallbacks, and
heavy imports were made lazy.  NO NEW FIGURES were produced with it for this
release (the release publishes existing measurements only), and it was NOT run
end to end here: it needs the ``datasets`` package, network access to the
Hugging Face hub and a real checkpoint.  Only the pure functions are unit
tested (``tests/test_perplexity_unit.py``).

Protocol (as written by the author)
-----------------------------------
* Datasets: ``neuralmagic/LLM_compression_calibration`` (conversations with at
  least two non-empty messages) or ``openai/gsm8k`` (question/answer pairs),
  the first ``max_samples`` usable items of the ``train`` split.
* An empty user message is appended to every conversation, the chat template
  is applied with ``add_generation_prompt=True, enable_thinking=False`` and
  the **last 13 tokens are dropped** (``[:, :-13]``).  The reason for the
  number 13 is not recorded; it matches the length of the template text that
  the appended empty turn and the generation prompt add for Qwen3, i.e. it
  appears to strip that scaffolding again - treat this as an inference.
* Perplexity of one conversation = ``exp(mean cross-entropy)`` of the logits
  at positions ``0..T-2`` against tokens ``1..T-1``; conversations longer than
  ``max_length`` tokens are skipped.  ``perplexity.md`` reports the median and
  the mean over conversations.

Providers
---------
``python``   Hugging Face ``Qwen3ForCausalLM`` in PyTorch (the reference).
``nemodel``  the NE PyTorch re-implementation loaded by ``ModelLoader`` (one
             prefill model over all layers, integrated head).
``swift``    logits produced by the Swift runtime: the conversation is written
             to a JSON file, ``swift test --filter <name>`` is run in the
             runtime package, and a JSON tensor written by that test is read.

Limitations with THIS release's models (documented, not fixed)
-------------------------------------------------------------
* The final prefill model returns logits for the first 64 slots only
  (``NeModel``: ``x[:, 0:64]``).  ``nemodel`` and ``swift`` therefore fail the
  shape assertion below for conversations longer than 64 tokens.  Which model
  revision produced the figures in ``perplexity.md`` is not recorded.
* The Swift test the original called (``jsonMessageTest``, which wrote
  ``swiftLogitsTensor.json``) is not part of the released runtime test-suite;
  the released tests can dump prefill logits through the
  ``VECTORSPACE_LOGITS_DUMP`` environment variable instead (see
  ``runtime/Tests``).  The ``swift`` provider is kept as it was, with every
  path and the test name configurable.
* ``conversation_lengths`` records ``len(full_tokens)`` of a ``(1, T)``
  tensor, i.e. always 1 (kept; it is not used by the reported numbers).
"""
from __future__ import annotations

import json
import os
import subprocess
from typing import Optional, Sequence

import torch
import torch.nn.functional as F

#: tokens dropped from the end of every templated conversation (author's value)
TRAILING_TEMPLATE_TOKENS = 13

ENV_REFERENCE_MODEL = "ANEFACTORY_REFERENCE_MODEL"   # HF checkpoint dir for the python provider
ENV_NE_MODEL = "ANEFACTORY_NE_MODEL"                 # checkpoint dir for the nemodel provider
ENV_TOKENIZER = "ANEFACTORY_TOKENIZER"               # tokenizer dir
ENV_SWIFT_PACKAGE = "ANEFACTORY_SWIFT_PACKAGE"       # Swift package dir for the swift provider


def _path(value: Optional[str], env: str, what: str) -> str:
    value = value or os.environ.get(env)
    if not value:
        raise ValueError(f"{what} not given: pass it explicitly or set ${env}")
    return value


class DataProcessor:
    def __init__(self):
        self.processors = {
            "neuralmagic/LLM_compression_calibration": self._process_neuralmagic,
            "openai/gsm8k": self._process_gsm8k,
        }

    def _process_neuralmagic(self, item):
        messages = [
            {'role': msg.get('role', 'user'), 'content': msg.get('content', '').strip()}
            for msg in item.get('messages', []) if msg.get('content', '').strip()
        ]
        return messages if len(messages) >= 2 else None

    def _process_gsm8k(self, item):
        question = item.get('question', '').strip()
        answer = item.get('answer', '').strip()
        return [{'role': 'user', 'content': question}, {'role': 'assistant', 'content': answer}] if question and answer else None

    def prepare(self, dataset_name, items, max_samples=50):
        """Turn raw dataset items into conversations (pure; no I/O)."""
        if dataset_name not in self.processors:
            raise ValueError(f"Unsupported dataset: {dataset_name}")
        conversations = []
        for item in items:
            if len(conversations) >= max_samples:
                break
            processed = self.processors[dataset_name](item)
            if processed:
                processed.append({"role": "user", "content": ""})
                conversations.append(processed)
        return conversations

    def load_and_prepare_data(self, dataset_name, max_samples=50):
        if dataset_name not in self.processors:
            raise ValueError(f"Unsupported dataset: {dataset_name}")
        from datasets import load_dataset

        if dataset_name == "openai/gsm8k":
            dataset = load_dataset(dataset_name, name="main", split="train")
        else:
            dataset = load_dataset(dataset_name, split="train")
        return self.prepare(dataset_name, dataset, max_samples)


class PythonLogitsProvider:
    def __init__(self, model_path: Optional[str] = None, device='cpu'):
        from transformers import Qwen3ForCausalLM

        model_path = _path(model_path, ENV_REFERENCE_MODEL, "reference checkpoint directory")
        self.model = Qwen3ForCausalLM.from_pretrained(model_path)
        self.model = self.model.to(device).eval()
        self.device = device

    def get_logits(self, token_ids):
        outputs = self.model(token_ids)
        return outputs.logits[:, :-1, :]


class NeModelLogitsProvider:
    def __init__(self, model_path: Optional[str] = None, ptq: bool = True):
        from .model_loader import ModelLoader
        from .ne_models import OutputMode

        model_path = _path(model_path, ENV_NE_MODEL, "NE checkpoint directory")
        model_loader = ModelLoader(model="qwen3", path=model_path, ptq=ptq)
        self.embed_model = model_loader.loadEmbFromSafeTensors()
        self.model = model_loader.loadTorchModel(outputMode=OutputMode.INTEGRATED_HEAD, inPrefill=True)

    def get_logits(self, token_ids):
        x = self.embed_model(token_ids)
        seqLen = token_ids.shape[1]  # sequence length
        mask = torch.triu(torch.ones(seqLen, seqLen), diagonal=1).bool()
        mask = mask.unsqueeze(0).unsqueeze(0)  # Add batch and head dimensions
        mask = mask.float() * -1e9  # Convert to attention mask values
        posIds = torch.arange(seqLen).unsqueeze(1)
        model_inputs = {
            'x': x,
            'mask': mask,
            'posIds': posIds
        }
        res = self.model.forward(**model_inputs)
        logits = torch.concat([res[0][0], res[0][1], res[0][2]], dim=-1)
        return logits[:, :-1, :]


class SwiftLogitsProvider:
    def __init__(self, package_dir: Optional[str] = None, test_filter: str = "jsonMessageTest",
                 messages_file: Optional[str] = None, logits_file: str = "swiftLogitsTensor.json",
                 timeout: int = 600):
        self.package_dir = _path(package_dir, ENV_SWIFT_PACKAGE, "Swift package directory")
        self.test_filter = test_filter
        self.messages_file = messages_file or os.path.join(
            self.package_dir, "Tests", "VectorSpaceTests", "Resources", "test_messages.json")
        self.logits_file = logits_file
        self.timeout = timeout

    def get_logits(self, conversation):
        self._save_conversation(conversation)
        if not self._run_swift_test():
            raise RuntimeError("Swift test execution failed.")
        return self._read_swift_logits()

    def _save_conversation(self, conversation):
        os.makedirs(os.path.dirname(self.messages_file), exist_ok=True)
        with open(self.messages_file, 'w', encoding='utf-8') as f:
            json.dump(conversation, f, indent=2, ensure_ascii=False)

    def _run_swift_test(self):
        try:
            subprocess.run(
                ['swift', 'test', '--filter', self.test_filter],
                cwd=self.package_dir,
                capture_output=True, text=True, timeout=self.timeout, check=True
            )
            return True
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            print(f"Error running Swift test: {e.stderr if hasattr(e, 'stderr') else e}")
            return False

    def _read_swift_logits(self):
        with open(self.logits_file, 'r') as f:
            data = json.load(f)
        return swift_logits_from_json(data)


def swift_logits_from_json(data: dict) -> torch.Tensor:
    """``{"shape": [...], "data": [...]}`` -> logits aligned with the labels:
    drop the last position, then the 13 trailing template positions."""
    tensor = torch.tensor(data['data'], dtype=torch.float32).reshape(data['shape'])
    tensor = tensor[..., :-1, :].contiguous()
    tensor = tensor[:, :-TRAILING_TEMPLATE_TOKENS, :]
    return tensor


def calculate_perplexity(logits, labels) -> float:
    if logits is None or labels is None:
        return float('inf')
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
    return torch.exp(loss).item()


class PerplexityEvaluator:
    def __init__(self, tokenizer_path: Optional[str] = None, max_length=2000, modes: Sequence[str] = ('python', 'swift'),
                 provider_kwargs: Optional[dict] = None):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(_path(tokenizer_path, ENV_TOKENIZER, "tokenizer directory"))
        self.modes = list(modes)
        self.data_processor = DataProcessor()
        self.max_length = max_length
        self.providerLookUp = {
            'python': PythonLogitsProvider,
            'swift': SwiftLogitsProvider,
            "nemodel": NeModelLogitsProvider
        }
        self.provider_kwargs = provider_kwargs or {}
        self.providers = {}
        self.buildProviders()

    def buildProviders(self):
        for mode in self.modes:
            self.providers[mode] = self.providerLookUp[mode](**self.provider_kwargs.get(mode, {}))

    def _calculate_perplexity(self, logits, labels):
        return calculate_perplexity(logits, labels)

    def evaluate(self, dataset_name, max_samples=50):
        from tqdm.auto import tqdm

        conversations = self.data_processor.load_and_prepare_data(dataset_name, max_samples)
        modes = self.modes
        results = {mode: [] for mode in modes}
        results['conversation_lengths'] = []

        for convo in tqdm(conversations, desc=f"Evaluating on {dataset_name}"):
            full_tokens = self.tokenizer.apply_chat_template(convo, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_tensors="pt")
            if full_tokens.shape[1] > self.max_length:
                continue

            results['conversation_lengths'].append(len(full_tokens))
            token_ids = full_tokens[:, :-TRAILING_TEMPLATE_TOKENS]
            labels = token_ids[:, 1:]

            for mode in modes:
                provider = self.providers[mode]
                if mode == 'swift':
                    logits = provider.get_logits(convo)
                else:
                    logits = provider.get_logits(token_ids)

                assert logits.shape[1] == labels.shape[1], f"Shape mismatch in {mode} mode. {logits.shape[1]}, {labels.shape[1]}"

                ppl = self._calculate_perplexity(logits, labels)
                results[mode].append(ppl)

        results['total_conversations'] = len(results[modes[0]]) if modes else 0
        return results
