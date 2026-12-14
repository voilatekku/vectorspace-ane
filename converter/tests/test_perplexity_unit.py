# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Pure parts of the perplexity harness (no dataset download, no model)."""
from __future__ import annotations

import math

import pytest
import torch

from anefactory import perplexity_evaluator as P


def test_perplexity_of_uniform_logits_is_vocab_size():
    logits = torch.zeros(1, 7, 50)
    labels = torch.randint(0, 50, (1, 7))
    assert P.calculate_perplexity(logits, labels) == pytest.approx(50.0, rel=1e-5)
    assert P.calculate_perplexity(None, labels) == math.inf


def test_perplexity_of_confident_correct_logits_is_one():
    labels = torch.tensor([[3, 1, 4, 1, 5]])
    logits = torch.full((1, 5, 10), -50.0)
    logits.scatter_(2, labels.unsqueeze(-1), 50.0)
    assert P.calculate_perplexity(logits, labels) == pytest.approx(1.0, abs=1e-6)


def test_data_processor_rules():
    dp = P.DataProcessor()
    items = [
        {"messages": [{"role": "user", "content": " hi "}, {"role": "assistant", "content": "hello"}]},
        {"messages": [{"role": "user", "content": "only one"}, {"role": "assistant", "content": "   "}]},   # dropped
        {"messages": [{"content": "no role"}, {"role": "assistant", "content": "x"}]},
    ]
    convs = dp.prepare("neuralmagic/LLM_compression_calibration", items, max_samples=10)
    assert len(convs) == 2
    assert convs[0] == [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"},
                        {"role": "user", "content": ""}]           # empty user turn appended
    assert convs[1][0]["role"] == "user"                           # default role
    gsm = dp.prepare("openai/gsm8k", [{"question": "2+2?", "answer": "4"}, {"question": "", "answer": "x"}], 10)
    assert gsm == [[{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"},
                    {"role": "user", "content": ""}]]
    assert len(dp.prepare("openai/gsm8k", [{"question": "a", "answer": "b"}] * 5, max_samples=3)) == 3
    with pytest.raises(ValueError):
        dp.prepare("unknown/dataset", [], 1)


def test_swift_logits_alignment():
    T, V = 20, 6
    data = {"shape": [1, T, V], "data": list(range(T * V))}
    out = P.swift_logits_from_json(data)
    assert out.shape == (1, T - 1 - P.TRAILING_TEMPLATE_TOKENS, V)
    assert out[0, 0, 0].item() == 0.0


def test_paths_come_from_arguments_or_environment(monkeypatch):
    monkeypatch.delenv(P.ENV_SWIFT_PACKAGE, raising=False)
    with pytest.raises(ValueError):
        P.SwiftLogitsProvider()
    monkeypatch.setenv(P.ENV_SWIFT_PACKAGE, "/nonexistent/pkg")
    provider = P.SwiftLogitsProvider()
    assert provider.package_dir == "/nonexistent/pkg"
    assert provider.messages_file.startswith("/nonexistent/pkg/Tests/")
