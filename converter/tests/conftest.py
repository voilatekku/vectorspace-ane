# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures: a tiny randomly initialised Qwen3 and its converted artifacts.

Nothing here downloads anything; the model is created from a fixed seed.
Artifacts are written to a pytest temporary directory (override the parent
with ``ANEFACTORY_TEST_WORKDIR``) and never to the repository.
"""
from __future__ import annotations

import gc
import os
import platform
import shutil
import sys
import warnings

import numpy as np
import pytest

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- config
#: Tiny Qwen3-architecture model.  head_dim != hidden/heads on purpose (as in
#: Qwen3-0.6B: hidden 1024, 16 heads, head_dim 128), grouped-query attention
#: with 2 groups, vocabulary not divisible by 3 (heads of 110/110/111).
TINY = dict(
    vocab_size=331,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
    max_position_embeddings=512,
    tie_word_embeddings=True,
    initializer_range=0.2,   # default 0.02 gives logits too flat for a meaningful argmax test
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
)
SEQ_LENS = [64, 128, 256]
SPLIT = [2, 2]
SEED = 0


def macos_major() -> int:
    if sys.platform != "darwin":
        return 0
    return int(platform.mac_ver()[0].split(".")[0] or 0)


needs_coreml_state = pytest.mark.skipif(
    macos_major() < 15,
    reason="Core ML state (MLState) needs macOS 15 or newer; the exported models target iOS 18 / macOS 15",
)


@pytest.fixture(scope="session")
def workdir(tmp_path_factory):
    parent = os.environ.get("ANEFACTORY_TEST_WORKDIR")
    if parent:
        os.makedirs(parent, exist_ok=True)
        path = os.path.join(parent, "anefactory-tests")
        shutil.rmtree(path, ignore_errors=True)
        os.makedirs(path)
        yield path
        if not os.environ.get("ANEFACTORY_TEST_KEEP"):
            shutil.rmtree(path, ignore_errors=True)
    else:
        yield str(tmp_path_factory.mktemp("anefactory"))


def save_tiny_tokenizer(path):
    """A synthetic word-level tokenizer with ``TINY['vocab_size']`` entries.

    Not the tokenizer of any real model; it exists so that the converter's
    copying of ``tokenizer.json`` / ``tokenizer_config.json`` (the files the
    Swift runtime loads) is exercised.  Written with ``save_pretrained``,
    which also writes ``special_tokens_map.json``.
    """
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2}
    vocab.update({f"w{i}": i for i in range(3, TINY["vocab_size"])})
    tok = Tokenizer(WordLevel(vocab, unk_token="<pad>"))
    tok.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", bos_token="<s>", eos_token="</s>",
                                   unk_token="<pad>")
    fast.save_pretrained(path)


@pytest.fixture(scope="session")
def tiny_qwen3_dir(workdir):
    """A saved, randomly initialised 4-layer Qwen3 (config ``TINY``, seed 0),
    with a synthetic tokenizer next to it."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    path = os.path.join(workdir, "tiny_qwen3")
    torch.manual_seed(SEED)
    model = Qwen3ForCausalLM(Qwen3Config(**TINY)).eval()
    model.save_pretrained(path)
    save_tiny_tokenizer(path)
    return path


@pytest.fixture(scope="session")
def hf_reference(tiny_qwen3_dir):
    """The float32 Hugging Face reference model."""
    import torch
    from transformers import Qwen3ForCausalLM

    return Qwen3ForCausalLM.from_pretrained(tiny_qwen3_dir, torch_dtype=torch.float32).eval()


class Reference:
    """Greedy continuation and per-step next-token logits of the HF model."""

    def __init__(self, model):
        self.model = model
        self._cache = {}

    def greedy(self, prompt, steps):
        import torch

        key = (tuple(prompt), steps)
        if key not in self._cache:
            ids = list(prompt)
            logits = []
            with torch.no_grad():
                for _ in range(steps):
                    lg = self.model(torch.tensor([ids])).logits[0, -1].numpy()
                    logits.append(lg)
                    ids.append(int(lg.argmax()))
            self._cache[key] = (ids[len(prompt):], np.stack(logits))
        return self._cache[key]


@pytest.fixture(scope="session")
def reference(hf_reference):
    return Reference(hf_reference)


def make_prompt(n_tokens: int, seed: int = 0):
    rng = np.random.default_rng(1000 + 17 * n_tokens + seed)
    return rng.integers(3, TINY["vocab_size"], size=n_tokens).tolist()


# --------------------------------------------------------------------------- conversion
def _convert(out, model_dir, **kw):
    from anefactory import Converter

    args = dict(seqLens=SEQ_LENS, splitLayerSizes=SPLIT, integrateHead=True, compression="none")
    args.update(kw)
    converter = Converter(out, model_dir, "qwen3", **args)
    return converter


_SHARED_PREFIXES = ("emb", "decoder", "prefillCache", "head")


@pytest.fixture(scope="session")
def artifacts(workdir, tiny_qwen3_dir):
    """Converted artifact sets.

    ``"default"``                    ``Converter`` with the release defaults
                                     (``maskVariant="permuted"``,
                                     ``extCacheVariant="auto"``), full ``convertAll``;
    ``("original", "slice_update")`` ``reproduce2025=True`` (the author's 2025 choices);
    ``("permuted", "where")``, ``("original", "where")``  explicit variants.

    The decoders, embedding and prefill cache writers do not depend on the
    variants, so they are converted once (default run) and copied; only the
    mask generators and the ext cache writers are converted per variant.  No
    palettization (``compression="none"``): the comparison against the float32
    reference should measure fp16/Core ML error only.
    """
    if macos_major() < 15:
        pytest.skip("Core ML state needs macOS 15+")
    base = os.path.join(workdir, "art_default")
    _convert(base, tiny_qwen3_dir).convertAll()
    dirs = {"default": base}
    derived = [
        (("original", "slice_update"), dict(reproduce2025=True)),
        (("permuted", "where"), dict(maskVariant="permuted", extCacheVariant="where")),
        (("original", "where"), dict(maskVariant="original", extCacheVariant="where")),
    ]
    for key, kw in derived:
        out = os.path.join(workdir, f"art_{key[0]}_{key[1]}")
        os.makedirs(out)
        for name in os.listdir(base):
            if name.startswith(_SHARED_PREFIXES):
                shutil.copytree(os.path.join(base, name), os.path.join(out, name))
        converter = _convert(out, tiny_qwen3_dir, **kw)
        converter.convertCaches()
        converter.convertMask(True)
        converter.convertMask(False)
        converter.copyTokenizerFiles()
        converter.writeMeta()
        dirs[key] = out
    return dirs


@pytest.fixture(scope="session")
def ext_cache_probe():
    """Does the author's per-token cache writer work on this OS?  (ok, observed)"""
    if macos_major() < 15:
        pytest.skip("Core ML state needs macOS 15+")
    from anefactory.cache_models import check_ext_cache_write

    return check_ext_cache_write("slice_update")


class BackendPool:
    """Loads Core ML backends lazily and keeps ONE live at a time.

    One backend and one ``TokenStream`` (one set of ``MLState`` objects) at a
    time is also how the app uses the models.
    """

    def __init__(self):
        self._key = None
        self._backend = None

    def get(self, directory, units):
        from anefactory.inference import CoreMLBackend

        key = (directory, units)
        if key != self._key:
            self._backend = None
            gc.collect()
            if units == "cpu":
                # CPU everywhere except the prefill decoders, which crash in
                # libBNNS under CPU_ONLY on macOS 26.5.2 (documented).
                backend = CoreMLBackend(directory, decoder_compute_units="CPU_ONLY",
                                        prefill_compute_units="CPU_AND_NE")
            else:
                backend = CoreMLBackend(directory, decoder_compute_units="CPU_AND_NE")
            self._key, self._backend = key, backend
        return self._backend


@pytest.fixture(scope="session")
def backends():
    return BackendPool()


def run_stream(backend, prompt, steps, forced=None):
    """One TokenStream, released (states freed) before returning."""
    from anefactory.inference import TokenStream

    stream = TokenStream(backend, prompt)
    tokens, logits = stream.generate(steps, forced_tokens=forced)
    trace = list(stream.trace)
    stream.states = None
    del stream
    gc.collect()
    return tokens, logits, trace


def compare_with_retry(case, backend, prompt, steps, forced, ref_logits, tol, units="cpu"):
    """Teacher-forced Core ML run; returns (tokens, logits, trace, max abs error, exact matches).

    Wrong results from the Core ML models were seen sporadically while this
    release was prepared on macOS 26.5.2: single streams whose logits were off
    by several units, while the identical stream was correct when repeated on
    the same loaded models or in another process.  They occurred with
    CPU-executed models and with the Neural Engine requested, could not be
    reproduced on demand, and the cause was not found (README "Known
    limitations", TESTED_VERSIONS.md "Reliability of the test session").  A
    conversion error is deterministic, so a stream whose error exceeds ``tol``
    is repeated ONCE; the repeat is recorded in the results table and reported
    as a warning, never hidden.  If the repeat is wrong too, the test fails.
    """
    import warnings

    tokens, logits, trace = run_stream(backend, prompt, steps, forced=forced)
    assert not np.isnan(logits).any(), f"{case}: NaN logits"
    err = float(np.abs(logits - ref_logits).max())
    if tol is not None and err >= tol:
        record(test="SPORADIC_COREML_MISMATCH", case=case, units=units,
               first_attempt_max_abs_logit_err=round(err, 4))
        warnings.warn(f"{case}/{units}: Core ML stream mismatched (max abs logit error {err:.3f}); repeating once")
        tokens, logits, trace = run_stream(backend, prompt, steps, forced=forced)
        err = float(np.abs(logits - ref_logits).max())
    strict = sum(int(a == b) for a, b in zip(tokens, forced))
    return tokens, logits, trace, err, strict


# --------------------------------------------------------------------------- results log
RESULTS = []


def record(**row):
    """Collect numbers for TESTED_VERSIONS.md / the paper (printed at the end)."""
    RESULTS.append(row)


def pytest_terminal_summary(terminalreporter):
    if not RESULTS:
        return
    terminalreporter.write_sep("=", "anefactory functional results (max abs logit error, token agreement)")
    for row in RESULTS:
        terminalreporter.write_line("  ".join(f"{k}={v}" for k, v in row.items()))
    path = os.environ.get("ANEFACTORY_TEST_RESULTS")
    if path:
        import json

        with open(path, "w", encoding="utf-8") as f:
            json.dump(RESULTS, f, indent=1)
