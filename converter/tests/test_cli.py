# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""The command line front end, run as a subprocess the way a user would."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from conftest import TINY, compare_with_retry, make_prompt, needs_coreml_state, record, run_stream

pytestmark = [pytest.mark.slow, needs_coreml_state]


def _cli(*args, env=None, expect_ok=True):
    proc = subprocess.run([sys.executable, "-m", "anefactory.convert", *args],
                          capture_output=True, text=True, timeout=1800, env=env)
    if expect_ok:
        assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    return proc


_SINGLE_BUCKET_NE_PROBE = """
import json, sys
import numpy as np
from anefactory.inference import CoreMLBackend, TokenStream
try:
    backend = CoreMLBackend(sys.argv[1], decoder_compute_units="CPU_AND_NE")
    tokens, logits = TokenStream(backend, json.loads(sys.argv[2])).generate(1)
except RuntimeError as e:
    print("RUNTIME-ERROR " + ("EXECUTION-PLAN" if "execution plan" in str(e) else "OTHER"))
    print(str(e)[:800], file=sys.stderr)
    sys.exit(3)
print("LOGITS " + json.dumps(np.asarray(logits)[0].astype(float).tolist()))
"""


def _packages(directory, suffix=".mlpackage"):
    return sorted(n[:-len(suffix)] for n in os.listdir(directory) if n.endswith(suffix))


def test_cli_two_buckets_palettized_and_compiled(workdir, tiny_qwen3_dir, reference):
    """[64, 128] (the prefill family has ONE shape -> fixed-shape model), one
    chunk, integrated head, 8-bit palettization, compile step; release
    defaults for mask and cache writer (no variant flags)."""
    out = os.path.join(workdir, "cli_two_buckets")
    proc = _cli("--model", tiny_qwen3_dir, "--out", out, "--arch", "qwen3", "--seq-lens", "64", "128",
                "--split", "4", "--integrated-head", "--palettize", "8", "--compile")
    expected = ["decoderExt0", "decoderPrefill0", "emb", "extCache0", "maskPrefill", "maskPrefill64", "prefillCache0"]
    assert _packages(out) == expected
    assert _packages(out, ".mlmodelc") == expected
    meta = json.load(open(os.path.join(out, "anefactory_meta.json")))
    assert meta["contextWindows"] == [64, 128] and meta["decoderCount"] == 1 and meta["integratedHead"] is True
    assert meta["compression"] == "ptq" and meta["nbits"] == 8
    assert meta["hiddenSize"] == TINY["hidden_size"] and meta["vocabSize"] == TINY["vocab_size"]
    assert meta["maskVariant"] == "permuted" and meta["extCacheVariantRequested"] == "auto"
    assert meta["extCacheVariant"] in ("slice_update", "where") and meta["extCacheProbe"]["results"]
    # the choice and the probe result are printed
    assert f"extCache writer: '{meta['extCacheVariant']}' - auto: " in proc.stdout
    assert "extCache probe: variant=slice_update computeUnits=CPU_AND_NE" in proc.stdout
    assert os.path.exists(os.path.join(out, "tokenizer.json")) and os.path.exists(os.path.join(out, "tokenizer_config.json"))

    from anefactory.inference import CoreMLBackend

    backend = CoreMLBackend(out, decoder_compute_units="CPU_AND_NE")
    for n, steps in ((60, 8), (100, 6)):        # 60 -> hop from bucket 64 to 128; 100 -> fixed-shape prefill model
        prompt = make_prompt(n)
        forced, ref_logits = reference.greedy(prompt, steps)
        tokens, logits, trace, err, _ = compare_with_retry(f"cli_{n}", backend, prompt, steps, forced, ref_logits,
                                                           1.5, "ne")
        record(test="cli", config=f"[64,128], 1 chunk, ptq 8-bit, defaults (permuted+auto->{meta['extCacheVariant']})",
               prompt_tokens=n,
               buckets=sorted(set(t["bucket"] for t in trace)), max_abs_logit_err=round(err, 4),
               forced_token_agreement=f"{sum(int(a == b) for a, b in zip(tokens, forced))}/{steps}")
        assert err < 1.5      # 8-bit LUTs on a tiny random model; see test_route_a_8bit_palettization


def test_cli_single_bucket_defaults_and_env(workdir, tiny_qwen3_dir, reference):
    """The original default ``seqLens=[64]``: no prefill family at all.  Paths
    from environment variables, --split omitted (one chunk), release defaults
    for mask and cache writer, no compression."""
    out = os.path.join(workdir, "cli_single_bucket")
    env = dict(os.environ, ANEFACTORY_MODEL=tiny_qwen3_dir, ANEFACTORY_OUT=out)
    _cli("--palettize", "none", env=env)
    assert _packages(out) == ["decoderExt0", "emb", "extCache0", "head", "maskPrefill", "maskPrefill64", "prefillCache0"]
    meta = json.load(open(os.path.join(out, "anefactory_meta.json")))
    assert meta["contextWindows"] == [64] and meta["splitLayerSizes"] == [TINY["num_hidden_layers"]]
    assert meta["integratedHead"] is False and meta["maskVariant"] == "permuted"

    from anefactory.inference import CoreMLBackend, TorchBackend

    emulation = TorchBackend(tiny_qwen3_dir, "qwen3", [64], [TINY["num_hidden_layers"]], False)
    prompt = make_prompt(30)
    _, want, _ = run_stream(emulation, prompt, 1)

    backend = CoreMLBackend(out, decoder_compute_units="CPU_ONLY")
    _, got, _ = run_stream(backend, prompt, 1)
    assert float(np.abs(got - want).max()) < 0.3
    del backend

    # Canary: the same single-bucket set with the Neural Engine requested.  Run
    # in a subprocess: the failure happens inside Core ML's native runtime
    # (E5RT prints C++ exceptions), and a pytest session once died with a
    # segmentation fault in unrelated Python code less than a minute after this
    # step had run in-process.  Cause and effect were not established, but a
    # canary for a native failure does not belong in the test process anyway.
    proc = subprocess.run([sys.executable, "-c", _SINGLE_BUCKET_NE_PROBE, out, json.dumps([int(t) for t in prompt])],
                          capture_output=True, text=True, timeout=600)
    plan_error = "RUNTIME-ERROR EXECUTION-PLAN" in proc.stdout
    logits_line = [line for line in proc.stdout.splitlines() if line.startswith("LOGITS ")]
    record(test="canary", case="single bucket [64] under CPU_AND_NE", ok=bool(logits_line),
           returncode=proc.returncode)
    if plan_error:
        pytest.xfail("single-bucket artifact set: decoderExt0 fails under CPU_AND_NE on this OS (macOS 26.5.2: "
                     "'Failed to build the model execution plan ... error code: -14' at the first prediction); "
                     "it runs under CPU_ONLY and CPU_AND_GPU. Use at least two buckets.")
    assert proc.returncode == 0 and logits_line, proc.stdout[-1500:] + proc.stderr[-1500:]
    got = np.asarray(json.loads(logits_line[0][len("LOGITS "):]), dtype=np.float32)
    assert float(np.abs(got - want[0]).max()) < 0.3


def test_cli_default_route_b_on_plain_checkpoint(workdir, tiny_qwen3_dir):
    """``--palettize pre`` (original ``ptq=False``) with a checkpoint that was
    NOT palettized beforehand: conversion must still succeed (weights stay
    dense where no LUT metadata exists)."""
    out = os.path.join(workdir, "cli_route_b_plain")
    _cli("--model", tiny_qwen3_dir, "--out", out, "--seq-lens", "64", "128", "--split", "4", "--integrated-head",
         "--only", "emb", "masks")
    assert _packages(out) == ["emb", "maskPrefill", "maskPrefill64"]
    meta = json.load(open(os.path.join(out, "anefactory_meta.json")))
    # no cache writer converted -> "auto" not resolved, no probe run
    assert meta["extCacheVariant"] is None and meta["extCacheVariantRequested"] == "auto"
    assert meta["extCacheProbe"] is None


def test_cli_print_meta(tiny_qwen3_dir, tmp_path):
    proc = _cli("--model", tiny_qwen3_dir, "--out", str(tmp_path / "unused"), "--seq-lens", "64", "2500", "4500",
                "--split", "4", "--integrated-head", "--palettize", "8", "--print-meta")
    meta = json.loads(proc.stdout[proc.stdout.index("{"):])
    assert meta["contextWindows"] == [64, 2500, 4500] and meta["nbits"] == 8


def test_cli_print_meta_defaults_and_reproduce_2025(tiny_qwen3_dir, tmp_path):
    """Defaults vs ``--reproduce-2025`` in the description, the printed warning,
    and the rejection of conflicting flags."""
    common = ("--model", tiny_qwen3_dir, "--out", str(tmp_path / "unused"), "--seq-lens", "64", "128",
              "--split", "4", "--print-meta")
    proc = _cli(*common)
    meta = json.loads(proc.stdout[proc.stdout.index("{"):])
    assert meta["maskVariant"] == "permuted" and meta["extCacheVariantRequested"] == "auto"
    assert meta["extCacheVariant"] is None and meta["reproduce2025"] is False      # decided at conversion time
    assert "reproduce-2025" not in proc.stderr

    proc = _cli(*common, "--reproduce-2025")
    meta = json.loads(proc.stdout[proc.stdout.index("{"):])
    assert meta["reproduce2025"] is True and meta["maskVariant"] == "original"
    assert meta["extCacheVariant"] == "slice_update" and meta["extCacheVariantRequested"] == "slice_update"
    assert meta["computePrecision"] == "float16" and len(meta["knownDefects"]) == 2
    assert "WARNING (--reproduce-2025" in proc.stderr and "not an exact permutation" in proc.stderr

    # a conflicting flag is rejected (all combinations: tests/test_defaults.py)
    proc = _cli(*common, "--reproduce-2025", "--mask-variant", "permuted", expect_ok=False)
    assert proc.returncode != 0 and "conflicting arguments" in proc.stderr

    # an explicit variant reaches the description
    out = _cli(*common, "--mask-variant", "original", "--ext-cache-variant", "where").stdout
    meta = json.loads(out[out.index("{"):])
    assert (meta["maskVariant"], meta["extCacheVariant"], meta["reproduce2025"]) == ("original", "where", False)
