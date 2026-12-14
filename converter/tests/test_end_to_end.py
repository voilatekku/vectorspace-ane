# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""END-TO-END functional test of the conversion pipeline.

A tiny randomly initialised Qwen3 (4 layers, hidden 64, GQA 4/2 heads, vocab
331) is converted by the real ``Converter`` with buckets [64, 128, 256] and
two decoder chunks; the produced ``.mlpackage`` files are loaded with
coremltools and driven exactly like the Swift runtime drives them
(``anefactory.inference.TokenStream``): prefill -> prefill cache write ->
token-by-token ext decode with per-token cache writes -> bucket hop.  The
next-token logits of every step are compared with

* the float32 Hugging Face model (``reference``), and
* the float32 PyTorch emulation of the exported algorithm (``TorchBackend``).

What is compared against what, and why
--------------------------------------
The release defaults (``maskVariant="permuted"``, ``extCacheVariant="auto"``,
artifact set ``"default"``) are *expected* to equal the reference model; they
must match the Hugging Face logits within fp16 error without any opt-in.  On
the test machine ``"auto"`` resolves to ``"where"`` because the probe shows the
``slice_update`` defect; elsewhere it may resolve to ``"slice_update"``.

The author's 2025 configuration (``reproduce2025=True``, artifact set
``("original", "slice_update")``) differs in two places that cannot match the
reference / cannot work on the test machine; both are kept selectable and
pinned:

* the original mask generator is not an exact permutation of the causal mask
  (``masks.py``) - Core ML must then match the PyTorch *emulation of that
  algorithm*, and the deviation from the reference is measured and pinned;
* the original per-token cache writer writes to slot 0 on macOS 26.5.2
  (``cache_models.py``) - the decode test for it is an explicit xfail on
  machines where the probe shows the defect.

Tolerances were chosen from the observed errors (<= 0.18 on logits spanning
about +-6) with headroom; exact figures are printed in the test summary and
recorded in TESTED_VERSIONS.md.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from conftest import (SEQ_LENS, SPLIT, TINY, compare_with_retry, make_prompt, needs_coreml_state, record,
                      run_stream)

pytestmark = [pytest.mark.slow, needs_coreml_state]

#: max abs difference allowed between Core ML (fp16) and float32 logits
LOGIT_TOL = 0.3
#: max abs difference allowed between the float32 NE emulation and Hugging Face
EMULATION_TOL = 0.1

UNITS = [pytest.param("cpu", id="cpu"), pytest.param("ne", id="cpu_and_ne", marks=pytest.mark.ane)]

# (prompt tokens, new tokens) -> expected buckets during the run
PROMPTS = {
    "bucket64_short": (5, 8, [64]),
    "bucket64_long": (40, 8, [64]),
    "bucket128": (70, 8, [128]),
    "bucket256": (150, 8, [256]),
    "hop_64_to_128": (60, 10, [64, 128]),
    "hop_128_to_256": (124, 10, [128, 256]),
}


def _torch_backend(model_dir, mask_variant, integrate_head=True, split=SPLIT):
    from anefactory.inference import TorchBackend

    return TorchBackend(model_dir, "qwen3", SEQ_LENS, split, integrate_head, maskVariant=mask_variant)


def _tokens_agree_within(tokens, ref_logits, tol):
    """Every chosen token must be a top token of the reference up to ``tol``.

    A random tiny model has near-ties (top-1/top-2 margins below the fp16
    error occur), so plain argmax equality would test luck, not correctness.
    """
    bad = []
    for step, token in enumerate(tokens):
        if ref_logits[step].max() - ref_logits[step][token] > tol:
            bad.append(step)
    return bad


_compare = compare_with_retry      # one documented retry for sporadic Core ML mismatches, see conftest.py


# --------------------------------------------------------------------------- artifact set
def test_artifact_set_is_complete(artifacts, tiny_qwen3_dir):
    d = artifacts["default"]
    names = sorted(n for n in os.listdir(d) if n.endswith(".mlpackage"))
    assert names == sorted([
        "emb.mlpackage", "maskPrefill.mlpackage", "maskPrefill64.mlpackage",
        "decoderPrefill0.mlpackage", "decoderPrefill1.mlpackage",
        "decoderExt0.mlpackage", "decoderExt1.mlpackage",
        "prefillCache0.mlpackage", "prefillCache1.mlpackage",
        "extCache0.mlpackage", "extCache1.mlpackage",
    ])
    assert os.path.exists(os.path.join(d, "anefactory_meta.json"))
    # the tokenizer files the Swift runtime loads, byte-identical to the checkpoint's
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        with open(os.path.join(d, name), "rb") as a, open(os.path.join(tiny_qwen3_dir, name), "rb") as b:
            assert a.read() == b.read(), name
    meta = json.load(open(os.path.join(d, "anefactory_meta.json")))
    assert meta["tokenizerFiles"] == ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]
    from transformers import AutoTokenizer

    assert AutoTokenizer.from_pretrained(d)("w3 w7 w330")["input_ids"] == [3, 7, 330]


def _mil_op_types(package):
    import coremltools as ct

    spec = ct.models.MLModel(package, skip_model_load=True).get_spec()
    return [op.type for blk in spec.mlProgram.functions["main"].block_specializations.values()
            for op in blk.operations]


def test_default_ext_cache_auto_selection_follows_probe(artifacts, ext_cache_probe):
    """``extCacheVariant="auto"`` (default): the exported writer is the author's
    ``slice_update`` exactly when the probe of this machine shows it working,
    otherwise ``where``; choice and probe results are in the metadata."""
    ok, observed = ext_cache_probe
    meta = json.load(open(os.path.join(artifacts["default"], "anefactory_meta.json")))
    expected_variant = "slice_update" if ok else "where"
    assert meta["maskVariant"] == "permuted" and meta["reproduce2025"] is False and meta["knownDefects"] == []
    assert meta["extCacheVariantRequested"] == "auto"
    assert meta["extCacheVariant"] == expected_variant, meta["extCacheSelection"]
    assert meta["extCacheSelection"].startswith("auto: ")
    probe = meta["extCacheProbe"]
    assert probe["expected"] == [1, 0, 3, 0, 0, 6, 0, 8]
    by_key = {(r["variant"], r["computeUnits"]): r for r in probe["results"]}
    assert by_key[("slice_update", "CPU_AND_NE")]["ok"] is ok
    assert by_key[("slice_update", "CPU_AND_NE")]["observed"] == observed
    if not ok:
        assert by_key[("where", "CPU_AND_NE")]["ok"] is True and by_key[("where", "CPU_ONLY")]["ok"] is True
    ops = _mil_op_types(os.path.join(artifacts["default"], "extCache0.mlpackage"))
    assert ("select" in ops) == (expected_variant == "where")
    record(test="auto_selection", ext_cache_probe_ok=ok, probe_observed=observed, exported=meta["extCacheVariant"])


def test_explicit_variants_are_exported_as_requested(artifacts):
    """Every variant stays selectable; the metadata and the exported cache-writer
    graph say which one was used (``where`` contains a ``select``)."""
    for key in [("permuted", "where"), ("original", "where"), ("original", "slice_update")]:
        d = artifacts[key]
        meta = json.load(open(os.path.join(d, "anefactory_meta.json")))
        assert (meta["maskVariant"], meta["extCacheVariant"]) == key
        assert meta["extCacheVariantRequested"] == key[1]
        assert meta["extCacheSelection"].startswith("explicit: ")
        ops = _mil_op_types(os.path.join(d, "extCache0.mlpackage"))
        assert ("select" in ops) == (key[1] == "where"), (key, ops)


def test_reproduce_2025_artifact_metadata(artifacts, ext_cache_probe):
    """``reproduce2025=True`` exports the author's choices and says so."""
    ok, observed = ext_cache_probe
    meta = json.load(open(os.path.join(artifacts[("original", "slice_update")], "anefactory_meta.json")))
    assert meta["reproduce2025"] is True
    assert meta["maskVariant"] == "original" and meta["extCacheVariant"] == "slice_update"
    assert meta["computePrecision"] == "float16"
    assert meta["extCacheSelection"] == "explicit: extCacheVariant='slice_update' (reproduce2025)"
    assert len(meta["knownDefects"]) == 2
    rows = [r for r in meta["extCacheProbe"]["results"] if r["computeUnits"] == "CPU_AND_NE"]
    assert rows[0]["variant"] == "slice_update" and rows[0]["ok"] is ok and rows[0]["observed"] == observed


def test_exported_shapes_match_documentation(artifacts):
    """Every input / output / state shape stated in README.md, from the specs."""
    import coremltools as ct
    from anefactory.coreml_patches import enumerated_shapes_in_spec

    d = artifacts["default"]
    H, nkv, hd, L = TINY["hidden_size"], TINY["num_key_value_heads"], TINY["head_dim"], SPLIT[0]

    def spec(name):
        return ct.models.MLModel(os.path.join(d, name + ".mlpackage"), skip_model_load=True).get_spec()

    def states(s):
        return {f.name: list(f.type.stateType.arrayType.shape) for f in s.description.state}

    def outputs(s):
        return sorted(f.name for f in s.description.output)

    s = spec("emb")
    assert enumerated_shapes_in_spec(s) == {"inputIds": [[1, 1], [1, 64], [1, 128], [1, 256]]}
    assert outputs(s) == ["hiddenStates"]

    s = spec("decoderPrefill0")
    assert enumerated_shapes_in_spec(s) == {
        "x": [[1, 128, H], [1, 256, H]],
        "mask": [[1, 1, 128, 128], [1, 1, 256, 256]],
        "posIds": [[128, 1], [256, 1]],
    }
    assert outputs(s) == ["hiddenStates", "kvs"] and states(s) == {}
    assert outputs(spec("decoderPrefill1")) == ["kvs", "logits0", "logits1", "logits2"]

    s = spec("decoderExt0")
    assert enumerated_shapes_in_spec(s) == {
        "x": [[1, 64, H], [1, 1, H], [1, 1, H + 1], [1, 1, H + 2]],
        "mask": [[1, 1, 64, 65], [1, 1, 1, 64], [1, 1, 1, 128], [1, 1, 1, 256]],
        "posIds": [[64, 1], [1, 1], [1, 2], [1, 3]],
    }
    assert states(s) == {"kvCache": [2, L, 256, nkv, hd]}
    assert outputs(spec("decoderExt1")) == ["kvs", "logits0", "logits1", "logits2"]

    s = spec("prefillCache0")
    assert enumerated_shapes_in_spec(s) == {"new_kv": [[2, L, n, nkv, hd] for n in SEQ_LENS]}
    assert states(s) == {"kvCache": [2, L, 256, nkv, hd]}

    s = spec("extCache0")
    assert enumerated_shapes_in_spec(s) == {"new_kv": [[2, L, 1, nkv, hd]], "position": [[1]]}
    assert states(s) == {"kvCache": [2, L, 256, nkv, hd]}

    for name in ("maskPrefill", "maskPrefill64"):
        s = spec(name)
        assert enumerated_shapes_in_spec(s) == {"seq_len": [[1]], "index": [[1]]}
        assert outputs(s) == ["mask"]


# --------------------------------------------------------------------------- reference-exact configuration
@pytest.mark.parametrize("units", UNITS)
@pytest.mark.parametrize("case", list(PROMPTS))
def test_pipeline_matches_huggingface_reference(case, units, artifacts, backends, reference, tiny_qwen3_dir):
    """prefill -> cache write -> token-by-token decode (-> bucket hop) vs HF,
    with the artifact set produced by the RELEASE DEFAULTS (no opt-in)."""
    n, steps, buckets = PROMPTS[case]
    prompt = make_prompt(n)
    forced, ref_logits = reference.greedy(prompt, steps)
    backend = backends.get(artifacts["default"], units)
    meta = json.load(open(os.path.join(artifacts["default"], "anefactory_meta.json")))

    tokens, logits, trace, err, strict = _compare(case, backend, prompt, steps, forced, ref_logits, LOGIT_TOL, units)
    assert sorted(set(t["bucket"] for t in trace)) == buckets
    assert trace[0]["phase"] == "prefill" and all(t["phase"] == "ext" for t in trace[1:])
    assert trace[0]["decoder"] == ("ext" if buckets[0] == 64 else "prefill")

    # free-running greedy decode (no teacher forcing)
    free_tokens, _, _ = run_stream(backend, prompt, steps)
    free_strict = sum(int(a == b) for a, b in zip(free_tokens, forced))

    margins = np.sort(ref_logits, axis=1)
    record(test="coreml_vs_hf", config=f"defaults ({meta['maskVariant']}+auto->{meta['extCacheVariant']})",
           case=case, units=units, prompt_tokens=n, steps=steps,
           buckets=buckets, max_abs_logit_err=round(err, 4), forced_token_agreement=f"{strict}/{steps}",
           free_run_token_agreement=f"{free_strict}/{steps}",
           min_ref_top1_top2_margin=round(float((margins[:, -1] - margins[:, -2]).min()), 4),
           ref_logit_range=[round(float(ref_logits.min()), 2), round(float(ref_logits.max()), 2)])

    assert err < LOGIT_TOL, f"{case}/{units}: max abs logit error {err}"
    assert _tokens_agree_within(tokens, ref_logits, LOGIT_TOL) == []


@pytest.mark.parametrize("case", list(PROMPTS))
def test_float32_emulation_matches_huggingface_reference(case, reference, tiny_qwen3_dir):
    """The NE re-implementation (log-domain norm, fp16 RoPE frequencies, stack /
    split attention, slot-0 swap, read-only cache) equals the reference model
    when the mask is an exact permutation.  Pure PyTorch, no Core ML."""
    n, steps, _ = PROMPTS[case]
    prompt = make_prompt(n)
    forced, ref_logits = reference.greedy(prompt, steps)
    tokens, logits, _ = run_stream(_torch_backend(tiny_qwen3_dir, "permuted"), prompt, steps, forced=forced)
    err = float(np.abs(logits - ref_logits).max())
    record(test="torch_emulation_vs_hf", config="permuted", case=case, max_abs_logit_err=round(err, 4),
           forced_token_agreement=f"{sum(int(a == b) for a, b in zip(tokens, forced))}/{steps}")
    assert err < EMULATION_TOL


# --------------------------------------------------------------------------- author's configuration
@pytest.mark.parametrize("units", UNITS)
@pytest.mark.parametrize("case", list(PROMPTS))
def test_author_mask_coreml_matches_its_torch_emulation(case, units, artifacts, backends, reference, tiny_qwen3_dir):
    """With the ORIGINAL mask generator Core ML reproduces the exported
    algorithm (its float32 emulation); the per-token cache writer is the
    workaround variant so that decode can be checked on this OS."""
    n, steps, buckets = PROMPTS[case]
    prompt = make_prompt(n)
    forced, ref_logits = reference.greedy(prompt, steps)
    _, emu_logits, _ = run_stream(_torch_backend(tiny_qwen3_dir, "original"), prompt, steps, forced=forced)
    backend = backends.get(artifacts[("original", "where")], units)
    tokens, logits, trace, err, _ = _compare(case, backend, prompt, steps, forced, emu_logits, LOGIT_TOL, units)
    hf_err = float(np.abs(logits - ref_logits).max())
    strict_hf = sum(int(a == b) for a, b in zip(tokens, forced))
    record(test="coreml_vs_emulation", config="original-mask+where", case=case, units=units,
           max_abs_logit_err_vs_emulation=round(err, 4), max_abs_logit_err_vs_hf=round(hf_err, 4),
           token_agreement_vs_hf=f"{strict_hf}/{steps}")
    assert sorted(set(t["bucket"] for t in trace)) == buckets
    assert err < LOGIT_TOL


def test_author_mask_deviates_from_reference(reference, tiny_qwen3_dir):
    """Characterisation (pinned, not desired): the original mask is not a
    permuted causal mask, so a multi-layer model driven with it does NOT
    reproduce the reference logits.  See ``masks.py``."""
    worst, rows = 0.0, []
    for case in ("bucket64_long", "bucket128"):
        n, steps, _ = PROMPTS[case]
        prompt = make_prompt(n)
        forced, ref_logits = reference.greedy(prompt, steps)
        tokens, logits, _ = run_stream(_torch_backend(tiny_qwen3_dir, "original"), prompt, steps, forced=forced)
        err = float(np.abs(logits - ref_logits).max())
        agree = sum(int(a == b) for a, b in zip(tokens, forced))
        rows.append((case, err, agree, steps))
        record(test="torch_emulation_vs_hf", config="original-mask", case=case, max_abs_logit_err=round(err, 4),
               forced_token_agreement=f"{agree}/{steps}")
        worst = max(worst, err)
    assert worst > 10 * EMULATION_TOL, rows


@pytest.mark.parametrize("units", UNITS)
def test_author_configuration_prefill(units, artifacts, backends, tiny_qwen3_dir):
    """Author's 2025 configuration (``reproduce2025=True``) end to end, prefill
    only (first token): bucket 64 through the ext decoder and buckets 128 / 256
    through the prefill decoder."""
    backend = backends.get(artifacts[("original", "slice_update")], units)
    emulation = _torch_backend(tiny_qwen3_dir, "original")
    for n in (5, 40, 70, 150):
        prompt = make_prompt(n)
        forced, emu_logits, _ = run_stream(emulation, prompt, 1)
        _, logits, _, err, _ = _compare(f"author_prefill_{n}", backend, prompt, 1, forced, emu_logits, LOGIT_TOL, units)
        record(test="coreml_vs_emulation", config="author-defaults", case=f"prefill_{n}", units=units,
               max_abs_logit_err_vs_emulation=round(err, 4))
        assert err < LOGIT_TOL


@pytest.mark.parametrize("units", UNITS)
def test_author_configuration_decode(units, artifacts, backends, ext_cache_probe, tiny_qwen3_dir):
    """Author's 2025 configuration (``reproduce2025=True``) end to end INCLUDING token-by-token decode.

    Needs the author's ``extCache`` (``slice_update`` with a runtime start
    index on a Core ML state) to write to the requested slot.  On macOS
    26.5.2 it writes to slot 0 instead; the test is then an explicit xfail.
    """
    ok, observed = ext_cache_probe
    backend = backends.get(artifacts[("original", "slice_update")], units)
    emulation = _torch_backend(tiny_qwen3_dir, "original")
    prompt = make_prompt(40)
    steps = 8
    forced, emu_logits, _ = run_stream(emulation, prompt, steps)
    _, logits, _ = run_stream(backend, prompt, steps, forced=forced)
    per_step = np.abs(logits - emu_logits).max(axis=1)
    record(test="coreml_vs_emulation", config="author-defaults", case="decode_40", units=units,
           per_step_max_abs_logit_err=[round(float(v), 3) for v in per_step], ext_cache_probe_ok=ok)
    if not ok:
        assert per_step[0] < LOGIT_TOL  # the prefill step is still right
        pytest.xfail(
            "Core ML on this OS executes the author's extCache (read_state -> slice_update with a runtime "
            f"begin -> coreml_update_state) as a write to slot 0: probe read back {observed} instead of "
            "[1,0,3,0,0,6,0,8]. Observed on macOS 26.5.2 (25F84), coremltools 8.3.0, CPU_ONLY and CPU_AND_NE. "
            "Last toolchain the author recorded: coremltools 8.3.0 / torch 2.7.1 (2025-09) and torch 2.9.1 "
            "(2026-08), iOS 18 / macOS 15 era. The release default extCacheVariant='auto' exports 'where' here."
        )
    assert float(per_step.max()) < LOGIT_TOL


# --------------------------------------------------------------------------- other configurations
@pytest.fixture(scope="module")
def split_head_artifacts(workdir, tiny_qwen3_dir):
    from anefactory import Converter

    out = os.path.join(workdir, "art_split_head")
    Converter(out, tiny_qwen3_dir, "qwen3", seqLens=SEQ_LENS, splitLayerSizes=[4], integrateHead=False,
              compression="none").convertAll()       # release defaults for mask and cache writer
    return out


@pytest.mark.parametrize("case", ["bucket64_long", "hop_64_to_128", "bucket128"])
def test_separate_head_single_chunk(case, split_head_artifacts, backends, reference):
    """``integrateHead=False`` with one 4-layer chunk: ``head.mlpackage`` gets
    ``(1, 64, hidden)`` from prefill decoders and ``(1, 1, hidden)`` in decode."""
    assert os.path.exists(os.path.join(split_head_artifacts, "head.mlpackage"))
    n, steps, buckets = PROMPTS[case]
    prompt = make_prompt(n)
    forced, ref_logits = reference.greedy(prompt, steps)
    backend = backends.get(split_head_artifacts, "ne")
    tokens, logits, trace, err, strict = _compare(case, backend, prompt, steps, forced, ref_logits, LOGIT_TOL, "ne")
    record(test="coreml_vs_hf", config="separate-head,1-chunk,defaults", case=case, units="ne",
           max_abs_logit_err=round(err, 4), forced_token_agreement=f"{strict}/{steps}")
    assert sorted(set(t["bucket"] for t in trace)) == buckets
    assert err < LOGIT_TOL


@pytest.fixture(scope="module")
def palettized_artifacts(workdir, tiny_qwen3_dir):
    from anefactory import Converter

    out = os.path.join(workdir, "art_ptq8")
    Converter(out, tiny_qwen3_dir, "qwen3", seqLens=SEQ_LENS, splitLayerSizes=SPLIT, integrateHead=True,
              ptq=True).convertAll()                 # release defaults for mask and cache writer
    return out


def test_route_a_8bit_palettization(palettized_artifacts, backends, reference):
    """Route A (``ptq=True``, 8-bit k-means LUTs, the author's last recorded
    setting) converts, contains palettized weights and still tracks the
    reference.  The bound is loose: 256 clusters on tiny random matrices are
    not representative of LLM weights; this is a smoke test of the route."""
    import coremltools as ct

    model = ct.models.MLModel(os.path.join(palettized_artifacts, "decoderExt0.mlpackage"), skip_model_load=True)
    ops = [op.op_type for op in model._mil_program.functions["main"].operations] if model._mil_program else []
    if ops:
        assert "constexpr_lut_to_dense" in ops, "no palettized weight in the converted decoder"

    worst = 0.0
    for case in ("bucket64_long", "hop_64_to_128"):
        n, steps, _ = PROMPTS[case]
        prompt = make_prompt(n)
        forced, ref_logits = reference.greedy(prompt, steps)
        backend = backends.get(palettized_artifacts, "ne")
        tokens, logits, _, err, strict = _compare(case, backend, prompt, steps, forced, ref_logits, 1.5, "ne")
        record(test="coreml_vs_hf", config="ptq 8-bit,defaults", case=case, units="ne",
               max_abs_logit_err=round(err, 4), forced_token_agreement=f"{strict}/{steps}")
        worst = max(worst, err)
    assert worst < 1.5


def test_compile_step_and_compiled_models(workdir, artifacts, reference):
    """``Converter.compile_mlpackages`` (``xcrun coremlcompiler``) and running
    the resulting ``.mlmodelc`` directories, which is what the app ships."""
    if shutil.which("xcrun") is None:
        pytest.skip("xcrun not available (Xcode command line tools needed for coremlcompiler)")
    from anefactory import Converter
    from anefactory.inference import CoreMLBackend

    src = artifacts["default"]
    out = os.path.join(workdir, "art_compiled")
    shutil.copytree(src, out)
    compiled = Converter.compile_mlpackages(out)
    assert len(compiled) == 11, compiled
    for name in os.listdir(out):
        if name.endswith(".mlpackage"):
            shutil.rmtree(os.path.join(out, name))  # force the backend to use .mlmodelc

    n, steps, _ = PROMPTS["hop_64_to_128"]
    prompt = make_prompt(n)
    forced, ref_logits = reference.greedy(prompt, steps)
    backend = CoreMLBackend(out, decoder_compute_units="CPU_AND_NE")
    tokens, logits, _, err, strict = _compare("compiled", backend, prompt, steps, forced, ref_logits, LOGIT_TOL, "ne")
    record(test="coreml_vs_hf", config="compiled .mlmodelc,defaults", case="hop_64_to_128", units="ne",
           max_abs_logit_err=round(err, 4), forced_token_agreement=f"{strict}/{steps}")
    assert err < LOGIT_TOL


_CPU_ONLY_PREFILL_PROBE = r"""
import sys, numpy as np, coremltools as ct
m = ct.models.MLModel(sys.argv[1], compute_units=ct.ComputeUnit.CPU_ONLY)
s, h = 128, int(sys.argv[2])
m.predict({"x": np.random.rand(1, s, h).astype(np.float32),
           "mask": np.zeros((1, 1, s, s), dtype=np.float32),
           "posIds": np.arange(s, dtype=np.float32).reshape(s, 1)})
print("PREDICTION-OK")
"""


def test_prefill_decoder_cpu_only_canary(artifacts):
    """Known issue canary: ``decoderPrefill{i}`` under CPU_ONLY.

    On macOS 26.5.2 the first prediction kills the process inside libBNNS
    (EXC_BREAKPOINT in ``BNNSGraphContextExecute_v2``); the same model runs
    under CPU_AND_NE / CPU_AND_GPU / ALL, and the runtime loads it with
    ``.cpuAndNeuralEngine``.  Run in a subprocess so a crash cannot take the
    test session down.  Passes where the OS does not crash.
    """
    path = os.path.join(artifacts["default"], "decoderPrefill0.mlpackage")
    proc = subprocess.run([sys.executable, "-c", _CPU_ONLY_PREFILL_PROBE, path, str(TINY["hidden_size"])],
                          capture_output=True, text=True, timeout=600)
    record(test="canary", case="decoderPrefill0 CPU_ONLY", returncode=proc.returncode,
           ok="PREDICTION-OK" in proc.stdout)
    if proc.returncode < 0:
        pytest.xfail(f"decoderPrefill0 with CPU_ONLY terminated by signal {-proc.returncode} on this OS "
                     "(macOS 26.5.2: SIGTRAP in libBNNS BNNSGraphContextExecute_v2). Prefill decoders must be "
                     "loaded with CPU_AND_NE, as the runtime does.")
    assert proc.returncode == 0 and "PREDICTION-OK" in proc.stdout, proc.stderr[-2000:]


@pytest.mark.ane
def test_compute_plan_prefers_neural_engine_for_decoders(workdir, artifacts):
    """Functional inspection (not a measurement): which device Core ML's compute
    plan *prefers* for each operation when the models are loaded the way the
    runtime loads them (CPU_AND_NE).  Recorded in the results table.

    The point of the whole design is that the decoders are ANE-resident; a
    conversion change that silently pushed them to the CPU would not be caught
    by any numerical comparison, so this is asserted for the decoder families
    on Apple silicon.  The cache writers and the embedding are expected on the
    CPU (state writes / gather) and are only recorded.
    """
    import collections
    import platform

    if platform.machine() != "arm64":
        pytest.skip("Neural Engine placement can only be inspected on Apple silicon")
    if shutil.which("xcrun") is None:
        pytest.skip("xcrun not available (needed to compile the packages for MLComputePlan)")
    try:
        from coremltools.models.compute_plan import MLComputePlan
    except ImportError:
        pytest.skip("coremltools without MLComputePlan")
    import coremltools as ct

    src = artifacts["default"]
    out = os.path.join(workdir, "plan_compiled")
    os.makedirs(out, exist_ok=True)
    fractions = {}
    for name in ("decoderExt0", "decoderExt1", "decoderPrefill0", "decoderPrefill1", "prefillCache0", "extCache0", "emb"):
        subprocess.run(["xcrun", "coremlcompiler", "compile", os.path.join(src, name + ".mlpackage"), out],
                       check=True, capture_output=True)
        plan = MLComputePlan.load_from_path(os.path.join(out, name + ".mlmodelc"),
                                            compute_units=ct.ComputeUnit.CPU_AND_NE)
        counts = collections.Counter()
        for op in plan.model_structure.program.functions["main"].block.operations:
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            if usage is None:
                continue                                  # constants
            counts[type(usage.preferred_compute_device).__name__.replace("ML", "").replace("ComputeDevice", "")] += 1
        total = sum(counts.values())
        fractions[name] = counts.get("NeuralEngine", 0) / max(total, 1)
        record(test="compute_plan", model=name, requested="CPU_AND_NE", preferred_device_op_counts=dict(counts))
    for name in ("decoderExt0", "decoderExt1", "decoderPrefill0", "decoderPrefill1"):
        assert fractions[name] > 0.9, f"{name}: only {fractions[name]:.0%} of the operations prefer the Neural Engine"
