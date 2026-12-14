# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Release defaults, ``reproduce2025`` and the ``"auto"`` cache-writer choice.

Pure Python: the cache-writer probe is replaced by a stub, nothing is
converted.  The real probe and real conversions are covered by
``test_end_to_end.py`` (``test_default_ext_cache_auto_selection_follows_probe``,
``test_reproduce_2025_artifact_metadata``) and ``test_cli.py``.
"""
from __future__ import annotations

import itertools
import os
import shutil

import pytest

WORKING = [1.0, 0.0, 3.0, 0.0, 0.0, 6.0, 0.0, 8.0]
SLOT0 = [8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]     # what slice_update read back on macOS 26.5.2


def _converter(model_dir, out, **kw):
    from anefactory import Converter

    return Converter(str(out), model_dir, "qwen3", seqLens=[64, 128], splitLayerSizes=[4], integrateHead=True,
                     compression="none", **kw)


@pytest.fixture
def stub_probe(monkeypatch):
    """Replace the Core ML probe: ``behaviour[variant]`` = 'ok' | 'slot0' | 'error'."""
    import anefactory.converter as conv

    behaviour = {"slice_update": "ok", "where": "ok"}
    calls = []

    def fake(variant, compute_units="CPU_AND_NE", slots=8):
        calls.append((variant, compute_units))
        mode = behaviour[variant]
        if mode == "error":
            raise RuntimeError("Core ML state unavailable (stub)")
        return (True, list(WORKING)) if mode == "ok" else (False, list(SLOT0))

    monkeypatch.setattr(conv, "check_ext_cache_write", fake)
    return behaviour, calls


def test_release_defaults(tiny_qwen3_dir, tmp_path):
    c = _converter(tiny_qwen3_dir, tmp_path)
    assert c.maskVariant == "permuted"
    assert c.extCacheVariantRequested == "auto" and c.extCacheVariant is None
    assert c.reproduce2025 is False
    meta = c.meta()
    assert meta["maskVariant"] == "permuted" and meta["extCacheVariant"] is None
    assert meta["extCacheProbe"] is None and meta["knownDefects"] == []

    from anefactory.inference import TorchBackend
    from anefactory.masks import TriangularMaskGenerator
    import inspect

    assert inspect.signature(TorchBackend).parameters["maskVariant"].default == "permuted"
    assert TriangularMaskGenerator(True).variant == "permuted"


@pytest.mark.parametrize("slice_update, exported", [("ok", "slice_update"), ("slot0", "where"), ("error", "where")])
def test_auto_selection(slice_update, exported, stub_probe, tiny_qwen3_dir, tmp_path, capsys):
    behaviour, calls = stub_probe
    behaviour["slice_update"] = slice_update
    c = _converter(tiny_qwen3_dir, tmp_path)
    assert c.resolveExtCacheVariant() == exported
    assert c.resolveExtCacheVariant() == exported          # decided once
    out = capsys.readouterr().out
    assert out.count("extCache writer:") == 1 and f"extCache writer: '{exported}' - auto: " in out
    assert "extCache probe: variant=slice_update computeUnits=CPU_AND_NE" in out
    # slice_update is probed under every unit; 'where' is verified when it is exported
    probed = {(v, u) for v, u in calls}
    assert {("slice_update", "CPU_AND_NE"), ("slice_update", "CPU_ONLY")} <= probed
    assert (("where", "CPU_AND_NE") in probed) == (exported == "where")
    meta = c.meta()
    assert meta["extCacheVariant"] == exported and meta["extCacheVariantRequested"] == "auto"
    assert meta["extCacheSelection"].startswith("auto: ")
    assert meta["extCacheProbe"]["expected"] == WORKING
    first = meta["extCacheProbe"]["results"][0]
    assert (first["variant"], first["computeUnits"]) == ("slice_update", "CPU_AND_NE")
    if slice_update == "error":
        assert first["ok"] is None and "stub" in first["error"]
        assert "probe could not run" in meta["extCacheSelection"]
    else:
        assert first["ok"] is (slice_update == "ok")
        assert first["observed"] == (WORKING if slice_update == "ok" else SLOT0)


def test_auto_requires_every_probe_unit(stub_probe, tiny_qwen3_dir, tmp_path, monkeypatch):
    """slice_update is chosen only if it works under CPU_AND_NE *and* CPU_ONLY."""
    import anefactory.converter as conv

    def fake(variant, compute_units="CPU_AND_NE", slots=8):
        if variant == "slice_update" and compute_units == "CPU_ONLY":
            return False, list(SLOT0)
        return True, list(WORKING)

    monkeypatch.setattr(conv, "check_ext_cache_write", fake)
    assert _converter(tiny_qwen3_dir, tmp_path).resolveExtCacheVariant() == "where"


def test_explicit_variant_warns_when_broken(stub_probe, tiny_qwen3_dir, tmp_path, capsys):
    behaviour, _ = stub_probe
    behaviour["slice_update"] = "slot0"
    c = _converter(tiny_qwen3_dir, tmp_path, extCacheVariant="slice_update")
    assert c.resolveExtCacheVariant() == "slice_update"     # explicit choice is respected
    out = capsys.readouterr().out
    assert "WARNING: on this machine the exported extCache variant 'slice_update'" in out
    assert c.meta()["extCacheSelection"] == "explicit: extCacheVariant='slice_update'"


@pytest.mark.parametrize("mask, cache", list(itertools.product(["original", "permuted"],
                                                                ["auto", "slice_update", "where"])))
def test_every_variant_selectable(mask, cache, tiny_qwen3_dir, tmp_path):
    c = _converter(tiny_qwen3_dir, tmp_path, maskVariant=mask, extCacheVariant=cache)
    assert c.maskVariant == mask and c.extCacheVariantRequested == cache
    assert c.extCacheVariant == (None if cache == "auto" else cache)


def test_unknown_variants_rejected(tiny_qwen3_dir, tmp_path):
    for kw in (dict(maskVariant="exact"), dict(extCacheVariant="scatter"), dict(computePrecision="bfloat16")):
        with pytest.raises(ValueError):
            _converter(tiny_qwen3_dir, tmp_path, **kw)


def test_reproduce_2025(stub_probe, tiny_qwen3_dir, tmp_path, capsys):
    from anefactory.converter import REPRODUCE_2025

    c = _converter(tiny_qwen3_dir, tmp_path, reproduce2025=True)
    err = capsys.readouterr().err
    assert "WARNING (--reproduce-2025" in err and "slot 0" in err and "not an exact permutation" in err
    assert (c.maskVariant, c.extCacheVariant, c.computePrecision) == (
        REPRODUCE_2025["maskVariant"], REPRODUCE_2025["extCacheVariant"], REPRODUCE_2025["computePrecision"])
    assert c.nbits == 8                                     # the final commit's Route A width; unchanged
    meta = c.meta()
    assert meta["reproduce2025"] is True and len(meta["knownDefects"]) == 2
    assert meta["maskVariant"] == "original" and meta["extCacheVariant"] == "slice_update"
    assert c.resolveExtCacheVariant() == "slice_update"
    assert c.meta()["extCacheSelection"] == "explicit: extCacheVariant='slice_update' (reproduce2025)"

    # repeating the 2025 values is allowed; a conflicting one is not
    _converter(tiny_qwen3_dir, tmp_path, reproduce2025=True, maskVariant="original",
               extCacheVariant="slice_update", computePrecision="float16")
    for kw in (dict(maskVariant="permuted"), dict(extCacheVariant="where"), dict(extCacheVariant="auto"),
               dict(computePrecision="float32")):
        with pytest.raises(ValueError, match="conflicting arguments"):
            _converter(tiny_qwen3_dir, tmp_path, reproduce2025=True, **kw)


def test_tokenizer_files_copied(tiny_qwen3_dir, tmp_path):
    c = _converter(tiny_qwen3_dir, tmp_path / "out")
    assert c.copyTokenizerFiles() == ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]
    for name in c.tokenizerFiles:
        with open(os.path.join(tmp_path, "out", name), "rb") as a, open(os.path.join(tiny_qwen3_dir, name), "rb") as b:
            assert a.read() == b.read()
    assert c.meta()["tokenizerFiles"] == c.tokenizerFiles


def test_missing_tokenizer_files_warn(tiny_qwen3_dir, tmp_path, capsys):
    bare = tmp_path / "bare"
    bare.mkdir()
    for name in os.listdir(tiny_qwen3_dir):
        if name == "config.json" or name.endswith(".safetensors"):
            shutil.copy(os.path.join(tiny_qwen3_dir, name), bare / name)
    c = _converter(str(bare), tmp_path / "out")
    assert c.copyTokenizerFiles() == []
    out = capsys.readouterr().out
    assert "WARNING: tokenizer.json not found" in out and "WARNING: tokenizer_config.json not found" in out
