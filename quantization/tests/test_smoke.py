# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Functional smoke tests of the palettization route on tiny random Qwen3 models.

No pretrained weights, no dataset and no network are used: models are randomly
initialised from a small ``Qwen3Config`` and calibration items are random token ids.
The tests check that the code runs and that its outputs have the structure the
converter expects; they say nothing about model quality or speed.

They need the pinned environment (requirements.txt) with both patches installed
(``python scripts/apply_patches.py apply``) and are skipped otherwise.
"""

import importlib.util
import inspect
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("coremltools")
transformers = pytest.importorskip("transformers")

from coremltools.optimize.torch._utils import k_means  # noqa: E402
from safetensors import safe_open  # noqa: E402
from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

HEAD_PATCHED = "lm_head_1" in inspect.getsource(transformers.models.qwen3.modeling_qwen3)
KMEANS_PATCHED = "Add fast k-means mode support similar to the elif block" in inspect.getsource(k_means)

needs_head_patch = pytest.mark.skipif(not HEAD_PATCHED, reason="transformers three-way-head patch not installed")
needs_kmeans_patch = pytest.mark.skipif(not KMEANS_PATCHED, reason="coremltools k_means patch not installed")


def tiny_config(vocab_size=3072, **kwargs):
    # Like the Qwen3 0.6B / 1.7B / 4B checkpoints, input and output embeddings are tied.
    # The SKM route depends on it: an untied, unused ``lm_head`` gets no gradient and
    # coremltools' sensitivity step then fails on ``param.grad`` being None.
    kwargs.setdefault("tie_word_embeddings", True)
    return Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        **kwargs,
    )


def save_tiny_model(path, vocab_size=3072, seed=0):
    torch.manual_seed(seed)
    model = Qwen3ForCausalLM(tiny_config(vocab_size)).eval()
    model.save_pretrained(path, safe_serialization=True)
    return path


def random_calibration_items(n, vocab_size, length=24, seed=0):
    generator = torch.Generator().manual_seed(seed)
    items = []
    for _ in range(n):
        tokens = torch.randint(0, vocab_size, (1, length + 1), generator=generator)
        items.append({"input_ids": tokens[:, :-1], "labels": tokens[:, 1:]})
    return items


def load_module_from(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # transformers' decorators look the module up by name
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- head split


@needs_head_patch
def test_three_way_head_reproduces_the_single_head():
    """lm_head_1/2/3 loaded from lm_head give the same logits as lm_head itself."""
    import palettize_skm

    torch.manual_seed(0)
    model = Qwen3ForCausalLM(tiny_config(vocab_size=3073)).eval()  # 3073 % 3 == 1, like 151936
    palettize_skm.loadHeadsweight(model)
    assert model.lm_head_1.out_features == 1024
    assert model.lm_head_3.out_features == 1025
    input_ids = torch.randint(0, 3073, (1, 12))
    with torch.no_grad():
        hidden = model.model(input_ids=input_ids).last_hidden_state
        heads = (model.lm_head_1, model.lm_head_2, model.lm_head_3)
        assert torch.equal(torch.cat([head.weight for head in heads]), model.lm_head.weight)
        reference = model.lm_head(hidden)
        split = torch.cat([head(hidden) for head in heads], dim=-1)
        logits = model(input_ids=input_ids).logits
    assert torch.equal(logits, split)
    # Different matrix widths can change the order of float32 accumulation.
    torch.testing.assert_close(logits, reference, rtol=1e-6, atol=1e-6)


def vendored(name):
    """Load a vendored modeling file by path, independent of what is installed."""
    return load_module_from(ROOT / "vendor/transformers" / f"{name}.py", f"transformers.models.qwen3._vendored_{name}")


def test_per_head_qkv_variant_reproduces_the_standard_model():
    """vendor/transformers/modeling_qwen3_ext.py + loadAttentionHeadWeight == q/k/v_proj."""
    import palettize_skm

    base, ext = vendored("modeling_qwen3"), vendored("modeling_qwen3_ext")
    torch.manual_seed(0)
    # declare eager attention so that both variants build an explicit causal mask
    reference = base.Qwen3ForCausalLM(tiny_config(attn_implementation="eager")).eval()
    candidate = ext.Qwen3ForCausalLM(tiny_config(attn_implementation="eager")).eval()
    missing, unexpected = candidate.load_state_dict(reference.state_dict(), strict=False)
    assert not unexpected and all("_heads_proj" in key for key in missing)
    for layer in candidate.model.layers:
        palettize_skm.loadAttentionHeadWeight(layer.self_attn)
        assert layer.self_attn.q_proj is None and layer.self_attn.k_proj is None
    input_ids = torch.randint(0, 3072, (1, 12))
    with torch.no_grad():
        expected = reference(input_ids=input_ids).logits
        got = candidate(input_ids=input_ids).logits
    assert torch.allclose(got, expected, atol=1e-5)


# ------------------------------------------------------------------------------ causality


def leak_from_last_token(model, **forward_kwargs):
    """Largest change of the logits at positions 0..T-2 when only token T-1 is edited."""
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(0, 3072, (1, 12), generator=generator)
    edited = input_ids.clone()
    edited[0, -1] = (edited[0, -1] + 1) % 3072
    with torch.no_grad():
        a = model(input_ids=input_ids, **forward_kwargs).logits
        b = model(input_ids=edited, **forward_kwargs).logits
    return float((a[0, :-1] - b[0, :-1]).abs().max())


def test_as_run_three_way_head_variant_attends_to_future_tokens_by_default():
    """Characterises a defect of the as-run modeling_qwen3.py (see README, known issues).

    With the default attention implementation ("sdpa") the 4.52-era code builds no
    explicit causal mask, expecting SDPA's ``is_causal``; the patch forces the eager
    attention function, which then runs unmasked. Declaring eager attention, or using
    the variant that keeps the upstream dispatch, restores causality.
    """
    torch.manual_seed(0)
    as_run = vendored("modeling_qwen3").Qwen3ForCausalLM(tiny_config()).eval()
    assert as_run.config._attn_implementation == "sdpa"
    assert leak_from_last_token(as_run) > 1e-3
    assert leak_from_last_token(as_run, use_cache=False, is_causual=True) > 1e-3  # as in loss_fn

    declared_eager = vendored("modeling_qwen3").Qwen3ForCausalLM(tiny_config(attn_implementation="eager")).eval()
    assert leak_from_last_token(declared_eager) == 0.0

    upstream_dispatch = vendored("modeling_qwen3_ext").Qwen3ForCausalLM(tiny_config()).eval()
    # (its per-head projections are randomly initialised here; irrelevant for the mask)
    assert leak_from_last_token(upstream_dispatch) == 0.0


# ----------------------------------------------------------------------- calibration loss


@needs_head_patch
def test_loss_fn_scores_position_t_against_token_t_plus_2():
    """Characterises the as-run calibration loss: labels end up shifted twice."""
    import palettize_skm
    import torch.nn.functional as F

    torch.manual_seed(0)
    model = Qwen3ForCausalLM(tiny_config()).eval()
    palettize_skm.loadHeadsweight(model)
    tokens = torch.randint(0, 3072, (1, 20))
    item = {"input_ids": tokens[:, :-1], "labels": tokens[:, 1:]}  # what DecoderDataIterator yields
    with torch.no_grad():
        loss = palettize_skm.loss_fn(model, item)
        logits = model(input_ids=item["input_ids"]).logits
    next_token = F.cross_entropy(logits[0], tokens[0, 1:])  # the intended objective
    token_after_next = F.cross_entropy(logits[0, :-1], tokens[0, 2:])  # what is computed
    assert torch.allclose(loss, token_after_next, atol=1e-5)
    assert not torch.allclose(loss, next_token, atol=1e-3)


@needs_head_patch
@needs_kmeans_patch
def test_corrected_calibration_is_causal_and_scores_the_next_token(tmp_path, monkeypatch):
    """The opt-in --corrected-calibration mode: causal model, plain next-token loss."""
    import palettize_skm
    import torch.nn.functional as F

    original = palettize_skm.corrected_loss_fn
    seen = {}

    def spy(model, datum):
        loss = original(model, datum)
        if not seen:
            with torch.no_grad():
                logits = model(input_ids=datum["input_ids"]).logits
            seen["leak"] = leak_from_last_token(model)
            seen["expected"] = float(F.cross_entropy(logits[0], datum["labels"][0]))
            seen["loss"] = float(loss)
        return loss

    monkeypatch.setattr(palettize_skm, "corrected_loss_fn", spy)  # looked up at call time
    palettized = palettize_skm.palettize_model(
        str(save_tiny_model(tmp_path / "tiny")),
        head_group_sizes=(32, 32, 64),
        calibration_nsamples=2,
        num_kmeans_workers=1,
        device_map="cpu",
        calibration_data=random_calibration_items(2, 3072),
        corrected_calibration=True,
    )
    assert seen["leak"] == 0.0
    assert seen["loss"] == pytest.approx(seen["expected"], rel=1e-5)
    assert "lm_head_1._COREML_/weight/lut" in palettized.state_dict()


@needs_head_patch
@needs_kmeans_patch
def test_as_run_calibration_sees_a_non_causal_model(tmp_path, monkeypatch):
    """Default mode, through from_pretrained exactly as the script does it."""
    import palettize_skm

    original = palettize_skm.loss_fn
    seen = {}

    def spy(model, datum):
        seen.setdefault("leak", leak_from_last_token(model))
        seen.setdefault("attn", model.config._attn_implementation)
        return original(model, datum)

    monkeypatch.setattr(palettize_skm, "loss_fn", spy)
    palettize_skm.palettize_model(
        str(save_tiny_model(tmp_path / "tiny")),
        head_group_sizes=(32, 32, 64),
        calibration_nsamples=1,
        num_kmeans_workers=1,
        device_map="cpu",
        calibration_data=random_calibration_items(1, 3072),
    )
    assert seen["attn"] == "sdpa"
    assert seen["leak"] > 1e-3


# ------------------------------------------------------------------- k-means fast path


@needs_kmeans_patch
def test_weighted_fast_path_is_cost_equivalent_on_fp16_exact_inputs():
    """On inputs that fp16 casting and 4-decimal rounding leave unchanged, the patched
    weighted fast path reaches the same weighted k-means cost as the upstream path."""
    generator = torch.Generator().manual_seed(0)
    weight = torch.randint(-64, 65, (32, 48), generator=generator).float() / 16.0  # multiples of 1/16
    importance = torch.rand((32, 48), generator=generator) + 0.01

    def cost(centroids, clusters):
        reconstructed = centroids.float()[clusters.long()].reshape(weight.shape)
        return float((importance * (weight - reconstructed) ** 2).sum())

    fast = k_means.KMeans._cluster_weights_1d(weight, importance, k_means.KMeansConfig(n_bits=3, enable_fast_kmeans_mode=True))
    slow = k_means.KMeans._cluster_weights_1d(weight, importance, k_means.KMeansConfig(n_bits=3, enable_fast_kmeans_mode=False))
    assert fast[1].numel() == slow[1].numel() == weight.numel()
    assert len(fast[0]) == len(slow[0]) == 8
    assert cost(*fast) == pytest.approx(cost(*slow), rel=1e-6)


# --------------------------------------------------------------------- end-to-end routes


def palettized_entries(safetensors_path):
    with safe_open(str(safetensors_path), framework="pt") as f:
        keys = set(f.keys())
        return {
            key[: -len("._COREML_/weight/lut")]: (f.get_tensor(key[: -len("._COREML_/weight/lut")] + ".weight"), f.get_tensor(key))
            for key in keys
            if key.endswith("._COREML_/weight/lut")
        }, keys


@needs_head_patch
@needs_kmeans_patch
@pytest.mark.parametrize("kmeans_workers", [1, 2])
def test_skm_route_writes_coreml_lut_metadata(tmp_path, kmeans_workers):
    import inspect_checkpoint
    import palettize_skm

    model_dir = save_tiny_model(tmp_path / "tiny")
    palettized = palettize_skm.palettize_model(
        str(model_dir),
        n_bits=4,
        group_size=32,
        head_group_sizes=(32, 32, 64),  # 3072 // 3 = 1024 rows per piece
        calibration_nsamples=4,
        num_kmeans_workers=kmeans_workers,
        device_map="cpu",
        calibration_data=random_calibration_items(4, 3072),
    )
    out_dir = tmp_path / "out"
    palettized.save_pretrained(out_dir, safe_serialization=True)

    entries, keys = palettized_entries(out_dir / "model.safetensors")
    assert "_COREML_/metadata_version" in keys
    assert "lm_head._COREML_/weight/lut" not in keys  # excluded
    expected_groups = {
        "model.embed_tokens": 3072 // 32,
        "model.layers.0.self_attn.q_proj": 64 // 32,
        "model.layers.0.self_attn.k_proj": 32 // 32,
        "model.layers.1.mlp.gate_proj": 128 // 32,
        "lm_head_1": 1024 // 32,
        "lm_head_3": 1024 // 64,
    }
    for module, groups in expected_groups.items():
        weight, lut = entries[module]
        assert tuple(lut.shape) == (groups, 1, 16, 1), module
        assert module + "._COREML_/weight/compression_type" in keys
        group_size = weight.shape[0] // groups
        for g in range(groups):
            block = weight[g * group_size : (g + 1) * group_size]
            assert block.unique().numel() <= 16
            # every stored weight is one of that group's LUT entries
            assert torch.isin(block, lut[g].flatten()).all()

    rows = inspect_checkpoint.describe(str(out_dir / "model.safetensors"), verify=True)
    assert all(row["max_distinct_values_per_group"] <= row["lut_entries"] for row in rows)
    torch.save({k: v[0] for k, v in entries.items()}, tmp_path / "weights.pt")


@needs_head_patch
@needs_kmeans_patch
def test_skm_route_is_identical_with_one_or_two_kmeans_workers(tmp_path):
    """Spawned workers must run the same (patched) clustering as the in-process path."""
    import palettize_skm

    model_dir = save_tiny_model(tmp_path / "tiny")
    results = []
    for workers in (1, 2):
        palettized = palettize_skm.palettize_model(
            str(model_dir),
            head_group_sizes=(32, 32, 64),
            calibration_nsamples=2,
            num_kmeans_workers=workers,
            device_map="cpu",
            calibration_data=random_calibration_items(2, 3072),
        )
        results.append({k: v.clone() for k, v in palettized.state_dict().items()})
    assert results[0].keys() == results[1].keys()
    for key in results[0]:
        assert torch.equal(results[0][key], results[1][key]), key


@needs_head_patch
@needs_kmeans_patch
@pytest.mark.slow
def test_skm_route_default_head_group_sizes_fit_the_qwen3_vocabulary(tmp_path):
    """35 / 35 / 46 are tied to a 151,936-token vocabulary; run them at that size."""
    import palettize_skm

    vocab = 151936
    model_dir = save_tiny_model(tmp_path / "tiny", vocab_size=vocab)
    palettized = palettize_skm.palettize_model(
        str(model_dir),
        calibration_nsamples=1,
        num_kmeans_workers=1,
        device_map="cpu",
        calibration_data=random_calibration_items(1, vocab),
    )
    state = palettized.state_dict()
    assert tuple(state["lm_head_1._COREML_/weight/lut"].shape) == (1447, 1, 16, 1)
    assert tuple(state["lm_head_2._COREML_/weight/lut"].shape) == (1447, 1, 16, 1)
    assert tuple(state["lm_head_3._COREML_/weight/lut"].shape) == (1101, 1, 16, 1)
    assert tuple(state["model.embed_tokens._COREML_/weight/lut"].shape) == (4748, 1, 16, 1)


@needs_head_patch
def test_ptq_route_leaves_embedding_and_heads_uncompressed(tmp_path):
    import palettize_ptq

    model_dir = save_tiny_model(tmp_path / "tiny")
    palettized = palettize_ptq.palettize_model(str(model_dir))
    out_dir = tmp_path / "out"
    palettized.save_pretrained(out_dir, safe_serialization=True)
    entries, keys = palettized_entries(out_dir / "model.safetensors")
    assert not any(name.startswith(("lm_head", "model.embed_tokens")) for name in entries)
    weight, lut = entries["model.layers.0.self_attn.q_proj"]
    assert tuple(lut.shape) == (2, 1, 64, 1)  # 6 bits, 64 rows in groups of 32
    assert weight[:32].unique().numel() <= 64
