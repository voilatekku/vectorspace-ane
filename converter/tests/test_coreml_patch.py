# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""The coremltools hand-edit of the July 2025 readme, as a runtime patch.

Proves three things:

* stock coremltools drops duplicate enumerated shapes of an input (what the
  hand-edit disabled);
* ``keep_duplicate_enumerated_shapes`` reproduces the hand-edit in memory and
  restores the original function afterwards;
* the shape tables of the FINAL design contain no duplicates, so the edit is
  not needed there (the end-to-end test additionally converts and runs the
  whole artifact set with unmodified coremltools).
"""
from __future__ import annotations

import inspect

import pytest
import torch
from torch import nn

from anefactory import coreml_patches as P
from anefactory.model_loader import AttentionShapes, EmbShapes

from conftest import needs_coreml_state


class TwoInputs(nn.Module):
    def forward(self, a, b):
        return a.sum(dim=1, keepdim=True) + b.sum(dim=1, keepdim=True)


def _convert(a_shapes, b_shapes):
    import coremltools as ct

    traced = torch.jit.trace(TwoInputs().eval(), (torch.zeros(1, 4), torch.zeros(1, 8)))
    return ct.convert(
        traced,
        inputs=[ct.TensorType(name="a", shape=ct.EnumeratedShapes(shapes=a_shapes)),
                ct.TensorType(name="b", shape=ct.EnumeratedShapes(shapes=b_shapes))],
        minimum_deployment_target=ct.target.iOS18,
    )


# July-style table: one model for prefill and decode, so shapes repeat inside an input
JULY_A = [(1, 4), (1, 4), (1, 8)]
JULY_B = [(1, 4), (1, 8), (1, 8)]


def test_dedup_line_is_present_in_installed_coremltools():
    import coremltools as ct
    from coremltools.models.neural_network import flexible_shape_utils as fsu

    src = inspect.getsource(fsu._add_multiarray_ndshape_enumeration_for_feature)
    if ct.__version__ in P.VERIFIED_COREMLTOOLS_VERSIONS:
        assert P._DEDUP_LINE in src
    else:
        pytest.skip(f"coremltools {ct.__version__} was not inspected for the de-duplication line")


@pytest.mark.slow
def test_stock_coremltools_drops_duplicates():
    model = _convert(JULY_A, JULY_B)
    shapes = P.enumerated_shapes_in_spec(model)
    assert shapes == {"a": [[1, 4], [1, 8]], "b": [[1, 4], [1, 8]]}
    with pytest.raises(AssertionError):
        P.assert_enumerated_shapes_preserved(model, {"a": JULY_A, "b": JULY_B})


@pytest.mark.slow
def test_runtime_patch_reproduces_the_hand_edit_and_is_restored():
    from coremltools.models.neural_network import flexible_shape_utils as fsu

    original = fsu._add_multiarray_ndshape_enumeration_for_feature
    with P.keep_duplicate_enumerated_shapes():
        assert fsu._add_multiarray_ndshape_enumeration_for_feature is not original
        model = _convert(JULY_A, JULY_B)
    assert fsu._add_multiarray_ndshape_enumeration_for_feature is original
    shapes = P.enumerated_shapes_in_spec(model)
    # "if True:" keeps every entry; the default shape (the first one) is
    # written once more in front, for every input alike, so the lists stay aligned.
    assert shapes == {"a": [[1, 4], [1, 4], [1, 4], [1, 8]], "b": [[1, 4], [1, 4], [1, 8], [1, 8]]}
    # after the context manager, stock behaviour is back
    assert P.enumerated_shapes_in_spec(_convert(JULY_A, JULY_B))["a"] == [[1, 4], [1, 8]]


def test_runtime_patch_is_version_checked(monkeypatch):
    import coremltools as ct

    monkeypatch.setattr(ct, "__version__", "0.0.0-not-verified")
    with pytest.raises(RuntimeError):
        with P.keep_duplicate_enumerated_shapes():
            pass
    with P.keep_duplicate_enumerated_shapes(force=True):
        pass


@pytest.mark.parametrize("seq_lens", [
    [64, 128, 256],                 # test configuration
    [64, 2500, 4500],               # author's OuteTTS configuration (condSeq.ipynb)
    [64, 500, 1000, 2000, 4000],    # author's Qwen3-0.6B configuration (stride.ipynb)
    [64, 1024, 4000, 8000],         # July default bucket list
])
def test_final_design_shape_tables_have_no_duplicates(seq_lens):
    """Every input's shape list is duplicate-free, so the de-duplication
    branch of coremltools cannot fire for the final converter."""
    att = AttentionShapes(hidden_size=1024, num_key_value_heads=8, num_attention_heads=16, head_dim=128,
                          seqLens=seq_lens)
    tables = {"ext": att.get_shape_lists_stride_ext(), "prefill": att.get_shape_lists_stride_pre(),
              "emb": {"inputIds": EmbShapes(1024, seq_lens).get_shape_list()}}
    for family, lists in tables.items():
        lengths = set()
        for shapes in lists.values():
            as_tuples = [tuple(s) for s in shapes]
            assert len(set(as_tuples)) == len(as_tuples), (family, shapes)
            lengths.add(len(as_tuples))
        assert len(lengths) == 1, (family, "inputs of one model must list the same number of shapes")
