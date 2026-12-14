# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Mask generator and the slot-0 swap logic (Python mirrors of the runtime).

The ORIGINAL mask generator is tested as a *characterisation*: its exact
output is pinned, including the parts that differ from a permuted causal
mask, so that any change to it is noticed.  The "permuted" variant (the release
default) is tested against the mathematical definition.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from anefactory import masks as M
from anefactory.masks import TriangularMaskGenerator

from conftest import needs_coreml_state

NEG = float("-inf")


def gen(n, index, inPrefill=True, variant="original"):
    with torch.no_grad():
        # (1,)-shaped int tensors, as the converter traces it and the runtime feeds it
        out = TriangularMaskGenerator(inPrefill, variant)(torch.tensor([n]), torch.tensor([index]))
    return out.numpy()


def visible(mask2d):
    """Boolean 'may attend' matrix."""
    return mask2d == 0


def test_values_are_zero_or_minus_inf_and_shapes():
    for variant in M.MASK_VARIANTS:
        m = gen(64, 10, inPrefill=True, variant=variant)
        assert m.shape == (1, 1, 64, 64) and m.dtype == np.float32
        assert set(np.unique(m).tolist()) == {NEG, 0.0}
        m64 = gen(64, 10, inPrefill=False, variant=variant)
        assert m64.shape == (1, 1, 64, 65)
        assert np.all(m64[0, 0, :, 0] == NEG)              # leading column masks the cache slot
        assert np.array_equal(m64[0, 0, :, 1:], m[0, 0])


# --------------------------------------------------------------------------- permuted variant
def causal_under_swap(n, index):
    """Slot s holds original position p(s), p = transposition (0 index).
    Slot r may attend slot c iff p(c) <= p(r)."""
    p = list(range(n))
    p[0], p[index] = p[index], p[0]
    return np.array([[p[c] <= p[r] for c in range(n)] for r in range(n)])


@pytest.mark.parametrize("n,index", [(6, 0), (6, 1), (6, 3), (6, 5), (64, 0), (64, 17), (64, 63), (128, 100)])
def test_permuted_variant_is_the_permuted_causal_mask(n, index):
    got = gen(n, index, variant="permuted")[0, 0]
    assert np.array_equal(visible(got), causal_under_swap(n, index))
    assert np.array_equal(got, M.reference_permuted_causal_mask(n, index))


def test_permuted_variant_makes_padding_harmless():
    """Padding slots hold positions > index; no real token may see them."""
    n, index = 64, 9
    vis = visible(gen(n, index, variant="permuted")[0, 0])
    real = [0] + list(range(1, index + 1))
    padding = list(range(index + 1, n))
    assert not vis[np.ix_(real, padding)].any()


# --------------------------------------------------------------------------- original variant (pinned)
def test_original_variant_exact_small_case():
    """n=6, index=3 (4 real tokens).  1 = may attend."""
    got = visible(gen(6, 3, variant="original")[0, 0]).astype(int)
    want = np.array([
        [1, 1, 1, 1, 0, 0],   # slot 0 (= last token, position 3): sees slots 0..3   (correct)
        [0, 1, 0, 0, 0, 0],   # slot 1 (position 1): does NOT see position 0 (slot 3) (differs)
        [0, 1, 1, 0, 0, 0],   # slot 2 (position 2): does NOT see position 0 (slot 3) (differs)
        [0, 1, 1, 1, 0, 0],   # slot 3 (holds position 0): sees positions 1, 2       (differs)
        [1, 1, 1, 1, 1, 0],   # padding
        [1, 1, 1, 1, 1, 1],   # padding
    ])
    assert np.array_equal(got, want)


@pytest.mark.parametrize("n,index", [(6, 3), (64, 17), (64, 62), (128, 100)])
def test_original_variant_properties(n, index):
    vis = visible(gen(n, index, variant="original")[0, 0])
    exact = causal_under_swap(n, index)
    # (a) the output row (slot 0) is exactly right: it sees every real token and no padding
    assert np.array_equal(vis[0], exact[0])
    # (b) rows 1..index-1 are the causal rows minus the view of position 0 (which sits in slot `index`)
    for r in range(1, index):
        want = exact[r].copy()
        want[index] = False
        assert np.array_equal(vis[r], want)
    # (c) slot `index` holds token 0 but attends slots 1..index (later tokens) and not slot 0
    want = np.zeros(n, dtype=bool)
    want[1:index + 1] = True
    assert np.array_equal(vis[index], want)
    # (d) hence it is not the permuted causal mask whenever there are >= 3 real tokens
    assert not np.array_equal(vis, exact)
    # (e) no real row sees padding
    assert not vis[:index + 1, index + 1:].any()


def test_original_variant_index_zero_masks_everything_in_row_zero():
    """A one-token prompt (index 0): row 0 is all -inf, so softmax over it is NaN.
    Pinned; the runtime reaches this with a 1-token prompt (README "Known numerical risks")."""
    m = gen(64, 0, variant="original")[0, 0]
    assert np.all(m[0] == NEG)
    assert torch.isnan(torch.softmax(torch.from_numpy(m[0]), dim=-1)).all()
    # the permuted variant does not have the problem
    assert visible(gen(64, 0, variant="permuted")[0, 0])[0, 0]


def test_original_variant_index_one():
    vis = visible(gen(6, 1, variant="original")[0, 0]).astype(int)
    assert vis[0].tolist() == [1, 1, 0, 0, 0, 0]
    assert vis[1].tolist() == [0, 1, 0, 0, 0, 0]   # equals the exact mask: a 2-token prompt is handled exactly
    assert np.array_equal(vis[:2, :2], causal_under_swap(6, 1)[:2, :2].astype(int))


# --------------------------------------------------------------------------- runtime helpers
def test_select_context_window_index():
    windows = [64, 128, 256]
    # the runtime takes the first window strictly greater than the token count
    assert M.select_context_window_index(windows, 1) == 0
    assert M.select_context_window_index(windows, 63) == 0
    assert M.select_context_window_index(windows, 64) == 1
    assert M.select_context_window_index(windows, 127) == 1
    assert M.select_context_window_index(windows, 128) == 2
    assert M.select_context_window_index(windows, 255) == 2
    # nothing larger: the last bucket (the Swift runtime then truncates the conversation)
    assert M.select_context_window_index(windows, 256) == 2
    assert M.select_context_window_index(windows, 9999) == 2


def test_pad_and_swap_token_ids():
    ids = M.pad_and_swap_token_ids([11, 12, 13, 14], 8)
    assert ids.shape == (1, 8) and ids.dtype == np.int32
    assert ids[0].tolist() == [14, 12, 13, 11, 0, 0, 0, 0]
    assert M.pad_and_swap_token_ids([7], 4)[0].tolist() == [7, 0, 0, 0]


def test_swapped_position_ids():
    pos = M.swapped_position_ids(8, 3)
    assert pos.shape == (8, 1) and pos.dtype == np.float32
    assert pos[:, 0].tolist() == [3, 1, 2, 0, 4, 5, 6, 7]


def test_ext_mask():
    m = M.ext_mask(8, 3)        # token at position 3 is being decoded; cache slots 0..2 are valid
    assert m.shape == (1, 1, 1, 8)
    assert m[0, 0, 0].tolist() == [0, 0, 0, NEG, NEG, NEG, NEG, 0]
    # last column is the new token itself (the graph appends it after W-1 cache slots)
    full = M.ext_mask(8, 7)[0, 0, 0]
    assert full.tolist() == [0] * 8


# --------------------------------------------------------------------------- Core ML mask models
@pytest.mark.slow
@needs_coreml_state
@pytest.mark.parametrize("variant", ["original", "permuted"])
def test_coreml_mask_models_equal_torch(variant, artifacts):
    import coremltools as ct
    import os

    directory = artifacts[("original" if variant == "original" else "permuted",
                           "slice_update" if variant == "original" else "where")]
    for name, in_prefill, cases in [
        ("maskPrefill64", False, [(64, 1), (64, 5), (64, 40), (64, 62)]),
        ("maskPrefill", True, [(128, 64), (128, 126), (256, 130), (256, 254)]),
    ]:
        model = ct.models.MLModel(os.path.join(directory, name + ".mlpackage"),
                                  compute_units=ct.ComputeUnit.CPU_ONLY)
        for n, index in cases:
            out = model.predict({"seq_len": np.array([n], np.int32), "index": np.array([index], np.int32)})["mask"]
            want = gen(n, index, inPrefill=in_prefill, variant=variant)
            assert out.shape == want.shape
            assert np.array_equal(np.asarray(out, dtype=np.float32), want), (name, n, index)
