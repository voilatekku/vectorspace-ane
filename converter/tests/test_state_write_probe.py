# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Canary: an IN-GRAPH write into Core ML state at a runtime index (one stateful model).

The release's cache-writer probe (``cache_models.check_ext_cache_write``) tests the author's
design, in which the per-token write lives in a separate small writer model that shares the
state with the decoder.  On macOS 26.5.2 that ``slice_update`` with a runtime start index
writes to slot 0.  This test asks whether the defect comes from splitting reads and writes
into separate models: it converts ONE stateful model that writes ``new`` into
``kvCache[:, position]`` inside its own graph (the pattern of the coremltools stateful-model
guide, with the index supplied at run time) and reads the whole state back.

Correctness only; nothing is timed.  Like the other platform canaries, the test is an explicit
xfail when the write lands in the wrong slot, so that an OS or toolchain that fixes it shows up
as a pass.  Added in response to review (round 2, finding R2-T2).
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from conftest import needs_coreml_state, record

SLOTS = 8
WIDTH = 4
POSITIONS = (0, 2, 5, 7)
EXPECTED = [1, 0, 3, 0, 0, 6, 0, 8]          # slot p holds p + 1 after the four writes


class _InGraphWriter(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("kvCache", torch.zeros(1, SLOTS, WIDTH))

    def forward(self, new, position):
        self.kvCache[:, position:position + 1, :] = new      # runtime index, in the same graph
        return self.kvCache * 1.0                            # read the whole state back


@pytest.mark.slow
@needs_coreml_state
@pytest.mark.parametrize("units", ["CPU_ONLY", "CPU_AND_NE"])
def test_in_graph_state_write_at_runtime_index(units):
    import coremltools as ct

    model = _InGraphWriter().eval()
    traced = torch.jit.trace(model, (torch.randn(1, 1, WIDTH), torch.tensor([SLOTS - 1], dtype=torch.int32)))
    ml = ct.convert(
        traced,
        inputs=[ct.TensorType(name="new", shape=(1, 1, WIDTH)),
                ct.TensorType(name="position", shape=(1,), dtype=np.int32)],
        outputs=[ct.TensorType(name="out")],
        states=[ct.StateType(name="kvCache", wrapped_type=ct.TensorType(shape=(1, SLOTS, WIDTH)))],
        minimum_deployment_target=ct.target.iOS18,
        compute_units=getattr(ct.ComputeUnit, units),
    )
    state = ml.make_state()
    out = None
    for p in POSITIONS:
        out = ml.predict({"new": np.full((1, 1, WIDTH), p + 1, np.float32),
                          "position": np.array([p], np.int32)}, state=state)["out"]
    observed = [int(round(float(v))) for v in out[0, :, 0]]
    record(test="in_graph_state_write_probe", units=units, observed=observed, expected=EXPECTED,
           ok=observed == EXPECTED)
    if observed != EXPECTED:
        pytest.xfail(
            f"An in-graph write into Core ML state at a runtime index read back {observed} instead of "
            f"{EXPECTED} ({units}). The same slot-0 failure as the separate slice_update writer, so the "
            "defect does not come from splitting reads and writes into separate models. Observed on "
            "macOS 26.5.2 (25F84), coremltools 8.3.0."
        )
    assert observed == EXPECTED
