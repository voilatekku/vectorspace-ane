# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""KV-cache *writer* models (``prefillCache{i}`` / ``extCache{i}``).

Origin: local ``KVCacheModule`` classes inside ``Converter.convertPrefillCache``
and ``Converter.convertExtCache`` (``AneFactory/converter.py``).

Design
------
The KV cache of one decoder chunk is a single Core ML *state* tensor::

    kvCache : (2, layersInChunk, maxSeqLen, nKvHeads, headDim)     [0]=K [1]=V

Three different Core ML models declare a state with this name and shape:

* ``decoderExt{i}``    only READS it (slice + concat inside attention) and
                       returns the new K/V as the ordinary output ``kvs``;
* ``prefillCache{i}``  WRITES ``kvCache[:, :, :S] = new_kv`` after a prefill;
* ``extCache{i}``      WRITES ``kvCache[:, :, position] = new_kv`` after each
                       decoded token.

At run time ONE ``MLState`` object (created from ``prefillCache{i}``) is
passed to all three models; the writes run as background tasks while the next
chunk is already computing.  Why reading and writing were split into separate
models is **not recorded** in a sentence.  The surrounding notes show (a) a
state-backed key tensor was what made the decode-time ``matmul`` run on the
Neural Engine at all (``speedTest.md`` lines 112-145: the stateless variant
"Did not trigger NE"), and (b) an earlier variant in which the decoder wrote
its own state with ``slice_update`` at a runtime index exists only as a MIL
dump (``temp.md``).

Both writers return a dummy 1-element slice of the state because a Core ML
model needs at least one output.

KNOWN INCOMPATIBILITY (found while testing this release, 2026-12)
-----------------------------------------------------------------
On macOS 26.5.2 (build 25F84) with coremltools 8.3.0 the author's
``extCache`` formulation - ``kvCache[:, :, position:position+1] = new_kv``,
which converts to ``read_state -> slice_update(begin=<runtime value>) ->
coreml_update_state`` - writes to **slot 0 regardless of ``position``**, on
CPU_ONLY and on CPU_AND_NE alike.  The MIL program is correct, and the same
``slice_update`` on an ordinary (non-state) tensor behaves correctly, so the
defect is in how this OS executes a state update whose slice start is a
runtime value.  (``prefillCache`` is unaffected: its slice starts at 0 and
its end is derived from a shape.)  Whether iOS 18 / macOS 15 - the systems
the author developed on - behave the same could not be tested here; the app
could not have produced coherent text if they did.

``EXT_CACHE_VARIANTS``:

``"slice_update"``  the author's module (behaviour preserved); exported by
                    ``extCacheVariant="slice_update"``, by
                    ``reproduce2025=True``, and by ``"auto"`` when the probe
                    shows that it works on the conversion machine.
``"where"``         NOT the author's code; a workaround that selects the slot
                    with a one-hot comparison and rewrites the whole state
                    (``where(slot == position, new_kv, kvCache)``).
                    Functionally identical, verified on macOS 26.5.2; its
                    cost grows with the state size and was not measured.
                    Exported by ``"auto"`` when the probe fails or cannot run.

``check_ext_cache_write`` is a 2-second functional probe of the running OS
(an 8-slot writer plus a separate reader sharing one state, like the real
artifact set).  The Converter's release default ``extCacheVariant="auto"``
uses it to choose the variant; for an explicit variant it warns when that
variant does not work on the conversion machine.  The probe says nothing
about the OS of the device the models are later run on.
"""
from __future__ import annotations

import torch
from torch import nn


class PrefillKVCacheModule(nn.Module):
    """``kvCache[:, :, :S, :, :] = new_kv`` for ``S`` = any enumerated bucket."""

    def __init__(self, config, nLayer, maxSeqLen):
        super().__init__()
        self.config = config
        self.register_buffer('kvCache', torch.zeros(2, nLayer, maxSeqLen, self.config.num_key_value_heads, self.config.head_dim))

    def forward(self, new_kv):
        shape = new_kv.shape[2]
        self.kvCache[:, :, :shape, :, :] = new_kv
        return self.kvCache[0:1, 0:1, 0:1, 0:1, 0:1].clone()


class ExtKVCacheModule(nn.Module):
    """``kvCache[:, :, position:position+1, :, :] = new_kv`` (one token)."""

    def __init__(self, config, nLayer, maxSeqLen):
        super().__init__()
        self.config = config
        self.register_buffer('kvCache', torch.zeros(2, nLayer, maxSeqLen, self.config.num_key_value_heads, self.config.head_dim))

    def forward(self, new_kv, position):
        self.kvCache[:, :, position:position+1, :, :] = new_kv
        return self.kvCache[0:1, 0:1, 0:1, 0:1, 0:1].clone()


class ExtKVCacheModuleWhere(nn.Module):
    """Workaround variant of ``ExtKVCacheModule`` (see module docstring).

    Not part of the original code base.  No dynamic slicing: the target slot
    is selected by comparing a constant slot-index ramp with ``position``.
    """

    def __init__(self, config, nLayer, maxSeqLen):
        super().__init__()
        self.config = config
        self.register_buffer('kvCache', torch.zeros(2, nLayer, maxSeqLen, self.config.num_key_value_heads, self.config.head_dim))
        self.register_buffer('slotIndex', torch.arange(maxSeqLen, dtype=torch.int32).view(1, 1, maxSeqLen, 1, 1), persistent=False)

    def forward(self, new_kv, position):
        selected = self.slotIndex == position
        self.kvCache[:, :, :, :, :] = torch.where(selected, new_kv, self.kvCache)
        return self.kvCache[0:1, 0:1, 0:1, 0:1, 0:1].clone()


EXT_CACHE_VARIANTS = {
    "slice_update": ExtKVCacheModule,
    "where": ExtKVCacheModuleWhere,
}


class _ProbeConfig:
    num_key_value_heads = 1
    head_dim = 4


class _ProbeReader(nn.Module):
    def __init__(self, slots):
        super().__init__()
        self.register_buffer('kvCache', torch.zeros(2, 1, slots, 1, 4))

    def forward(self, x):
        return self.kvCache + x


_PROBE_RESULTS = {}
_PROBE_POSITIONS = (0, 2, 5)  # plus the last slot


def expected_probe_values(slots: int = 8):
    """State contents a working writer leaves after the probe's writes."""
    expected = [0.0] * slots
    for p in _PROBE_POSITIONS + (slots - 1,):
        expected[p] = float(p + 1)
    return expected


def check_ext_cache_write(variant: str = "slice_update", compute_units: str = "CPU_AND_NE", slots: int = 8):
    """Does a per-token cache write land in the requested slot on THIS machine?

    Converts a miniature ``extCache`` (chosen variant) and a separate reader
    model, shares one ``MLState`` between them exactly as the runtime does,
    writes the value ``p + 1`` to each of the slots ``p = 0, 2, 5, 7`` and
    reads the state back.

    Returns ``(ok, observed)`` where ``observed`` is the list of slot values
    after the last write; a working writer gives ``[1, 0, 3, 0, 0, 6, 0, 8]``
    for the default 8 slots (on macOS 26.5.2 the ``slice_update`` variant
    gives ``[8, 0, 0, 0, 0, 0, 0, 0]``).  Results are cached per process.
    Requires macOS 15+ (Core ML state).
    """
    import coremltools as ct
    import numpy as np

    key = (variant, compute_units, slots)
    if key in _PROBE_RESULTS:
        return _PROBE_RESULTS[key]
    units = getattr(ct.ComputeUnit, compute_units)
    state_shape = (2, 1, slots, 1, 4)
    states = [ct.StateType(name="kvCache", wrapped_type=ct.TensorType(shape=state_shape))]

    writer_module = EXT_CACHE_VARIANTS[variant](_ProbeConfig(), 1, slots).eval()
    writer = ct.convert(
        torch.jit.trace(writer_module, (torch.randn(2, 1, 1, 1, 4), torch.tensor(slots - 1))),
        inputs=[ct.TensorType(name="new_kv", shape=(2, 1, 1, 1, 4)),
                ct.TensorType(name="position", shape=(1,), dtype=np.int32)],
        states=states, minimum_deployment_target=ct.target.iOS18, compute_units=units,
    )
    reader = ct.convert(
        torch.jit.trace(_ProbeReader(slots).eval(), (torch.zeros(1),)),
        inputs=[ct.TensorType(name="x", shape=(1,))], outputs=[ct.TensorType(name="out")],
        states=states, minimum_deployment_target=ct.target.iOS18, compute_units=units,
    )
    state = writer.make_state()
    expected = expected_probe_values(slots)
    for p in _PROBE_POSITIONS + (slots - 1,):
        writer.predict({"new_kv": np.full((2, 1, 1, 1, 4), p + 1, np.float32),
                        "position": np.array([p], np.int32)}, state=state)
    out = reader.predict({"x": np.zeros(1, np.float32)}, state=state)["out"]
    observed = [float(v) for v in np.asarray(out)[0, 0, :, 0, 0]]
    _PROBE_RESULTS[key] = (observed == expected, observed)
    return _PROBE_RESULTS[key]
