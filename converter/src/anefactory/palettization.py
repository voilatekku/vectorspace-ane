# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Weight-compression routes of the converter (LUT palettization).

Origin: the ``if self.ptq: ... else: ...`` blocks of ``Converter.convertEmb``,
``convertDecoder`` and ``convertHead`` in ``AneFactory/converter.py``,
collected in one place.  Parameters are unchanged.

Route A - ``"ptq"`` (post-training, data-free; the author's last recorded run)
    Convert with dense fp16 weights, then
    ``ct.optimize.coreml.palettize_weights`` with per-tensor k-means LUTs:

    * decoders and stand-alone head: ``OpPalettizerConfig(nbits=N,
      weight_threshold=512)`` as the global config,
    * embedding: ``OpPalettizerConfig(nbits=N)``.

    ``N = 8`` in the final commit (2026-08-29 archival commit; the run saved
    in ``condSeq.ipynb`` shows the whole-model pass).  The July 2025 snapshot
    used ``N = 6``.  Between those, the committed code (2025-11-11) defined a
    6-bit per-grouped-channel config but passed ``global_config=None`` and
    only named the three head ops, so what intermediate ``ptq=True`` runs
    compressed is unclear.

Route B - ``"pre"`` (pre-palettized checkpoint; ``ptq=False`` in the original)
    The checkpoint was palettized on the PyTorch side with coremltools'
    ``SKMPalettizer`` / ``PostTrainingPalettizer`` (4-bit, per-grouped-channel,
    group size 32; LM-head pieces with group sizes 35/35/46 - see the
    quantization part of this release).  ``ModelLoader`` re-attaches the
    ``_COREML_`` LUT metadata, so ``ct.convert`` emits palettized weights and
    nothing is done after conversion - except for the embedding, which is
    re-expressed as a LUT with ``mode="unique",
    granularity="per_grouped_channel"`` (no k-means; it only succeeds on
    weights that already take few distinct values).

``"none"`` - no compression (dense fp16).  Not an option in the original
    code; added for functional testing and debugging (CHANGES.md).

Notes recorded by the author that explain the parameter choices:

* "cluster_dim appears not supported on ane" and the per-grouped-channel
  timing table (``speedTest2.md`` lines 187-199: group sizes 8..256 run at
  per-tensor speed, group sizes 1-2 are slower).
* "We have found out the per block quant does not work with ANE."
  (``ModelLoader``; about GGUF-style block-wise linear quantization).
"""
from __future__ import annotations

import coremltools as ct

COMPRESSION_MODES = ("ptq", "pre", "none")

#: weights with fewer elements than this stay uncompressed (author's value)
WEIGHT_THRESHOLD = 512


def resolve_compression(ptq: bool, compression=None) -> str:
    """Map the original boolean ``ptq`` to a route name unless overridden."""
    if compression is None:
        return "ptq" if ptq else "pre"
    if compression not in COMPRESSION_MODES:
        raise ValueError(f"compression must be one of {COMPRESSION_MODES}, got {compression!r}")
    return compression


def palettize_embedding(mlmodel, compression: str, nbits: int = 8):
    if compression == "none":
        return mlmodel
    if compression == "ptq":
        op_config = ct.optimize.coreml.OpPalettizerConfig(
            nbits=nbits,
            # granularity="per_grouped_channel"
        )
    else:  # "pre"
        op_config = ct.optimize.coreml.OpPalettizerConfig(
            # nbits=4,
            mode="unique",
            granularity="per_grouped_channel",
        )
    config = ct.optimize.coreml.OptimizationConfig(global_config=op_config)
    return ct.optimize.coreml.palettize_weights(mlmodel, config)


def palettize_decoder(mlmodel, compression: str, nbits: int = 8):
    """Also used for the stand-alone head."""
    if compression != "ptq":
        # "pre": LUTs were attached before conversion; "none": nothing to do.
        return mlmodel
    op_config = ct.optimize.coreml.OpPalettizerConfig(nbits=nbits, weight_threshold=WEIGHT_THRESHOLD)
    config = ct.optimize.coreml.OptimizationConfig(global_config=op_config)
    return ct.optimize.coreml.palettize_weights(mlmodel, config)
