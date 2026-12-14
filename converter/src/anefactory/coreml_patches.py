# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
#
# THIRD-PARTY NOTICE: ``_add_enumeration_keep_duplicates`` below follows
# ``_add_multiarray_ndshape_enumeration_for_feature`` of coremltools 8.3.0,
# ``coremltools/models/neural_network/flexible_shape_utils.py``
# (Copyright (c) 2017, Apple Inc. All rights reserved; BSD-3-Clause,
# https://opensource.org/licenses/BSD-3-Clause), with the de-duplication
# condition removed.
"""Runtime replacement for the hand-edit of coremltools that the July 2025
readme asked for.

The instruction (``legacy/vscoreml-2025-07/readme.md``)::

    Then you need to change a line in coremltools.
    Search up `if list(shape) not in shapes_added_so_far:`
    Change this to `if True:`

What the line does
------------------
``coremltools.models.neural_network.flexible_shape_utils.
_add_multiarray_ndshape_enumeration_for_feature`` writes the enumerated shapes
of ONE input feature into the model spec and silently drops a shape that is
already in that feature's list.  The ML Program backend calls it once per
input (``coremltools/converters/mil/backend/mil/load.py``).

Effect on the July design (verified, ``tests/test_coreml_patch.py``)
-----------------------------------------------------------------
The July converter exported ONE decoder for prefill and decode ("COMBINED"
shapes), so within a single input the same shape occurs several times - e.g.
the decode-phase ``inputEmbs (1, hidden, 1, 1)`` is identical for every
context length while ``attentionMask (1, seqLen, 1, 1)`` differs.  Stock
coremltools shortens such lists, and by different amounts for different
inputs, so the i-th entries of the inputs no longer describe the same
configuration.  With the edit every list keeps its full length (plus one:
the default shape is written first and then written again as entry 0, in
every input alike), so entry i of every input still belongs to
configuration i.

WHY the author needed the lists to stay aligned is NOT recorded in the
sources; the readme only gives the instruction.  The natural reading is that
some part of the stack treats the lists as position-paired configurations.
That reading could not be confirmed here: on macOS 26.5.2 a small two-input
model with enumerated shapes accepted every cross combination of the two
inputs' shapes, with and without the edit (CPU_ONLY and CPU_AND_NE).  Treat
"enumerated shapes are paired by position" as the author's working
assumption, not as an established property of Core ML.

Why the final design does NOT need it (verified)
------------------------------------------------
The final converter makes every shape of every input unique by construction:
the ext model pads ``x`` to ``hidden + shapeIndex`` channels and ``posIds``
to ``shapeIndex + 1`` columns (the "index game", ``NeModel``), the prefill
model's shapes all contain the bucket length, and the bucket lengths are
required to be distinct.  The de-duplication branch can therefore never
fire, and stock coremltools 8.3.0 writes exactly the requested tables.
``assert_enumerated_shapes_preserved`` checks this on every converted model
(the Converter calls it), and the end-to-end test converts and runs the whole
artifact set with unmodified coremltools.

The patch is still provided, as a version-checked context manager, for anyone
who wants to re-run the legacy converter without editing site-packages.
"""
from __future__ import annotations

import contextlib
import inspect
from typing import Dict, List, Sequence

import coremltools as ct

#: coremltools releases whose ``_add_multiarray_ndshape_enumeration_for_feature``
#: was inspected and contains the de-duplication line this module replaces.
VERIFIED_COREMLTOOLS_VERSIONS = ("8.3.0",)

_DEDUP_LINE = "if list(shape) not in shapes_added_so_far:"


def _add_enumeration_keep_duplicates(feature, enumerated_shapes):
    """Same contract as the coremltools function, without de-duplication."""
    if not isinstance(enumerated_shapes, list):
        raise Exception("enumerated_shapes must be a list")
    if len(enumerated_shapes) == 0:
        raise Exception("enumerated_shapes is empty")
    if feature.type.WhichOneof("Type") != "multiArrayType":
        raise Exception("Trying to update shape range for a non-multiArray feature type")

    if feature.type.multiArrayType.WhichOneof("ShapeFlexibility") != "enumeratedShapes":
        feature.type.multiArrayType.ClearField("ShapeFlexibility")

    if len(feature.type.multiArrayType.enumeratedShapes.shapes) == 0:
        fixed_shape = feature.type.multiArrayType.shape
        s = feature.type.multiArrayType.enumeratedShapes.shapes.add()
        s.shape.extend(fixed_shape)

    for shape in enumerated_shapes:
        if not isinstance(shape, tuple):
            raise Exception("An element in 'enumerated_shapes' is not a tuple")
        s = feature.type.multiArrayType.enumeratedShapes.shapes.add()  # "if True:"
        s.shape.extend(list(shape))


@contextlib.contextmanager
def keep_duplicate_enumerated_shapes(force: bool = False):
    """Temporarily apply the July readme's ``if True:`` edit, in memory.

    Version-checked: refuses to patch a coremltools release that was not
    inspected, or whose function no longer contains the de-duplication line,
    unless ``force=True``.  The original function is restored on exit.
    """
    from coremltools.models.neural_network import flexible_shape_utils as fsu

    name = "_add_multiarray_ndshape_enumeration_for_feature"
    original = getattr(fsu, name, None)
    if original is None:
        raise RuntimeError(f"coremltools {ct.__version__} has no {name}; nothing to patch")
    if not force:
        if ct.__version__ not in VERIFIED_COREMLTOOLS_VERSIONS:
            raise RuntimeError(
                f"keep_duplicate_enumerated_shapes was verified against coremltools "
                f"{VERIFIED_COREMLTOOLS_VERSIONS}, found {ct.__version__}; pass force=True to patch anyway"
            )
        if _DEDUP_LINE not in inspect.getsource(original):
            raise RuntimeError("the de-duplication line is not present in this coremltools build")
    setattr(fsu, name, _add_enumeration_keep_duplicates)
    try:
        yield
    finally:
        setattr(fsu, name, original)


def enumerated_shapes_in_spec(mlmodel) -> Dict[str, List[List[int]]]:
    """``{input name: [shape, ...]}`` as stored in a converted model's spec."""
    spec = mlmodel.get_spec() if hasattr(mlmodel, "get_spec") else mlmodel
    out: Dict[str, List[List[int]]] = {}
    for feature in spec.description.input:
        if feature.type.WhichOneof("Type") != "multiArrayType":
            continue
        mat = feature.type.multiArrayType
        if mat.WhichOneof("ShapeFlexibility") == "enumeratedShapes":
            out[feature.name] = [list(s.shape) for s in mat.enumeratedShapes.shapes]
        else:
            out[feature.name] = [list(mat.shape)]
    return out


def assert_enumerated_shapes_preserved(mlmodel, expected: Dict[str, Sequence[Sequence[int]]]) -> None:
    """Fail loudly if coremltools altered the requested shape tables.

    The converter and the Swift runtime both assume that entry i of every
    input's list belongs to configuration i; a dropped duplicate or a
    reordered list would silently break that assumption.
    """
    actual = enumerated_shapes_in_spec(mlmodel)
    for name, shapes in expected.items():
        want = [list(s) for s in shapes]
        got = actual.get(name)
        if got != want:
            raise AssertionError(
                f"enumerated shapes of input {name!r} were altered by coremltools "
                f"{ct.__version__}: requested {want}, stored {got}"
            )
