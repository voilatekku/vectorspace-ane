# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Attention-mask generation and the "slot-0 swap" convention.

Origin: ``TriangularMaskGenerator`` was a local class inside
``Converter.convertMask`` (``AneFactory/converter.py``); the pure-Python
helpers mirror the Swift runtime (``VectorSpace.swift``: ``pad(tokenIds:)``,
``makeSwappedTensor``, ``generateExtMask``) so that Python tests can drive the
exported models exactly as the app does.

The slot-0 swap
---------------
The decoders always return the hidden state of **slot 0** (``x[:, 0:1]`` in
the ext model, ``x[:, 0:64]`` in the prefill model), never "the last real
token".  For a prompt of ``N`` tokens padded to a bucket of ``W`` slots the
runtime therefore

1. swaps token ids ``0`` and ``N-1`` (``pad_and_swap_token_ids``),
2. swaps their position ids likewise (``swapped_position_ids``), and
3. asks a small CPU-only Core ML model (``maskPrefill`` / ``maskPrefill64``)
   for a causal mask whose rows/columns ``0`` and ``N-1`` are rearranged to
   match (``TriangularMaskGenerator``).

Because keys are cached *after* RoPE, slot order in the KV cache is free.
The motive is **not recorded** by the author; the evident effect is that the
"last real token" appears at a constant output index for every prompt length,
so the ANE graph needs no data-dependent gather.

IMPORTANT - the original mask is not an exact permutation of the causal mask
--------------------------------------------------------------------------
``variant="original"`` reproduces the author's code verbatim.  Its row/column
"swap" saves the *index* row, overwrites row 0 with the index row and then
writes the saved (index) row back to the index row - so row 0 and column 0 of
the causal mask (the first prompt token) are *lost* instead of being moved to
``index``.  With ``idx = N-1`` the resulting mask lets

* slot 0   (last token, position idx)   attend slots ``0..idx``    - correct;
* slot i   (token i, ``0 < i < idx``)   attend slots ``1..i``      - token 0
  (which sits in slot idx) is **not visible**;
* slot idx (token 0, position 0)        attend slots ``1..idx``    - it sees
  the *later* tokens ``1..idx-1`` and itself;
* ``index == 0`` (one-token prompt): row 0 is entirely ``-inf`` -> NaN after
  softmax.

The first decoder layer's slot-0 output is unaffected, but from the second
layer on the hidden states (and the cached K/V) of all prompt tokens differ
from those of a causal transformer.  ``tests/test_masks.py`` pins this
behaviour and ``tests/test_end_to_end.py`` quantifies the resulting logit
difference against the Hugging Face reference on a tiny model.

``variant="permuted"`` (NOT the author's code; added for this release, the
release default since 2026-12-14) is the exact conjugation
``M'[i][j] = M[s(i)][s(j)]`` with ``s`` the transposition ``(0 idx)``.  With it
the exported pipeline reproduces the reference model up to fp16 rounding.
Model input/output names and shapes are identical, so the Swift runtime works
unchanged with either variant.  ``variant="original"`` is selected explicitly
or by ``Converter(..., reproduce2025=True)``.
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np
import torch
from torch import nn

MASK_VARIANTS = ("original", "permuted")


class TriangularMaskGenerator(nn.Module):
    """``forward(n, index) -> mask`` exported as ``maskPrefill`` / ``maskPrefill64``.

    ``n``      bucket length ``W`` (int32, shape ``(1,)``; Core ML name ``seq_len``).
    ``index``  slot that is swapped with slot 0, i.e. ``N-1`` (int32, ``(1,)``).

    ``inPrefill=True``  -> ``maskPrefill``:   output ``(1, 1, n, n)``, used with
    the stateless prefill decoders (buckets > 64).

    ``inPrefill=False`` -> ``maskPrefill64``: output ``(1, 1, n, n + 1)`` with a
    leading all ``-inf`` column.  It is used when the *ext* (stateful) decoder
    performs the 64-token prefill: that graph always reads ``shape3 - shape2``
    = 1 slot from the KV state and concatenates it in front of the 64 new
    keys; the extra column masks that (stale or zero) cache slot.

    Exported with ``compute_units=CPU_ONLY`` and loaded by the runtime with
    ``.cpuOnly``.  Why the mask is a Core ML model rather than runtime code:
    reason not recorded.  The values are true ``-inf``.
    """

    def __init__(self, inPrefill, variant: str = "permuted"):
        super().__init__()
        if variant not in MASK_VARIANTS:
            raise ValueError(f"variant must be one of {MASK_VARIANTS}, got {variant!r}")
        self.inPrefill = inPrefill
        self.variant = variant

    def forward(self, n, index):
        mask = torch.tril(torch.ones((n, n), dtype=torch.bool))
        zeros = torch.zeros_like(mask)
        mask = torch.where(mask, zeros, torch.tensor(float('-inf')))

        if self.variant == "original":
            # --- author's code, verbatim -------------------------------------
            row = mask[index, :].clone()
            mask[0:1, :] = mask[index:index+1, :]
            mask[index:index+1, :] = row

            col = mask[:, index].clone()
            mask[:, 0:1] = mask[:, index:index+1]
            mask[:, index:index+1] = col

            mask[index:index+1, 0:1] = torch.tensor([float('-inf')])
        else:
            # --- exact transposition (0 index) of rows and columns -----------
            row0 = mask[0:1, :].clone()
            rowi = mask[index:index+1, :].clone()
            mask[0:1, :] = rowi
            mask[index:index+1, :] = row0

            col0 = mask[:, 0:1].clone()
            coli = mask[:, index:index+1].clone()
            mask[:, 0:1] = coli
            mask[:, index:index+1] = col0

        if not self.inPrefill:
            negs = torch.full(size=(n, 1), fill_value=float('-inf'))
            mask = torch.concat([negs, mask], dim=1)
        mask = mask.unsqueeze(0).unsqueeze(0)
        return mask


# ---------------------------------------------------------------------------
# Runtime-side helpers (Python mirrors of the Swift runtime)
# ---------------------------------------------------------------------------

def select_context_window_index(context_windows: Sequence[int], token_count: int) -> int:
    """Smallest bucket strictly larger than the prompt; the largest one if none.

    Mirrors ``VSModel.shortenPrefillMessages`` (``firstIndex(where: { $0 >
    tokenCount })``).  The Swift runtime then truncates the conversation to the
    bucket; truncation is the caller's business here.
    """
    for i, w in enumerate(context_windows):
        if w > token_count:
            return i
    return len(context_windows) - 1


def pad_and_swap_token_ids(token_ids: Sequence[int], context_window: int) -> np.ndarray:
    """Zero-pad to the bucket and swap slot 0 with the last real token.

    Mirrors ``TokenStream.pad(tokenIds:)``: padding id is the literal ``0`` and
    ``swapAt(0, currentIndex)`` with ``currentIndex = len(token_ids) - 1``.
    Returns int32 ``(1, context_window)``.
    """
    ids: List[int] = list(token_ids)
    if not ids:
        raise ValueError("empty prompt")
    if len(ids) > context_window:
        raise ValueError(f"prompt of {len(ids)} tokens does not fit bucket {context_window}")
    current_index = len(ids) - 1
    ids = ids + [0] * (context_window - len(ids))
    ids[0], ids[current_index] = ids[current_index], ids[0]
    return np.asarray([ids], dtype=np.int32)


def swapped_position_ids(context_window: int, current_index: int) -> np.ndarray:
    """Position ids ``(context_window, 1)`` with 0 and ``current_index`` swapped.

    Mirrors ``makeSwappedTensor(n:)`` + ``expandingShape(at: 1)``.  The runtime
    builds them as ``Float16`` and the exported decoders declare fp16 inputs;
    float32 is returned here because coremltools converts numpy inputs to the
    declared type (same values after the cast, up to fp16's integer range,
    see README "Known numerical risks").
    """
    pos = np.arange(context_window, dtype=np.float32)
    pos[0] = float(current_index)
    pos[current_index] = 0.0
    return pos.reshape(context_window, 1)


def ext_mask(context_window: int, current_index: int) -> np.ndarray:
    """Decode-step mask ``(1, 1, 1, context_window)``.

    Mirrors ``VSModel.generateExtMask(seqLen:currentPos:)``: the ext decoder
    sees ``context_window - 1`` cache slots followed by the new token's own
    key.  Cache slots ``0 .. current_index-1`` hold real tokens and get 0, the
    final column (the new token itself) gets 0, everything in between
    (unwritten or stale cache slots) gets ``-inf``.
    """
    m = np.zeros((1, 1, 1, context_window), dtype=np.float32)
    m[0, 0, 0, current_index:context_window - 1] = -np.inf
    return m


def reference_permuted_causal_mask(n: int, index: int) -> np.ndarray:
    """Exact ``(0 index)``-conjugated causal mask, plain numpy, for tests."""
    causal = np.where(np.tril(np.ones((n, n), dtype=bool)), 0.0, -np.inf).astype(np.float32)
    perm = np.arange(n)
    perm[0], perm[index] = index, 0
    return causal[np.ix_(perm, perm)]
