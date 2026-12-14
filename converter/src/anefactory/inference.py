# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Python reference runtime for the exported artifact set.

This is a line-by-line Python port of the control flow of the Swift runtime
(``VectorSpace/Sources/VectorSpace/VectorSpace.swift``: ``TokenStream.pad``,
``prefillPipeline``, ``extensionPipline``, ``nextTokenID``,
``expandExtContextWindow``; compute units from ``ModelLoader.swift``), without
the asynchronous task plumbing and with greedy sampling only.  It replaces
``AneFactory/Qwen3InferenceHelper.py``, which still targeted the July 2025
interface (separate rotary model, K/V passed as tensors) and could not drive
the final models; the old file is preserved under ``legacy/``.

Two interchangeable backends execute the individual sub-models:

``CoreMLBackend``   the real ``.mlpackage`` / ``.mlmodelc`` files through
                    coremltools (macOS 15+), with ONE ``MLState`` per decoder
                    chunk shared by ``decoderExt{i}``, ``prefillCache{i}`` and
                    ``extCache{i}`` exactly as in the app.
``TorchBackend``    the same NE PyTorch modules the converter traces (float32),
                    with the state held in a tensor.  It isolates "what the
                    exported algorithm computes" from Core ML / fp16 effects.

Protocol (per chunk ``i``; ``W`` = current bucket, ``N`` = tokens so far)
-------------------------------------------------------------------------
Prefill (first prediction):
    1. ``W`` = smallest bucket ``> N``.
    2. ids zero-padded to ``W``; slots 0 and ``N-1`` swapped.
    3. mask = ``maskPrefill64(seq_len=W, index=N-1)`` if ``W == 64`` else
       ``maskPrefill(...)``.
    4. posIds ``(W, 1)`` with 0 and ``N-1`` swapped.
    5. chunk i: ``decoderExt{i}`` if ``W == 64`` else ``decoderPrefill{i}``;
       then ``prefillCache{i}(new_kv=kvs)`` on the chunk's state.
    6. logits = concat(logits0..2)[:, 0]   (slot 0).
Decode (every further prediction), ``p = N-1`` = index of the input token:
    0. if ``N == W``: hop to the next bucket (or stop if there is none).
    1. mask ``(1,1,1,W)``: 0 for cache slots ``< p`` and for the last column.
    2. posIds ``(1, 1 + bucketIndex)`` = ``[p, 0, ...]``; x padded with
       ``bucketIndex`` zero channels (the "index game").
    3. chunk i: ``decoderExt{i}``; then ``extCache{i}(new_kv=kvs, position=p)``.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import masks as _masks

META_FILE_NAME = "anefactory_meta.json"


@dataclass
class ModelMeta:
    """Python counterpart of the Swift ``VSModelMeta``."""

    contextWindows: List[int]
    decoderCount: int
    integratedHead: bool
    hiddenSize: int
    architecture: str = "qwen3"
    splitLayerSizes: Optional[List[int]] = None
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.contextWindows or self.contextWindows[0] != 64:
            raise ValueError("64 must always be the first of contextWindows")

    @classmethod
    def from_directory(cls, directory: str) -> "ModelMeta":
        with open(os.path.join(directory, META_FILE_NAME), encoding="utf-8") as f:
            d = json.load(f)
        return cls(
            contextWindows=d["contextWindows"],
            decoderCount=d["decoderCount"],
            integratedHead=d["integratedHead"],
            hiddenSize=d["hiddenSize"],
            architecture=d.get("architecture", "qwen3"),
            splitLayerSizes=d.get("splitLayerSizes"),
            extra=d,
        )


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

class CoreMLBackend:
    """Runs the exported Core ML models with coremltools.

    Compute units follow the Swift ``ModelLoaderDefault``: ``emb`` and the two
    mask generators ``.cpuOnly``; decoders, cache writers and head
    ``.cpuAndNeuralEngine`` (override with ``decoder_compute_units``, e.g.
    ``"CPU_ONLY"`` for a deterministic CPU run).
    """

    def __init__(self, directory: str, meta: Optional[ModelMeta] = None,
                 decoder_compute_units: str = "CPU_AND_NE", load_prefill: bool = True,
                 prefill_compute_units: Optional[str] = None):
        import coremltools as ct

        self._ct = ct
        self.directory = directory
        self.meta = meta or ModelMeta.from_directory(directory)
        self.decoder_compute_units = decoder_compute_units
        # KNOWN ISSUE (macOS 26.5.2, Xcode 26.6): `decoderPrefill{i}` loaded
        # with CPU_ONLY crashes the process inside libBNNS at the first
        # prediction (see README "Known limitations").  `prefill_compute_units`
        # lets a caller keep everything else on the CPU while the prefill
        # decoders use the runtime's setting.
        self.prefill_compute_units = prefill_compute_units or decoder_compute_units
        cpu = ct.ComputeUnit.CPU_ONLY
        dec = getattr(ct.ComputeUnit, decoder_compute_units)
        pre = getattr(ct.ComputeUnit, self.prefill_compute_units)
        self.models: Dict[str, object] = {}
        self._load("emb", cpu)
        self._load("maskPrefill64", cpu)
        self._load("maskPrefill", cpu)
        if not self.meta.integratedHead:
            self._load("head", dec)
        has_prefill = len(self.meta.contextWindows) > 1 and load_prefill
        for i in range(self.meta.decoderCount):
            self._load(f"extCache{i}", dec)
            self._load(f"prefillCache{i}", dec)
            self._load(f"decoderExt{i}", dec)
            if has_prefill:
                self._load(f"decoderPrefill{i}", pre)

    def _load(self, name, compute_units):
        ct = self._ct
        package = os.path.join(self.directory, name + ".mlpackage")
        compiled = os.path.join(self.directory, name + ".mlmodelc")
        if os.path.exists(package):
            self.models[name] = ct.models.MLModel(package, compute_units=compute_units)
        elif os.path.exists(compiled):
            self.models[name] = ct.models.CompiledMLModel(compiled, compute_units=compute_units)
        else:
            raise FileNotFoundError(f"neither {package} nor {compiled} exists")

    # one MLState per chunk, created from the prefill cache writer (as in Swift)
    def new_states(self):
        return [self.models[f"prefillCache{i}"].make_state() for i in range(self.meta.decoderCount)]

    def emb(self, input_ids: np.ndarray) -> np.ndarray:
        out = self.models["emb"].predict({"inputIds": input_ids.astype(np.int32)})
        return np.asarray(out["hiddenStates"], dtype=np.float32)

    def mask_prefill(self, seq_len: int, index: int, for_ext_decoder: bool) -> np.ndarray:
        name = "maskPrefill64" if for_ext_decoder else "maskPrefill"
        out = self.models[name].predict({
            "seq_len": np.asarray([seq_len], dtype=np.int32),
            "index": np.asarray([index], dtype=np.int32),
        })
        return np.asarray(out["mask"], dtype=np.float32)

    @staticmethod
    def _decoder_inputs(x, mask, posIds):
        return {"x": x.astype(np.float32), "mask": mask.astype(np.float32), "posIds": posIds.astype(np.float32)}

    def decoder_prefill(self, i, x, mask, posIds, state):
        # Swift passes the chunk state here as well; the prefill model declares
        # no state, so it is simply not handed over in Python.
        return self.models[f"decoderPrefill{i}"].predict(self._decoder_inputs(x, mask, posIds))

    def decoder_ext(self, i, x, mask, posIds, state):
        return self.models[f"decoderExt{i}"].predict(self._decoder_inputs(x, mask, posIds), state=state)

    def prefill_cache(self, i, new_kv, state):
        self.models[f"prefillCache{i}"].predict({"new_kv": np.asarray(new_kv, dtype=np.float32)}, state=state)

    def ext_cache(self, i, new_kv, position, state):
        self.models[f"extCache{i}"].predict({
            "new_kv": np.asarray(new_kv, dtype=np.float32),
            "position": np.asarray([position], dtype=np.int32),
        }, state=state)

    def head(self, last_emb):
        out = self.models["head"].predict({"lastEmb": np.asarray(last_emb, dtype=np.float32)})
        return out["logits0"], out["logits1"], out["logits2"]

    def read_state(self, state) -> np.ndarray:
        """Copy of the ``kvCache`` state tensor (for tests / debugging).

        Needs an ``MLState`` with a ``read_state`` method.  coremltools 8.3.0,
        the version the author used and the one tested, has none (not tested
        with any release that does).
        """
        if not hasattr(state, "read_state"):
            raise NotImplementedError("this coremltools version cannot read an MLState back (no MLState.read_state)")
        return np.array(state.read_state("kvCache"))


class TorchBackend:
    """Runs the NE PyTorch modules (what the converter traces), float32.

    The KV state is a tensor per chunk; the cache writers are the same
    ``nn.Module`` classes the converter exports.
    """

    def __init__(self, model_path: str, arch: str, seqLens: Sequence[int], splitLayerSizes: Sequence[int],
                 integrateHead: bool, maskVariant: str = "permuted"):
        import torch

        from .cache_models import ExtKVCacheModule, PrefillKVCacheModule
        from .model_loader import ModelLoader, load_config
        from .ne_models import OutputMode

        self._torch = torch
        config = load_config(arch, model_path)
        self.config = config
        loader = ModelLoader(arch, model_path, ptq=True)
        self.meta = ModelMeta(contextWindows=list(seqLens), decoderCount=len(splitLayerSizes),
                              integratedHead=integrateHead, hiddenSize=config.hidden_size,
                              architecture=arch, splitLayerSizes=list(splitLayerSizes))
        self.maxSeqLen = max(seqLens)
        self._emb = loader.loadEmbFromSafeTensors()
        self._mask = {
            True: _masks.TriangularMaskGenerator(inPrefill=False, variant=maskVariant),   # maskPrefill64
            False: _masks.TriangularMaskGenerator(inPrefill=True, variant=maskVariant),   # maskPrefill
        }
        self._prefill, self._ext, self._layers = [], [], []
        begin = 0
        for i, n in enumerate(splitLayerSizes):
            end = begin + n
            last = i == len(splitLayerSizes) - 1
            mode = (OutputMode.INTEGRATED_HEAD if integrateHead else OutputMode.LAST) if last else OutputMode.INTERMEDIATE
            self._prefill.append(loader.loadTorchModel(begin, end, mode, self.maxSeqLen, inPrefill=True))
            self._ext.append(loader.loadTorchModel(begin, end, mode, self.maxSeqLen, inPrefill=False))
            self._layers.append(n)
            begin = end
        self._head = None if integrateHead else loader.loadHeadFromSafeTensors()
        self._PrefillKV, self._ExtKV = PrefillKVCacheModule, ExtKVCacheModule

    def new_states(self):
        t = self._torch
        return [t.zeros(2, n, self.maxSeqLen, self.config.num_key_value_heads, self.config.head_dim)
                for n in self._layers]

    def emb(self, input_ids):
        t = self._torch
        with t.no_grad():
            return self._emb(t.from_numpy(input_ids.astype(np.int64))).numpy()

    def mask_prefill(self, seq_len, index, for_ext_decoder):
        t = self._torch
        with t.no_grad():
            m = self._mask[for_ext_decoder](t.tensor([seq_len], dtype=t.int32), t.tensor([index], dtype=t.int32))
        return m.numpy()

    def _run(self, model, x, mask, posIds):
        t = self._torch
        with t.no_grad():
            out, kvs = model(t.from_numpy(np.asarray(x, dtype=np.float32)),
                             t.from_numpy(np.asarray(mask, dtype=np.float32)),
                             t.from_numpy(np.asarray(posIds, dtype=np.float32)))
        if isinstance(out, tuple):
            return {"logits0": out[0].numpy(), "logits1": out[1].numpy(), "logits2": out[2].numpy(), "kvs": kvs.numpy()}
        return {"hiddenStates": out.numpy(), "kvs": kvs.numpy()}

    def decoder_prefill(self, i, x, mask, posIds, state):
        return self._run(self._prefill[i], x, mask, posIds)

    def decoder_ext(self, i, x, mask, posIds, state):
        self._ext[i].kvCache = state
        return self._run(self._ext[i], x, mask, posIds)

    def prefill_cache(self, i, new_kv, state):
        new_kv = self._torch.from_numpy(np.asarray(new_kv, dtype=np.float32))
        state[:, :, :new_kv.shape[2], :, :] = new_kv

    def ext_cache(self, i, new_kv, position, state):
        new_kv = self._torch.from_numpy(np.asarray(new_kv, dtype=np.float32))
        state[:, :, position:position + 1, :, :] = new_kv

    def head(self, last_emb):
        t = self._torch
        with t.no_grad():
            l0, l1, l2 = self._head(t.from_numpy(np.asarray(last_emb, dtype=np.float32)))
        return l0.numpy(), l1.numpy(), l2.numpy()

    def read_state(self, state) -> np.ndarray:
        return state.numpy().copy()


# ---------------------------------------------------------------------------
# Token stream (port of the Swift TokenStream)
# ---------------------------------------------------------------------------

class ContextWindowExceeded(RuntimeError):
    """Swift: ``VSError.predictionMaxSequenceLengthExceeded``."""


class TokenStream:
    """Greedy token-by-token generation over a backend.

    ``tokens`` holds prompt + generated ids (Swift ``TokenStreamForTokenIds``).
    ``sliding_context_window=True`` (the Swift default) allows hopping to the
    next bucket when the current one is full.
    """

    def __init__(self, backend, token_ids: Sequence[int], sliding_context_window: bool = True):
        self.backend = backend
        self.meta: ModelMeta = backend.meta
        self.tokens: List[int] = [int(t) for t in token_ids]
        if not self.tokens:
            raise ValueError("empty prompt")
        if len(self.tokens) >= self.meta.contextWindows[-1]:
            raise ContextWindowExceeded(
                f"prompt of {len(self.tokens)} tokens needs a bucket larger than {self.meta.contextWindows[-1]}")
        self.sliding_context_window = sliding_context_window
        self.prefill_length = len(self.tokens)
        self.context_window_index = _masks.select_context_window_index(self.meta.contextWindows, len(self.tokens))
        self.states = backend.new_states()
        self.is_in_prefill = True
        self.generated: List[int] = []
        self.trace: List[dict] = []  # one record per prediction (phase, bucket, slot)

    # -- Swift computed properties ------------------------------------------
    @property
    def context_window(self) -> int:
        return self.meta.contextWindows[self.context_window_index]

    @property
    def current_length(self) -> int:
        return len(self.tokens)

    @property
    def current_index(self) -> int:
        return self.current_length - 1

    # -- pipelines -----------------------------------------------------------
    def _logits_from(self, result) -> np.ndarray:
        if self.meta.integratedHead:
            parts = (result["logits0"], result["logits1"], result["logits2"])
        else:
            parts = self.backend.head(result["hiddenStates"])
        logits = np.concatenate([np.asarray(p, dtype=np.float32) for p in parts], axis=-1)
        return logits[0, 0]  # slot 0 ("gatherLastDimension" gathers index 0)

    def prefill_pipeline(self) -> np.ndarray:
        W, idx = self.context_window, self.current_index
        use_ext = W == 64
        input_ids = _masks.pad_and_swap_token_ids(self.tokens, W)
        mask = self.backend.mask_prefill(W, idx, for_ext_decoder=use_ext)
        x = self.backend.emb(input_ids)
        pos = _masks.swapped_position_ids(W, idx)
        result = None
        for i in range(self.meta.decoderCount):
            if use_ext:
                result = self.backend.decoder_ext(i, x, mask, pos, self.states[i])
            else:
                result = self.backend.decoder_prefill(i, x, mask, pos, self.states[i])
            self.backend.prefill_cache(i, result["kvs"], self.states[i])
            if i != self.meta.decoderCount - 1:
                x = np.asarray(result["hiddenStates"], dtype=np.float32)
        self.trace.append({"phase": "prefill", "bucket": W, "index": idx, "decoder": "ext" if use_ext else "prefill"})
        return self._logits_from(result)

    def extension_pipeline(self) -> np.ndarray:
        W, idx, widx = self.context_window, self.current_index, self.context_window_index
        mask = _masks.ext_mask(W, idx)
        x = self.backend.emb(np.asarray([[self.tokens[-1]]], dtype=np.int32))
        pos = np.zeros((1, 1 + widx), dtype=np.float32)
        pos[0, 0] = float(idx)
        result = None
        for i in range(self.meta.decoderCount):
            if widx > 0:
                x = np.concatenate([x, np.zeros((1, 1, widx), dtype=np.float32)], axis=2)
            result = self.backend.decoder_ext(i, x, mask, pos, self.states[i])
            self.backend.ext_cache(i, result["kvs"], idx, self.states[i])
            if i != self.meta.decoderCount - 1:
                x = np.asarray(result["hiddenStates"], dtype=np.float32)
        self.trace.append({"phase": "ext", "bucket": W, "index": idx, "decoder": "ext"})
        return self._logits_from(result)

    def expand_ext_context_window(self):
        if self.context_window_index + 1 < len(self.meta.contextWindows):
            self.context_window_index += 1
        else:
            raise ContextWindowExceeded("no larger context bucket")

    # -- public API ----------------------------------------------------------
    def next_logits(self) -> np.ndarray:
        """Logits for the token following ``self.tokens`` (Swift ``singlePrediction``)."""
        if self.is_in_prefill:
            logits = self.prefill_pipeline()
            self.is_in_prefill = False
            return logits
        if not self.sliding_context_window and self.current_length >= self.context_window:
            raise ContextWindowExceeded("exceed max contextWindow")
        if self.current_length == self.context_window:
            self.expand_ext_context_window()
        return self.extension_pipeline()

    def append(self, token_id: int):
        self.tokens.append(int(token_id))
        self.generated.append(int(token_id))

    def generate(self, max_new_tokens: int, forced_tokens: Optional[Sequence[int]] = None,
                 eos_token_id: Optional[int] = None):
        """Greedy decode.  With ``forced_tokens`` the given ids are fed back
        instead of the argmax (teacher forcing), which keeps two runtimes on
        the same token sequence so that their logits can be compared step by
        step.  Returns ``(argmax_tokens, logits[step, vocab])``."""
        argmax_tokens, all_logits = [], []
        for step in range(max_new_tokens):
            logits = self.next_logits()
            token = int(np.argmax(logits))
            argmax_tokens.append(token)
            all_logits.append(logits)
            if forced_tokens is None and eos_token_id is not None and token == eos_token_id:
                break
            self.append(forced_tokens[step] if forced_tokens is not None else token)
        return argmax_tokens, np.stack(all_logits)
