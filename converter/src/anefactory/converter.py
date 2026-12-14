# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""``Converter``: Hugging Face checkpoint -> the VectorSpace Core ML artifact set.

Origin: ``AneFactory/converter.py`` (final path = everything reached from
``Converter.convertAll()`` at the last commit).  Class and method names are
the author's.

Exported artifact set (``N`` = number of decoder chunks = ``len(splitLayerSizes)``)::

    emb.mlpackage               token ids  -> embeddings            (runtime: CPU)
    maskPrefill.mlpackage       (seq_len, index) -> (1,1,n,n)   mask (CPU only)
    maskPrefill64.mlpackage     (seq_len, index) -> (1,1,n,n+1) mask (CPU only)
    decoderPrefill{i}.mlpackage stateless, buckets > 64, per-head-split attention
    decoderExt{i}.mlpackage     stateful (reads kvCache), 64-token prefill and
                                single-token decode for every bucket
    prefillCache{i}.mlpackage   writes a whole prefill's K/V into the state
    extCache{i}.mlpackage       writes one token's K/V into the state
    head.mlpackage              only when integrateHead=False
    anefactory_meta.json        description of the above (added in this release)
    tokenizer.json, tokenizer_config.json
                                copied from the checkpoint (added in this release;
                                the Swift runtime loads them from the same folder)

Every model targets iOS 18 / macOS 15 (``minimum_deployment_target=iOS18``:
required for Core ML state) and uses the coremltools default compute
precision (float16).
"""
from __future__ import annotations

import glob
import json
import os
import platform
import shutil
import subprocess
import sys
from typing import List, Optional, Sequence

import coremltools as ct
import numpy as np
import torch

from . import palettization
from .cache_models import EXT_CACHE_VARIANTS, PrefillKVCacheModule, check_ext_cache_write, expected_probe_values
from .coreml_patches import assert_enumerated_shapes_preserved
from .masks import MASK_VARIANTS, TriangularMaskGenerator
from .model_loader import ModelLoader, ShapeLoader, load_config
from .ne_models import OutputMode, PREFILL_OUTPUT_SLOTS

META_FILE_NAME = "anefactory_meta.json"

_PRECISIONS = {
    None: None,
    "float16": ct.precision.FLOAT16,
    "float32": ct.precision.FLOAT32,
}

#: Release defaults (December 2026).
DEFAULT_MASK_VARIANT = "permuted"
DEFAULT_EXT_CACHE_VARIANT = "auto"
EXT_CACHE_CHOICES = ("auto",) + tuple(EXT_CACHE_VARIANTS)

#: The author's 2025 graph choices, restored by ``reproduce2025=True`` /
#: ``--reproduce-2025``.  ``computePrecision`` None = coremltools default
#: (float16).  The positional constructor defaults (seqLens, splitLayerSizes,
#: integrateHead, ptq) and ``nbits=8`` were never changed by this release, so
#: they need no override.  July 2025 used 6-bit Route A palettization; pass
#: ``nbits=6`` / ``--palettize 6`` explicitly to reproduce that.
REPRODUCE_2025 = {"maskVariant": "original", "extCacheVariant": "slice_update", "computePrecision": None}

#: Files the Swift runtime reads from the model directory besides the Core ML
#: models (``runtime/Sources/VectorSpace/ModelLoader.swift``, ``Tokenizer.swift``:
#: swift-transformers ``AutoTokenizer.from(modelFolder:)``).
TOKENIZER_FILES_REQUIRED = ("tokenizer.json", "tokenizer_config.json")
#: Copied as well when the checkpoint has them (other tokenizer loaders and
#: newer checkpoints keep special tokens / the chat template there).  The
#: VectorSpace runtime itself uses a hard-coded chat template.
TOKENIZER_FILES_OPTIONAL = ("special_tokens_map.json", "chat_template.jinja", "chat_template.json")

REPRODUCE_2025_WARNING = """\
WARNING (--reproduce-2025 / reproduce2025=True): exporting the author's 2025 graph choices
  maskVariant='original', extCacheVariant='slice_update', float16. Known defects, found in the 2026
  functional audit (README 'Known numerical risks' 1-2, 'Known limitations' 1):
  * the original prefill mask is not an exact permutation of the causal mask: prompt tokens 1..N-2
    cannot attend token 0 and token 0 attends later tokens, so prefill logits differ from the
    reference model (max abs logit error 1.4-4.8 on the tiny test model); a one-token prompt gives NaN;
  * the author's slice_update extCache writer, with a runtime start index on a Core ML state, wrote
    every token to slot 0 on macOS 26.5.2; token-by-token decoding is then wrong. The probe printed
    when the cache writers are converted shows whether this conversion machine has the defect.
    Whether iOS 18 / macOS 15 behave the same is not known.
  Use the defaults (maskVariant='permuted', extCacheVariant='auto') for anything but reproduction.
  This mode does not undo the release's bug fixes (CHANGES.md A1-A18)."""


def _package_version() -> str:
    from . import __version__

    return __version__


def resolve_variant_options(maskVariant: Optional[str], extCacheVariant: Optional[str],
                            computePrecision: Optional[str], reproduce2025: bool):
    """Validate the variant options and fill in the defaults of the mode.

    Returns ``(maskVariant, extCacheVariant)``; ``extCacheVariant`` may be
    ``"auto"`` (resolved later, at conversion time).
    """
    if maskVariant is not None and maskVariant not in MASK_VARIANTS:
        raise ValueError(f"maskVariant must be one of {MASK_VARIANTS}")
    if extCacheVariant is not None and extCacheVariant not in EXT_CACHE_CHOICES:
        raise ValueError(f"extCacheVariant must be one of {list(EXT_CACHE_CHOICES)}")
    if computePrecision not in _PRECISIONS:
        raise ValueError(f"computePrecision must be one of {list(_PRECISIONS)}")
    if reproduce2025:
        conflicts = []
        if maskVariant not in (None, REPRODUCE_2025["maskVariant"]):
            conflicts.append(f"maskVariant={maskVariant!r}")
        if extCacheVariant not in (None, REPRODUCE_2025["extCacheVariant"]):
            conflicts.append(f"extCacheVariant={extCacheVariant!r}")
        if computePrecision not in (None, "float16"):
            conflicts.append(f"computePrecision={computePrecision!r}")
        if conflicts:
            raise ValueError("reproduce2025=True fixes the 2025 choices "
                             f"{REPRODUCE_2025}; conflicting arguments: {', '.join(conflicts)}")
        return REPRODUCE_2025["maskVariant"], REPRODUCE_2025["extCacheVariant"]
    return (maskVariant or DEFAULT_MASK_VARIANT,
            extCacheVariant or DEFAULT_EXT_CACHE_VARIANT)


class Converter:
    """Convert one checkpoint into the multi-bucket prefill/ext artifact set.

    Parameters (the first seven are the original signature)
    -------------------------------------------------------
    savingPath        output directory for the ``.mlpackage`` files.
    modelPath         Hugging Face checkpoint directory.
    convertModel      architecture: ``"qwen3"`` (``"gemma3"`` experimental).
    seqLens           context buckets (enumerated lengths); the first MUST be
                      64 and all must be distinct.
    splitLayerSizes   layers per decoder chunk; must sum to
                      ``num_hidden_layers``.
    integrateHead     True: the last chunk also contains final norm + 3-way LM
                      head (``logits0..2``).  False: the last chunk returns
                      normed hidden states and a separate ``head`` model is
                      exported.
    ptq               True: palettize after conversion (Route A).  False:
                      expect a pre-palettized checkpoint (Route B).

    Added keyword arguments
    -----------------------
    nbits             LUT bits for Route A (8 in the final commit, 6 in July 2025).
    compression       ``"ptq"`` / ``"pre"`` / ``"none"``; overrides ``ptq``.
    maskVariant       ``"permuted"`` (exact permutation of the causal mask,
                      the release default) or ``"original"`` (the author's
                      mask generator, which is not an exact permutation; see
                      ``masks.py``).  ``None`` = the default of the mode.
    extCacheVariant   ``"auto"`` (release default: probe the author's writer
                      on the conversion machine, use it if it writes the
                      requested slots, else ``"where"``), ``"slice_update"``
                      (the author's per-token cache writer) or ``"where"``
                      (workaround for the macOS 26.5 state-update defect; see
                      ``cache_models.py``).  ``None`` = the default of the mode.
    computePrecision  ``None``/``"float16"`` (default) or ``"float32"``
                      (debugging aid; float32 programs do not run on the ANE).
    reproduce2025     ``True`` restores the author's 2025 graph choices
                      (``REPRODUCE_2025``: original mask, ``slice_update``
                      writer, float16) for faithful reproduction and prints a
                      warning about their known defects.  Explicitly passing
                      a conflicting variant raises ``ValueError``.  It does
                      not undo the release's bug fixes (CHANGES.md, A1-A18).

    Author's notes on limits (kept from the original class comment)
    ---------------------------------------------------------------
    For Mac: appears to have a top limit for ane. During test, 16000 Ok, 16834 not OK.
    Shapes tested that are ok: [64, 2048], [64, 1024, 4000, 16000],
    [64, 256, 1024, 2048, 8000, 16000], [64, 256, 512, 1024, 2048, 4000, 8000, 16000].
    It appears that the more options it provide, the longer the initial load
    takes, but TODO: further testing is needed.

    For iPhone 14: looks like max length is between 10000 and 12000. Increase
    in uncached load with seqLen length is linear.
    """

    def __init__(
        self,
        savingPath: str,
        modelPath: str,
        convertModel: str,
        seqLens: Sequence[int] = (64,),
        splitLayerSizes: Sequence[int] = (16, 16),
        integrateHead: bool = False,
        ptq: bool = False,
        *,
        nbits: int = 8,
        compression: Optional[str] = None,
        maskVariant: Optional[str] = None,
        extCacheVariant: Optional[str] = None,
        computePrecision: Optional[str] = None,
        reproduce2025: bool = False,
    ):
        self.savingPath = savingPath
        self.modelPath = modelPath
        self.convertModel = convertModel

        # Validate the variant options before anything is loaded.
        maskVariant, extCacheVariant = resolve_variant_options(
            maskVariant, extCacheVariant, computePrecision, reproduce2025)

        config = load_config(convertModel, modelPath)
        self.config = config

        # Validate splitLayerSizes
        splitLayerSizes = list(splitLayerSizes)
        if sum(splitLayerSizes) != config.num_hidden_layers:
            raise ValueError(f"Sum of splitLayerSizes ({sum(splitLayerSizes)}) must equal config.num_hidden_layers ({config.num_hidden_layers})")

        self.splitLayerSizes = splitLayerSizes
        self.integrateHead = integrateHead
        self.shapeLoader = ShapeLoader(config=config, seqLens=list(seqLens))
        self.modelLoader = ModelLoader(convertModel, modelPath, ptq)
        self.ptq = ptq
        self.nbits = nbits
        self.compression = palettization.resolve_compression(ptq, compression)
        self.maskVariant = maskVariant
        #: what was asked for ("auto", "slice_update" or "where")
        self.extCacheVariantRequested = extCacheVariant
        #: what is exported; for "auto" decided by the probe in convertExtCache
        self.extCacheVariant = None if extCacheVariant == "auto" else extCacheVariant
        self.extCacheSelection: Optional[str] = None
        self._extCacheProbe: Optional[dict] = None
        self.computePrecision = computePrecision
        self.reproduce2025 = bool(reproduce2025)
        self.tokenizerFiles: List[str] = []
        if self.reproduce2025:
            print(REPRODUCE_2025_WARNING, file=sys.stderr)
        os.makedirs(self.savingPath, exist_ok=True)

    # ------------------------------------------------------------------ drivers
    def toMLModelCs(self):
        """Convert everything, then compile every package with ``coremlcompiler``."""
        self.convertAll()
        Converter.compile_mlpackages(self.savingPath)

    def convertAll(self):
        self.convertEmb()
        self.convertDecoders(True)
        self.convertDecoders(False)
        self.convertCaches()
        self.convertMask(True)
        self.convertMask(False)
        if not self.integrateHead:
            # Not in the original convertAll(): the runtime loads `head` when
            # integratedHead is false, so the set was incomplete (CHANGES.md).
            self.convertHead()
        self.copyTokenizerFiles()
        self.writeMeta()

    def _precision_kwargs(self):
        precision = _PRECISIONS[self.computePrecision]
        return {} if precision is None else {"compute_precision": precision}

    # ------------------------------------------------------------------ decoders
    def convertDecoders(self, inPrefill):
        beginLayerIndex = 0
        for i, layerSize in enumerate(self.splitLayerSizes):
            endLayerIndex = beginLayerIndex + layerSize

            # Determine outputMode based on position and integrateHead setting
            if i == len(self.splitLayerSizes) - 1:  # Last split
                if self.integrateHead:
                    outputMode = OutputMode.INTEGRATED_HEAD
                else:
                    outputMode = OutputMode.LAST
            else:
                outputMode = OutputMode.INTERMEDIATE

            self.convertDecoder(beginLayerIndex, endLayerIndex, i, outputMode, inPrefill)
            beginLayerIndex = endLayerIndex

    def convertDecoder(self, beginLayerIndex, endLayerIndex, nameNumber, outputMode, inPrefill):
        """Convert one decoder chunk of one family (prefill or ext)."""
        ext = "Ext" if not inPrefill else "Prefill"
        model_name = f"decoder{ext}{nameNumber}"
        if inPrefill and len(self.shapeLoader.seqLens) < 2:
            # With seqLens == [64] the prefill family has no shape at all: the
            # ext model serves the only bucket.  (The original would have
            # called ct.EnumeratedShapes with an empty list here.)
            print(f"{model_name}: skipped, no bucket larger than 64")
            return

        # The state of the ext model is sized for the largest bucket.
        seqLen = self.shapeLoader.seqLens[-1]
        torch_model = self.modelLoader.loadTorchModel(beginLayerIndex=beginLayerIndex, endLayerIndex=endLayerIndex, outputMode=outputMode, seqLen=seqLen, inPrefill=inPrefill)
        torch_model.eval()
        if not inPrefill:
            example_inputs = self.shapeLoader.attention.get_torch_stride_ext()
            shapeLists = self.shapeLoader.attention.get_shape_lists_stride_ext()
            ctInputs = self.shapeLoader.attention.get_coreml_inputs_stride_ext()
        else:
            example_inputs = self.shapeLoader.attention.get_torch_stride_pre()
            shapeLists = self.shapeLoader.attention.get_shape_lists_stride_pre()
            ctInputs = self.shapeLoader.attention.get_coreml_inputs_stride_pre()

        with torch.no_grad():
            traced_model = torch.jit.trace(torch_model, example_inputs)
        print("Trace Completed")
        # Set outputs based on outputMode
        if outputMode == OutputMode.INTEGRATED_HEAD:
            outputs = [
                ct.TensorType(name="logits0"),
                ct.TensorType(name="logits1"),
                ct.TensorType(name="logits2"),
                ct.TensorType(name="kvs"),
            ]
        else:
            outputs = [
                ct.TensorType(name="hiddenStates"),
                ct.TensorType(name="kvs"),
            ]

        # Only the ext model declares the KV state; the prefill model is stateless.
        states = [
            ct.StateType(name="kvCache", wrapped_type=ct.TensorType(shape=torch_model.kvCache.shape)),
        ] if not inPrefill else None

        mlmodel = ct.convert(
            traced_model,
            inputs=ctInputs,
            outputs=outputs,
            states=states,
            skip_model_load=True,
            minimum_deployment_target=ct.target.iOS18,
            **self._precision_kwargs(),
        )
        assert_enumerated_shapes_preserved(mlmodel, shapeLists)
        mlmodel = palettization.palettize_decoder(mlmodel, self.compression, self.nbits)

        mlmodel.save(f"{self.savingPath}/{model_name}.mlpackage")

    # ------------------------------------------------------------------ caches
    def convertCaches(self):
        beginLayerIndex = 0
        for i, layerSize in enumerate(self.splitLayerSizes):
            endLayerIndex = beginLayerIndex + layerSize
            self.convertPrefillCache(i, beginLayerIndex, endLayerIndex, layerSize)
            self.convertExtCache(i, beginLayerIndex, endLayerIndex, layerSize)
            beginLayerIndex = endLayerIndex

    def convertPrefillCache(self, decoderNum, beginLayerIdx, endLayerIdx, layerCount):
        """Convert prefill cache model for a specific decoder split"""
        maxSeqLen = max(self.shapeLoader.seqLens)
        nLayer = endLayerIdx - beginLayerIdx

        model = PrefillKVCacheModule(self.config, nLayer, maxSeqLen)
        model.eval()

        # Input shape is only for the layers in this split
        example_new_kv = torch.randn(2, layerCount, maxSeqLen, self.config.num_key_value_heads, self.config.head_dim)
        traced_model = torch.jit.trace(model, (example_new_kv,))

        kv_shapes = []
        for seqLen in self.shapeLoader.seqLens:
            kv_shapes.append([2, layerCount, seqLen, self.config.num_key_value_heads, self.config.head_dim])

        coreml_model = ct.convert(
            traced_model,
            inputs=[
                # ct.EnumeratedShapes needs >= 2 shapes; a single bucket
                # ([64], the original default, which could not be converted
                # at all) gets a fixed shape instead (CHANGES.md).
                ct.TensorType(name="new_kv", shape=ct.EnumeratedShapes(shapes=kv_shapes)
                              if len(kv_shapes) > 1 else tuple(kv_shapes[0])),
            ],
            states=[
                ct.StateType(name="kvCache", wrapped_type=ct.TensorType(shape=model.kvCache.shape))
            ],
            minimum_deployment_target=ct.target.iOS18,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
            **self._precision_kwargs(),
        )
        assert_enumerated_shapes_preserved(coreml_model, {"new_kv": kv_shapes})

        coreml_model.save(f"{self.savingPath}/prefillCache{decoderNum}.mlpackage")

    def convertExtCache(self, decoderNum, beginLayerIdx, endLayerIdx, layerCount):
        """Convert extension cache model for a specific decoder split"""
        maxSeqLen = max(self.shapeLoader.seqLens)
        nLayer = endLayerIdx - beginLayerIdx

        variant = self.resolveExtCacheVariant()
        model = EXT_CACHE_VARIANTS[variant](self.config, nLayer, maxSeqLen)
        model.eval()

        # Create example inputs for tracing - input shape is only for layers in this split
        example_new_kv = torch.randn(2, layerCount, 1, self.config.num_key_value_heads, self.config.head_dim)
        example_position = torch.tensor(100 if maxSeqLen > 100 else maxSeqLen - 1)

        traced_model = torch.jit.trace(model, (example_new_kv, example_position))

        coreml_model = ct.convert(
            traced_model,
            inputs=[
                ct.TensorType(name="new_kv", shape=(2, layerCount, 1, self.config.num_key_value_heads, self.config.head_dim)),
                ct.TensorType(name="position", shape=(1,), dtype=np.int32)
            ],
            states=[
                ct.StateType(name="kvCache", wrapped_type=ct.TensorType(shape=model.kvCache.shape))
            ],
            minimum_deployment_target=ct.target.iOS18,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
            **self._precision_kwargs(),
        )

        coreml_model.save(f"{self.savingPath}/extCache{decoderNum}.mlpackage")

    #: compute units under which the cache-writer probe runs: the runtime's
    #: setting for ``extCache{i}`` (``.cpuAndNeuralEngine``) and CPU_ONLY.
    PROBE_COMPUTE_UNITS = ("CPU_AND_NE", "CPU_ONLY")

    def _probe(self, variant: str) -> List[dict]:
        """Run ``check_ext_cache_write`` for ``variant`` under every probe unit.

        Records the results in the metadata; returns them.  A probe that cannot
        run (not macOS 15+, Core ML unavailable, ...) is recorded with
        ``ok=None`` and the error.
        """
        if self._extCacheProbe is None:
            self._extCacheProbe = {
                "description": "functional probe of the conversion machine: an 8-slot extCache writer and a "
                               "reader sharing one MLState; value p+1 written to slots p = 0, 2, 5, 7",
                "machine": {"system": platform.system(), "macOS": platform.mac_ver()[0] or None,
                            "arch": platform.machine()},
                "expected": expected_probe_values(),
                "results": [],
            }
        rows = []
        for units in self.PROBE_COMPUTE_UNITS:
            row = {"variant": variant, "computeUnits": units}
            try:
                ok, observed = check_ext_cache_write(variant, compute_units=units)
                row.update(ok=bool(ok), observed=observed)
            except Exception as e:  # not macOS 15+, Core ML unavailable, ...
                row.update(ok=None, error=f"{type(e).__name__}: {e}"[:300])
            rows.append(row)
            self._extCacheProbe["results"].append(row)
            print(f"extCache probe: variant={variant} computeUnits={units} "
                  + (f"ok={row['ok']} observed={row.get('observed')}" if row["ok"] is not None
                     else f"could not run ({row['error']})"))
        return rows

    def resolveExtCacheVariant(self) -> str:
        """Decide (once) which per-token cache writer is exported, and probe it.

        ``"auto"``: probe the author's ``slice_update`` writer on THIS machine;
        if it writes the requested slots under every probe unit, export it,
        otherwise (or if the probe cannot run) export ``"where"``.  An explicit
        variant is exported as asked; it is probed too, and a warning is
        printed if it does not work here.  Choice and probe results go into
        ``anefactory_meta.json``.
        """
        if self.extCacheSelection is not None:
            return self.extCacheVariant
        expected = expected_probe_values()
        if self.extCacheVariantRequested == "auto":
            rows = self._probe("slice_update")
            if all(r["ok"] is True for r in rows):
                self.extCacheVariant = "slice_update"
                why = "auto: the author's slice_update writer wrote the requested slots on this machine"
            elif any(r["ok"] is False for r in rows):
                self.extCacheVariant = "where"
                bad = next(r for r in rows if r["ok"] is False)
                why = ("auto: the author's slice_update writer did not write the requested slots on this machine "
                       f"(probe {bad['computeUnits']} read back {bad['observed']} instead of {expected})")
            else:
                self.extCacheVariant = "where"
                why = ("auto: the probe could not run on this machine; 'where' is exported because it does not "
                       "depend on the state-update behaviour of the OS")
            if self.extCacheVariant == "where":
                verify = self._probe("where")
            else:
                verify = rows
        else:
            why = f"explicit: extCacheVariant={self.extCacheVariant!r}" + (
                " (reproduce2025)" if self.reproduce2025 else "")
            verify = self._probe(self.extCacheVariant)
        self.extCacheSelection = why
        print(f"extCache writer: {self.extCacheVariant!r} - {why}")
        if any(r["ok"] is False for r in verify):
            bad = next(r for r in verify if r["ok"] is False)
            print(
                "WARNING: on this machine the exported extCache variant "
                f"{self.extCacheVariant!r} does not write to the requested slot "
                f"(probe {bad['computeUnits']} read back {bad['observed']} instead of {expected}). "
                "Token-by-token decoding with the exported extCache models will be wrong on this OS. "
                "See README 'Known limitations'; extCacheVariant='where' is the workaround."
            )
        print("NOTE: the probe tests the conversion machine, not the device the models will run on. If the "
              "target OS differs (e.g. converting on macOS for an iPhone), check decoding there; "
              "extCacheVariant='where' does not depend on the slice_update behaviour.")
        return self.extCacheVariant

    # ------------------------------------------------------------------ masks
    def convertMask(self, inPrefill):
        """Convert the triangular mask generator (see ``masks.py``)."""
        model = TriangularMaskGenerator(inPrefill, variant=self.maskVariant)
        model.eval()

        example_seq_len = torch.tensor([5], dtype=torch.int32)
        example_index = torch.tensor([2], dtype=torch.int32)

        traced_model = torch.jit.trace(model, (example_seq_len, example_index))

        coreml_model = ct.convert(
            traced_model,
            inputs=[
                ct.TensorType(name="seq_len", shape=(1,), dtype=np.int32),
                ct.TensorType(name="index", shape=(1,), dtype=np.int32)
            ],
            outputs=[
                ct.TensorType(name="mask")
            ],
            minimum_deployment_target=ct.target.iOS18,
            compute_units=ct.ComputeUnit.CPU_ONLY,
            pass_pipeline=ct.PassPipeline.DEFAULT,
            skip_model_load=False,
        )

        ext = "64" if not inPrefill else ""

        coreml_model.save(f"{self.savingPath}/maskPrefill{ext}.mlpackage")

    # ------------------------------------------------------------------ embedding
    def convertEmb(self):
        print("convertEmb")
        torch_model = self.modelLoader.loadEmbFromSafeTensors()
        input_ids = torch.zeros(size=(1, 64), dtype=torch.int32)
        example_inputs = (input_ids,)
        traced_model = torch.jit.trace(torch_model, example_inputs=example_inputs)
        print("Trace completed")
        inputIdsShape = self.shapeLoader.emb.get_coreml_shapes()
        inputs = [
            ct.TensorType(shape=inputIdsShape, dtype=np.int32, name="inputIds"),
        ]
        outputs = [ct.TensorType(dtype=np.float16, name="hiddenStates")]
        mlmodel = ct.convert(
            traced_model,
            inputs=inputs,
            outputs=outputs,
            minimum_deployment_target=ct.target.iOS18,
            skip_model_load=True,
        )
        assert_enumerated_shapes_preserved(mlmodel, {"inputIds": self.shapeLoader.emb.get_shape_list()})
        mlmodel = palettization.palettize_embedding(mlmodel, self.compression, self.nbits)
        mlmodel.save(f"{self.savingPath}/emb.mlpackage")
        print("convertEmb done")

    # ------------------------------------------------------------------ head
    def convertHead(self):
        """Stand-alone 3-way LM head (``integrateHead=False``).

        Input ``lastEmb``: ``(1, 1, hidden)`` (decode) or ``(1, 64, hidden)``
        (what a ``LAST`` prefill decoder returns).  The original declared only
        the fixed shape ``(1, 1, hidden)``, with which the runtime's prefill
        path (which feeds the decoder's ``hiddenStates`` straight into the
        head) cannot work; see CHANGES.md.
        """
        torch_model = self.modelLoader.loadHeadFromSafeTensors()
        shape = (1, 1, self.config.hidden_size)
        example_inputs = (torch.rand(size=shape),)
        traced_model = torch.jit.trace(torch_model, example_inputs=example_inputs)

        head_shapes = [[1, 1, self.config.hidden_size], [1, PREFILL_OUTPUT_SLOTS, self.config.hidden_size]]
        inputs = [
            ct.TensorType(shape=ct.EnumeratedShapes(head_shapes), name="lastEmb"),
        ]

        outputs = [
            ct.TensorType(name="logits0"),
            ct.TensorType(name="logits1"),
            ct.TensorType(name="logits2"),
        ]
        mlmodel = ct.convert(
            traced_model,
            inputs=inputs,
            outputs=outputs,
            minimum_deployment_target=ct.target.iOS18,
            skip_model_load=True,
            **self._precision_kwargs(),
        )
        assert_enumerated_shapes_preserved(mlmodel, {"lastEmb": head_shapes})
        mlmodel = palettization.palettize_decoder(mlmodel, self.compression, self.nbits)
        mlmodel.save(f"{self.savingPath}/head.mlpackage")

    # ------------------------------------------------------------------ metadata
    def meta(self) -> dict:
        cfg = self.config
        head_dim = self.shapeLoader.head_dim
        return {
            "format": "vectorspace-ane/1",
            "architecture": self.convertModel,
            "contextWindows": list(self.shapeLoader.seqLens),
            "decoderCount": len(self.splitLayerSizes),
            "splitLayerSizes": list(self.splitLayerSizes),
            "integratedHead": bool(self.integrateHead),
            "hiddenSize": int(cfg.hidden_size),
            "numKeyValueHeads": int(cfg.num_key_value_heads),
            "numAttentionHeads": int(cfg.num_attention_heads),
            "headDim": int(head_dim),
            "vocabSize": int(cfg.vocab_size),
            "compression": self.compression,
            "nbits": int(self.nbits) if self.compression == "ptq" else None,
            "maskVariant": self.maskVariant,
            # null until the cache writers were converted ("auto" is decided then)
            "extCacheVariant": self.extCacheVariant,
            "extCacheVariantRequested": self.extCacheVariantRequested,
            "extCacheSelection": self.extCacheSelection,
            "extCacheProbe": self._extCacheProbe,
            "computePrecision": self.computePrecision or "float16",
            "reproduce2025": self.reproduce2025,
            "knownDefects": ([
                "maskVariant 'original' is not an exact permutation of the causal mask (README numerical risk 1); "
                "one-token prompts give NaN (risk 2)",
                "extCacheVariant 'slice_update' writes to slot 0 on macOS 26.5.2 (README limitation 1); see "
                "extCacheProbe for this conversion machine",
            ] if self.reproduce2025 else []),
            "tokenizerFiles": list(self.tokenizerFiles),
            "tools": {
                "anefactory": _package_version(),
                "coremltools": ct.__version__,
                "torch": torch.__version__,
            },
        }

    # ------------------------------------------------------------------ tokenizer
    def copyTokenizerFiles(self) -> List[str]:
        """Copy the tokenizer files the Swift runtime loads into the output.

        ``tokenizer.json`` and ``tokenizer_config.json`` are required by the
        runtime (``Tokenizer(folderURL:)`` -> swift-transformers); a warning is
        printed if the checkpoint lacks them.  ``TOKENIZER_FILES_OPTIONAL`` are
        copied when present.  Returns the names copied.
        """
        copied = []
        for name in TOKENIZER_FILES_REQUIRED + TOKENIZER_FILES_OPTIONAL:
            src = os.path.join(self.modelPath, name)
            if os.path.isfile(src):
                shutil.copyfile(src, os.path.join(self.savingPath, name))
                copied.append(name)
            elif name in TOKENIZER_FILES_REQUIRED:
                print(f"WARNING: {name} not found in the checkpoint directory; the Swift runtime needs it next "
                      "to the models (copy it from the model's Hugging Face repository)")
        self.tokenizerFiles = copied
        if copied:
            print(f"copied tokenizer files: {', '.join(copied)}")
        return copied

    def writeMeta(self):
        with open(os.path.join(self.savingPath, META_FILE_NAME), "w", encoding="utf-8") as f:
            json.dump(self.meta(), f, indent=2)

    # ------------------------------------------------------------------ compile
    @staticmethod
    def compile_mlpackages(directory_path) -> List[str]:
        """Compile every ``.mlpackage`` in the directory to ``.mlmodelc``.

        Uses ``xcrun coremlcompiler compile`` (needs Xcode).  Existing
        ``.mlmodelc`` directories are skipped.  Returns the compiled paths.
        """
        if not os.path.isdir(directory_path):
            raise ValueError(f"Directory does not exist: {directory_path}")

        mlpackage_files = sorted(glob.glob(os.path.join(directory_path, "*.mlpackage")))
        compiled: List[str] = []

        if not mlpackage_files:
            print(f"No .mlpackage files found in {directory_path}")
            return compiled

        for mlpackage_path in mlpackage_files:
            base_name = os.path.basename(mlpackage_path).replace('.mlpackage', '')
            destination_path = directory_path

            # skip existing
            mlmodelc_path = os.path.join(destination_path, f"{base_name}.mlmodelc")
            if os.path.exists(mlmodelc_path):
                print(f"Skipping {base_name}.mlpackage as {base_name}.mlmodelc already exists")
                compiled.append(mlmodelc_path)
                continue

            try:
                cmd = ["xcrun", "coremlcompiler", "compile", mlpackage_path, destination_path]
                print(f"Running: {' '.join(cmd)}")
                subprocess.run(cmd, check=True, text=True, capture_output=True)
                print(f"Successfully compiled {base_name}.mlpackage to {base_name}.mlmodelc")
                compiled.append(mlmodelc_path)
            except subprocess.CalledProcessError as e:
                print(f"Error compiling {mlpackage_path}: {e}")
                print(f"Error output: {e.stderr}")
        return compiled

    def compile(self):
        return Converter.compile_mlpackages(self.savingPath)
