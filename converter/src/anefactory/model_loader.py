# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""``ModelLoader`` (weights -> NE torch modules) and ``ShapeLoader`` (Core ML
enumerated input shapes).

Origin: ``AneFactory/ModelLoader.py``.  Only the functions reached from
``Converter.convertAll()`` are kept; the July 2025 "combined" shape tables
(``PhaseType`` etc.), the GGUF entry point and the per-head weight splitting
are in ``legacy/`` and ``experiments/``.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import coremltools as ct
import torch

from .ne_models import NeHead, NeWordEmbedding, OutputMode, PREFILL_OUTPUT_SLOTS
from .safetensor_loader import MLSafeTensorLoader, MLStateDictFromSafeTensor

SUPPORTED_MODELS = ("qwen3", "gemma3")

_HEAD_KEYS = ("lm_head_1", "lm_head_2", "lm_head_3")


def load_config(model: str, path: str):
    """Read the Hugging Face config with the class matching ``model``.

    The original code read every checkpoint with ``LlamaConfig`` in
    ``Converter.__init__`` / ``loadEmbFromSafeTensors`` (transformers warns
    "You are using a model of type qwen3 to instantiate a model of type
    llama") and with ``Qwen3Config`` / ``Gemma3Config`` in ``loadTorchModel``.
    The fields the converter reads are the same in both; this release uses the
    matching class everywhere (CHANGES.md).
    """
    if model == "qwen3":
        from transformers import Qwen3Config

        return Qwen3Config.from_pretrained(path)
    if model == "gemma3":
        from transformers import Gemma3Config

        return Gemma3Config.from_pretrained(path)
    raise ValueError(f"unsupported model {model!r}; supported: {SUPPORTED_MODELS}")


class ModelLoader:
    """Builds NE modules for a layer range and fills them from safetensors.

    ``model``  architecture name (``"qwen3"``; ``"gemma3"`` is experimental).
    ``path``   Hugging Face checkpoint directory (``config.json`` +
               ``*.safetensors``).
    ``ptq``    True  -> "Route A": the checkpoint is plain; weights are
               palettized *after* conversion by the Converter.
               False -> "Route B": the checkpoint may carry ``_COREML_``
               palettization metadata produced by coremltools' torch
               palettizers; it is re-attached so the converted model keeps
               those LUTs.  (With a plain checkpoint nothing is attached.)
    """

    def __init__(self, model, path, ptq):
        if model not in SUPPORTED_MODELS:
            raise ValueError(f"unsupported model {model!r}; supported: {SUPPORTED_MODELS}")
        self.model = model
        self.path = path
        self.ptq = ptq
        self.mlsafetensorLoader = MLSafeTensorLoader.from_directory(path)

    # ------------------------------------------------------------------ decoders
    def loadTorchModel(self, beginLayerIndex=None, endLayerIndex=None, outputMode=None, seqLen=127, inPrefill=False):
        """NE model for layers ``[beginLayerIndex, endLayerIndex)``.

        ``seqLen`` sizes the ``kvCache`` buffer of the ext model (largest
        bucket).  ``inPrefill`` selects the stateless prefill family.
        """
        model = self.model
        if model == "qwen3":
            from .qwen3ne import Qwen3NEModel

            Model = Qwen3NEModel
        elif model == "gemma3":
            from .gemma3ne import Gemma3NeTextModel

            Model = Gemma3NeTextModel
        config = load_config(model, self.path)

        if beginLayerIndex is not None:
            config.num_hidden_layers = endLayerIndex - beginLayerIndex

        torch_model = Model(config=config, outputMode=outputMode, seqLen=seqLen, inPrefill=inPrefill).eval()
        tStateDict = torch_model.state_dict()
        tStateDictKeys = tStateDict.keys()

        mldict = MLStateDictFromSafeTensor(
            mlSafeTensorLoader=self.mlsafetensorLoader,
            torch_keys=tStateDictKeys,
        )
        mldict.construct_MLWeights(beginLayerIndex, endLayerIndex)
        torchStateDict = mldict.obtainFinalStateDict()

        # Load head weights only when outputMode is INTEGRATED_HEAD
        if outputMode == OutputMode.INTEGRATED_HEAD:
            w1, w2, w3 = self._head_weights(config)
            torchStateDict["head.lm_head_1.weight"] = w1
            torchStateDict["head.lm_head_2.weight"] = w2
            torchStateDict["head.lm_head_3.weight"] = w3
            if not self._attach_head_luts(torch_model.head):
                print("head no LUT, ptq needed.")

        result = torch_model.load_state_dict(torchStateDict, strict=False)
        # The original loaded non-strictly and ignored the result; norm weights
        # are initialised with torch.rand, so a silently missing key would give
        # a wrong model.  Only the (unused) head of non-integrated chunks may
        # legitimately be missing.
        missing = [k for k in result.missing_keys
                   if not (k.startswith("head.") and outputMode != OutputMode.INTEGRATED_HEAD)]
        if missing or result.unexpected_keys:
            raise ValueError(
                f"checkpoint {self.path} does not match the {model} NE model: "
                f"missing={missing[:8]} unexpected={list(result.unexpected_keys)[:8]}"
            )
        mldict.loadQuantsToModel(torch_model)

        return torch_model

    # ------------------------------------------------------------------ head
    def _head_weights(self, config):
        """Three weight matrices for ``NeHead``.

        Order of preference: pre-split keys ``lm_head_{1,2,3}.weight`` (written
        by the split-head Qwen3 class used for torch-side palettization),
        ``lm_head.weight`` (untied head), ``model.embed_tokens.weight`` (tied
        weights, e.g. Qwen3-0.6B).  The original integrated-head path skipped
        the ``lm_head.weight`` case and would have used the embedding matrix
        for an untied checkpoint (CHANGES.md).
        """
        keys = self.mlsafetensorLoader.key_to_file
        if all(f"{k}.weight" in keys for k in _HEAD_KEYS):
            return tuple(self.mlsafetensorLoader._get_tensor_by_key(f"{k}.weight").to(torch.float32)
                         for k in _HEAD_KEYS)
        if "lm_head.weight" in keys:
            original_weight = self.mlsafetensorLoader._get_tensor_by_key("lm_head.weight")
        else:
            original_weight = self.mlsafetensorLoader._get_tensor_by_key("model.embed_tokens.weight")
        original_weight = original_weight.to(torch.float32)
        vocab_per_head = config.vocab_size // 3
        head1_weight = original_weight[:vocab_per_head]
        head2_weight = original_weight[vocab_per_head:2 * vocab_per_head]
        head3_weight = original_weight[2 * vocab_per_head:]
        return head1_weight, head2_weight, head3_weight

    def _attach_head_luts(self, head: NeHead) -> bool:
        """Route B: re-attach palettization LUTs of pre-split head weights."""
        keys = self.mlsafetensorLoader.key_to_file
        needed = [f"{k}._COREML_/weight/{suffix}" for k in _HEAD_KEYS for suffix in ("compression_type", "lut")]
        if not all(k in keys for k in needed):
            return False
        for k in _HEAD_KEYS:
            module = getattr(head, k)
            module.register_buffer("_COREML_/weight/compression_type",
                                   self.mlsafetensorLoader._get_tensor_by_key(f"{k}._COREML_/weight/compression_type"))
            module.register_buffer("_COREML_/weight/lut",
                                   self.mlsafetensorLoader._get_tensor_by_key(f"{k}._COREML_/weight/lut"))
        return True

    def loadHeadFromSafeTensors(self):
        """Stand-alone ``NeHead`` for the non-integrated configuration.

        The original required pre-split *and* pre-palettized head weights (its
        branch for plain checkpoints was disabled with ``if False:``) and was
        not called from ``convertAll``.  Here plain checkpoints work as well.
        """
        config = load_config(self.model, self.path)
        w1, w2, w3 = self._head_weights(config)
        model = NeHead(config).eval()
        model.load_state_dict({"lm_head_1.weight": w1, "lm_head_2.weight": w2, "lm_head_3.weight": w3})
        if self._attach_head_luts(model):
            model.register_buffer("_COREML_/metadata_version", torch.tensor(1))
        return model

    # ------------------------------------------------------------------ embedding
    def loadEmbFromSafeTensors(self):
        embed_tokens_weight = self.mlsafetensorLoader._get_tensor_by_key("model.embed_tokens.weight")

        state_dict = {"embed_tokens.weight": embed_tokens_weight.to(torch.float32)}
        config = load_config(self.model, self.path)
        if self.model == "gemma3":
            from .gemma3ne import Gemma3NeWordEmbedding

            Model = Gemma3NeWordEmbedding
        else:
            Model = NeWordEmbedding
        model = Model(config).eval()
        model.load_state_dict(state_dict)
        return model


# ---------------------------------------------------------------------------
# Core ML input shapes
# ---------------------------------------------------------------------------

class EmbShapes:
    """``inputIds``: ``(1, 1)`` for decode plus ``(1, seqLen)`` per bucket."""

    def __init__(self, hidden_size, seqLens):
        self.hidden_size = hidden_size
        self.seqLens = seqLens

    def get_shape_list(self):
        shapes = [(1, seqLen) for seqLen in self.seqLens]
        shapes.insert(0, (1, 1))
        return shapes

    def get_coreml_shapes(self):
        return ct.EnumeratedShapes(self.get_shape_list())


class AttentionShapes:
    """Enumerated shapes of the two decoder families ("stride" layout).

    The first bucket must be 64 (``assert``): the author's design rule is "64
    must always be the first of contextWindows ... ext decoder models will
    handle prefill with contextWindow 64 ... prefill decoder models will
    handle the rest" (``speedTestP.md``).  A prompt shorter than 64 tokens
    thus never needs the large prefill models to be loaded at all.
    """

    def __init__(self, hidden_size, num_key_value_heads, num_attention_heads, head_dim, seqLens):
        self.hidden_size = hidden_size
        self.num_key_value_heads = num_key_value_heads
        self.num_attention_heads = num_attention_heads
        self.head_dim = head_dim
        self.cache_size = self.head_dim * self.num_key_value_heads
        self.seqLens = seqLens
        self.first_seqLen = seqLens[0]
        assert self.first_seqLen == PREFILL_OUTPUT_SLOTS, "64 must always be the first of seqLens"
        if len(set(seqLens)) != len(seqLens):
            raise ValueError(f"seqLens must be unique, got {seqLens}")

    # -- example inputs for torch.jit.trace --------------------------------
    def get_torch_stride_pre(self):
        return [
            torch.rand(1, 64, self.hidden_size),  # x
            torch.rand(1, 1, 64, 64),             # mask
            torch.rand(64, 1),                    # posIds
        ]

    def get_torch_stride_ext(self):
        return [
            torch.rand(1, 1, self.hidden_size),         # x
            torch.rand(1, 1, 1, self.first_seqLen),     # mask
            torch.rand(1, 1),                           # posIds
        ]

    # -- enumerated shape tables -------------------------------------------
    def get_shape_lists_stride_ext(self):
        """Ext model.  Entry 0 is the 64-token prefill, then one single-token
        decode shape per bucket; ``x`` and ``posIds`` carry ``shapeIndex``
        dummy channels/columns to keep every tuple unique (the "index game",
        see ``NeModel``)."""
        pSize = 64
        x_shapes = [[1, pSize, self.hidden_size]]
        mask_shapes = [[1, 1, pSize, pSize + 1]]
        posIds_shapes = [[pSize, 1]]

        for shapeIndex, seqLen in enumerate(self.seqLens):
            x_shapes.append([1, 1, self.hidden_size + shapeIndex])
            mask_shapes.append([1, 1, 1, seqLen])
            posIds_shapes.append([1, shapeIndex + 1])
        return {"x": x_shapes, "mask": mask_shapes, "posIds": posIds_shapes}

    def get_shape_lists_stride_pre(self):
        """Prefill model: one shape per bucket except the first (64)."""
        x_shapes, mask_shapes, posIds_shapes = [], [], []
        for shapeIndex, seqLen in enumerate(self.seqLens):
            if shapeIndex == 0:
                continue
            x_shapes.append([1, seqLen, self.hidden_size])
            mask_shapes.append([1, 1, seqLen, seqLen])
            posIds_shapes.append([seqLen, 1])
        return {"x": x_shapes, "mask": mask_shapes, "posIds": posIds_shapes}

    @staticmethod
    def _to_tensor_types(shape_lists):
        # ct.EnumeratedShapes needs at least two shapes.  With exactly two
        # buckets ([64, L]) the prefill family has a single shape and is
        # exported with a fixed shape instead (the original raised here).
        return [ct.TensorType(name=name, shape=ct.EnumeratedShapes(shapes) if len(shapes) > 1 else tuple(shapes[0]))
                for name, shapes in shape_lists.items()]

    def get_coreml_inputs_stride_ext(self):
        return self._to_tensor_types(self.get_shape_lists_stride_ext())

    def get_coreml_inputs_stride_pre(self):
        return self._to_tensor_types(self.get_shape_lists_stride_pre())


class ShapeLoader:
    def __init__(self, config, seqLens: Sequence[int] = (64, 256, 1024, 2048)):
        self.hidden_size = config.hidden_size
        self.num_key_value_heads = config.num_key_value_heads
        self.num_attention_heads = config.num_attention_heads
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.seqLens: List[int] = list(seqLens)

        self.attention = AttentionShapes(
            self.hidden_size,
            self.num_key_value_heads,
            self.num_attention_heads,
            self.head_dim,
            self.seqLens,
        )
        self.emb = EmbShapes(self.hidden_size, self.seqLens)
