# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Architecture-independent building blocks of the Neural-Engine ("NE") model.

Origin: ``AneFactory/NEModels.py`` (final state of the private repository,
last functional change 2025-11-11).  The forward passes are kept line for line
because the *traced graph* is the product: operator order, reshapes and the
choice between ``stack``/``split``/``expand`` decide whether Core ML places a
layer on the Apple Neural Engine (ANE) and how much memory the compiled program
needs.  Only dead code was removed (see ``CHANGES.md``).

Tensor layout used everywhere in the final design::

    hidden states   (1, S, hidden)                 batch, sequence, channels
    q               (1, S, nHeads, headDim)   -> transposed to (1, nHeads, S, headDim)
    k, v            (1, S, nKvHeads, headDim)
    kvCache state   (2, nLayersInChunk, maxSeqLen, nKvHeads, headDim)   [0]=K, [1]=V
    kvs output      (2, nLayersInChunk, S, nKvHeads, headDim)

This is *not* the ``(B, C, 1, S)`` + ``Conv2d`` layout of Apple's
"ml-ane-transformers" recipe that the July 2025 snapshot (``legacy/``) used.
The author's notes record the measurements behind the switch to ``nn.Linear``
(``speedTest.md`` lines 171-200: MLP at S=8000, Conv2d "NE: 20.11" vs Linear
"NE: 19.04"; 4-bit palettized S=1, Conv2d "NE: 0.55" vs Linear "NE: 0.35";
units are not written down in the notes) and the loader carries the remark
"for now, we are using all Linear again, so nothing is reshaped".
"""
from __future__ import annotations

import math
from enum import Enum
from typing import Tuple

import torch
from torch import nn
from transformers.activations import ACT2FN
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

#: Number of slots the *prefill* decoder returns after the final norm
#: (``x[:, 0:64, :]``) and the size of the first, mandatory context bucket.
#: The runtime only ever reads slot 0 (see ``masks.py`` for the slot-0 swap).
PREFILL_OUTPUT_SLOTS = 64


class OutputMode(Enum):
    """What a decoder chunk returns.

    * ``INTERMEDIATE``     - ``(hiddenStates, kvs)`` for every chunk but the last.
    * ``LAST``             - last chunk: slice to slot 0 (ext) / slots 0..63
      (prefill), apply the final norm, return ``(hiddenStates, kvs)``; a
      separate ``head`` model produces logits.
    * ``INTEGRATED_HEAD``  - as ``LAST`` and additionally run the 3-way LM head
      inside the same Core ML program, returning ``(logits0, logits1, logits2,
      kvs)``.
    """

    INTERMEDIATE = "intermediate"
    LAST = "last"
    INTEGRATED_HEAD = "integratedHead"


class NeRotaryEmbedding(nn.Module):
    """RoPE cos/sin tables computed *inside* the decoder graph from ``posIds``.

    The July 2025 design exported a separate ``rotaryEmb`` model; the final
    design feeds raw position ids (as floating point numbers) and generates
    the tables in-graph, which is what makes the slot permutation in
    ``masks.py`` possible: every slot carries its own position.

    ANE-specific choices
    --------------------
    * ``inv_freq`` is cast to ``float16``.  Author's comment (kept below): the
      robust fix would be to change ``ROPE_INIT_FUNCTIONS``, which converts to
      float32.  Known numerical risk: position ids travel through the graph as
      fp16 values, and IEEE half precision represents consecutive integers
      exactly only up to 2048, while context buckets of 2500-16000 were
      exported.  No mitigation exists in the code; see README "Known numerical
      risks".
    * The frequency product is written as ``einsum('bchq,bkhc->bkhq')`` on
      4-D tensors.  This is the einsum pattern of Apple's ANE transformer
      reference that the July snapshot used throughout; why it was kept here
      after the rest of the model moved to ``matmul`` is not recorded.
    """

    def __init__(self, config):
        super().__init__()
        if hasattr(config, "rope_scaling") and config.rope_scaling is not None:
            self.rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type"))
        else:
            self.rope_type = "default"

        self.config = config
        self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device=None)
        # A more rebust solution is to modify the implementation of the ROPE_INIT_FUNCTIONS, which has a line to convert everything into float32. For now:
        inv_freq = inv_freq.to(torch.float16)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def calculate_cos_sin_for(self, position_ids):
        inv_freq_expanded = self.inv_freq.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)  # shape: (1, D, 1, 1)

        # Use einsum to compute the product over the contraction dimension (c) using the equation 'bchq,bkhc->bkhq'
        # Here, for position_ids_expanded: b=batch, c=1, h=1, q=sequence length;
        #       for inv_freq_expanded: b=batch, k=D, h=1, c=1.
        # The contraction over c gives you a result of shape (B, D, 1, S)
        freqs = torch.einsum("bchq,bkhc->bkhq", position_ids, inv_freq_expanded)

        emb = torch.cat((freqs, freqs), dim=1)
        cos = emb.cos()
        sin = emb.sin()

        # Advanced RoPE types (e.g. yarn) apply a post-processing scaling factor, equivalent to scaling attention
        cos = cos * self.attention_scaling
        sin = sin * self.attention_scaling

        return cos, sin

    @torch.no_grad()
    def forward(self, position_ids, **kwargs):
        # position_ids (S,) -> (1, 1, 1, S)
        position_ids = position_ids.unsqueeze(0).unsqueeze(0).unsqueeze(0)
        return self.calculate_cos_sin_for(position_ids)


class NeRmsNorm(nn.Module):
    """RMSNorm evaluated in the log domain (``use_log=True``, the default).

    Standard RMSNorm computes ``x * rsqrt(mean(x**2) + eps) * weight``.  The
    final design instead computes::

        sign(x) * exp( log|x| - 0.5 * ( logsumexp(2*log|x|) - log(N) ) ) * weight

    so that neither ``x**2`` nor its sum over the hidden dimension is ever
    materialised.

    Why (ANE-specific)
    ------------------
    The author's code never states the motive in a sentence.  What the
    repository history shows: the July 2025 snapshot guarded the *plain* path
    with ``clamp(x, -1000, 1000)`` and ``clamp(variance, eps, 3e2)`` (both now
    commented out below), i.e. the earlier answer to the same problem.  The
    ANE computes in float16 (max 65504); ``sum(x**2)`` over a 1024-wide vector
    overflows as soon as typical ``|x|`` exceeds about 8.  The unit tests in
    ``tests/test_rmsnorm.py`` demonstrate exactly this: the plain formula
    returns inf/NaN/0 in fp16 for large-magnitude inputs while the log-domain
    form stays within fp16 rounding of the float32 reference.

    Known numerical differences from the reference (kept on purpose, see
    README "Known numerical risks"):

    * ``eps`` is **not** applied in the log path (``variance_epsilon_log`` is
      computed but unused).  The only floor is ``clamp(|x|, min=1e-5)``.  For
      an all-zero vector the reference returns 0; this returns 0 as well
      (``sign(0) == 0``), but a vector whose entries are all below 1e-5 in
      magnitude is normalised as if every entry were +-1e-5.
    * ``logsumexp`` is written as ``max + logsumexp(x - max)`` by hand
      (``logsumexpCoreml``) so that the ``exp`` inside Core ML's
      ``reduce_log_sum_exp`` never sees a large argument in fp16.
    * The weight is initialised with ``torch.rand`` and filled by a
      non-strict ``load_state_dict``; a missing key would go unnoticed
      (``ModelLoader`` in this release verifies that every norm weight was
      loaded, see CHANGES.md).

    A side effect recorded by the author for one variant (notebook
    ``FourBP.ipynb``): "dont know why but causes wiredMemory to increase when
    use log" (on ``q_norm``).  The final code uses the log path everywhere.
    """

    def __init__(self, hidden_size, eps=1e-6, use_log=True):
        super().__init__()
        self.hidden_size_log = torch.tensor([math.log(hidden_size)])
        self.variance_epsilon_log = torch.tensor([math.log(eps)])  # unused, kept from the original
        self.weight = nn.Parameter(torch.rand(hidden_size))
        self.variance_epsilon = eps
        self.max_clip = 3e2  # only referenced by the commented-out clamp
        self.use_log = use_log

    def logsumexpCoreml(self, hidden_states):
        max_vals, _ = hidden_states.max(dim=-1, keepdim=True)
        stable_exp = hidden_states - max_vals
        stable_exp = torch.logsumexp(stable_exp, dim=-1, keepdim=True)
        res = max_vals + stable_exp
        return res

    def forward(self, hidden_states: torch.Tensor, **kwargs):
        if not self.use_log:
            # hidden_states = torch.clamp(hidden_states, min=-1000, max=1000)
            variance = (hidden_states * hidden_states).mean(-1, keepdim=True)
            # variance = torch.clamp(variance, min=self.variance_epsilon, max=self.max_clip)
            hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
            res = self.weight.view(1, 1, -1) * hidden_states
            return res
        else:
            signs = torch.sign(hidden_states)
            log = hidden_states.abs().clamp(min=1e-5)
            log = log.log()
            log_squared = 2 * log
            log_variance = self.logsumexpCoreml(log_squared)
            log_variance = log_variance - self.hidden_size_log
            log_rms = log - 0.5 * log_variance
            # log_rms = torch.clamp(log_rms, min=-11, max=11)
            hidden_states = signs * torch.exp(log_rms)
            weights = self.weight.view(1, 1, -1)
            hidden_states = weights * hidden_states
            return hidden_states


class NeAttention(nn.Module):
    """Shared attention tail; subclasses add projections and q/k norms.

    Two formulations are final, one per decoder family:

    ``inPrefill=False`` ("ext" / decode model) - **stack**
        Cached K/V are read from the Core ML *state* ``kvCache`` with a slice
        ``[:shapeDiff]`` and concatenated with the K/V of the new token(s).
        Grouped-query attention is expanded by ``torch.stack`` of
        ``num_key_value_groups`` copies followed by a reshape, then a single
        batched ``matmul -> + mask -> softmax -> matmul`` over all heads.
        The ``expand`` formulation is kept as a comment; it lowers to MIL
        ``tile``.  The author's phone measurements (``speedTest2.md`` lines
        57-66, 9 layers, context 4000, "original" row vs head-split rows)
        show the un-split graph had by far the smallest un-cached load figure
        (20k vs 75k-225k) and the largest number of simultaneously loadable
        instances (>=6 vs 2-3), although 4/8-head splits decoded faster
        (26.6-27.7 vs 39.28).  No sentence records the decision; this is the
        evidence it is consistent with.

    ``inPrefill=True`` (prefill model) - **per-head split**
        ``q``, ``k``, ``v`` are split into single heads (``split(1, dim=1)``)
        and every query head runs its own ``matmul -> softmax -> matmul``
        against K/V head ``idx // num_key_value_groups``.  Notes
        (``speedTestP.md`` lines 1-11, 1 layer, 2000-token prefill): "stack:
        81 ... split=1: 59", fused ``scaled_dot_product_attention`` variants
        88.  (Units not written down.)

    Both formulations are mathematically the same attention; the unit test
    ``tests/test_attention.py`` checks that numerically.

    K is cached *after* q/k-norm and RoPE, V is cached raw.  Because K already
    carries its rotary position, cache slots need not be in sequence order -
    the runtime relies on this (slot 0 holds the last prompt token).

    The mask is added as-is; the exported mask generator and the runtime use
    true ``-inf`` (not a large negative number).  A query row that is fully
    masked therefore yields NaN after softmax (see README).
    """

    def __init__(self, config, layer_idx: int, inPrefill=False):
        super().__init__()
        self.config = config
        self.inPrefill = inPrefill
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5

    def rest_of_attention(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        kvCache: torch.Tensor,
        attention_mask: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        shape2: torch.Tensor,
        shape3: torch.Tensor,
        shapeDiff: torch.Tensor,
    ):
        v = self.v_proj(hidden_states)  # (B, SeqLen, nKvHead * dHead)

        cos, sin = position_embeddings
        q = self.apply_rotary_pos_emb(q, cos, sin)
        q = q.transpose(1, 2)
        k = self.apply_rotary_pos_emb(k, cos, sin)
        v = v.reshape(1, shape2, self.config.num_key_value_heads, self.head_dim)
        # New K/V of this layer, returned to the caller and written to the
        # state by a *separate* cache-writer model: (2, 1, S, nKv, headDim)
        kv = torch.concat([k, v], dim=0).unsqueeze(1)

        if not self.inPrefill:
            # --- "stack" formulation (ext model) -----------------------------
            # Read-only access to the state: the first `shapeDiff` slots.
            key = kvCache[0:1, self.layer_idx:self.layer_idx + 1, :shapeDiff, :, :]
            key = torch.concat([key, k.unsqueeze(0)], dim=2)
            value = kvCache[1:2, self.layer_idx:self.layer_idx + 1, :shapeDiff, :, :]
            value = torch.concat([value, v.unsqueeze(0)], dim=2)
            key = key.squeeze(0).permute(0, 2, 3, 1)
            value = value.squeeze(0)
            keyss = [key for _ in range(self.num_key_value_groups)]
            key = torch.stack(keyss, dim=2)
            key = key.reshape(1, self.config.num_attention_heads, self.head_dim, shape3)
            # key = key.unsqueeze(2).expand(1, self.config.num_key_value_heads, self.num_key_value_groups, self.head_dim, shape3).reshape(1, self.config.num_attention_heads, self.head_dim, shape3)
            attn_weights = torch.matmul(q, key) * self.scaling
            attn_weights = attn_weights + attention_mask
            attn_weights = nn.functional.softmax(attn_weights, dim=-1)
            valuess = [value for _ in range(self.num_key_value_groups)]
            value = torch.stack(valuess, dim=3)
            value = value.reshape(1, shape3, self.config.num_attention_heads, self.head_dim)
            # value = value.unsqueeze(3).expand(1, shape3, self.config.num_key_value_heads, self.num_key_value_groups, self.head_dim).reshape(1, shape3, self.config.num_attention_heads, self.head_dim)
            value = value.transpose(1, 2)
            attn_output = torch.matmul(attn_weights, value)
        else:
            # --- per-head split formulation (prefill model) ------------------
            key: torch.Tensor = k.permute(0, 2, 3, 1)
            value: torch.Tensor = v.transpose(1, 2)
            qss = q.split(1, dim=1)
            kss = key.split(1, dim=1)
            vss = value.split(1, dim=1)
            ass = [torch.matmul(qss[idx], kss[idx // self.num_key_value_groups]) * self.scaling + attention_mask
                   for idx in range(self.config.num_attention_heads)]
            ass = [nn.functional.softmax(ass[idx], dim=-1)
                   for idx in range(self.config.num_attention_heads)]
            ass = [torch.matmul(ass[idx], vss[idx // self.num_key_value_groups])
                   for idx in range(self.config.num_attention_heads)]
            attn_output = torch.concat(ass, dim=1)

        attn_output = attn_output.transpose(1, 2).reshape(1, shape2, self.config.num_attention_heads * self.head_dim)
        attn_output = self.o_proj(attn_output)

        return attn_output, kv

    def apply_rotary_pos_emb(self, x, cos, sin):
        """Apply rotary position embedding to input tensor."""
        x1 = x[:, :, :, :self.head_dim // 2]
        x2 = x[:, :, :, self.head_dim // 2:]
        x_rot = torch.cat([-x2, x1], dim=-1)
        return x * cos + x_rot * sin


class NeMlp(nn.Module):
    """Gated MLP (SwiGLU for Qwen3) with ``nn.Linear`` projections."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


class NeDecoderLayer(nn.Module):
    """Pre-norm decoder layer; returns the layer's new K/V next to ``x``."""

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_idx = layer_idx

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor,
        kvCache: torch.Tensor,
        shape2: torch.Tensor,
        shape3: torch.Tensor,
        shapeDiff: torch.Tensor,
    ) -> torch.Tensor:
        r = x
        x = self.input_layernorm(x)
        x, kv = self.self_attn.forward(x, cos, sin, mask, kvCache, shape2, shape3, shapeDiff)
        x = r + x
        r = x
        x = self.post_attention_layernorm(x)
        x = self.mlp.forward(x)
        x = r + x

        return x, kv


class NeModel(nn.Module):
    """A chunk of consecutive decoder layers exported as one Core ML program.

    Inputs (names are the Core ML feature names)
    --------------------------------------------
    ``x``       hidden states.  Prefill model: ``(1, S, hidden)``.  Ext model:
                ``(1, 64, hidden)`` for the 64-token prefill, or
                ``(1, 1, hidden + shapeIndex)`` for single-token decode in
                context bucket ``shapeIndex``.
    ``mask``    additive attention mask ``(1, 1, newTokens, totalKeys)``.
                Its two trailing dimensions are how the graph learns the
                lengths: ``shape2 = mask.shape[2]`` new tokens, ``shape3 =
                mask.shape[3]`` keys, and ``shapeDiff = shape3 - shape2`` cache
                slots to read (ext model only).
    ``posIds``  position ids as floats.  Prefill: ``(S, 1)``.  Ext decode:
                ``(1, shapeIndex + 1)``, only column 0 is used.

    The "index game" (ext model only)
    ---------------------------------
    Single-token decode has the same ``x`` shape ``(1, 1, hidden)`` and the
    same ``posIds`` shape ``(1, 1)`` for every context bucket; only ``mask``
    differs.  Core ML enumerated shapes are stored per input and the i-th
    shapes of all inputs belong together, but coremltools drops duplicates
    inside one input's list, which would break the pairing (this is what the
    July 2025 readme's hand-patch of coremltools worked around, see
    ``coreml_patches.py``).  The final design instead pads ``x`` to
    ``hidden + shapeIndex`` channels and ``posIds`` to ``shapeIndex + 1``
    columns so that every enumerated shape is unique, and slices the padding
    off again as the first two graph operations below.
    """

    def __init__(self, config, outputMode, inPrefill=False):
        super().__init__()
        self.config = config
        self.inPrefill = inPrefill
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.outputMode = outputMode
        self.rot = NeRotaryEmbedding(config)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        posIds: torch.Tensor,
    ) -> torch.Tensor:
        # Add auxiliary slicing ops for ext mode like stride.ipynb
        if not self.inPrefill:
            posIds = posIds[:, 0:1]
            x = x[:, :, 0:self.config.hidden_size]
        posIds = posIds.squeeze(1)
        shape3 = mask.shape[3] if not self.inPrefill else None
        shape2 = mask.shape[2]
        shapeDiff = shape3 - shape2 if not self.inPrefill else None

        cos, sin = self.rot(posIds)
        cos = cos.transpose(1, 3)
        sin = sin.transpose(1, 3)

        kvs = []
        for layer in self.layers:
            x, kv = layer(x, cos, sin, mask, self.kvCache, shape2, shape3, shapeDiff)
            kvs.append(kv)
        kvs = torch.concat(kvs, dim=1)

        if self.outputMode == OutputMode.INTERMEDIATE:
            return x, kvs,

        # Common processing for LAST and INTEGRATED_HEAD modes.
        # The output is always read from slot 0 (the runtime swaps the last
        # real prompt token into slot 0).  Prefill returns the first 64 slots,
        # of which the shipped runtime uses only slot 0.
        if self.inPrefill:
            x = x[:, 0:PREFILL_OUTPUT_SLOTS, :]
        else:
            x = x[:, 0:1, :]
        x = self.norm(x)

        if self.outputMode == OutputMode.LAST:
            return x, kvs
        elif self.outputMode == OutputMode.INTEGRATED_HEAD:
            logitsTuple = self.head(x)
            return logitsTuple, kvs


class NeWordEmbedding(nn.Module):
    """Plain embedding lookup, exported as its own model (``emb``).

    The runtime loads it with ``.cpuOnly``; the converter itself does not pin
    a compute unit for it.
    """

    def __init__(self, config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)

    def forward(self, input_ids: torch.LongTensor) -> torch.Tensor:
        # (B, S) -> (B, S, D)
        inputs_embeds = self.embed_tokens(input_ids)
        return inputs_embeds


class NeHead(nn.Module):
    """LM head split into three linears over thirds of the vocabulary.

    Returns three logits tensors (``logits0``, ``logits1``, ``logits2`` in
    Core ML); the runtime concatenates them.  For Qwen3 (vocab 151,936) the
    pieces are 50,645 / 50,645 / 50,646 outputs.

    Why three: **reason not recorded**.  No comment or note explains the
    choice or compares 1/2/3/N pieces.  The only related evidence is the
    author's measured ANE limit of roughly 16,000-16,384 per tensor axis
    (class comment of ``Converter``), which a third of the vocabulary still
    exceeds, so the split is not derived from that limit.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        vocab_per_head = config.vocab_size // 3
        vocab_remainder = config.vocab_size % 3
        self.lm_head_1 = nn.Linear(config.hidden_size, vocab_per_head, bias=False)
        self.lm_head_2 = nn.Linear(config.hidden_size, vocab_per_head, bias=False)
        self.lm_head_3 = nn.Linear(config.hidden_size, vocab_per_head + vocab_remainder, bias=False)

    def forward(self, last_embed: torch.Tensor):
        logits_1 = self.lm_head_1(last_embed)
        logits_2 = self.lm_head_2(last_embed)
        logits_3 = self.lm_head_3(last_embed)
        return logits_1, logits_2, logits_3
