# coding=utf-8
# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# THIRD-PARTY NOTICE / MODIFIED: derived from
# ``transformers/models/qwen3/modeling_qwen3.py`` (Hugging Face transformers,
# Apache-2.0).  The original project overwrote that installed file with a
# modified copy (``VSQuant/copy_qwen3.py``).  This module expresses the same
# modification - a language-model head split into three ``nn.Linear`` pieces -
# as a subclass, so nothing in site-packages has to be replaced.  The lines
# taken from the modified upstream file are the head construction in
# ``__init__`` and the logits computation in ``forward``.
# Modifications Copyright 2025-2026 VoilaTech K.K..
"""``Qwen3ForCausalLMSplitHead``: Qwen3 with ``lm_head_1 / lm_head_2 / lm_head_3``.

Why it exists
-------------
The converter exports the LM head as three matrices (``NeHead``).  For
"Route B" compression (palettize in PyTorch, before conversion) each of the
three pieces needs its own ``nn.Linear`` so that coremltools' torch
palettizers give each its own look-up tables; the checkpoint saved from this
class then contains ``lm_head_{1,2,3}.weight`` (plus ``_COREML_`` metadata
buffers), which ``ModelLoader`` picks up in preference to ``lm_head.weight``.

The complete modified upstream files, as the author used them, are kept in
``../../../../quantization/vendor/`` together with unified diffs; this
subclass is the dependency-light equivalent for the head only (the per-head
Q/K/V projection variant, ``modeling_qwen3_ext.py``, is not reproduced here).

Behaviour notes
---------------
* ``forward`` computes ``cat([lm_head_1(h), lm_head_2(h), lm_head_3(h)], -1)``
  and never calls ``lm_head`` (as in the modified file).
* ``from_pretrained`` of an ordinary checkpoint leaves the three pieces
  randomly initialised (transformers reports them as newly initialised);
  call ``load_split_head_weights(model)`` afterwards, as the author's
  notebooks did with ``loadHeadsweight``.  This implementation **clones** the
  rows; the as-run SKM notebook assigned views of ``lm_head.weight`` (the PTQ
  notebook cloned).  See ``quantization/README.md`` for that defect.
"""
from __future__ import annotations

import torch
from torch import nn
from transformers import Qwen3ForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast

HEAD_NAMES = ("lm_head_1", "lm_head_2", "lm_head_3")


class Qwen3ForCausalLMSplitHead(Qwen3ForCausalLM):
    def __init__(self, config):
        super().__init__(config)
        vocab_per_head = config.vocab_size // 3
        vocab_remainder = config.vocab_size % 3
        self.lm_head_1 = nn.Linear(config.hidden_size, vocab_per_head, bias=False)
        self.lm_head_2 = nn.Linear(config.hidden_size, vocab_per_head, bias=False)
        self.lm_head_3 = nn.Linear(config.hidden_size, vocab_per_head + vocab_remainder, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, labels=None, use_cache=None, output_attentions=None,
                output_hidden_states=None, cache_position=None, logits_to_keep=0, **kwargs):
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep

        last_embed = hidden_states[:, slice_indices, :]
        logits_1 = self.lm_head_1(last_embed)
        logits_2 = self.lm_head_2(last_embed)
        logits_3 = self.lm_head_3(last_embed)
        logits = torch.cat([logits_1, logits_2, logits_3], dim=2)

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


def load_split_head_weights(model: Qwen3ForCausalLMSplitHead) -> Qwen3ForCausalLMSplitHead:
    """Copy the rows of ``lm_head.weight`` into the three pieces (cloned)."""
    original_weight = model.lm_head.weight
    vocab_per_head = model.config.vocab_size // 3
    with torch.no_grad():
        model.lm_head_1.weight.data = original_weight[:vocab_per_head].detach().clone()
        model.lm_head_2.weight.data = original_weight[vocab_per_head:2 * vocab_per_head].detach().clone()
        model.lm_head_3.weight.data = original_weight[2 * vocab_per_head:].detach().clone()
    return model
