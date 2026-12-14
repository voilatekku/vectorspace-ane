# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""The hand-over contract between quantization/ and converter/.

The palettizers store ``<module>._COREML_/weight/lut`` and
``<module>._COREML_/weight/compression_type`` in the safetensors file. The converter's
loader registers them again as buffers on its own re-implemented modules (plus
``_COREML_/metadata_version`` on the model), and ``coremltools.convert`` then emits a
palettized constant (``constexpr_lut_to_dense``) instead of a dense one. This test
exercises that contract on a single ``nn.Linear``; it does not use the converter.
"""

import collections

import pytest

torch = pytest.importorskip("torch")
ct = pytest.importorskip("coremltools")

from coremltools.optimize.torch.palettization import (  # noqa: E402
    ModulePostTrainingPalettizerConfig,
    PostTrainingPalettizer,
    PostTrainingPalettizerConfig,
)
from safetensors.torch import load_file, save_file  # noqa: E402


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(64, 64, bias=False)

    def forward(self, x):
        return self.proj(x)


def mil_ops(model):
    x = torch.randn(1, 4, 64)
    mlmodel = ct.convert(
        torch.jit.trace(model, x),
        inputs=[ct.TensorType(name="x", shape=x.shape)],
        minimum_deployment_target=ct.target.iOS18,
        convert_to="mlprogram",
        skip_model_load=True,
    )
    return collections.Counter(op.op_type for op in mlmodel._mil_program.functions["main"].operations)


def test_reattached_lut_buffers_convert_to_palettized_constants(tmp_path):
    torch.manual_seed(0)
    config = PostTrainingPalettizerConfig(
        global_config=ModulePostTrainingPalettizerConfig(n_bits=4, granularity="per_grouped_channel", group_size=32)
    )
    palettized = PostTrainingPalettizer(Tiny().eval(), config).compress()
    path = str(tmp_path / "tiny.safetensors")
    save_file({k: v.contiguous() for k, v in palettized.state_dict().items()}, path)

    stored = load_file(path)
    assert tuple(stored["proj._COREML_/weight/lut"].shape) == (2, 1, 16, 1)
    assert stored["proj._COREML_/weight/compression_type"].tolist() == [2]  # 2 = palettization

    # loader side: a fresh module, weights from the file, metadata registered as buffers
    fresh = Tiny().eval()
    fresh.proj.weight.data = stored["proj.weight"]
    fresh.proj.register_buffer("_COREML_/weight/compression_type", stored["proj._COREML_/weight/compression_type"])
    fresh.proj.register_buffer("_COREML_/weight/lut", stored["proj._COREML_/weight/lut"])
    fresh.register_buffer("_COREML_/metadata_version", torch.tensor(1))
    assert mil_ops(fresh)["constexpr_lut_to_dense"] == 1

    # the same weights without the metadata are converted as an ordinary dense constant
    plain = Tiny().eval()
    plain.proj.weight.data = stored["proj.weight"]
    assert "constexpr_lut_to_dense" not in mil_ops(plain)
