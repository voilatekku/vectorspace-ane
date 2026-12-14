# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""NeRmsNorm (log-domain RMSNorm) against a float64 reference.

Three levels:

1. float32 PyTorch: the log-domain form equals the textbook formula.
2. half-precision PyTorch (IEEE fp16 arithmetic on the CPU): the log-domain
   form stays accurate for large-magnitude inputs, for which the textbook
   formula overflows.
3. Core ML, fp16 compute precision (slow): the same two statements for the
   converted graphs, on the CPU and with the Neural Engine requested.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from anefactory.ne_models import NeRmsNorm

from conftest import needs_coreml_state, record

HIDDEN = 1024  # hidden size of Qwen3-0.6B, the model the author converted
FP16_MAX = 65504.0


def reference_rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float = 0.0) -> np.ndarray:
    """Textbook RMSNorm in float64."""
    x = x.astype(np.float64)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * weight.astype(np.float64)


def make_norm(use_log: bool, seed: int = 0, hidden: int = HIDDEN) -> NeRmsNorm:
    torch.manual_seed(seed)
    norm = NeRmsNorm(hidden, eps=1e-6, use_log=use_log).eval()
    with torch.no_grad():
        norm.weight.copy_(torch.rand(hidden) + 0.5)
    return norm


def inputs(scale: float, seed: int = 0, seq: int = 4, hidden: int = HIDDEN) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, seq, hidden, generator=g) * scale


SCALES = [1e-3, 1.0, 30.0, 300.0, 3000.0, 10000.0]   # 10000 * 4.5 sigma is still below the fp16 maximum


@pytest.mark.parametrize("scale", SCALES)
def test_log_domain_equals_reference_float32(scale):
    norm = make_norm(use_log=True)
    x = inputs(scale)
    with torch.no_grad():
        got = norm(x).numpy()
    want = reference_rmsnorm(x.numpy(), norm.weight.detach().numpy())
    err = np.abs(got - want).max()
    if scale >= 1.0:
        assert err < 2e-4 * np.abs(want).max()
    else:
        # |x| < 1e-5 is clamped to 1e-5 (no eps in the log path): at scale 1e-3
        # roughly 1 % of the entries are affected and come out too large, by
        # at most 1e-5 / rms * weight.  Pinned as a bound, not "fixed".
        rms = np.sqrt((x.numpy().astype(np.float64) ** 2).mean(-1)).min()
        assert err <= 1e-5 / rms * norm.weight.max().item() * 1.01
        assert err > 1e-3


@pytest.mark.parametrize("scale", [1e-3, 1.0, 30.0, 300.0])
def test_plain_path_equals_reference_float32(scale):
    """``use_log=False`` is the ordinary formula (with eps); kept for comparison."""
    norm = make_norm(use_log=False)
    x = inputs(scale)
    with torch.no_grad():
        got = norm(x).numpy()
    want = reference_rmsnorm(x.numpy(), norm.weight.detach().numpy(), eps=1e-6)
    assert np.abs(got - want).max() < 2e-4 * np.abs(want).max()


def test_scale_invariance_and_sign():
    norm = make_norm(use_log=True)
    x = inputs(1.0)
    with torch.no_grad():
        a, b, c = norm(x), norm(x * 1000.0), norm(-x)
    assert torch.allclose(a, b, rtol=1e-4, atol=1e-5)
    assert torch.allclose(a, -c, rtol=1e-6, atol=0)


def test_zero_vector_and_tiny_entries_pin_the_clamp():
    """Characterisation of ``clamp(|x|, min=1e-5)`` with no eps (kept as is)."""
    norm = make_norm(use_log=True)
    with torch.no_grad():
        zero = norm(torch.zeros(1, 1, HIDDEN))
        assert torch.equal(zero, torch.zeros_like(zero))          # sign(0) == 0
        # entries below the clamp are treated as +-1e-5: a vector of 1e-7 is
        # normalised like a vector of 1e-5, i.e. to +-weight
        tiny = norm(torch.full((1, 1, HIDDEN), 1e-7))
        assert torch.allclose(tiny, norm.weight.view(1, 1, -1), rtol=1e-4)
        # one large entry among sub-clamp entries: the small ones are inflated
        x = torch.full((1, 1, HIDDEN), 1e-7)
        x[0, 0, 0] = 1.0
        got = norm(x)[0, 0, 1] / norm.weight[1]
        want = reference_rmsnorm(x.numpy(), np.ones(HIDDEN))[0, 0, 1]
        assert got.item() == pytest.approx(want * 100, rel=1e-3)    # 1e-5 / 1e-7


# --------------------------------------------------------------------------- fp16 arithmetic (PyTorch half)
@pytest.mark.parametrize("scale", SCALES)
def test_log_domain_half_precision(scale):
    """All intermediates are fp16; inputs up to a third of the fp16 maximum."""
    norm = make_norm(use_log=True)
    x = inputs(scale).half()
    assert torch.isfinite(x).all() and x.abs().max() < FP16_MAX
    half = make_norm(use_log=True).half()
    half.hidden_size_log = half.hidden_size_log.half()
    with torch.no_grad():
        got = half(x).float().numpy()
    want = reference_rmsnorm(x.float().numpy(), norm.weight.detach().numpy())
    assert np.isfinite(got).all()
    rel = np.abs(got - want).max() / np.abs(want).max()
    record(test="rmsnorm_fp16_torch_half", form="log-domain", input_scale=scale, max_rel_err=round(float(rel), 5))
    assert rel < 0.02


@pytest.mark.parametrize("scale", [300.0, 3000.0, 10000.0])
def test_plain_formula_overflows_in_half_precision(scale):
    """Why the log domain: ``x*x`` exceeds 65504 once |x| > 256, and the plain
    formula then yields 0 (x * rsqrt(inf)) or NaN instead of the normalised value."""
    half = make_norm(use_log=False).half()
    x = inputs(scale).half()
    with torch.no_grad():
        got = half(x).float().numpy()
    want = reference_rmsnorm(x.float().numpy(), half.weight.detach().float().numpy())
    broken = ~np.isfinite(got) | (np.abs(got - want) > 0.5 * np.abs(want) + 1e-3)
    record(test="rmsnorm_fp16_torch_half", form="plain", input_scale=scale,
           fraction_of_outputs_wrong=round(float(broken.mean()), 4))
    assert broken.mean() > 0.9


# --------------------------------------------------------------------------- Core ML fp16
def _to_coreml(norm, units):
    import coremltools as ct

    example = torch.randn(1, 4, HIDDEN)
    traced = torch.jit.trace(norm, example)
    return ct.convert(
        traced,
        inputs=[ct.TensorType(name="x", shape=(1, 4, HIDDEN))],
        outputs=[ct.TensorType(name="y")],
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
        compute_units=getattr(ct.ComputeUnit, units),
    )


@pytest.fixture(scope="module")
def coreml_norms():
    cache = {}

    def get(use_log, units):
        key = (use_log, units)
        if key not in cache:
            cache[key] = _to_coreml(make_norm(use_log), units)
        return cache[key]

    return get


@pytest.mark.slow
@needs_coreml_state
@pytest.mark.parametrize("units", ["CPU_ONLY", pytest.param("CPU_AND_NE", marks=pytest.mark.ane)])
@pytest.mark.parametrize("scale", SCALES)
def test_log_domain_coreml_fp16(scale, units, coreml_norms):
    norm = make_norm(use_log=True)
    x = inputs(scale).half().float()          # exactly representable in fp16
    got = coreml_norms(True, units).predict({"x": x.numpy()})["y"].astype(np.float32)
    want = reference_rmsnorm(x.numpy(), norm.weight.detach().numpy())
    assert np.isfinite(got).all()
    rel = np.abs(got - want).max() / np.abs(want).max()
    record(test="rmsnorm_fp16_coreml", form="log-domain", units=units, input_scale=scale,
           max_rel_err=round(float(rel), 5))
    assert rel < 0.02


@pytest.mark.slow
@needs_coreml_state
@pytest.mark.parametrize("units", ["CPU_ONLY", pytest.param("CPU_AND_NE", marks=pytest.mark.ane)])
def test_plain_formula_coreml_fp16_fails_on_large_inputs(units, coreml_norms):
    """The converted *plain* graph is fine at scale 1 and wrong at scale 3000.

    Recorded for information; asserted only in the direction that matters for
    the design (the plain graph must not be *better* than the log graph at
    large magnitude)."""
    norm = make_norm(use_log=False)
    model = coreml_norms(False, units)
    rows = {}
    for scale in (1.0, 3000.0):
        x = inputs(scale).half().float()
        got = model.predict({"x": x.numpy()})["y"].astype(np.float32)
        want = reference_rmsnorm(x.numpy(), norm.weight.detach().numpy(), eps=1e-6)
        broken = ~np.isfinite(got) | (np.abs(got - want) > 0.5 * np.abs(want) + 1e-3)
        rows[scale] = float(broken.mean())
        record(test="rmsnorm_fp16_coreml", form="plain", units=units, input_scale=scale,
               fraction_of_outputs_wrong=round(rows[scale], 4))
    assert rows[1.0] == 0.0
    assert rows[3000.0] > 0.9
