# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Replacements for the "copy a file over site-packages" steps of the original
workflow: the split-head Qwen3 class and the k-means runtime patch."""
from __future__ import annotations

import os
import queue

import numpy as np
import pytest
import torch

from conftest import TINY


# --------------------------------------------------------------------------- split head
def test_split_head_model_equals_stock_and_feeds_the_converter(tmp_path, tiny_qwen3_dir, hf_reference):
    from anefactory.model_loader import ModelLoader
    from anefactory.vendor.qwen3_split_head import HEAD_NAMES, Qwen3ForCausalLMSplitHead, load_split_head_weights

    model = Qwen3ForCausalLMSplitHead.from_pretrained(tiny_qwen3_dir, torch_dtype=torch.float32).eval()
    load_split_head_weights(model)
    ids = torch.randint(3, TINY["vocab_size"], (1, 12), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        got = model(ids).logits
        want = hf_reference(ids).logits
    assert got.shape == want.shape
    assert torch.allclose(got, want, atol=1e-6)
    third = TINY["vocab_size"] // 3
    assert [getattr(model, n).weight.shape[0] for n in HEAD_NAMES] == [third, third, TINY["vocab_size"] - 2 * third]
    # clones, not views of lm_head.weight
    assert model.lm_head_1.weight.data_ptr() != model.lm_head.weight.data_ptr()

    # a checkpoint saved from it carries the pre-split keys, which ModelLoader prefers
    out = os.path.join(tmp_path, "split_head_ckpt")
    with torch.no_grad():
        model.lm_head_2.weight.mul_(1.5)          # make the pieces distinguishable from lm_head
    model.save_pretrained(out, safe_serialization=True)
    loader = ModelLoader("qwen3", out, ptq=False)
    w1, w2, w3 = loader._head_weights(model.config)
    assert torch.equal(w1, model.lm_head_1.weight) and torch.equal(w3, model.lm_head_3.weight)
    assert torch.equal(w2, model.lm_head_2.weight)
    assert not torch.equal(w2, model.lm_head.weight[third:2 * third])


# --------------------------------------------------------------------------- k-means patch
def _km():
    from coremltools.optimize.torch._utils import k_means

    return k_means


def _block(seed=0, n=4096):
    g = torch.Generator().manual_seed(seed)
    weight = torch.randn(n, generator=g) * 0.05
    importance = torch.rand(n, generator=g) ** 4 + 1e-6
    return weight, importance


def _reconstruction_error(weight, importance, centroids, clusters):
    rec = centroids[clusters].to(torch.float64)
    return float((importance.to(torch.float64) * (rec - weight.to(torch.float64)) ** 2).sum())


def test_kmeans_patch_is_version_checked_and_restored():
    from anefactory.vendor import kmeans_weighted_fast_path as P

    km = _km()
    import coremltools as ct

    if ct.__version__ not in P.VERIFIED_COREMLTOOLS_VERSIONS:
        pytest.skip(f"coremltools {ct.__version__} not verified for the k-means patch")
    assert P.upstream_source_sha256() == P.UPSTREAM_SOURCE_SHA256
    original = km.KMeans.__dict__["_cluster_weights_1d"]
    original_prepare = km.ParallelKMeans.__dict__["_prepare_worker_processes"]
    with P.weighted_fast_kmeans():
        assert km.KMeans.__dict__["_cluster_weights_1d"] is not original
        with pytest.raises(RuntimeError):            # refuses to patch an already-patched build
            with P.weighted_fast_kmeans():
                pass
    assert km.KMeans.__dict__["_cluster_weights_1d"] is original
    assert km.ParallelKMeans.__dict__["_prepare_worker_processes"] is original_prepare


def test_kmeans_patch_behaviour():
    from anefactory.vendor import kmeans_weighted_fast_path as P

    km = _km()
    weight, importance = _block()
    fast = km.KMeansConfig(n_bits=4, enable_fast_kmeans_mode=True, rounding_precision=4)
    slow = km.KMeansConfig(n_bits=4, enable_fast_kmeans_mode=False)

    stock_c, stock_k = km.KMeans._cluster_weights_1d(weight, importance, fast)
    with P.weighted_fast_kmeans():
        fast_c, fast_k = km.KMeans._cluster_weights_1d(weight, importance, fast)
        off_c, off_k = km.KMeans._cluster_weights_1d(weight, importance, slow)
        plain_c, plain_k = km.KMeans._cluster_weights_1d(weight, None, fast)
    stock_plain_c, stock_plain_k = km.KMeans._cluster_weights_1d(weight, None, fast)

    # with the fast mode off, and without importance, the patch changes nothing
    assert torch.equal(off_c, stock_c) and torch.equal(off_k, stock_k)
    assert torch.equal(plain_c, stock_plain_c) and torch.equal(plain_k, stock_plain_k)
    # the weighted fast path: same number of clusters, valid assignment, nearly
    # the same importance-weighted reconstruction error as exact weighted k-means
    assert fast_c.numel() == 16 and fast_k.shape == stock_k.shape and int(fast_k.max()) < 16
    e_stock = _reconstruction_error(weight, importance, stock_c, stock_k)
    e_fast = _reconstruction_error(weight, importance, fast_c, fast_k)
    assert e_fast <= e_stock * 1.05
    # it clusters rounded values, so centroids are close to, not identical with, upstream's
    assert float((fast_c.sort().values - stock_c.sort().values).abs().max()) < 1e-3


def _run_worker(km, prepare, weight, importance):
    config = km.KMeansConfig(n_bits=4, axis=0, block_size=weight.shape[0], cluster_dim=1,
                             importance=importance, enable_fast_kmeans_mode=True, rounding_precision=2)
    work_q, results_q, processes = prepare(1)
    work_q.put(("layer", "weight", weight, config))
    for p in processes:
        p.start()
    for p in processes:
        p.join(timeout=120)
    return results_q.get(timeout=10)


@pytest.mark.slow
def test_kmeans_patch_reaches_spawned_workers():
    """coremltools spawns k-means workers that re-import coremltools; the patch
    must be re-applied inside them.  ``rounding_precision=2`` makes the fast
    path visibly different from the exact one."""
    from anefactory.vendor import kmeans_weighted_fast_path as P

    km = _km()
    g = torch.Generator().manual_seed(1)
    weight = torch.randn(64, 32, generator=g) * 0.05
    importance = torch.rand(64, 32, generator=g) + 0.1

    stock = _run_worker(km, km.ParallelKMeans._prepare_worker_processes, weight, importance)
    with P.weighted_fast_kmeans():
        patched = _run_worker(km, km.ParallelKMeans._prepare_worker_processes, weight, importance)

    def new_weight(result):
        tensors = [v for v in result if isinstance(v, torch.Tensor) and v.shape == weight.shape]
        assert tensors, f"unexpected worker result layout: {[type(v) for v in result]}"
        return tensors[0]

    w_stock, w_patched = new_weight(stock), new_weight(patched)
    assert len(torch.unique(w_stock)) <= 16 and len(torch.unique(w_patched)) <= 16
    assert not torch.equal(w_stock, w_patched), "spawned worker did not use the patched clustering"
