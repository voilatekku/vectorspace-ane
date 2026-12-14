# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
#  Copyright (c) 2024, Apple Inc. All rights reserved.
#
#  Use of this source code is governed by a BSD-3-clause license that can be
#  found in the LICENSE.txt file or at https://opensource.org/licenses/BSD-3-Clause
#
# THIRD-PARTY NOTICE / MODIFIED: ``_cluster_weights_1d`` below is
# ``KMeans._cluster_weights_1d`` from coremltools 8.3.0,
# ``coremltools/optimize/torch/_utils/k_means.py`` (BSD-3-Clause), with the
# modification the original project made by overwriting that installed file
# (``VSQuant/copy_kmeans.py``): a "fast" path for the importance-weighted
# branch.  The three debug ``print`` calls of the as-run copy are omitted.
# ``_prepare_worker_processes`` below follows
# ``ParallelKMeans._prepare_worker_processes`` of the same upstream file, with
# the worker target replaced.  The remaining runtime-patch machinery is
# Copyright 2025-2026 VoilaTech K.K., Apache-2.0.
"""Runtime patch: fast path for sensitivity-weighted 1-D k-means.

What upstream does
------------------
With ``enable_fast_kmeans_mode`` coremltools rounds a block of weights to
fp16 / ``rounding_precision`` decimals, clusters only the *unique* values
(weighted by their counts) and expands the result - but only when there are
no importance weights.  Sensitive k-means (``SKMPalettizer``) always passes
importance weights, so it always took the slow branch: exact weighted 1-D
k-means over every element of the block.

What the modification does
--------------------------
The same rounding / ``np.unique`` reduction for the weighted branch; the
importance of each unique value is the sum of the importances of the
elements that round to it.  Why the author needed it: reason not recorded in
a sentence; it is the weighted twin of upstream's own fast path, i.e. a
speed-up of SKM palettization (no timing is recorded and none was measured
for this release).  It changes results slightly, because values are rounded
before clustering.

Use
---
::

    from anefactory.vendor.kmeans_weighted_fast_path import weighted_fast_kmeans
    with weighted_fast_kmeans():
        palettizer.compress(...)      # coremltools.optimize.torch SKMPalettizer

The context manager is version-checked (coremltools 8.3.0 and an unchanged
upstream function, verified by a hash of its source) and restores the
original on exit.  coremltools runs k-means in *spawned* worker processes
which re-import coremltools and would lose an in-memory patch, so the context
manager also routes ``ParallelKMeans`` workers through ``_patched_worker``,
which re-applies the patch inside each worker.

The complete modified upstream file and a unified diff are kept in
``quantization/vendor/coremltools/`` and ``quantization/patches/``.
"""
from __future__ import annotations

import contextlib
import hashlib
import inspect

VERIFIED_COREMLTOOLS_VERSIONS = ("8.3.0",)
#: sha256 of ``inspect.getsource(KMeans._cluster_weights_1d)`` in coremltools 8.3.0
UPSTREAM_SOURCE_SHA256 = "570c4da9fcbbcf4dad243e53ce6e0d0698cf84e6e71ea3dfbd6012bef801b2cf"


def _cluster_weights_1d(cls, block_weight, block_importance, config):
    """
    Cluster weights such that each centroid is a 1d scalar, i.e., cluster_dim == 1.
    """
    import numpy as _np
    import torch as _torch
    from coremltools._deps import _kmeans1d

    num_clusters = 2**config.n_bits

    block_weight_flatten = block_weight.flatten().numpy()
    if block_importance is not None:
        block_importance_flatten = block_importance.flatten().numpy()

        # Add fast k-means mode support similar to the elif block
        if config.enable_fast_kmeans_mode and (
            _np.max(block_weight_flatten) <= _np.finfo(_np.float16).max
            and _np.min(block_weight_flatten) >= _np.finfo(_np.float16).min
        ):
            # Cast fp32 -> fp16
            if block_weight_flatten.dtype != _np.float16:
                block_weight_flatten = block_weight_flatten.astype(_np.float16)

            # Rounding
            scale = 10**config.rounding_precision
            block_weight_flatten = (
                _np.round(block_weight_flatten.astype(_np.float32) * scale) / scale
            )

            # To speed up parallel kmeans, use numpy.unique instead of
            # torch.unique in multiprocessing setting.
            values, indices, counts = _np.unique(
                block_weight_flatten,
                return_inverse=True,
                return_counts=True,
            )

            # Aggregate importance weights for unique values
            importance_aggregated = _np.zeros(len(values))
            for i, count in enumerate(counts):
                importance_aggregated[i] = _np.sum(block_importance_flatten[indices == i])

            num_clusters = min(len(values), num_clusters)
            kmeans_results = _kmeans1d.cluster(values, num_clusters, weights=importance_aggregated)
            # Expand clusters according to np.unique indices
            # XXX: kmeans_results is a namedtuple, which is why we use this constructor
            kmeans_results = type(kmeans_results)(
                clusters=_np.array(kmeans_results.clusters)[indices].tolist(),
                centroids=kmeans_results.centroids,
            )
        else:
            kmeans_results = _kmeans1d.cluster(
                block_weight_flatten,
                num_clusters,
                weights=block_importance_flatten,
            )
    elif (block_weight_flatten.dtype == _np.float16) or (
        config.enable_fast_kmeans_mode
        and _np.max(block_weight_flatten) <= _np.finfo(_np.float16).max
        and _np.min(block_weight_flatten) >= _np.finfo(_np.float16).min
    ):
        # With fp16 values we often have a reduced amount of unique values
        # and performing weighted kmeans becomes much faster

        # Add rounding before computing unique values to further reduce clustered weight size
        if config.enable_fast_kmeans_mode:
            # Cast fp32 -> fp16
            if block_weight_flatten.dtype != _np.float16:
                block_weight_flatten = block_weight_flatten.astype(_np.float16)

            # Rounding
            scale = 10**config.rounding_precision
            block_weight_flatten = (
                _np.round(block_weight_flatten.astype(_np.float32) * scale) / scale
            )

        # To speed up parallel kmeans, use numpy.unique instead of
        # torch.unique in multiprocessing setting.
        values, indices, counts = _np.unique(
            block_weight_flatten,
            return_inverse=True,
            return_counts=True,
        )
        num_clusters = min(len(values), num_clusters)
        kmeans_results = _kmeans1d.cluster(values, num_clusters, weights=counts)
        # Expand clusters according to np.unique indices
        # XXX: kmeans_results is a namedtuple, which is why we use this constructor
        kmeans_results = type(kmeans_results)(
            clusters=_np.array(kmeans_results.clusters)[indices].tolist(),
            centroids=kmeans_results.centroids,
        )
    else:
        kmeans_results = _kmeans1d.cluster(block_weight_flatten, num_clusters)

    # First create numpy array from list and then tensor from numpy array.
    # This is much faster than creating tensor from list.
    centroids = _torch.from_numpy(_np.array(kmeans_results.centroids))
    clusters = _torch.from_numpy(_np.array(kmeans_results.clusters))
    return centroids, clusters


# --------------------------------------------------------------------------- patch machinery
def _k_means_module():
    from coremltools.optimize.torch._utils import k_means

    return k_means


def upstream_source_sha256() -> str:
    km = _k_means_module()
    return hashlib.sha256(inspect.getsource(km.KMeans._cluster_weights_1d).encode()).hexdigest()


def _check(force: bool):
    import coremltools as ct

    if force:
        return
    if ct.__version__ not in VERIFIED_COREMLTOOLS_VERSIONS:
        raise RuntimeError(
            f"weighted_fast_kmeans was verified against coremltools {VERIFIED_COREMLTOOLS_VERSIONS}, "
            f"found {ct.__version__}; pass force=True to patch anyway")
    if upstream_source_sha256() != UPSTREAM_SOURCE_SHA256:
        raise RuntimeError("KMeans._cluster_weights_1d differs from the coremltools 8.3.0 source this patch "
                           "was derived from (already patched, or a different build)")


def _install(km):
    """Replace the method on ``KMeans`` (inherited by Parallel/SequentialKMeans)."""
    km.KMeans._cluster_weights_1d = classmethod(_cluster_weights_1d)


def _patched_worker(parallel: bool, rank, work_q, results_q):
    """Entry point of a spawned k-means worker: patch, then run upstream's loop."""
    km = _k_means_module()
    _install(km)
    cls = km.ParallelKMeans if parallel else km.SequentialKMeans
    return cls._cluster_weights_worker(rank, work_q, results_q)


def _prepare_worker_processes(cls, num_workers):
    """``ParallelKMeans._prepare_worker_processes`` with a patched worker target."""
    import torch.multiprocessing as _mp

    ctx = _mp.get_context("spawn")
    manager = ctx.Manager()
    work_q = manager.Queue()
    results_q = manager.Queue()

    worker_processes = [
        ctx.Process(
            target=_patched_worker,
            args=(True, rank, work_q, results_q),
            name=f"Process-{rank}",
            daemon=True,
        )
        for rank in range(num_workers)
    ]
    return work_q, results_q, worker_processes


@contextlib.contextmanager
def weighted_fast_kmeans(force: bool = False):
    """Apply the modification in memory for the duration of the block."""
    km = _k_means_module()
    _check(force)
    original_1d = km.KMeans.__dict__["_cluster_weights_1d"]
    original_prepare = km.ParallelKMeans.__dict__["_prepare_worker_processes"]
    _install(km)
    km.ParallelKMeans._prepare_worker_processes = classmethod(_prepare_worker_processes)
    try:
        yield
    finally:
        km.KMeans._cluster_weights_1d = original_1d
        km.ParallelKMeans._prepare_worker_processes = original_prepare
