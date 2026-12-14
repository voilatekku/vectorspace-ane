#!/usr/bin/env python3
# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""List the Core ML compression metadata stored in a palettized safetensors file.

Script form of the inspection cells at the end of ``notebooks/w8a8New.ipynb``: it
prints, for every palettized weight, the weight shape, the look-up-table shape and the
compression type, and optionally checks that the stored (de-palettized) weight really
uses no more distinct values per group than the LUT allows.

    python scripts/inspect_checkpoint.py <dir>/model.safetensors
    python scripts/inspect_checkpoint.py <dir>/model.safetensors --prefix lm_head --verify
"""

from __future__ import annotations

import argparse

from safetensors import safe_open

LUT_SUFFIX = "._COREML_/weight/lut"
TYPE_SUFFIX = "._COREML_/weight/compression_type"


def describe(path, prefix="", verify=False):
    """Return one dict per palettized weight found in ``path``."""
    rows = []
    with safe_open(path, framework="pt") as f:
        keys = set(f.keys())
        for lut_key in sorted(k for k in keys if k.endswith(LUT_SUFFIX) and k.startswith(prefix)):
            module = lut_key[: -len(LUT_SUFFIX)]
            weight = f.get_tensor(module + ".weight")
            lut = f.get_tensor(lut_key)
            row = {
                "module": module,
                "weight_shape": tuple(weight.shape),
                "lut_shape": tuple(lut.shape),
                "compression_type": f.get_tensor(module + TYPE_SUFFIX).tolist() if module + TYPE_SUFFIX in keys else None,
            }
            if verify:
                # LUT layout for a 2-D weight palettized along axis 0: [groups, 1, 2**bits, 1]
                groups, entries = lut.shape[0], lut.shape[-2]
                group_size = weight.shape[0] // groups
                row["group_size"] = group_size
                row["max_distinct_values_per_group"] = max(
                    weight[g * group_size : (g + 1) * group_size].unique().numel() for g in range(groups)
                )
                row["lut_entries"] = entries
            rows.append(row)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("safetensors", help="path to model.safetensors")
    parser.add_argument("--prefix", default="", help="only modules whose name starts with this (e.g. lm_head)")
    parser.add_argument("--verify", action="store_true", help="count distinct weight values per LUT group (slow on large files)")
    args = parser.parse_args(argv)
    rows = describe(args.safetensors, args.prefix, args.verify)
    for row in rows:
        print("  ".join(f"{k}={v}" for k, v in row.items()))
    print(f"{len(rows)} palettized weights")


if __name__ == "__main__":
    main()
