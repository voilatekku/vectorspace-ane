#!/usr/bin/env python3
# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Install, inspect or remove the two library patches the palettization route needs.

The experiments patched two installed packages by overwriting one file in each:

* ``coremltools/optimize/torch/_utils/k_means.py``  (fast path for the
  importance-weighted k-means used by ``SKMPalettizer``)
* ``transformers/models/qwen3/modeling_qwen3.py``   (three-way LM head)

This script does the same thing as the original ``copy_kmeans.py`` /
``copy_qwen3.py`` helpers, with three additions: it keeps a ``.orig`` backup so the
change can be undone, it refuses to touch an unexpected package version unless
``--force`` is given, and it can report what is currently installed.

The files have to be replaced on disk (rather than monkey-patched at import time)
because coremltools runs k-means in ``spawn``-ed worker processes, which import
``coremltools.optimize.torch._utils.k_means`` afresh from site-packages.

Usage::

    python scripts/apply_patches.py status
    python scripts/apply_patches.py apply                       # k_means + three-way head
    python scripts/apply_patches.py apply --qwen3-variant per-head-qkv
    python scripts/apply_patches.py revert
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import shutil
import sys
from pathlib import Path

VENDOR = Path(__file__).resolve().parent.parent / "vendor"

# sha256 of the pristine upstream files (see ../THIRD_PARTY.md)
UPSTREAM_SHA256 = {
    "554c8368328434d01a050a38c314cfea3a5b1017b499c0270c4f5409dfba84a3": "coremltools 8.3.0 k_means.py",
    "69d13b8f2ea9fae48ce595c90b00df7a3df478a9a66fbcdf970f964a4e2bc462": "transformers 4.52.0-4.52.4 modeling_qwen3.py",
    "c12b4c4a34a06e887f3df399b1b09e9966c12d2a19769c258b7379066e585ea4": "transformers 4.53.1-4.53.3 modeling_qwen3.py",
}

QWEN3_VARIANTS = {
    "three-way-head": VENDOR / "transformers" / "modeling_qwen3.py",
    "per-head-qkv": VENDOR / "transformers" / "modeling_qwen3_ext.py",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _package_dir(name: str) -> Path:
    """Locate an installed package without importing it."""
    spec = importlib.util.find_spec(name)
    if spec is None or not spec.submodule_search_locations:
        sys.exit(f"error: package '{name}' is not installed in this environment")
    return Path(next(iter(spec.submodule_search_locations)))


def _targets(qwen3_variant: str):
    """(label, vendored source, installed target, package, accepted version prefixes)."""
    return [
        (
            "coremltools k_means.py",
            VENDOR / "coremltools" / "k_means.py",
            _package_dir("coremltools") / "optimize" / "torch" / "_utils" / "k_means.py",
            "coremltools",
            ("8.3",),
        ),
        (
            f"transformers modeling_qwen3.py [{qwen3_variant}]",
            QWEN3_VARIANTS[qwen3_variant],
            _package_dir("transformers") / "models" / "qwen3" / "modeling_qwen3.py",
            "transformers",
            # the vendored file derives from 4.52.x; the experiments ran it inside 4.53.2
            ("4.52.", "4.53."),
        ),
    ]


def _describe(path: Path) -> str:
    if not path.exists():
        return "missing"
    digest = _sha256(path)
    if digest in UPSTREAM_SHA256:
        return f"pristine upstream ({UPSTREAM_SHA256[digest]})"
    for vendored in [VENDOR / "coremltools" / "k_means.py", *QWEN3_VARIANTS.values()]:
        if digest == _sha256(vendored):
            return f"patched (identical to vendor/{vendored.relative_to(VENDOR)})"
    return f"unrecognised content (sha256 {digest[:16]}...)"


def cmd_status(args) -> int:
    for label, _src, dst, package, _ok in _targets(args.qwen3_variant):
        version = importlib.metadata.version(package)
        print(f"{label}\n  package version : {package} {version}\n  installed file  : {_describe(dst)}")
        backup = dst.with_name(dst.name + ".orig")
        if backup.exists():
            print(f"  backup          : {backup.name} -> {_describe(backup)}")
    return 0


def cmd_apply(args) -> int:
    for label, src, dst, package, accepted in _targets(args.qwen3_variant):
        version = importlib.metadata.version(package)
        if not version.startswith(accepted) and not args.force:
            sys.exit(
                f"error: {package} {version} is installed, but the vendored file was only used with "
                f"{' / '.join(a + 'x' for a in accepted)}. Re-run with --force to overwrite anyway."
            )
        dst.parent.mkdir(parents=True, exist_ok=True)
        backup = dst.with_name(dst.name + ".orig")
        if dst.exists() and not backup.exists():
            shutil.copy2(dst, backup)
        shutil.copy2(src, dst)
        print(f"Copied {label}: vendor/{src.relative_to(VENDOR)} -> <site-packages>/{package}/{dst.relative_to(_package_dir(package))}")
    return 0


def cmd_revert(args) -> int:
    for label, _src, dst, _package, _ok in _targets(args.qwen3_variant):
        backup = dst.with_name(dst.name + ".orig")
        if backup.exists():
            shutil.move(backup, dst)
            print(f"Restored {label} from {backup.name}")
        else:
            print(f"No backup for {label}; nothing done")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["status", "apply", "revert"])
    parser.add_argument(
        "--qwen3-variant",
        choices=sorted(QWEN3_VARIANTS),
        default="three-way-head",
        help="which vendored modeling_qwen3.py to install (default: three-way-head)",
    )
    parser.add_argument("--force", action="store_true", help="apply even if the package version is unexpected")
    args = parser.parse_args(argv)
    return {"status": cmd_status, "apply": cmd_apply, "revert": cmd_revert}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
