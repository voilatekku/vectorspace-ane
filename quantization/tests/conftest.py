# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path

# make scripts/ importable as plain modules (palettize_skm, palettize_ptq, ...)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: takes about a minute (full-size vocabulary)")
