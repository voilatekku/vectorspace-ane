# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""anefactory - convert decoder-only transformer LLMs to a multi-bucket,
prefill/decode-split Core ML artifact set for the Apple Neural Engine.

Public entry points::

    from anefactory import Converter            # conversion
    from anefactory.inference import CoreMLBackend, TorchBackend, TokenStream
    python -m anefactory.convert --help         # command line

Heavy dependencies (torch, coremltools, transformers) are imported lazily so
that ``import anefactory`` stays cheap.
"""

__version__ = "0.1.0"

__all__ = ["Converter", "ModelLoader", "ShapeLoader", "OutputMode", "__version__"]


def __getattr__(name):
    if name == "Converter":
        from .converter import Converter

        return Converter
    if name in ("ModelLoader", "ShapeLoader"):
        from . import model_loader

        return getattr(model_loader, name)
    if name == "OutputMode":
        from .ne_models import OutputMode

        return OutputMode
    raise AttributeError(f"module 'anefactory' has no attribute {name!r}")
