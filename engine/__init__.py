"""Engine package: the ML inference layer.

Sub-packages:
- catalog: static catalog of upstream model variants (source of truth for seeding).
- download: fetch checkpoints/backbones from HuggingFace into the local model store.
- compat: legacy .bin backbone -> safetensors conversion (torch>=2.6 weights_only).
- registry: in-memory LRU cache of loaded predictors.
- resolution: translate a user request (family/kind/model slug) into a runnable engine.

The engine is the ONLY place that knows about torch/transformers. Django apps
interact with it through :mod:`engine.api` — a small, typed surface.
"""

from __future__ import annotations

from .api import EngineResult, ModelEngine, engine_result_to_response, get_engine  # noqa: F401
