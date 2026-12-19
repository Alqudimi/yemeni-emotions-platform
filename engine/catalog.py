"""Static model catalog: the single source of truth for every deployable variant.

``data/catalog.json`` is generated from the upstream HuggingFace repository
(scripts/build_catalog.py) and mirrors: variants, taxonomies, quality metrics
and defaults. The engine and the ``apps.catalog`` models both consume it —
the JSON file never changes at runtime.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

CATALOG_PATH = Path(__file__).resolve().parent / "data" / "catalog.json"


@dataclass(frozen=True)
class LabelInfo:
    """One taxonomy entry: stable id, canonical English name, Arabic display name."""

    id: int
    name: str
    name_ar: str


@dataclass(frozen=True)
class Taxonomy:
    """Label taxonomy of a model family (v2: 13 emotions, v3: 6 emotions)."""

    family: str
    version: str
    num_labels: int
    multi_label: bool
    labels: tuple[LabelInfo, ...] = field(default_factory=tuple)

    @property
    def label_names(self) -> tuple[str, ...]:
        return tuple(lbl.name for lbl in self.labels)

    def label_ar(self, name: str) -> str:
        for lbl in self.labels:
            if lbl.name == name:
                return lbl.name_ar
        return name


@dataclass(frozen=True)
class Variant:
    """One selectable model variant offered by the platform."""

    id: str
    family: str
    kind: str  # single | ensemble | distilled
    display_name: str
    description: str
    supported: bool
    backbone: str | None
    hf_checkpoint_path: str | None
    hf_ensemble_config: str | None
    members: tuple[str, ...]
    params_millions: float | None
    quality: dict[str, Any]
    tokenizer_files: tuple[str, ...] = ()
    weights_file: str = "model.safetensors"
    metrics_file: str = "metrics.json"


class ModelCatalog:
    """Read-only accessor over the static catalog with lookup helpers."""

    def __init__(self, raw: dict[str, Any]) -> None:
        self._raw = raw
        self._variants: dict[str, Variant] = {}
        for item in raw["variants"]:
            variant = Variant(
                id=item["id"],
                family=item["family"],
                kind=item["kind"],
                display_name=item.get("display_name", item["id"]),
                description=item.get("description", ""),
                supported=bool(item.get("supported", True)),
                backbone=item.get("backbone"),
                hf_checkpoint_path=item.get("hf_checkpoint_path"),
                hf_ensemble_config=item.get("hf_ensemble_config"),
                members=tuple(item.get("members", [])),
                params_millions=item.get("params_millions"),
                quality=dict(item.get("quality", {})),
                tokenizer_files=tuple(item.get("tokenizer_files", [])),
                weights_file=item.get("weights_file", "model.safetensors"),
                metrics_file=item.get("metrics_file", "metrics.json"),
            )
            self._variants[variant.id] = variant
        self._taxonomies: dict[str, Taxonomy] = {}
        for family, tax in raw["families"].items():
            self._taxonomies[family] = Taxonomy(
                family=family,
                version=tax["version"],
                num_labels=tax["num_labels"],
                multi_label=tax["multi_label"],
                labels=tuple(
                    LabelInfo(id=lbl["id"], name=lbl["name"], name_ar=lbl["name_ar"])
                    for lbl in tax["labels"]
                ),
            )

    # ------------------------------------------------------------------ lookups
    @property
    def variants(self) -> list[Variant]:
        return list(self._variants.values())

    def get(self, variant_id: str) -> Variant | None:
        return self._variants.get(variant_id)

    def taxonomy(self, family: str) -> Taxonomy | None:
        return self._taxonomies.get(family)

    @property
    def taxonomies(self) -> dict[str, Taxonomy]:
        return dict(self._taxonomies)

    def default_variant(self, family: str) -> Variant | None:
        default_id = self._raw.get("defaults", {}).get(family)
        return self._variants.get(default_id) if default_id else None

    def find(self, *, family: str | None = None, kind: str | None = None) -> list[Variant]:
        """Filter variants by family and/or kind (e.g. family='v3', kind='distilled')."""
        return [
            v
            for v in self._variants.values()
            if (family is None or v.family == family) and (kind is None or v.kind == kind)
        ]

    def member_variants(self, ensemble_id: str) -> list[Variant]:
        """Resolve ensemble member ids (skip the TF-IDF baseline which is not served)."""
        variant = self.get(ensemble_id)
        if variant is None:
            return []
        members: list[Variant] = []
        for member_id in variant.members:
            member = self.get(member_id)
            if member is not None:
                members.append(member)
        return members


@lru_cache(maxsize=1)
def load_catalog() -> ModelCatalog:
    """Load and memoize the static catalog (immutable at runtime)."""
    raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    return ModelCatalog(raw)
