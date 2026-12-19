"""Seed/sync the DB catalog from the engine's static catalog.json.

Idempotent: families/labels/variants are upserted by natural keys. Existing
rows keep their PKs so prediction history stays intact across re-seeds.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from django.core.management.base import BaseCommand
from django.db import transaction

from apps.catalog.models import Label, ModelFamily, ModelVariant
from engine.catalog import CATALOG_PATH

logger = logging.getLogger("yemeni.engine")


class Command(BaseCommand):
    help = "مزامنة كتالوج النماذج من engine/data/catalog.json إلى قاعدة البيانات (idempotent)"

    def add_arguments(self, parser) -> None:
        parser.add_argument("--revision", default="seed-1", help="وسم مراجعة الكتالوج")

    @transaction.atomic
    def handle(self, *args, **options) -> None:
        revision = options["revision"]
        raw = json.loads(Path(CATALOG_PATH).read_text(encoding="utf-8"))

        families_created = variants_created = 0

        for family_name, tax in raw["families"].items():
            family, created = ModelFamily.objects.update_or_create(
                name=family_name,
                defaults={
                    "version": tax["version"],
                    "num_labels": tax["num_labels"],
                    "multi_label": tax["multi_label"],
                },
            )
            families_created += int(created)
            for lbl in tax["labels"]:
                Label.objects.update_or_create(
                    family=family,
                    index=lbl["id"],
                    defaults={"name": lbl["name"], "name_ar": lbl["name_ar"]},
                )

        for item in raw["variants"]:
            family = ModelFamily.objects.get(name=item["family"])
            quality = item.get("quality", {})
            _, created = ModelVariant.objects.update_or_create(
                slug=item["id"],
                defaults={
                    "family": family,
                    "kind": item["kind"],
                    "display_name": item.get("display_name", item["id"]),
                    "description": item.get("description", ""),
                    "backbone": item.get("backbone") or "",
                    "members": item.get("members", []),
                    "params_millions": item.get("params_millions"),
                    "is_transformer": bool(item.get("is_transformer", True)),
                    "supported": bool(item.get("supported", True)),
                    "test_accuracy": quality.get("test_accuracy"),
                    "test_macro_f1": quality.get("test_macro_f1"),
                    "test_weighted_f1": quality.get("test_weighted_f1"),
                    "test_ece": quality.get("test_ece"),
                    "test_top2_accuracy": quality.get("test_top2_accuracy"),
                    "winner_strategy": quality.get("winner_strategy") or "",
                    "hf_checkpoint_path": item.get("hf_checkpoint_path") or "",
                    "hf_ensemble_config": item.get("hf_ensemble_config") or "",
                    "catalog_revision": revision,
                },
            )
            variants_created += int(created)

        self.stdout.write(
            self.style.SUCCESS(
                f"seeded: families={families_created} new, "
                f"variants={variants_created} new (total={ModelVariant.objects.count()})"
            )
        )
