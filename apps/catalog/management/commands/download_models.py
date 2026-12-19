"""Pre-download one or more model variants into the local store.

Usage:
    python manage.py download_models --model student_distilled_v3
    python manage.py download_models --family v3 --kind distilled
"""

from __future__ import annotations

from django.core.management.base import BaseCommand, CommandError

from engine.catalog import load_catalog
from engine.compat import ensure_backbone
from engine.download import get_model_store


class Command(BaseCommand):
    help = "تنزيل نموذج/نماذج من HuggingFace إلى المخزن المحلي (checkpoints + backbones)"

    def add_arguments(self, parser) -> None:
        parser.add_argument("--model", help="معرّف النموذج مثل student_distilled_v3")
        parser.add_argument("--family", choices=["v2", "v3"])
        parser.add_argument("--kind", choices=["single", "ensemble", "distilled"])
        parser.add_argument("--with-backbones", action="store_true",
                            help="حوّل backbones النماذج المحملة إلى safetensors محلياً")

    def handle(self, *args, **options) -> None:
        catalog = load_catalog()
        store = get_model_store()

        if options["model"]:
            variant = catalog.get(options["model"])
            if variant is None:
                raise CommandError(f"نموذج غير معروف: {options['model']}")
            variants = [variant]
        elif options["family"] or options["kind"]:
            variants = catalog.find(family=options["family"], kind=options["kind"])
            if not variants:
                raise CommandError("لا توجد نماذج مطابقة للفلاتر المطلوبة")
        else:
            raise CommandError("حدد --model أو --family/--kind")

        for variant in variants:
            self.stdout.write(f"→ {variant.id} ({variant.kind}) …")
            if variant.kind == "ensemble":
                config_path, member_dirs = store.ensure_ensemble(variant, catalog)
                self.stdout.write(self.style.SUCCESS(
                    f"  ensemble جاهز: {config_path} + {len(member_dirs)} عضواً"))
            else:
                directory = store.ensure_checkpoint(variant)
                self.stdout.write(self.style.SUCCESS(f"  checkpoint جاهز: {directory}"))
            if options["with_backbones"] and variant.backbone:
                local = ensure_backbone(variant.backbone)
                self.stdout.write(self.style.SUCCESS(f"  backbone محوّل: {local}"))
