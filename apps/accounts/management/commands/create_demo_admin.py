"""Create platform demo fixtures: superuser + staff user + API key (dev only).

Reads credentials from environment when present; never prints the raw key
except once into stdout for the operator to copy.
"""

from __future__ import annotations

import os

from django.core.management.base import BaseCommand, CommandError

from apps.accounts.models import APIKey, User


class Command(BaseCommand):
    help = "إنشاء مستخدم مشرف تجريبي + مفتاح API (للبيئات التجريبية فقط)"

    def add_arguments(self, parser) -> None:
        parser.add_argument("--username", default="admin")
        parser.add_argument("--password", default=os.getenv("DJANGO_ADMIN_PASSWORD", "Admin@12345"))
        parser.add_argument("--key-name", default="default-key")

    def handle(self, *args, **options) -> None:
        if os.getenv("DJANGO_SETTINGS_MODULE", "").endswith("prod"):
            raise CommandError("هذا الأمر للتطوير فقط — لا تستخدمه في الإنتاج.")

        user, created = User.objects.get_or_create(
            username=options["username"],
            defaults={"role": User.Role.ADMIN, "is_staff": True, "is_superuser": True},
        )
        if created:
            user.set_password(options["password"])
            user.save(update_fields=["password"])
            self.stdout.write(self.style.SUCCESS(f"user created: {user.username}"))
        else:
            self.stdout.write(f"user exists: {user.username}")

        if not user.api_keys.filter(is_active=True).exists():
            _, raw_key = APIKey.issue(user=user, name=options["key_name"])
            self.stdout.write(self.style.SUCCESS(f"API key (copy now, shown once): {raw_key}"))
        else:
            self.stdout.write("active API key already exists — skip issuing")
