"""Custom user model with a simple role, plus hashed API keys.

API keys are stored as SHA-256 hashes; the raw key is shown exactly once at
creation time. Lookups authenticate via the ``APIKeyBackend``.
"""

from __future__ import annotations

import hashlib
import secrets

from django.contrib.auth.models import AbstractUser
from django.db import models
from django.utils import timezone

from .managers import UserManager


def hash_api_key(raw_key: str) -> str:
    """Deterministic SHA-256 of a raw API key (no salt needed: keys are 256-bit random)."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


class User(AbstractUser):
    """Platform user: adds a role on top of Django's AbstractUser."""

    class Role(models.TextChoices):
        USER = "user", "مستخدم"
        DEVELOPER = "developer", "مطوّر"
        ADMIN = "admin", "مشرف"

    role = models.CharField(max_length=16, choices=Role.choices, default=Role.USER, verbose_name="الدور")

    objects: UserManager = UserManager()  # type: ignore[assignment]

    class Meta:
        verbose_name = "مستخدم"
        verbose_name_plural = "المستخدمون"

    @property
    def is_developer(self) -> bool:
        return self.role in {self.Role.DEVELOPER, self.Role.ADMIN}


class APIKey(models.Model):
    """A hashed API key bound to a user, with optional scoping and expiry."""

    PREFIX_HEADER = "X-API-Key"

    name = models.CharField(max_length=64, verbose_name="اسم المفتاح")
    user = models.ForeignKey(
        User,
        on_delete=models.CASCADE,
        related_name="api_keys",
        verbose_name="المستخدم",
    )
    key_hash = models.CharField(max_length=64, unique=True, db_index=True, verbose_name="بصمة المفتاح")
    key_prefix = models.CharField(max_length=12, verbose_name="بداية المفتاح")
    created_at = models.DateTimeField(auto_now_add=True, verbose_name="أُنشئ في")
    expires_at = models.DateTimeField(null=True, blank=True, verbose_name="ينتهي في")
    is_active = models.BooleanField(default=True, verbose_name="نشط")
    last_used_at = models.DateTimeField(null=True, blank=True, verbose_name="آخر استخدام")

    class Meta:
        verbose_name = "مفتاح API"
        verbose_name_plural = "مفاتيح API"
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"{self.name} ({self.key_prefix}…) — {self.user.username}"

    # ------------------------------------------------------------- lifecycle
    @classmethod
    def issue(cls, user: User, name: str, expires_at=None) -> tuple["APIKey", str]:
        """Create a key; returns (model instance, raw key shown only once)."""
        raw_key = f"yem_{secrets.token_urlsafe(32)}"
        instance = cls.objects.create(
            user=user,
            name=name,
            key_hash=hash_api_key(raw_key),
            key_prefix=raw_key[:10],
            expires_at=expires_at,
        )
        return instance, raw_key

    @classmethod
    def authenticate_raw(cls, raw_key: str) -> "APIKey | None":
        """Return the active, non-expired key record for ``raw_key`` (or None)."""
        record = cls.objects.filter(key_hash=hash_api_key(raw_key), is_active=True).first()
        if record is None:
            return None
        if record.expires_at is not None and record.expires_at <= timezone.now():
            return None
        cls.objects.filter(pk=record.pk).update(last_used_at=timezone.now())
        return record
