"""Custom user manager supporting email-less username-only creation."""

from __future__ import annotations

from django.contrib.auth.base_user import BaseUserManager


class UserManager(BaseUserManager):
    """Manager for the custom User model (username-based, role-aware)."""

    use_in_migrations = True

    def _create(self, username: str, password: str | None, **extra: dict) -> "User":  # noqa: F821
        if not username:
            raise ValueError("username is required")
        user = self.model(username=username, **extra)
        user.set_password(password)
        user.full_clean(exclude=["password"])
        user.save(using=self._db)
        return user

    def create_user(self, username: str, password: str | None = None, **extra: dict) -> "User":  # noqa: F821
        extra.setdefault("is_staff", False)
        extra.setdefault("is_superuser", False)
        return self._create(username, password, **extra)

    def create_superuser(self, username: str, password: str | None = None, **extra: dict) -> "User":  # noqa: F821
        extra.setdefault("is_staff", True)
        extra.setdefault("is_superuser", True)
        extra.setdefault("role", self.model.Role.ADMIN)
        return self._create(username, password, **extra)
