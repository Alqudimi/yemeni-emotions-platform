"""Serializers: register/login/profile/API-key CRUD."""

from __future__ import annotations

from rest_framework import serializers
from rest_framework_simplejwt.serializers import TokenObtainPairSerializer

from .models import APIKey, User


class UserSerializer(serializers.ModelSerializer):
    """Read-only representation of a platform user."""

    class Meta:
        model = User
        fields = ["id", "username", "email", "role", "date_joined", "is_active"]
        read_only_fields = fields


class RegisterSerializer(serializers.ModelSerializer):
    """Signup: username + password (+ optional email)."""

    password = serializers.CharField(write_only=True, min_length=8, style={"input_type": "password"})

    class Meta:
        model = User
        fields = ["username", "email", "password"]

    def validate_username(self, value: str) -> str:
        if User.objects.filter(username__iexact=value).exists():
            raise serializers.ValidationError("اسم المستخدم محجوز مسبقاً.")
        return value

    def create(self, validated_data: dict) -> User:
        return User.objects.create_user(
            username=validated_data["username"],
            password=validated_data["password"],
            email=validated_data.get("email", ""),
        )


class LoginSerializer(TokenObtainPairSerializer):
    """JWT login adding the user role into the token payload."""

    @classmethod
    def get_token(cls, user):
        token = super().get_token(user)
        token["role"] = user.role
        token["username"] = user.username
        return token


class APIKeySerializer(serializers.ModelSerializer):
    """API key metadata (never exposes the raw key after creation)."""

    class Meta:
        model = APIKey
        fields = ["id", "name", "key_prefix", "created_at", "expires_at", "is_active", "last_used_at"]
        read_only_fields = ["id", "key_prefix", "created_at", "last_used_at"]


class APIKeyCreateSerializer(serializers.ModelSerializer):
    """Creation request; response includes the raw key exactly once."""

    raw_key = serializers.CharField(read_only=True)

    class Meta:
        model = APIKey
        fields = ["id", "name", "expires_at", "raw_key", "key_prefix"]
        read_only_fields = ["id", "raw_key", "key_prefix"]

    def create(self, validated_data: dict) -> APIKey:
        request = self.context["request"]
        instance, raw_key = APIKey.issue(user=request.user, name=validated_data["name"],
                                         expires_at=validated_data.get("expires_at"))
        instance.raw_key = raw_key  # display-only attribute, not persisted
        return instance
