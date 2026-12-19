"""Auth + profile + API-key endpoints."""

from __future__ import annotations

from rest_framework import generics, permissions, status, viewsets
from rest_framework.response import Response
from rest_framework_simplejwt.views import TokenObtainPairView

from .models import APIKey
from .serializers import (
    APIKeyCreateSerializer,
    APIKeySerializer,
    LoginSerializer,
    RegisterSerializer,
    UserSerializer,
)


class RegisterView(generics.CreateAPIView):
    """POST /auth/register/ — إنشاء حساب جديد."""

    serializer_class = RegisterSerializer
    permission_classes = [permissions.AllowAny]

    def create(self, request, *args, **kwargs):
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        user = serializer.save()
        output = UserSerializer(user, context=self.get_serializer_context()).data
        return Response(output, status=status.HTTP_201_CREATED)


class LoginView(TokenObtainPairView):
    """POST /auth/login/ — إصدار زوج JWT (يحمل الدور واسم المستخدم)."""

    serializer_class = LoginSerializer


class MeView(generics.RetrieveUpdateAPIView):
    """GET/PATCH /auth/me/ — بيانات المستخدم الحالي."""

    serializer_class = UserSerializer
    permission_classes = [permissions.IsAuthenticated]

    def get_object(self):
        return self.request.user


class APIKeyViewSet(viewsets.ModelViewSet):
    """CRUD /auth/api-keys/ — إدارة مفاتيح API (المفتاح الخام يظهر مرة واحدة عند الإنشاء)."""

    permission_classes = [permissions.IsAuthenticated]
    http_method_names = ["get", "post", "delete"]

    def get_serializer_class(self):
        if self.action == "create":
            return APIKeyCreateSerializer
        return APIKeySerializer

    def get_queryset(self):
        return APIKey.objects.filter(user=self.request.user)

    def perform_create(self, serializer):
        serializer.save(user=self.request.user)

    def destroy(self, request, *args, **kwargs):
        instance = self.get_object()
        instance.is_active = False
        instance.save(update_fields=["is_active"])
        return Response(status=status.HTTP_204_NO_CONTENT)
