"""Catalog read-only API: families, variants, engine overview."""

from __future__ import annotations

from rest_framework import generics, permissions, serializers
from rest_framework.response import Response

from engine.api import get_engine

from .models import ModelFamily, ModelVariant
from .serializers import FamilySerializer, VariantDetailSerializer, VariantSerializer


class FamilyListView(generics.ListAPIView):
    """GET /models/families/ — عائلات التصنيف مع وسومها."""

    permission_classes = [permissions.AllowAny]
    serializer_class = FamilySerializer
    queryset = ModelFamily.objects.prefetch_related("labels").all()


class VariantListView(generics.ListAPIView):
    """GET /models/ — كل النماذج مع فلاتر family و kind."""

    permission_classes = [permissions.AllowAny]
    serializer_class = VariantSerializer
    filterset_fields = ["family__name", "kind", "supported"]

    def get_queryset(self):
        qs = ModelVariant.objects.select_related("family").order_by(
            "family__name", "kind", "-test_macro_f1"
        )
        family = self.request.query_params.get("family")
        if family:
            qs = qs.filter(family__name=family)
        kind = self.request.query_params.get("kind")
        if kind:
            qs = qs.filter(kind=kind)
        return qs


class VariantDetailView(generics.RetrieveAPIView):
    """GET /models/{slug}/ — تفاصيل نموذج واحد."""

    permission_classes = [permissions.AllowAny]
    serializer_class = VariantDetailSerializer
    lookup_field = "slug"
    queryset = ModelVariant.objects.select_related("family")


class EngineOverviewSerializerStub(serializers.Serializer):
    pass


class EngineOverviewView(generics.GenericAPIView):
    """GET /engine/overview/ — حالة المحرك: الجهاز، الذاكرة، النماذج المحمّلة."""

    serializer_class = EngineOverviewSerializerStub
    permission_classes = [permissions.IsAdminUser]

    def get(self, request):
        return Response(get_engine().overview())
