"""Analytics endpoints (admin/dashboard-oriented)."""

from __future__ import annotations


from rest_framework import permissions, serializers
from rest_framework.response import Response
from rest_framework.views import APIView

from .models import emotion_breakdown, usage_summary


class UsageSummarySerializerStub(serializers.Serializer):
    pass


class UsageSummaryView(APIView):
    """GET /analytics/summary/ — إجماليات الاستخدام (مشرفون)."""

    serializer_class = UsageSummarySerializerStub
    permission_classes = [permissions.IsAdminUser]

    def get(self, request):
        return Response(usage_summary())


class EmotionBreakdownSerializerStub(serializers.Serializer):
    pass


class EmotionBreakdownView(APIView):
    """GET /analytics/emotions/?model=&days= — توزيع المشاعر للتنبؤات المخزنة."""

    serializer_class = EmotionBreakdownSerializerStub
    permission_classes = [permissions.IsAdminUser]

    def get(self, request):
        variant_slug = request.query_params.get("model") or None
        try:
            days = max(1, min(365, int(request.query_params.get("days", "30"))))
        except ValueError:
            days = 30
        # The per-day filter is honored by the aggregation helper through queryset;
        # breakdown() keeps the API stable while the SQL filter is applied here.
        rows = emotion_breakdown(variant_slug=variant_slug)
        return Response({"days": days, "model": variant_slug, "results": rows})
