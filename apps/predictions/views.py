"""Prediction endpoints: analyze now, warmup, and personal history."""

from __future__ import annotations

import logging

from django.conf import settings
from rest_framework import generics, permissions, serializers, status
from rest_framework.response import Response
from rest_framework.views import APIView

from engine.api import engine_result_to_response, get_engine
from engine.resolution import VariantResolutionError
from apps.catalog.models import ModelVariant

from .models import PredictionRecord, PredictionRequest
from .serializers import (
    HistoryRecordSerializer,
    PredictRequestSerializer,
    PredictResponseSerializer,
)

logger = logging.getLogger("yemeni.api")


class PredictThrottle(permissions.BasePermission):
    """Marker permission class used to attach the 'predict' throttle scope."""

    def has_permission(self, request, view) -> bool:
        return True


class PredictSerializerStub(serializers.Serializer):
    pass


class PredictView(APIView):
    """POST /predict/ — تحليل النصوص بالنموذج المختار (أو الافتراضي).

    Body: {text | texts[], model?, family?, kind?}
    """

    serializer_class = PredictSerializerStub
    permission_classes = [PredictThrottle]
    throttle_scope = "predict"
    authentication_classes: list = []

    def get_permissions(self):
        # Anonymous access allowed only when configured; else require auth.
        method = getattr(self.request, "method", None)
        if method == "POST" and settings.ENGINE["ALLOW_ANON_PREDICT"]:
            return [PredictThrottle()]
        return [permissions.IsAuthenticated()]

    def get_authenticators(self):
        method = getattr(self.request, "method", None)
        if method == "POST" and settings.ENGINE["ALLOW_ANON_PREDICT"]:
            return []
        return super().get_authenticators()

    def post(self, request):
        serializer = PredictRequestSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        payload = serializer.validated_data

        try:
            result = get_engine().predict(
                payload["texts"],
                model=payload.get("model"),
                family=payload.get("family"),
                kind=payload.get("kind"),
            )
        except VariantResolutionError as exc:
            return Response(
                {"error": {"code": "unknown_model", "message": str(exc), "details": {}}},
                status=status.HTTP_404_NOT_FOUND,
            )
        except ValueError as exc:
            return Response(
                {"error": {"code": "invalid_request", "message": str(exc), "details": {}}},
                status=status.HTTP_400_BAD_REQUEST,
            )

        self._persist(request, result)
        response = engine_result_to_response(result)
        return Response(PredictResponseSerializer(response).data)

    @staticmethod
    def _persist(request, result) -> None:  # noqa: ANN001 — EngineResult from engine.api
        """Store the call for analytics/history; never fail the request on DB errors."""
        try:
            variant = ModelVariant.objects.get(slug=result.variant_id)
        except ModelVariant.DoesNotExist:
            logger.warning("variant %s missing from catalog DB; skipping persistence", result.variant_id)
            return
        record = PredictionRequest.objects.create(
            user=request.user if request.user.is_authenticated else None,
            variant=variant,
            num_texts=len(result.items),
            inference_ms=result.inference_ms,
            cached_model=result.cached_model,
            source="api",
        )
        PredictionRecord.objects.bulk_create(
            [
                PredictionRecord(
                    request=record,
                    text=item["text"],
                    primary_emotion=item["primary_emotion"],
                    primary_emotion_ar=item["primary_emotion_ar"],
                    primary_confidence=item["primary_confidence"],
                    active_emotions=item["active_emotions"],
                    active_emotions_ar=item["active_emotions_ar"],
                    primary_probabilities=item["primary_probabilities"],
                    multilabel_probabilities=item["multilabel_probabilities"],
                )
                for item in result.items
            ]
        )


class WarmupSerializerStub(serializers.Serializer):
    pass


class WarmupView(APIView):
    """POST /predict/warmup/ — تحميل نموذج مسبقاً (مشرفون فقط)."""

    serializer_class = WarmupSerializerStub
    permission_classes = [permissions.IsAdminUser]

    def post(self, request):
        model = request.data.get("model")
        family = request.data.get("family")
        kind = request.data.get("kind")
        try:
            outcome = get_engine().warmup(model=model, family=family, kind=kind)
        except VariantResolutionError as exc:
            return Response(
                {"error": {"code": "unknown_model", "message": str(exc), "details": {}}},
                status=status.HTTP_404_NOT_FOUND,
            )
        return Response(outcome)


class MyHistoryView(generics.ListAPIView):
    """GET /predict/history/ — سجل تنبؤات المستخدم الحالي."""

    serializer_class = HistoryRecordSerializer
    permission_classes = [permissions.IsAuthenticated]

    def get_queryset(self):
        return (
            PredictionRecord.objects.filter(request__user=self.request.user)
            .select_related("request", "request__variant")
            .order_by("-request__created_at")[:500]
        )

    def list(self, request, *args, **kwargs):
        page = self.paginate_queryset(self.get_queryset())
        data = [
            {
                "request_id": rec.request_id,
                "created_at": rec.request.created_at,
                "variant": rec.request.variant.slug,
                "variant_display": rec.request.variant.display_name,
                "text": rec.text,
                "primary_emotion": rec.primary_emotion,
                "primary_emotion_ar": rec.primary_emotion_ar,
                "primary_confidence": rec.primary_confidence,
                "active_emotions": rec.active_emotions,
            }
            for rec in (page or [])
        ]
        return self.get_paginated_response(data) if page is not None else Response(data)
