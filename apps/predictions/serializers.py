"""Prediction serializers with strict, documented validation."""

from __future__ import annotations

from django.conf import settings
from rest_framework import serializers


class PredictRequestSerializer(serializers.Serializer):
    """POST /predict/ payload: text(s) + optional model selector."""

    text = serializers.CharField(required=False, help_text="نص واحد (بديل عن texts)")
    texts = serializers.ListField(
        child=serializers.CharField(allow_blank=True),
        required=False,
        allow_empty=False,
        help_text="قائمة نصوص (حتى الحد الأقصى)",
    )
    model = serializers.CharField(required=False, help_text="معرّف النموذج مثل student_distilled_v3")
    family = serializers.ChoiceField(choices=["v2", "v3"], required=False, help_text="عائلة النماذج")
    kind = serializers.ChoiceField(
        choices=["single", "ensemble", "distilled"], required=False,
        help_text="نوع النموذج عند عدم تحديد معرّف",
    )

    def validate(self, attrs: dict) -> dict:
        text = attrs.get("text")
        texts = attrs.get("texts")
        if text is None and texts is None:
            raise serializers.ValidationError("أرسل إما text (نص واحد) أو texts (قائمة).")
        if text is not None and texts is not None:
            raise serializers.ValidationError("أرسل أحد الحقلين فقط: text أو texts.")

        max_chars = int(settings.ENGINE["MAX_TEXT_CHARS"])
        max_batch = int(settings.ENGINE["MAX_BATCH_SIZE"])

        normalized: list[str] = [text.strip()] if text is not None else [t.strip() for t in texts]
        if len(normalized) > max_batch:
            raise serializers.ValidationError(f"الحد الأقصى {max_batch} نصاً في الطلب الواحد.")
        if any(len(t) > max_chars for t in normalized):
            raise serializers.ValidationError(f"الحد الأقصى {max_chars} حرفاً للنص الواحد.")
        if any(not t for t in normalized):
            raise serializers.ValidationError("النصوص الفارغة غير مسموحة.")
        attrs["texts"] = normalized
        attrs.pop("text", None)
        return attrs


class PredictionItemSerializer(serializers.Serializer):
    """One analyzed text."""

    text = serializers.CharField()
    primary_emotion = serializers.CharField()
    primary_emotion_ar = serializers.CharField()
    primary_confidence = serializers.FloatField()
    active_emotions = serializers.ListField(child=serializers.CharField())
    active_emotions_ar = serializers.ListField(child=serializers.CharField())
    primary_probabilities = serializers.DictField(child=serializers.FloatField())
    multilabel_probabilities = serializers.DictField(child=serializers.FloatField())


class PredictResponseSerializer(serializers.Serializer):
    """Envelope returned by /predict/ endpoints."""

    model = serializers.DictField()
    labels = serializers.ListField(child=serializers.DictField())
    results = PredictionItemSerializer(many=True)
    inference_ms = serializers.FloatField()
    cached_model = serializers.BooleanField()


class HistoryRecordSerializer(serializers.Serializer):
    """One stored prediction record (history endpoint)."""

    request_id = serializers.IntegerField()
    created_at = serializers.DateTimeField()
    variant = serializers.CharField()
    variant_display = serializers.CharField()
    text = serializers.CharField()
    primary_emotion = serializers.CharField()
    primary_emotion_ar = serializers.CharField()
    primary_confidence = serializers.FloatField()
    active_emotions = serializers.ListField(child=serializers.CharField())
