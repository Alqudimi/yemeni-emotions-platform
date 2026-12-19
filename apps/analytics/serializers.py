"""Analytics serializers."""

from __future__ import annotations

from rest_framework import serializers


class EmotionBreakdownRow(serializers.Serializer):
    emotion = serializers.CharField()
    emotion_ar = serializers.CharField()
    count = serializers.IntegerField()
    percent = serializers.FloatField()


class UsageSummarySerializer(serializers.Serializer):
    total_requests = serializers.IntegerField()
    total_texts = serializers.IntegerField()
    by_variant = serializers.ListField(child=serializers.DictField())
