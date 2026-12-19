"""Catalog serializers: families, variants, labels."""

from __future__ import annotations

from rest_framework import serializers

from .models import Label, ModelFamily, ModelVariant


class LabelSerializer(serializers.ModelSerializer):
    class Meta:
        model = Label
        fields = ["index", "name", "name_ar"]


class FamilySerializer(serializers.ModelSerializer):
    labels = LabelSerializer(many=True, read_only=True)

    class Meta:
        model = ModelFamily
        fields = ["name", "version", "num_labels", "multi_label", "labels"]


class VariantSerializer(serializers.ModelSerializer):
    family = serializers.CharField(source="family.name", read_only=True)

    class Meta:
        model = ModelVariant
        fields = [
            "slug", "family", "kind", "display_name", "description",
            "backbone", "members", "params_millions", "supported",
            "test_accuracy", "test_macro_f1", "test_weighted_f1",
            "test_ece", "test_top2_accuracy", "winner_strategy",
            "updated_at",
        ]


class VariantDetailSerializer(VariantSerializer):
    class Meta(VariantSerializer.Meta):
        fields = VariantSerializer.Meta.fields + [
            "hf_checkpoint_path", "hf_ensemble_config", "is_transformer",
        ]
