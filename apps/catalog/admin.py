"""Admin registration for the catalog app."""

from __future__ import annotations

from django.contrib import admin

from .models import Label, ModelFamily, ModelVariant


class LabelInline(admin.TabularInline):
    model = Label
    extra = 0


@admin.register(ModelFamily)
class ModelFamilyAdmin(admin.ModelAdmin):
    list_display = ("name", "version", "num_labels")
    inlines = [LabelInline]


@admin.register(ModelVariant)
class ModelVariantAdmin(admin.ModelAdmin):
    list_display = ("slug", "family", "kind", "test_accuracy", "test_macro_f1", "supported", "updated_at")
    list_filter = ("family", "kind", "supported")
    search_fields = ("slug", "display_name")
    readonly_fields = ("created_at", "updated_at")
