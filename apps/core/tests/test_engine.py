"""Engine unit tests: catalog integrity, resolution rules, registry LRU."""

from __future__ import annotations

import pytest

from engine.catalog import load_catalog
from engine.resolution import VariantResolutionError, resolve_variant
from engine.registry import PredictorRegistry

pytestmark = pytest.mark.django_db


class TestCatalog:
    def test_loads_all_variants(self):
        catalog = load_catalog()
        assert len(catalog.variants) == 33

    def test_families_present(self):
        catalog = load_catalog()
        assert catalog.taxonomy("v2").num_labels == 13
        assert catalog.taxonomy("v3").num_labels == 6

    def test_default_variants_resolve(self):
        catalog = load_catalog()
        assert catalog.default_variant("v2").id == "v2_ensemble"
        assert catalog.default_variant("v3").id == "v3_ensemble"

    def test_ensemble_members_are_cataloged(self):
        catalog = load_catalog()
        members = catalog.member_variants("v2_ensemble")
        assert len(members) == 10  # TF-IDF baseline intentionally excluded
        assert all(m.hf_checkpoint_path for m in members)

    def test_v2_labels_order(self):
        taxonomy = load_catalog().taxonomy("v2")
        assert taxonomy.label_names[0] == "humor"
        assert taxonomy.label_names[-1] == "NEUTRAL"


class TestResolution:
    def test_explicit_model_slug(self):
        variant = resolve_variant(model="student_distilled_v3")
        assert variant.id == "student_distilled_v3"
        assert variant.kind == "distilled"

    def test_unknown_model_raises(self):
        with pytest.raises(VariantResolutionError):
            resolve_variant(model="not_a_model")

    def test_family_kind_picks_best(self):
        variant = resolve_variant(family="v3", kind="single")
        assert variant.family == "v3"
        assert variant.kind == "single"
        # best macro-F1 single in v3 is marbertv2_v3
        assert variant.id == "marbertv2_v3"

    def test_unknown_family_raises(self):
        with pytest.raises(VariantResolutionError):
            resolve_variant(family="v9", kind="single")

    def test_no_selector_uses_platform_default(self, settings):
        settings.ENGINE["DEFAULT_VARIANT"] = "v3_ensemble"
        variant = resolve_variant()
        assert variant.id == "v3_ensemble"


class TestRegistry:
    def test_put_get_evict(self):
        registry = PredictorRegistry(max_entries=2, idle_ttl_seconds=3600)
        registry.put("a", "predictor-a")
        registry.put("b", "predictor-b")
        assert registry.get("a") == "predictor-a"
        registry.put("c", "predictor-c")  # evicts LRU ("a" was touched -> "b" evicted)
        assert registry.get("b") is None
        assert registry.get("a") == "predictor-a"
        assert registry.get("c") == "predictor-c"

    def test_stats_shape(self):
        registry = PredictorRegistry(max_entries=4, idle_ttl_seconds=60)
        registry.put("x", object())
        stats = registry.stats()
        assert stats["cached_predictors"] == 1
        assert stats["capacity"] == 4
