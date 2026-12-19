"""Shared test fixtures: users, seeded catalog, fake engine."""

from __future__ import annotations

from unittest import mock

import pytest

from apps.accounts.models import APIKey, User


@pytest.fixture
def user(db) -> User:
    return User.objects.create_user(username="tester", password="Secret@123", role=User.Role.DEVELOPER)


@pytest.fixture
def admin_user(db) -> User:
    return User.objects.create_user(
        username="adminx", password="Secret@123", role=User.Role.ADMIN, is_staff=True
    )


@pytest.fixture
def api_client():
    from rest_framework.test import APIClient

    return APIClient()


@pytest.fixture
def auth_client(user):
    from rest_framework.test import APIClient

    client = APIClient()
    client.force_authenticate(user=user)
    return client


@pytest.fixture
def admin_client(admin_user):
    from rest_framework.test import APIClient

    client = APIClient()
    client.force_authenticate(user=admin_user)
    return client


@pytest.fixture
def api_key(user) -> tuple[APIKey, str]:
    return APIKey.issue(user=user, name="test-key")


@pytest.fixture
def seeded_catalog(db):
    """Seed the DB from the real engine catalog.json."""
    from django.core.management import call_command

    call_command("seed_models", verbosity=0)


@pytest.fixture
def dummy_engine(seeded_catalog):
    """Patch ModelEngine.predict with a deterministic fake (no torch in tests)."""
    from engine.api import ModelEngine
    from engine.catalog import load_catalog

    def fake_predict(self, texts, *, model=None, family=None, kind=None):
        from engine.resolution import VariantResolutionError

        catalog = load_catalog()
        if model is not None:
            variant = catalog.get(model)
            if variant is None:
                raise VariantResolutionError(f"unknown model '{model}'")
        elif family:
            variant = catalog.default_variant(family)
        else:
            variant = catalog.default_variant("v3")
        taxonomy = catalog.taxonomy(variant.family)
        return self._fake_result(variant, taxonomy, texts)

    def fake_result(_self, variant, taxonomy, texts):
        from engine.api import EngineResult

        return EngineResult(
            variant_id=variant.id,
            family=variant.family,
            kind=variant.kind,
            model_display_name=variant.display_name,
            labels=[
                {"id": lbl.id, "name": lbl.name, "name_ar": lbl.name_ar}
                for lbl in taxonomy.labels
            ],
            items=[
                {
                    "text": t,
                    "primary_emotion": taxonomy.labels[0].name,
                    "primary_emotion_ar": taxonomy.labels[0].name_ar,
                    "primary_confidence": 0.9,
                    "active_emotions": [taxonomy.labels[0].name],
                    "active_emotions_ar": [taxonomy.labels[0].name_ar],
                    "primary_probabilities": {lbl.name: 0.5 for lbl in taxonomy.labels},
                    "multilabel_probabilities": {lbl.name: 0.5 for lbl in taxonomy.labels},
                }
                for t in texts
            ],
            inference_ms=1.0,
            cached_model=True,
        )

    ModelEngine._fake_result = fake_result
    with mock.patch.object(ModelEngine, "predict", fake_predict):
        yield
    del ModelEngine._fake_result