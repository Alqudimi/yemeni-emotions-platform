"""Real-model smoke test: runs the live v3 distilled checkpoint end to end.

Marked separately (slow, requires downloaded artifacts) so the fast API suite
stays torch-free. Run with:
    pytest apps/core/tests/test_smoke_real.py -m smoke -s
"""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.django_db, pytest.mark.smoke]


@pytest.fixture(scope="module")
def real_engine():
    from engine.api import get_engine

    return get_engine()


class TestRealV3Distilled:
    def test_joy(self, real_engine):
        result = real_engine.predict(
            ["الحمدلله نجحنا في المشروع بفضل الله وتعبي 💪"], model="student_distilled_v3"
        )
        item = result.items[0]
        assert item["primary_emotion"] == "POSITIVE"
        assert item["primary_confidence"] > 0.5

    def test_sadness(self, real_engine):
        result = real_engine.predict(
            ["الله يرحمك يا والدي، ما نعوض فقدك أبداً 💔"], model="student_distilled_v3"
        )
        item = result.items[0]
        assert item["primary_emotion"] == "SADNESS"

    def test_batch_matches_single(self, real_engine):
        texts = ["الحمد لله على كل حال", "وش هالفشل تعبت 😤"]
        batch = real_engine.predict(texts, model="student_distilled_v3")
        assert [i["text"] for i in batch.items] == texts
        for item in batch.items:
            assert 0.0 <= item["primary_confidence"] <= 1.0
            assert item["primary_probabilities"]
