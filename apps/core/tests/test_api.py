"""API tests: auth (JWT + API key), catalog endpoints, prediction flow, analytics."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.django_db


class TestHealthz:
    def test_healthz_public(self, api_client):
        response = api_client.get("/healthz/")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"


class TestAuth:
    def test_register_login_me(self, api_client):
        register = api_client.post(
            "/api/v1/auth/register/",
            {"username": "newuser", "password": "Secret@123", "email": "n@n.com"},
            format="json",
        )
        assert register.status_code == 201

        login = api_client.post(
            "/api/v1/auth/login/", {"username": "newuser", "password": "Secret@123"}, format="json"
        )
        assert login.status_code == 200
        tokens = login.json()
        assert "access" in tokens and "refresh" in tokens

        api_client.credentials(HTTP_AUTHORIZATION=f"Bearer {tokens['access']}")
        me = api_client.get("/api/v1/auth/me/")
        assert me.status_code == 200
        assert me.json()["username"] == "newuser"

    def test_duplicate_username_rejected(self, api_client, user):
        response = api_client.post(
            "/api/v1/auth/register/", {"username": "tester", "password": "Secret@123"}, format="json"
        )
        assert response.status_code == 400

    def test_api_key_authenticates(self, api_client, api_key):
        record, raw_key = api_key
        api_client.credentials(HTTP_X_API_KEY=raw_key)
        response = api_client.get("/api/v1/predict/history/")
        assert response.status_code == 200

    def test_invalid_api_key_rejected(self, api_client):
        api_client.credentials(HTTP_X_API_KEY="yem_bogus_key")
        response = api_client.get("/api/v1/predict/history/")
        assert response.status_code in (401, 403)  # both are valid rejections

    def test_api_key_flow_issue_and_use(self, auth_client):
        issue = auth_client.post("/api/v1/auth/api-keys/", {"name": "ci-key"}, format="json")
        assert issue.status_code == 201
        raw_key = issue.json()["raw_key"]
        assert raw_key.startswith("yem_")

        from rest_framework.test import APIClient

        fresh = APIClient()
        fresh.credentials(HTTP_X_API_KEY=raw_key)
        assert fresh.get("/api/v1/predict/history/").status_code == 200


class TestCatalogEndpoints:
    def test_families_public(self, api_client, seeded_catalog):
        response = api_client.get("/api/v1/models/families/")
        assert response.status_code == 200
        data = response.json()
        if isinstance(data, dict) and "results" in data:
            data = data["results"]
        names = {f["name"] for f in data}
        assert names == {"v2", "v3"}

    def test_variants_filter(self, api_client, seeded_catalog):
        response = api_client.get("/api/v1/models/?family=v3&kind=distilled")
        assert response.status_code == 200
        data = response.json()
        rows = data["results"] if isinstance(data, dict) and "results" in data else data
        assert len(rows) == 1
        assert rows[0]["slug"] == "student_distilled_v3"

    def test_variant_detail(self, api_client, seeded_catalog):
        response = api_client.get("/api/v1/models/marbertv2_v3/")
        assert response.status_code == 200
        assert response.json()["test_macro_f1"] == pytest.approx(0.90796, abs=1e-4)

    def test_engine_overview_requires_admin(self, api_client, auth_client, admin_client):
        assert api_client.get("/api/v1/engine/overview/").status_code in (401, 403)
        assert auth_client.get("/api/v1/engine/overview/").status_code == 403
        assert admin_client.get("/api/v1/engine/overview/").status_code == 200


class TestPredictions:
    def test_predict_single_text(self, auth_client, dummy_engine):
        response = auth_client.post(
            "/api/v1/predict/", {"text": "يا هلا بالغالي"}, format="json"
        )
        assert response.status_code == 200
        body = response.json()
        assert body["model"]["id"]
        assert body["results"][0]["primary_emotion"]
        assert body["inference_ms"] > 0

    def test_predict_batch(self, auth_client, dummy_engine):
        response = auth_client.post(
            "/api/v1/predict/", {"texts": ["نص ١", "نص ٢"], "family": "v3"}, format="json"
        )
        assert response.status_code == 200
        assert len(response.json()["results"]) == 2

    def test_predict_unknown_model_404(self, auth_client, dummy_engine):
        response = auth_client.post(
            "/api/v1/predict/", {"text": "x", "model": "nope"}, format="json"
        )
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "unknown_model"

    def test_predict_requires_text(self, auth_client, dummy_engine):
        response = auth_client.post("/api/v1/predict/", {}, format="json")
        assert response.status_code == 400

    def test_predict_rejects_both_fields(self, auth_client, dummy_engine):
        response = auth_client.post(
            "/api/v1/predict/", {"text": "a", "texts": ["b"]}, format="json"
        )
        assert response.status_code == 400

    def test_predict_rejects_empty_string(self, auth_client, dummy_engine):
        response = auth_client.post("/api/v1/predict/", {"text": "   "}, format="json")
        assert response.status_code == 400

    def test_predict_persists_history(self, auth_client, dummy_engine):
        auth_client.post("/api/v1/predict/", {"text": "تجربة تخزين"}, format="json")
        history = auth_client.get("/api/v1/predict/history/")
        assert history.status_code == 200
        body = history.json()
        rows = body["results"] if isinstance(body, dict) and "results" in body else body
        assert len(rows) >= 1
        assert rows[-1]["text"] == "تجربة تخزين"


class TestAnalytics:
    def test_summary_requires_admin(self, api_client, admin_client, seeded_catalog):
        assert api_client.get("/api/v1/analytics/summary/").status_code in (401, 403)
        response = admin_client.get("/api/v1/analytics/summary/")
        assert response.status_code == 200
        assert "total_requests" in response.json()

    def test_breakdown_after_predictions(self, admin_client, auth_client, dummy_engine):
        auth_client.post("/api/v1/predict/", {"texts": ["a", "b", "c"], "family": "v3"}, format="json")
        response = admin_client.get("/api/v1/analytics/emotions/")
        assert response.status_code == 200
        rows = response.json()["results"]
        assert rows and rows[0]["count"] >= 3


class TestSchema:
    def test_openapi_schema_generated(self, api_client):
        response = api_client.get("/api/schema/")
        assert response.status_code == 200
        assert "predict" in response.content.decode()
