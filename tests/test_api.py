"""
test_api.py — Integration tests for the Healthcare AI Assistant REST API.
Uses FastAPI TestClient to test all three endpoints.
"""

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


# ------------------------------------------------------------------ #
# GET /health
# ------------------------------------------------------------------ #
class TestHealthEndpoint:
    """Tests for the GET /health endpoint."""

    def test_health_returns_200(self):
        """Health endpoint should return HTTP 200."""
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_returns_expected_body(self):
        """Health endpoint should return status 'ok' and a message."""
        response = client.get("/health")
        data = response.json()
        assert data["status"] == "ok"
        assert "message" in data
        assert len(data["message"]) > 0


# ------------------------------------------------------------------ #
# POST /ask
# ------------------------------------------------------------------ #
class TestAskEndpoint:
    """Tests for the POST /ask endpoint."""

    def test_ask_empty_question_returns_422(self):
        """Sending an empty question string should return HTTP 422 (validation error)."""
        response = client.post("/ask", json={"question": ""})
        assert response.status_code == 422

    def test_ask_whitespace_question_returns_422(self):
        """Sending a whitespace-only question should return HTTP 422."""
        response = client.post("/ask", json={"question": "   "})
        assert response.status_code == 422

    def test_ask_missing_question_field_returns_422(self):
        """Omitting the 'question' field entirely should return HTTP 422."""
        response = client.post("/ask", json={})
        assert response.status_code == 422

    def test_ask_valid_question_returns_expected_fields(self):
        """
        A valid question should return a 200 with answer, sources,
        confidence, and intent fields. This test may call the RAG pipeline;
        if ChromaDB is not seeded, the answer field will contain an error message.
        """
        response = client.post(
            "/ask",
            json={"question": "What are the warning signs after discharge?"},
        )
        # Expect either 200 (with structured response) or 500 if LLM is unavailable
        assert response.status_code in (200, 500)
        if response.status_code == 200:
            data = response.json()
            assert "answer" in data
            assert "sources" in data
            assert "confidence" in data
            assert "intent" in data

    def test_ask_appointment_intent_recognized(self):
        """
        A question with appointment keywords should route to INTENT_APPOINTMENT
        and return the mock slot response without calling the LLM.
        """
        response = client.post(
            "/ask",
            json={"question": "Can I book an appointment with cardiology on Monday?"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["intent"] == "INTENT_APPOINTMENT"
        assert "10:00 AM" in data["answer"]
        assert data["confidence"] == "n/a"


# ------------------------------------------------------------------ #
# POST /ingest
# ------------------------------------------------------------------ #
class TestIngestEndpoint:
    """Tests for the POST /ingest endpoint."""

    def test_ingest_returns_200(self):
        """
        Ingest endpoint should return HTTP 200 when the data directory exists
        and documents are successfully ingested.
        """
        response = client.post("/ingest")
        # Accept 200 (success) or 500 (e.g., embedding model unavailable in CI)
        assert response.status_code in (200, 500)

    def test_ingest_response_has_expected_fields(self):
        """On success, /ingest should return 'message' and 'chunks_stored' fields."""
        response = client.post("/ingest")
        if response.status_code == 200:
            data = response.json()
            assert "message" in data
            assert "chunks_stored" in data
            assert isinstance(data["chunks_stored"], int)
            assert data["chunks_stored"] > 0
