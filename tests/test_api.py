"""
tests/test_api.py
OLFET — FastAPI endpoint tests (uses mock model)
"""

import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# Mock model fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def mock_model_state():
    """Patch global model state so tests don't need a real GPU."""
    mock_tok = MagicMock()
    mock_tok.pad_token = "<pad>"
    mock_tok.eos_token = "</s>"
    mock_tok.pad_token_id = 0
    mock_tok.encode.return_value = [1, 2, 3]
    mock_tok.return_value = {"input_ids": MagicMock(shape=[1, 10])}

    mock_mod = MagicMock()
    mock_mod.generate.return_value = MagicMock()
    mock_mod.parameters.return_value = iter([MagicMock(device="cpu")])

    import serve.app as app_module
    app_module._model = mock_mod
    app_module._tokenizer = mock_tok
    app_module._model_info = {"base_model": "test-model", "adapter": None, "device": "cpu"}

    with patch("serve.app._generate", return_value=("I can help you with that.", 0.5, 10)):
        yield


@pytest.fixture
def client():
    from serve.app import app
    return TestClient(app, raise_server_exceptions=False)


# ---------------------------------------------------------------------------
# Health + models
# ---------------------------------------------------------------------------

def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"


def test_list_models(client):
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "list"
    assert len(data["data"]) >= 1


# ---------------------------------------------------------------------------
# Chat completions
# ---------------------------------------------------------------------------

def test_chat_completion(client):
    payload = {
        "model": "olfet-mistral-7b",
        "messages": [
            {"role": "user", "content": "How do I reset my password?"}
        ],
        "max_tokens": 100,
    }
    resp = client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "chat.completion"
    assert len(data["choices"]) == 1
    assert data["choices"][0]["message"]["role"] == "assistant"


def test_chat_completion_with_system(client):
    payload = {
        "messages": [
            {"role": "system", "content": "You are a billing specialist."},
            {"role": "user", "content": "I was charged twice."},
        ],
    }
    resp = client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200


def test_completions_endpoint(client):
    payload = {"prompt": "Customer: I need help with my order.\nAgent:", "max_tokens": 50}
    resp = client.post("/v1/completions", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "text_completion"


# ---------------------------------------------------------------------------
# (End of tests)
# ---------------------------------------------------------------------------
