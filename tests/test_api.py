from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from technical_interview_model.api import routes_interview
from technical_interview_model.api.main import app
from technical_interview_model.config import get_settings
from technical_interview_model.db.session import init_db, reset_engine


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("DATABASE_URL", f"sqlite+pysqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("AUDIO_DIR", str(tmp_path / "audio"))
    get_settings.cache_clear()
    reset_engine()
    init_db()

    def fake_reply(_messages: list[dict[str, str]]) -> str:
        return "Тестовый вопрос интервьюера?"

    monkeypatch.setattr(routes_interview.interviewer, "generate_reply", fake_reply)
    monkeypatch.setattr(routes_interview.vad, "has_speech", lambda _path: True)
    monkeypatch.setattr(
        routes_interview.asr, "transcribe", lambda _path: "Ответ кандидата."
    )

    with TestClient(app) as test_client:
        yield test_client

    get_settings.cache_clear()
    reset_engine()


def test_create_session_has_opening(client: TestClient) -> None:
    response = client.post(
        "/api/sessions",
        json={
            "position": "ML Engineer",
            "level": "junior",
            "topics": ["classic_ml"],
            "duration_min": 30,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["position"] == "ML Engineer"
    assert any(turn["role"] == "interviewer" for turn in data["turns"])
    assert any(turn["role"] == "candidate" for turn in data["turns"])


def test_text_turn_returns_reply(client: TestClient) -> None:
    session = client.post("/api/sessions", json={}).json()
    response = client.post(
        f"/api/sessions/{session['id']}/text",
        json={"text": "Я бы использовал кросс-валидацию."},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["transcript"] == "Я бы использовал кросс-валидацию."
    assert data["reply"] == "Тестовый вопрос интервьюера?"


def test_audio_turn_transcribes_and_replies(client: TestClient) -> None:
    session = client.post("/api/sessions", json={}).json()
    response = client.post(
        f"/api/sessions/{session['id']}/turn",
        files={"audio": ("turn.webm", b"fake-audio-bytes", "audio/webm")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["transcript"] == "Ответ кандидата."
    assert data["reply"] == "Тестовый вопрос интервьюера?"


def test_export_script(client: TestClient) -> None:
    session = client.post("/api/sessions", json={}).json()
    response = client.get(f"/api/sessions/{session['id']}/export")
    assert response.status_code == 200
    data = response.json()
    assert data["session_id"] == session["id"]
    assert data["turns"]


def test_unknown_session(client: TestClient) -> None:
    response = client.get("/api/sessions/does-not-exist")
    assert response.status_code == 404


def test_export_is_utf8_json(client: TestClient) -> None:
    session = client.post("/api/sessions", json={}).json()
    response = client.get(f"/api/sessions/{session['id']}/export")
    assert response.status_code == 200
    assert "charset=utf-8" in response.headers["content-type"].lower()
    assert "attachment" in response.headers["content-disposition"].lower()

    body = response.content.decode("utf-8")
    assert "Здравствуйте" in body
    data = json.loads(body)
    assert data["session_id"] == session["id"]
    assert any(t["text"] == "Тестовый вопрос интервьюера?" for t in data["turns"])
