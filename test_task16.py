"""Run python -m pytest test_task16.py --cov=Task16 --cov-report=term-missing."""
import json
import subprocess
from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient

import Task16 as api

VALID = json.dumps({"candidate_name": "Mira Rao", "skills": ["Python", "SQL", "Excel"],
                    "required_skills": ["Python", "SQL", "Tableau"]})
JOB = {"job_description": api.EXAMPLE["job_description"]}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "PROVIDER", "local")
    monkeypatch.setattr(api.time, "sleep", lambda seconds: None)
    with TestClient(api.app) as session:
        yield session


@pytest.fixture(autouse=True)
def runner(monkeypatch):
    mock = Mock(side_effect=AssertionError("Unexpected inference"))
    monkeypatch.setattr(api.subprocess, "run", mock)
    return mock


def completion(text=VALID):
    return subprocess.CompletedProcess([], 0, stdout=text + " [end of text]",
        stderr="prompt eval time = 1 ms / 100 tokens\nsampling time = 2 ms / 140 runs")


def test_success(client, runner):
    runner.side_effect = [completion()]
    response = client.post("/analyze", json=api.EXAMPLE)
    assert response.status_code == 200
    assert len(response.headers["x-request-id"]) == 32
    data = response.json()
    assert data["candidate_name"] == "Mira Rao"
    assert data["score"] == 67
    assert data["matched_skills"] == ["Python", "SQL"]
    assert data["missing_skills"] == ["Tableau"]
    assert data["token_usage"] == {"input_tokens": 100, "output_tokens": 40, "total_tokens": 140}
    assert data["estimated_cost_usd"] == 0
    assert runner.call_count == 1


def test_invalid_json_then_success(client, runner):
    runner.side_effect = [completion("{broken"), completion()]
    response = client.post("/analyze", data=JOB, files={"file": ("test.txt", api.EXAMPLE["resume_text"])})
    assert response.status_code == 200
    assert response.json()["score"] == 67
    assert runner.call_count == 2


@pytest.mark.parametrize("filename,content,status,phrase", [
    ("empty.txt", b"", 422, "empty"),
    ("wrong.exe", b"unsupported", 415, "PDF"),
    ("binary.txt", b"\xff", 415, "UTF-8"),
    ("fake.pdf", b"no PDF header", 415, "PDF"),
    ("binary.txt", b"a\0b", 415, "Binary"),
    ("large.txt", b"x" * (api.MAX_FILE + 1), 413, "2 MiB"),
])
def test_bad_upload(client, runner, filename, content, status, phrase):
    response = client.post("/analyze", data=JOB, files={"file": (filename, content)})
    assert response.status_code == status
    assert phrase in response.json()["detail"]
    runner.assert_not_called()


@pytest.mark.parametrize("resume,status", [("", 422), ("x " * 2001, 413), ("a" * 6001, 413)])
def test_invalid_text(client, runner, resume, status):
    assert client.post("/analyze", json=dict(JOB, resume_text=resume)).status_code == status
    runner.assert_not_called()


def test_requests(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.post("/analyze", json=[]).status_code == 422
    assert client.post("/analyze", content="x").status_code == 415
    assert client.post("/analyze", content="{", headers={"Content-Type": "application/json"}).status_code == 400
    assert client.post("/analyze", data=api.EXAMPLE, files={"file": ("test.txt", b"x")}).status_code == 422


@pytest.mark.parametrize("failure,status", [(completion("bad JSON"), 502),
    (subprocess.TimeoutExpired("model", 60), 503), (OSError("unavailable"), 503)])
def test_retry_exhaustion(client, runner, failure, status):
    runner.side_effect = [failure, failure]
    response = client.post("/analyze", json=api.EXAMPLE)
    assert response.status_code == status
    assert runner.call_count == 2


@pytest.mark.parametrize("code,expected,attempts", [(429, 503, 2), (500, 502, 2), (401, 502, 1), (200, 200, 1)])
def test_hosted_mock(client, monkeypatch, code, expected, attempts):
    monkeypatch.setattr(api, "PROVIDER", "openai")
    monkeypatch.setattr(api, "CONFIG", {"OPENAI_API_KEY": "test-placeholder"})
    payload = {"choices": [{"message": {"content": VALID}}],
               "usage": {"prompt_tokens": 100, "completion_tokens": 50}}
    post = Mock(return_value=httpx.Response(code, json=payload, request=httpx.Request("POST", "https://example.invalid")))
    monkeypatch.setattr(api.httpx, "post", post)
    response = client.post("/analyze", json=api.EXAMPLE)
    assert response.status_code == expected
    assert post.call_count == attempts
    assert "test-placeholder" not in response.text
    if code == 200:
        assert response.json()["estimated_cost_usd"] == 0.0003


def test_job_only_skills_filtered(client, runner):
    record = json.loads(VALID)
    record["skills"] = ["Python", "Tableau", "Excel", "PYTHON"]
    runner.side_effect = [completion(json.dumps(record))]
    response = client.post("/analyze", json=dict(JOB, resume_text="Mira Rao\nSkills\nPython, Excel"))
    assert response.json()["skills"] == ["Python", "Excel"]
    assert response.json()["score"] == 33


def test_blank_pdf(client, runner):
    import io
    from pypdf import PdfWriter

    buffer = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=400)
    writer.write(buffer)
    response = client.post("/analyze", data=JOB, files={"file": ("blank.pdf", buffer.getvalue())})
    assert response.status_code == 422
    assert "OCR" in response.json()["detail"]
    runner.assert_not_called()


def test_unsupported_provider(client, monkeypatch):
    monkeypatch.setattr(api, "PROVIDER", "other")
    assert client.post("/analyze", json=api.EXAMPLE).status_code == 503


def test_missing_hosted_key(client, monkeypatch):
    monkeypatch.setattr(api, "PROVIDER", "openai")
    monkeypatch.setattr(api, "CONFIG", {})
    assert client.post("/analyze", json=api.EXAMPLE).status_code == 503


def test_no_job_skills(client, runner):
    record = json.loads(VALID)
    record["required_skills"] = []
    runner.side_effect = [completion(json.dumps(record))]
    response = client.post("/analyze", json=dict(api.EXAMPLE, job_description="Help wanted"))
    assert response.status_code == 422
