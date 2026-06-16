from __future__ import annotations

import json

from alecto_agent.benchmark import BenchmarkClient, BenchmarkMeasurement, render_benchmark_summary, run_benchmark


class _Resp:
    def __init__(self, status_code=200, data=None, text=""):
        self.status_code = status_code
        self._data = data or {}
        self.text = text

    def json(self):
        return self._data


def test_benchmark_client_parses_success(monkeypatch):
    def fake_get(url, timeout):
        if url.endswith("/health"):
            return _Resp(200, {})
        return _Resp(200, {"data": [{"id": "model"}]})

    def fake_post(url, json, timeout):
        return _Resp(
            200,
            {
                "choices": [{"message": {"content": "Summary\nRoot cause\nConfidence\nEvidence\nActions"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20},
            },
        )

    monkeypatch.setattr("requests.get", fake_get)
    monkeypatch.setattr("requests.post", fake_post)
    client = BenchmarkClient("http://127.0.0.1:8080/v1")
    assert client.models()["data"][0]["id"] == "model"
    data, latency, error = client.complete("hello")
    assert error is None
    assert data["usage"]["completion_tokens"] == 20
    assert latency >= 0


def test_benchmark_client_handles_server_error(monkeypatch):
    monkeypatch.setattr("requests.post", lambda *a, **k: _Resp(500, text="boom"))
    client = BenchmarkClient()
    data, _, error = client.complete("hello")
    assert data is None
    assert "HTTP 500" in error


def test_run_benchmark_writes_jsonl_and_summary(monkeypatch, tmp_path):
    monkeypatch.setattr("alecto_agent.benchmark._discover_llama_server_rss", lambda: 123)
    monkeypatch.setattr("requests.get", lambda *a, **k: _Resp(200, {"data": [{"id": "model"}]}))
    monkeypatch.setattr(
        "requests.post",
        lambda *a, **k: _Resp(
            200,
            {
                "choices": [{"message": {"content": "Summary\nRoot cause\nConfidence\nEvidence\nActions"}}],
                "usage": {"completion_tokens": 30},
            },
        ),
    )
    output = tmp_path / "bench.jsonl"
    raw_path, summary_path = run_benchmark(
        base_url="http://127.0.0.1:8080",
        profile="current-sycl",
        runs=1,
        output=output,
    )
    lines = raw_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert json.loads(lines[0])["profile"] == "current-sycl"
    assert "Benchmark Summary" in summary_path.read_text(encoding="utf-8")


def test_render_benchmark_summary_failure_rate():
    summary = render_benchmark_summary(
        [
            BenchmarkMeasurement(profile="p", run_index=1, prompt_name="a", base_url="x", http_error="timeout"),
            BenchmarkMeasurement(profile="p", run_index=2, prompt_name="b", base_url="x", wall_clock_latency_s=1.0, report_schema_valid=True),
        ]
    )
    assert "50%" in summary
