"""Benchmark an already-running llama.cpp-compatible server."""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil
import requests

from alecto_agent.investigator import RCAReport


BUILTIN_PROMPTS = {
    "rca": [
        "Create an RCA for a Python test process that exited 1 after AssertionError in flaky_tests.py.",
        "Create an RCA for a local llama.cpp monitor event where logs show CUDA out of memory.",
        "Create an RCA for storage pressure: D:/ reached 96 percent used during checkpoint writes.",
    ]
}


@dataclass
class BenchmarkMeasurement:
    profile: str
    run_index: int
    prompt_name: str
    base_url: str
    health_latency_s: float | None = None
    model_metadata: dict[str, Any] = field(default_factory=dict)
    wall_clock_latency_s: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    tokens_per_second: float | None = None
    first_token_latency_s: float | None = None
    http_error: str | None = None
    parse_success: bool = False
    report_schema_valid: bool = False
    llama_server_rss_bytes: int | None = None
    gpu: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, default=str)


def _normalize_base_url(base_url: str) -> str:
    value = base_url.rstrip("/")
    if value.endswith("/v1"):
        value = value[:-3]
    return value


def _discover_llama_server_rss() -> int | None:
    for proc in psutil.process_iter(["name", "memory_info"]):
        try:
            name = (proc.info.get("name") or "").lower()
            if "llama-server" in name or name == "llama-server.exe":
                mem = proc.info.get("memory_info")
                return getattr(mem, "rss", None)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return None


def _parse_report_schema(text: str) -> tuple[bool, bool]:
    parse_success = bool(text.strip())
    report = RCAReport(
        summary="x" if "summary" in text.lower() else "",
        likely_root_cause="x" if "root" in text.lower() else "",
        confidence="x" if "confidence" in text.lower() else "",
        supporting_evidence=["x"] if "evidence" in text.lower() else [],
        next_actions=["x"] if "action" in text.lower() else [],
        raw_evidence_refs=["x"] if "evidence" in text.lower() else [],
    )
    return parse_success, report.schema_valid()


class BenchmarkClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8080", timeout_s: int = 120):
        self.base_url = _normalize_base_url(base_url)
        self.timeout_s = timeout_s

    def health(self) -> tuple[float | None, str | None]:
        start = time.perf_counter()
        try:
            response = requests.get(f"{self.base_url}/health", timeout=5)
            latency = time.perf_counter() - start
            if response.status_code == 200:
                return latency, None
            return latency, f"HTTP {response.status_code}"
        except requests.RequestException as exc:
            return None, str(exc)

    def models(self) -> dict[str, Any]:
        try:
            response = requests.get(f"{self.base_url}/v1/models", timeout=5)
            if response.status_code == 200:
                return response.json()
        except requests.RequestException:
            pass
        return {}

    def complete(self, prompt: str) -> tuple[dict[str, Any] | None, float, str | None]:
        body = {
            "model": "default",
            "messages": [
                {"role": "system", "content": "Return a concise RCA report with summary, root cause, confidence, evidence, actions."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
            "max_tokens": 500,
            "stream": False,
        }
        start = time.perf_counter()
        try:
            response = requests.post(f"{self.base_url}/v1/chat/completions", json=body, timeout=self.timeout_s)
            latency = time.perf_counter() - start
            if response.status_code >= 400:
                return None, latency, f"HTTP {response.status_code}: {response.text[:200]}"
            return response.json(), latency, None
        except requests.RequestException as exc:
            return None, time.perf_counter() - start, str(exc)


def run_benchmark(
    *,
    base_url: str,
    profile: str,
    prompt_set: str = "rca",
    runs: int = 3,
    output: str | Path | None = None,
) -> tuple[Path, Path]:
    prompts = BUILTIN_PROMPTS.get(prompt_set)
    if not prompts:
        raise ValueError(f"Unknown prompt set '{prompt_set}'")

    if output is None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output_path = Path("reports") / "benchmarks" / f"{ts}.jsonl"
    else:
        output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = output_path.with_suffix(".md")

    client = BenchmarkClient(base_url=base_url)
    metadata = client.models()
    measurements: list[BenchmarkMeasurement] = []

    with open(output_path, "w", encoding="utf-8") as f:
        for run_index in range(1, runs + 1):
            for prompt_index, prompt in enumerate(prompts, start=1):
                health_latency, health_error = client.health()
                measurement = BenchmarkMeasurement(
                    profile=profile,
                    run_index=run_index,
                    prompt_name=f"{prompt_set}-{prompt_index}",
                    base_url=_normalize_base_url(base_url),
                    health_latency_s=health_latency,
                    model_metadata=metadata,
                    llama_server_rss_bytes=_discover_llama_server_rss(),
                )
                if health_error:
                    measurement.http_error = f"health: {health_error}"
                else:
                    data, latency, error = client.complete(prompt)
                    measurement.wall_clock_latency_s = latency
                    measurement.http_error = error
                    if data:
                        usage = data.get("usage", {})
                        measurement.prompt_tokens = usage.get("prompt_tokens")
                        measurement.completion_tokens = usage.get("completion_tokens")
                        content = (
                            data.get("choices", [{}])[0]
                            .get("message", {})
                            .get("content", "")
                        )
                        measurement.parse_success, measurement.report_schema_valid = _parse_report_schema(content)
                        if measurement.completion_tokens and latency > 0:
                            measurement.tokens_per_second = measurement.completion_tokens / latency
                measurements.append(measurement)
                f.write(measurement.to_json() + "\n")

    summary_path.write_text(render_benchmark_summary(measurements), encoding="utf-8")
    return output_path, summary_path


def render_benchmark_summary(measurements: list[BenchmarkMeasurement]) -> str:
    by_profile: dict[str, list[BenchmarkMeasurement]] = {}
    for measurement in measurements:
        by_profile.setdefault(measurement.profile, []).append(measurement)

    lines = ["# Benchmark Summary", ""]
    lines.append("| Profile | Runs | Failure Rate | Median Latency | Median Tok/s | Valid Reports | RSS |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for profile, items in sorted(by_profile.items()):
        failures = sum(1 for item in items if item.http_error)
        latencies = [item.wall_clock_latency_s for item in items if item.wall_clock_latency_s is not None]
        tps = [item.tokens_per_second for item in items if item.tokens_per_second is not None]
        rss = [item.llama_server_rss_bytes for item in items if item.llama_server_rss_bytes is not None]
        valid = sum(1 for item in items if item.report_schema_valid)
        lines.append(
            f"| {profile} | {len(items)} | {failures / max(len(items), 1):.0%} | "
            f"{statistics.median(latencies):.3f}s" if latencies else f"| {profile} | {len(items)} | {failures / max(len(items), 1):.0%} | n/a"
        )
        if latencies:
            lines[-1] += (
                f" | {statistics.median(tps):.2f}" if tps else " | n/a"
            )
            lines[-1] += f" | {valid}/{len(items)}"
            lines[-1] += f" | {int(statistics.median(rss))}" if rss else " | n/a"
            lines[-1] += " |"
        else:
            lines[-1] += f" | n/a | {valid}/{len(items)} | n/a |"
    lines.append("")
    lines.append("This benchmark records observed RCA-workload behavior only; it does not assume a cache or quantization setting is beneficial.")
    return "\n".join(lines)

