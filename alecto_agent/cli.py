"""Alecto monitor and local llama.cpp product CLI.

Usage:
    alecto init
    alecto doctor
    alecto server --dry-run
    alecto monitor --launch python train.py
"""
from __future__ import annotations

import argparse
import sys

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def _sanitize_process_name(command: str) -> str:
    """Derive a stable report directory name from a command string."""
    import re
    from pathlib import Path

    parts = command.split() if command else []
    if not parts:
        base = "unknown"
    else:
        first = Path(parts[0]).stem.lower()
        if first.startswith("python") and len(parts) > 1:
            candidate = parts[1]
            if candidate.startswith("-") and len(parts) > 2:
                candidate = parts[2]
            base = Path(candidate).stem
        else:
            base = Path(parts[0]).stem

    safe = re.sub(r"[^\w\-.]", "_", base)
    return safe[:80] or "process"


def _send_ntfy_fallback(
    *,
    server: str,
    topic: str,
    title: str,
    message: str,
    priority: int,
    tags: str,
) -> tuple[str, int | None]:
    """Send a direct ntfy notification.

    Returns (result_message, http_status_code_or_None). Notification failure is
    intentionally nonfatal for the monitor.
    """
    import requests

    headers = {
        "Title": title[:256],
        "Priority": str(max(1, min(5, int(priority)))),
    }
    if tags:
        headers["Tags"] = tags

    url = f"{server.rstrip('/')}/{topic}"
    try:
        resp = requests.post(
            url,
            data=message[:4096].encode("utf-8"),
            headers=headers,
            timeout=10,
        )
        resp.raise_for_status()
        return f"Fallback notification sent: {title}", resp.status_code
    except requests.RequestException as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        return f"Fallback notification failed: {exc}", status


def _write_report_fallback(
    *,
    reports_dir: str,
    process_name: str,
    status: str,
    title: str,
    body: str,
) -> str:
    """Write a markdown report."""
    from datetime import datetime, timezone
    from pathlib import Path

    now = datetime.now(timezone.utc)
    ts = now.strftime("%Y%m%d_%H%M%S")
    safe_name = _sanitize_process_name(process_name)
    status_upper = status.strip().upper()
    if status_upper not in ("SUCCESS", "PARTIAL", "WARNING", "CRITICAL", "INFO"):
        status_upper = "INFO"

    proc_dir = Path(reports_dir) / safe_name
    proc_dir.mkdir(parents=True, exist_ok=True)

    filepath = proc_dir / f"{safe_name}_{ts}_{status_upper}.md"
    content = (
        f"# {title}\n\n"
        "| Field | Value |\n"
        "|-------|-------|\n"
        f"| Process | `{process_name}` |\n"
        f"| Status | **{status_upper}** |\n"
        f"| Timestamp | {now.isoformat()} |\n\n"
        f"{body}\n"
    )
    filepath.write_text(content, encoding="utf-8")
    return f"Fallback report written: {filepath}"


def _new_run_id(process_name: str) -> str:
    """Create a readable run directory ID."""
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{_sanitize_process_name(process_name)}_{now}"


def _write_rca_report(*, reports_dir: str, run_id: str, markdown: str) -> str:
    """Write the evidence-backed RCA report for a monitor run."""
    from pathlib import Path

    run_dir = Path(reports_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "rca_report.md"
    path.write_text(markdown, encoding="utf-8")
    return f"RCA report written: {path}"


def _state_payload(state) -> dict:
    return {
        "command": state.command,
        "pid": state.pid,
        "elapsed_s": state.elapsed_s,
        "cpu_pct": state.cpu_pct,
        "rss_bytes": state.rss_bytes,
        "peak_rss_bytes": state.peak_rss_bytes,
        "process_exited": state.process_exited,
        "exit_code": state.exit_code,
        "killed_by_signal": state.killed_by_signal,
        "child_pids": state.child_pids,
        "child_names": state.child_names,
        "network_connections": [str(conn) for conn in state.network_connections],
    }


def _log_payload(log_summary) -> dict:
    return {
        "total_lines": log_summary.total_lines,
        "error_count": log_summary.error_count,
        "warning_count": log_summary.warning_count,
        "test_passes": log_summary.test_passes,
        "test_failures": log_summary.test_failures,
        "test_skipped": getattr(log_summary, "test_skipped", 0),
        "error_lines": log_summary.error_lines[:20],
        "warning_lines": log_summary.warning_lines[:20],
        "tracebacks": log_summary.tracebacks[:5],
        "keyword_hits": log_summary.keyword_hits[:20],
        "metrics": log_summary.metrics,
        "exit_code": log_summary.exit_code,
    }


def _storage_payload(storage) -> dict | None:
    if storage is None:
        return None
    return {
        "path": storage.path,
        "usage_pct": storage.usage_pct,
        "free_bytes": storage.free_bytes,
        "write_rate_bytes_s": storage.write_rate_bytes_s,
        "time_to_full_s": storage.time_to_full_s,
    }


def _events_payload(events) -> list[dict]:
    return [
        {
            "event_type": e.event_type.value if hasattr(e.event_type, "value") else str(e.event_type),
            "severity": e.severity.name if hasattr(e.severity, "name") else str(e.severity),
            "message": e.message,
            "details": getattr(e, "details", {}),
        }
        for e in events
    ]


def _build_monitor_model(backend: str | None = None):
    """Create a lightweight model handle for monitor text generation."""
    backend_norm = (backend or "").lower()
    if backend_norm in {"none", "deterministic", "off"}:
        return None
    try:
        from alecto_agent.models import get_model

        return get_model(backend=backend or "llamacpp")
    except Exception as exc:
        import logging

        logging.getLogger(__name__).warning(
            "Could not initialise LLM model (%s) - monitor will use deterministic fallback.",
            exc,
        )
        return None


def build_monitor_model(backend: str | None = None):
    """Public wrapper for monitor model construction."""
    return _build_monitor_model(backend=backend)


def _parse_llm_response(raw: str) -> tuple[str | None, str | None]:
    """Extract report body and notification from delimited LLM output."""
    report_body = None
    notification = None

    if "===REPORT===" in raw:
        after_report = raw.split("===REPORT===", 1)[1]
        if "===NOTIFICATION===" in after_report:
            report_body = after_report.split("===NOTIFICATION===", 1)[0].strip()
            after_notif = after_report.split("===NOTIFICATION===", 1)[1]
            if "===END===" in after_notif:
                notification = after_notif.split("===END===", 1)[0].strip()
            else:
                notification = after_notif.strip()
        else:
            if "===END===" in after_report:
                report_body = after_report.split("===END===", 1)[0].strip()
            else:
                report_body = after_report.strip()

    return report_body, notification


def _parse_llm_output(raw: str) -> tuple[str | None, str | None]:
    """Parse LLM output and truncate notification text to 300 chars."""
    report, notif = _parse_llm_response(raw)
    if notif and len(notif) > 300:
        truncated = notif[:297]
        last_space = truncated.rfind(" ")
        if last_space > 0:
            truncated = truncated[:last_space]
        notif = truncated + "..."
    return report, notif


def _extract_executive_summary(report: str) -> str | None:
    """Return the first sentence of the Executive Summary section, or None."""
    import re

    match = re.search(r"##\s*Executive Summary\s*\n(.+)", report)
    if not match:
        return None
    text = match.group(1).strip()
    period = text.find(".")
    if period >= 0:
        return text[: period + 1]
    return text


def _generate_report_text(model, observation: str) -> str:
    """Call the LLM to generate a report from an observation string."""
    from alecto_agent.prompts import MONITOR_SYSTEM_PROMPT

    return model.generate_text(
        system_prompt=MONITOR_SYSTEM_PROMPT,
        user_message=observation,
    )


def _generate_rca_report_text(model, observation: str) -> str:
    """Call the LLM to generate an evidence-backed RCA report."""
    from alecto_agent.prompts import RCA_SYSTEM_PROMPT

    return model.generate_text(
        system_prompt=RCA_SYSTEM_PROMPT,
        user_message=observation,
    )


def _build_rca_observation(
    *,
    evidence_records,
    events: list[dict],
    state: dict,
    log_summary: dict,
    storage: dict | None,
    runbooks,
    prior_incidents,
) -> str:
    """Build compact JSON evidence context for RCA generation."""
    import json

    context = {
        "state": state,
        "events": events,
        "log_summary": log_summary,
        "storage": storage,
        "evidence": [
            {
                "id": record.id,
                "type": record.evidence_type,
                "summary": record.summary,
                "severity": record.severity,
                "payload": record.payload,
            }
            for record in evidence_records
        ],
        "matched_runbooks": [
            {
                "name": runbook.name,
                "path": runbook.path,
                "body": runbook.body[:2000],
            }
            for runbook in runbooks
        ],
        "similar_prior_incidents": [
            {
                "run_id": incident.run_id,
                "root_cause_label": incident.root_cause_label,
                "summary": incident.summary,
                "report_path": incident.report_path,
            }
            for incident in prior_incidents
        ],
    }
    return "RCA_EVIDENCE_JSON:\n" + json.dumps(context, indent=2, default=str)


def _llm_rca_report_is_valid(report: str | None, evidence_ids: list[str]) -> bool:
    """Check that an LLM RCA is parseable and grounded in known evidence IDs."""
    if not report:
        return False
    required = [
        "## Summary",
        "## Likely Root Cause",
        "## Supporting Evidence",
        "## Rejected Alternatives",
        "## Next Actions",
        "## Raw Evidence References",
    ]
    if not all(section in report for section in required):
        return False
    return any(evidence_id in report for evidence_id in evidence_ids)


def _normalize_llm_rca_report(report: str | None, evidence_ids: list[str]) -> str | None:
    """Return a valid RCA report from evidence-grounded but loosely formatted LLM text."""
    if not report:
        return None
    report = report.strip()
    if _llm_rca_report_is_valid(report, evidence_ids):
        return report

    cited_ids = [evidence_id for evidence_id in evidence_ids if evidence_id in report]
    if not cited_ids:
        return None

    lower = report.lower()
    if not all(token in lower for token in ("root cause", "evidence", "action")):
        return None

    def clean_line(line: str) -> str:
        return line.strip().strip("-*").strip()

    lines = [clean_line(line) for line in report.splitlines() if clean_line(line)]
    summary = lines[0] if lines else "The local LLM generated an evidence-grounded RCA draft."

    def first_matching(*needles: str) -> str:
        for line in lines:
            line_lower = line.lower()
            if any(needle in line_lower for needle in needles):
                if ":" in line:
                    return line.split(":", 1)[1].strip() or line
                return line
        return "Not stated clearly by the local LLM response."

    likely_root_cause = first_matching("likely root cause", "root cause")
    supporting_evidence = first_matching("supporting evidence", "evidence")
    rejected_alternatives = first_matching("rejected alternatives", "rejected")
    next_actions = first_matching("next actions", "action")

    return "\n".join(
        [
            "# RCA Report",
            "",
            "## Summary",
            summary,
            "",
            "## Likely Root Cause",
            likely_root_cause,
            "",
            "## Supporting Evidence",
            f"- {supporting_evidence}",
            "",
            "## Rejected Alternatives",
            f"- {rejected_alternatives}",
            "",
            "## Next Actions",
            f"- {next_actions}",
            "",
            "## Raw Evidence References",
            *[f"- {evidence_id}" for evidence_id in cited_ids],
            "",
        ]
    )


def _build_monitor_observation(state, filtered_events, log_summary, storage) -> str:
    """Build a structured observation string for LLM analysis."""
    import json

    context: dict = {
        "process": {
            "command": state.command,
            "pid": state.pid,
            "elapsed_s": state.elapsed_s,
            "cpu_pct": state.cpu_pct,
            "rss_bytes": state.rss_bytes,
            "peak_rss_bytes": state.peak_rss_bytes,
            "exited": state.process_exited,
            "exit_code": state.exit_code,
            "child_pids": state.child_pids,
            "network_connections": state.network_connections,
        },
        "events": [
            {
                "severity": e.severity.name,
                "type": e.event_type.value,
                "message": e.message,
                "details": e.details,
            }
            for e in filtered_events
        ],
        "log_summary": {
            "total_lines": log_summary.total_lines,
            "error_count": log_summary.error_count,
            "warning_count": log_summary.warning_count,
            "test_passes": log_summary.test_passes,
            "test_failures": log_summary.test_failures,
            "error_lines": log_summary.error_lines,
            "warning_lines": log_summary.warning_lines,
            "tracebacks": log_summary.tracebacks,
            "keyword_hits": log_summary.keyword_hits,
            "metrics": log_summary.metrics,
        },
    }
    if storage:
        context["storage"] = {
            "path": storage.path,
            "usage_pct": storage.usage_pct,
            "free_bytes": storage.free_bytes,
            "write_rate_bytes_s": storage.write_rate_bytes_s,
        }

    parts: list[str] = ["MONITOR_CONTEXT_JSON:", json.dumps(context, indent=2)]
    if log_summary.error_lines:
        parts.append("")
        parts.extend(log_summary.error_lines)
    parts.extend(["", "RAW_LOG_VIEW:", log_summary.for_llm()])
    return "\n".join(parts)


def _parse_bench_args(raw_args: list[str]):
    parser = argparse.ArgumentParser(prog="alecto bench", description="Benchmark a running llama.cpp-compatible server")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--profile", required=True)
    parser.add_argument("--prompt-set", default="rca")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(raw_args)
    args.mode = "bench"
    return args


def _parse_setup_args(mode: str, raw_args: list[str]):
    if mode == "init":
        parser = argparse.ArgumentParser(prog="alecto init", description="Create project-local Alecto config")
        parser.add_argument("--force", action="store_true")
        parser.add_argument("--model-path", default=None)
        parser.add_argument("--llama-server", default="llama-server")
        parser.add_argument("--gpu-profile", default="auto")
        parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    elif mode == "doctor":
        parser = argparse.ArgumentParser(prog="alecto doctor", description="Inspect local Alecto setup")
    elif mode == "server":
        parser = argparse.ArgumentParser(prog="alecto server", description="Launch a user-installed llama.cpp server")
        parser.add_argument("--dry-run", action="store_true", help="Print the command without starting llama-server")
        parser.add_argument("--llama-server", default=None, help="Path or command for llama-server")
        parser.add_argument("--model", default=None, help="GGUF model path")
        parser.add_argument("--gpu-profile", default=None, help="auto, intel-sycl, nvidia-cuda, amd-rocm, or cpu")
        parser.add_argument("--base-url", default=None)
    else:
        raise ValueError(f"Unsupported setup mode: {mode}")

    args = parser.parse_args(raw_args)
    args.mode = mode
    return args


def _parse_monitor_args(raw_args: list[str]):
    """Parse Alecto monitor arguments."""

    launch_remainder: list[str] | None = None
    if raw_args and raw_args[0] == "run":
        launch_remainder = raw_args[1:]
        raw_args = ["--launch", "__CMD__"]
    elif "--" in raw_args:
        idx = raw_args.index("--")
        launch_remainder = raw_args[idx + 1:]
        raw_args = raw_args[:idx] + ["--launch", "__CMD__"]

    parser = argparse.ArgumentParser(prog="alecto monitor", description="Alecto process monitor")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--launch", nargs="+", help="Command to launch and monitor")
    group.add_argument("--pid", type=int, help="PID of an existing process to attach to")
    group.add_argument("--name", type=str, help="Process name substring to attach to")

    parser.add_argument("--interval", type=float, default=10.0)
    parser.add_argument("--log", action="append", default=[])
    parser.add_argument("--watch-dir", action="append", default=[])
    parser.add_argument("--keyword", action="append", default=[])
    parser.add_argument("--storage-threshold", type=float, default=90.0)
    parser.add_argument("--max-duration", type=float, default=None)
    parser.add_argument("--expected-output", action="append", default=[])
    parser.add_argument("--allow-child-name", action="append", default=[])
    parser.add_argument("--allow-any-child", action="store_true")
    parser.add_argument("--ntfy-topic", default="alecto-monitor")
    parser.add_argument("--ntfy-server", default="https://ntfy.sh")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--model", "-m", default=None, help="Display label for the local model")
    parser.add_argument(
        "--backend",
        "-b",
        default=None,
        choices=("llamacpp", "none", "deterministic", "off"),
        help="Inference backend. Use 'none' for deterministic-only mode.",
    )
    parser.add_argument("--no-dashboard", action="store_true")
    parser.add_argument("--run-id", default=None, help="Override report/evidence run ID")
    parser.add_argument("--runbooks-dir", default="runbooks")
    parser.add_argument("--incident-db", default="data/incidents.db")

    args = parser.parse_args(raw_args)
    if launch_remainder is not None:
        args.launch = launch_remainder
    args.mode = "monitor"
    return args


def _parse_args(argv: list[str] | None = None):
    """Parse Alecto CLI arguments."""
    raw_args = list(argv if argv is not None else sys.argv[1:])
    if not raw_args or raw_args[0] in {"-h", "--help"}:
        parser = argparse.ArgumentParser(
            prog="alecto",
            description="Alecto local monitoring, RCA, and llama.cpp helper",
        )
        parser.add_argument(
            "command",
            nargs="?",
            choices=("init", "doctor", "server", "monitor", "bench", "run"),
            help="Command to run. Use `alecto <command> --help` for command-specific options.",
        )
        parser.print_help()
        raise SystemExit(0)

    command = raw_args[0]
    if command in {"init", "doctor", "server"}:
        return _parse_setup_args(command, raw_args[1:])
    if command == "bench":
        return _parse_bench_args(raw_args[1:])
    if command == "monitor":
        return _parse_monitor_args(raw_args[1:])

    return _parse_monitor_args(raw_args)


def _deterministic_report_body(filtered_events, state, storage) -> str:
    event_lines = [
        f"- [{e.severity.name}] {e.event_type.value}: {e.message}"
        for e in filtered_events
    ]
    body_parts = [
        "## Snapshot",
        f"- PID: {state.pid}",
        f"- Command: `{state.command}`",
        f"- Elapsed: {state.elapsed_s:.0f}s",
        f"- CPU: {state.cpu_pct:.1f}%",
        f"- Peak RSS: {(state.peak_rss_bytes or 0) / 1e6:.1f}MB",
        f"- Exit code: {state.exit_code if state.process_exited else 'running'}",
        "",
        "## Events",
        *event_lines,
    ]
    if storage:
        storage_parts = [
            "",
            "## Storage",
            f"- Path: {storage.path}",
            f"- Used: {storage.usage_pct:.1f}%",
            f"- Free: {storage.free_bytes / 1e9:.1f}GB",
        ]
        if storage.write_rate_bytes_s > 0:
            storage_parts.append(f"- Write rate: {storage.write_rate_bytes_s / 1e6:.1f}MB/s")
        if storage.time_to_full_s is not None:
            storage_parts.append(f"- Time to full: {storage.time_to_full_s:.0f}s")
        body_parts.extend(storage_parts)
    return "\n".join(body_parts)


def _event_notification(filtered_events, state) -> tuple[str, str]:
    primary = filtered_events[0]
    script_name = _sanitize_process_name(state.command or "process")
    title = f"{script_name} | {max(e.severity for e in filtered_events).name}: {primary.event_type.value}"
    msg_parts = [primary.message, f"elapsed={state.elapsed_s:.0f}s"]
    if state.process_exited:
        msg_parts.append(f"exit={state.exit_code}")
    return title, " | ".join(msg_parts)


def _run_monitor(args) -> None:
    import logging
    import os

    from alecto_agent.audit import AuditWriter, EventCoalescer
    from alecto_agent.event_detector import EventType, Severity
    from alecto_agent.evidence import EvidenceWriter
    from alecto_agent.incidents import IncidentMemory
    from alecto_agent.investigator import Investigator
    from alecto_agent.monitor import ProcessMonitor
    from alecto_agent.runbooks import load_runbooks, match_runbooks

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logger = logging.getLogger(__name__)

    resolved_backend = (args.backend or os.environ.get("ALECTO_BACKEND", "llamacpp")).lower()
    model = _build_monitor_model(backend=resolved_backend)
    if model is None:
        logger.warning("Running in deterministic mode (no local LLM analysis).")
    else:
        logger.info("LLM model ready: %s", type(model).__name__)

    backend_health_state = {"down_logged": False}
    audit_writer = AuditWriter()
    event_coalescer = EventCoalescer(window_s=30.0)
    pending_events: list = []
    run_id_holder = {"value": args.run_id}
    evidence_writer_holder = {"value": None}
    incident_memory = IncidentMemory(args.incident_db)
    runbooks = load_runbooks(args.runbooks_dir)
    investigator = Investigator()

    def on_events(events, state, log_summary, storage):
        for event in events:
            logger.info("[%s] %s - %s", event.severity.name, event.event_type.value, event.message)

        max_severity = max(event.severity for event in events)
        has_completion = any(event.severity in (Severity.SUCCESS, Severity.PARTIAL) for event in events)
        if max_severity < Severity.WARNING and not has_completion:
            return {"agent_called": False}

        filtered_events, was_coalesced = event_coalescer.filter(events)
        if not filtered_events:
            logger.debug("All events coalesced (debounced) - skipping cycle.")
            return {"agent_called": False, "coalesced": True}

        exit_types = {EventType.PROCESS_EXITED, EventType.PROCESS_CRASHED}
        has_exit = any(event.event_type in exit_types for event in filtered_events)
        cycle_max_sev = max(event.severity for event in filtered_events)

        if not has_exit and cycle_max_sev < Severity.CRITICAL:
            pending_events.extend(filtered_events)
            logger.info(
                "Buffering %d mid-run event(s) - will include in final exit report.",
                len(filtered_events),
            )
            return {"agent_called": False, "buffered": len(filtered_events)}

        if pending_events:
            filtered_events[:] = list(pending_events) + list(filtered_events)
            pending_events.clear()
            max_severity = max(event.severity for event in filtered_events)

        if not run_id_holder["value"]:
            run_id_holder["value"] = _new_run_id(state.command or "process")
        if evidence_writer_holder["value"] is None:
            evidence_writer_holder["value"] = EvidenceWriter(args.reports_dir, run_id_holder["value"])
        evidence_writer = evidence_writer_holder["value"]

        audit_rec = audit_writer.begin_cycle(filtered_events, state, log_summary, storage)
        audit_rec.coalesced = was_coalesced
        audit_rec.observation_sent = "Evidence IDs are authoritative; see reports run evidence.jsonl."

        outcome = {
            "agent_called": True,
            "backend_ok": False,
            "backend_restart_success": False,
            "fallback_used": False,
            "report_written": False,
            "notification_attempted": False,
        }

        backend_failure = None
        backend_ok = False
        if model is not None:
            from alecto_agent.models import check_backend_health

            backend_ok, backend_msg = check_backend_health(resolved_backend)
            audit_rec.backend_ok = backend_ok
            outcome["backend_ok"] = backend_ok
            if not backend_ok:
                backend_failure = backend_msg
                if not backend_health_state["down_logged"]:
                    logger.warning(
                        "LLM backend unavailable (%s) - using deterministic RCA fallback.",
                        backend_msg,
                    )
                    backend_health_state["down_logged"] = True
            else:
                backend_health_state["down_logged"] = False

        state_data = _state_payload(state)
        log_data = _log_payload(log_summary)
        storage_data = _storage_payload(storage)
        event_data = _events_payload(filtered_events)

        records = []
        records.append(evidence_writer.add("process_metrics", "Process metrics snapshot", state_data))
        records.append(evidence_writer.add("events", f"{len(event_data)} monitor event(s)", {"events": event_data}, severity=max_severity.name))
        records.append(evidence_writer.add("log_findings", f"{log_summary.error_count} error(s), {log_summary.warning_count} warning(s)", log_data))
        if storage_data:
            records.append(evidence_writer.add("storage_state", f"Storage {storage.path}: {storage.usage_pct:.1f}% used", storage_data))
        if state.child_pids:
            records.append(evidence_writer.add("child_processes", f"{len(state.child_pids)} child process(es)", {"child_pids": state.child_pids, "child_names": state.child_names}))
        if state.network_connections:
            records.append(evidence_writer.add("network_connections", f"{len(state.network_connections)} network connection(s)", {"connections": state_data["network_connections"]}))
        if backend_failure:
            records.append(evidence_writer.add("backend_health", "llama.cpp backend unavailable", {"backend": resolved_backend, "message": backend_failure}, severity="WARNING"))

        context_text = "\n".join(record.summary + " " + str(record.payload) for record in records)
        matched_runbooks = match_runbooks(
            runbooks,
            {
                "events": event_data,
                "command": state.command,
                "exit_code": state.exit_code,
                "text": context_text,
                "search_text": "\n".join(
                    [
                        state.command or "",
                        backend_failure or "",
                        *[str(event.get("message", "")) for event in event_data],
                        *[str(line) for line in log_data.get("error_lines", [])],
                        *[str(line) for line in log_data.get("warning_lines", [])],
                        *[str(line) for line in log_data.get("tracebacks", [])],
                        *[str(line) for line in log_data.get("keyword_hits", [])],
                    ]
                ),
                "backend_failure": backend_failure or "",
            },
        )
        for runbook in matched_runbooks:
            records.append(evidence_writer.add("runbook_match", f"Matched runbook: {runbook.name}", {"path": runbook.path, "name": runbook.name}))

        prior_incidents = incident_memory.retrieve_similar(
            events=event_data,
            command=state.command,
            limit=3,
        )
        for incident in prior_incidents:
            records.append(evidence_writer.add("prior_incident", f"Similar prior incident: {incident.run_id}", {"run_id": incident.run_id, "root_cause_label": incident.root_cause_label, "report_path": incident.report_path}))

        deterministic_rca = investigator.investigate(
            evidence=records,
            events=event_data,
            state=state_data,
            log_summary=log_data,
            storage=storage_data,
            runbooks=matched_runbooks,
            prior_incidents=prior_incidents,
            backend_failure=backend_failure,
        )
        rca = deterministic_rca
        report_markdown = deterministic_rca.to_markdown()
        notification_line = deterministic_rca.summary

        evidence_ids = [record.id for record in records]
        rca_observation = _build_rca_observation(
            evidence_records=records,
            events=event_data,
            state=state_data,
            log_summary=log_data,
            storage=storage_data,
            runbooks=matched_runbooks,
            prior_incidents=prior_incidents,
        )
        audit_rec.observation_sent = rca_observation

        if model is not None and backend_ok and backend_failure is None:
            try:
                audit_rec.llm_called = True
                raw_response = _generate_rca_report_text(model, rca_observation)
                audit_rec.llm_raw_response = raw_response
                report_body, llm_notification = _parse_llm_output(raw_response)
                normalized_report = _normalize_llm_rca_report(report_body, evidence_ids)
                if normalized_report:
                    report_markdown = normalized_report
                    notification_line = llm_notification or _extract_executive_summary(report_body) or deterministic_rca.summary
                    audit_rec.used_fallback = False
                    outcome["fallback_used"] = False
                    logger.info("LLM RCA report generated successfully.")
                else:
                    audit_rec.llm_error = "LLM RCA response missing required sections or evidence references"
                    audit_rec.used_fallback = True
                    outcome["fallback_used"] = True
                    logger.warning("LLM RCA response was malformed or ungrounded; using deterministic fallback.")
            except Exception as exc:
                audit_rec.llm_error = str(exc)
                audit_rec.used_fallback = True
                outcome["fallback_used"] = True
                logger.error("LLM RCA generation failed: %s", exc)
        else:
            audit_rec.used_fallback = True
            outcome["fallback_used"] = True

        report_res = _write_rca_report(
            reports_dir=args.reports_dir,
            run_id=run_id_holder["value"],
            markdown=report_markdown,
        )
        logger.info(report_res)
        if "written:" in report_res:
            audit_rec.report_path = report_res.split("written:", 1)[-1].strip()
            outcome["report_written"] = True
        audit_rec.report_status = max_severity.name
        audit_rec.evidence_ids = evidence_ids

        incident_memory.insert(
            run_id=run_id_holder["value"],
            events=event_data,
            root_cause_label=rca.root_cause_label,
            summary=rca.summary,
            evidence_snippets=[record.summary for record in records[:8]],
            report_path=audit_rec.report_path or "",
            profile=args.model or resolved_backend,
            command=state.command,
        )

        title, message = _event_notification(filtered_events, state)
        notif_res, ntfy_status = _send_ntfy_fallback(
            server=args.ntfy_server,
            topic=args.ntfy_topic,
            title=title,
            message=notification_line[:250] or message,
            priority=max_severity.ntfy_priority,
            tags=max_severity.emoji_tag,
        )
        logger.info(notif_res)
        audit_rec.ntfy_http_status = ntfy_status
        audit_rec.ntfy_response = notif_res
        outcome["notification_attempted"] = True
        audit_writer.commit(audit_rec)
        return outcome

    monitor_kwargs = dict(
        interval_s=args.interval,
        log_paths=args.log or None,
        watch_dirs=args.watch_dir or None,
        watch_keywords=args.keyword or None,
        storage_threshold_pct=args.storage_threshold,
        max_duration_s=args.max_duration,
        expected_outputs=args.expected_output or None,
        allowed_child_names=args.allow_child_name or None,
        allow_any_child=args.allow_any_child,
        on_events=on_events,
    )

    if args.launch:
        pm = ProcessMonitor.launch(args.launch, **monitor_kwargs)
    elif args.pid:
        pm = ProcessMonitor.attach(pid=args.pid, **monitor_kwargs)
    else:
        pm = ProcessMonitor.attach(name=args.name, **monitor_kwargs)

    if args.no_dashboard:
        pm.run()
        return

    try:
        from alecto_agent.dashboard import MonitorDashboard

        dash = MonitorDashboard(
            monitor=pm,
            backend=resolved_backend,
            model=args.model or "local",
        )
        dash.run()
    except Exception as exc:
        logger.warning("Dashboard failed to start (%s) - falling back to headless mode.", exc)
        pm.run()


def _run_init(args) -> None:
    from alecto_agent.config import AlectoConfig, write_default_config

    config = AlectoConfig(
        model_path=args.model_path,
        llama_server=args.llama_server,
        gpu_profile=args.gpu_profile,
        base_url=args.base_url,
    )
    path = write_default_config(config=config, force=args.force)
    print(f"Alecto config written: {path}")


def _run_doctor(args) -> None:
    from alecto_agent.config import config_path, load_config
    from alecto_agent.product import discover_models, llama_server_available, resolve_profile, select_model

    config = load_config()
    profile = resolve_profile(config.gpu_profile)
    models = discover_models()
    model = select_model(config)
    server_ok = llama_server_available(config.llama_server)
    cfg_path = config_path()

    print("Alecto doctor")
    print(f"- Config: {cfg_path if cfg_path.exists() else 'not found; defaults in use'}")
    print(f"- GPU profile: {profile.name} ({profile.vendor})")
    print(f"- Profile status: {profile.support_note}")
    print(f"- Detection: {profile.detection}")
    print(f"- llama-server: {config.llama_server} ({'found' if server_ok else 'not found'})")
    print(f"- Base URL: {config.base_url}")
    print(f"- Model: {model if model else 'not found'}")
    print(f"- Discovered GGUF files: {len(models)}")

    if model:
        from alecto_agent.product import build_server_command

        cmd, _ = build_server_command(config=config, profile=profile, model_path=model)
        print("- Generated server command:")
        print("  " + " ".join(cmd))


def _run_server(args) -> None:
    import subprocess
    from dataclasses import replace
    from pathlib import Path

    from alecto_agent.config import load_config
    from alecto_agent.product import build_server_command, llama_server_available, resolve_profile, select_model

    config = load_config()
    if args.llama_server:
        config = replace(config, llama_server=args.llama_server)
    if args.base_url:
        config = replace(config, base_url=args.base_url)

    profile = resolve_profile(args.gpu_profile or config.gpu_profile)
    model = Path(args.model) if args.model else select_model(config)
    if model is None:
        raise SystemExit("No GGUF model found. Put one under ./models or set model_path in .alecto.toml.")
    if not model.exists():
        raise SystemExit(f"Model file not found: {model}")

    cmd, env = build_server_command(config=config, profile=profile, model_path=model)
    print(f"Alecto server profile: {profile.name} ({profile.support_note})")
    print(" ".join(cmd))
    if args.dry_run:
        return
    if not llama_server_available(cmd[0]):
        raise SystemExit(
            "llama-server executable not found: "
            f"{cmd[0]}\n"
            "Install/build llama.cpp's llama-server and put it on PATH, "
            "or set `llama_server` in .alecto.toml, "
            "or pass `alecto server --llama-server <path-to-llama-server.exe>`."
        )
    try:
        raise SystemExit(subprocess.run(cmd, env=env, check=False).returncode)
    except FileNotFoundError as exc:
        raise SystemExit(
            "llama-server executable not found: "
            f"{cmd[0]}\n"
            "Install/build llama.cpp's llama-server and put it on PATH, "
            "or set `llama_server` in .alecto.toml, "
            "or pass `alecto server --llama-server <path-to-llama-server.exe>`."
        ) from exc


def main() -> None:
    args = _parse_args()
    if args.mode == "init":
        _run_init(args)
        return
    if args.mode == "doctor":
        _run_doctor(args)
        return
    if args.mode == "server":
        _run_server(args)
        return
    if args.mode == "bench":
        from alecto_agent.benchmark import run_benchmark

        output_path, summary_path = run_benchmark(
            base_url=args.base_url,
            profile=args.profile,
            prompt_set=args.prompt_set,
            runs=args.runs,
            output=args.output,
        )
        print(f"Benchmark written: {output_path}")
        print(f"Summary written: {summary_path}")
        return
    _run_monitor(args)


if __name__ == "__main__":
    main()

