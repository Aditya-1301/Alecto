"""XPU_Agents monitor CLI.

This project is intentionally monitoring-first:
- attach to an existing process OR launch and monitor a new process
- detect notable events from process state, logs, storage, and runtime behavior
- generate report + send push notification
- prefer local llama.cpp (Qwen), then optional Gemini fallback, then deterministic fallback
"""
from __future__ import annotations

import argparse
import json
import os
import sys

# Load .env early so GOOGLE_API_KEY and any other secrets are available
# before model/tool constructors read os.environ.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed; fall back to plain env vars

# NOTE: All smolagents / model / tool imports are deferred to inside functions.
# This keeps deterministic monitoring usable even when LLM deps are unavailable.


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
    """Send a direct ntfy notification when LLM tool-calling is unavailable.

    Returns (result_message, http_status_code_or_None).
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
    """Write a deterministic markdown report when LLM tool-calling is unavailable."""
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
        f"| Timestamp | {now.strftime('%Y-%m-%d %H:%M:%S GMT')} |\n\n"
        f"{body}\n"
    )
    filepath.write_text(content, encoding="utf-8")
    return f"Fallback report written: {filepath}"


def _build_monitor_observation(
    *,
    state,
    filtered_events,
    log_summary,
    storage,
) -> str:
    """Build a high-signal structured observation for the monitoring LLM."""

    def _truncate(text: str, limit: int) -> str:
        if len(text) <= limit:
            return text
        return text[:limit].rstrip() + "... (truncated)"

    def _summarize_details(details_obj) -> str:
        try:
            payload = json.dumps(details_obj or {}, ensure_ascii=True, default=str)
        except Exception:
            payload = str(details_obj)
        return _truncate(payload, 800)


    process_snapshot = {
        "command": state.command,
        "pid": state.pid,
        "elapsed_s": round(state.elapsed_s, 2),
        "cpu_pct": round(state.cpu_pct, 2),
        "rss_mb": round((state.rss_bytes or 0) / 1e6, 2),
        "peak_rss_mb": round((state.peak_rss_bytes or 0) / 1e6, 2),
        "process_exited": bool(state.process_exited),
        "exit_code": state.exit_code,
        "child_process_count": len(state.child_pids),
        "network_connection_count": len(state.network_connections),
    }

    event_items = []
    for e in filtered_events:
        event_items.append(
            {
                "severity": e.severity.name,
                "event_type": e.event_type.value,
                "message": e.message,
                "details": _summarize_details(getattr(e, "details", {}) or {}),
            }
        )

    log_summary_struct = {
        "total_lines": getattr(log_summary, "total_lines", 0),
        "error_count": getattr(log_summary, "error_count", 0),
        "warning_count": getattr(log_summary, "warning_count", 0),
        "test_passes": getattr(log_summary, "test_passes", 0),
        "test_failures": getattr(log_summary, "test_failures", 0),
        "test_skipped": getattr(log_summary, "test_skipped", 0),
        "exit_code_hint": getattr(log_summary, "exit_code", None),
        "keyword_hits": getattr(log_summary, "keyword_hits", [])[:10],
        "metrics": getattr(log_summary, "metrics", {}),
        "progress": {
            "current": getattr(getattr(log_summary, "progress", None), "current", 0),
            "total": getattr(getattr(log_summary, "progress", None), "total", 0),
            "pct": round(getattr(getattr(log_summary, "progress", None), "pct", 0.0), 2),
        },
        "sample_error_lines": [
            _truncate(str(x), 400) for x in ((getattr(log_summary, "error_lines", []) or [])[:3])
        ],
        "sample_warning_lines": [
            _truncate(str(x), 400) for x in ((getattr(log_summary, "warning_lines", []) or [])[:3])
        ],
        "sample_tracebacks": [
            _truncate(str(x), 500) for x in ((getattr(log_summary, "tracebacks", []) or [])[:1])
        ],
    }

    storage_struct = None
    if storage:
        storage_struct = {
            "path": storage.path,
            "usage_pct": round(storage.usage_pct, 2),
            "free_gb": round(storage.free_bytes / 1e9, 3),
            "write_rate_kb_s": round(storage.write_rate_bytes_s / 1024.0, 2),
        }

    raw_log_view = log_summary.for_llm() if log_summary else "(no log data)"
    raw_log_view = _truncate(raw_log_view, 3000)

    sections = [
        "MONITOR_CONTEXT_JSON:",
        json.dumps(
            {
                "process": process_snapshot,
                "events": event_items,
                "log_summary": log_summary_struct,
                "storage": storage_struct,
            },
            ensure_ascii=True,
            default=str,
            indent=2,
        ),
        "",
        "RAW_LOG_VIEW:",
        raw_log_view,
    ]
    return "\n".join(sections)


def _parse_llm_output(text: str) -> tuple[str | None, str | None]:
    """Parse combined LLM output with ===REPORT=== and ===NOTIFICATION=== delimiters.

    Returns (report_body, notification_brief).
    Returns (None, None) if ===REPORT=== marker is missing (treat as full failure).
    """
    import re

    # Try to find both sections
    report_m = re.search(
        r"===REPORT===\s*\n(.*?)(?=\n===NOTIFICATION===)", text, re.DOTALL
    )
    if report_m:
        report_body = report_m.group(1).strip() or None
        notif_m = re.search(
            r"===NOTIFICATION===\s*\n(.*?)(?=\n===END===|\Z)", text, re.DOTALL
        )
        notification_brief = None
        if notif_m:
            raw = notif_m.group(1).strip()
            if raw:
                line = raw.split("\n")[0].strip()
                if len(line) > 300:
                    # truncate at word boundary
                    line = line[:297].rsplit(" ", 1)[0] + "..."
                notification_brief = line
        return report_body, notification_brief

    # No NOTIFICATION section — try report-only
    report_m = re.search(
        r"===REPORT===\s*\n(.*?)(?=\n===END===|\Z)", text, re.DOTALL
    )
    if report_m:
        return report_m.group(1).strip() or None, None

    return None, None


def _extract_executive_summary(report_body: str, max_chars: int = 300) -> str | None:
    """Extract first sentence of Executive Summary for notification fallback."""
    import re

    m = re.search(
        r"##\s*Executive Summary\s*\n+(.*?)(?=\n##|\Z)", report_body, re.DOTALL
    )
    if not m:
        return None
    text = m.group(1).strip()
    if not text:
        return None
    # Take first sentence
    for end in (". ", ".\n"):
        idx = text.find(end)
        if idx >= 0:
            text = text[: idx + 1]
            break
    return text[:max_chars]


def _generate_report_text(model, observation: str) -> str:
    """Single LLM call: observation → combined report + notification text.

    Uses the model's generate_text() method (works for both LlamaCppHandle
    and GeminiModel). Returns raw text containing ===REPORT=== / ===NOTIFICATION===
    delimiters for parsing by _parse_llm_output().
    """
    from src.prompts import MONITOR_SYSTEM_PROMPT

    return model.generate_text(
        system_prompt=MONITOR_SYSTEM_PROMPT,
        user_message=observation,
    )


def build_monitor_model(
    *,
    backend: str,
    gemini_model: str = "gemini-2.5-flash-lite",
):
    """Build a lightweight model handle for text generation (no agent, no tools).

    Returns a LlamaCppHandle or GeminiModel, or None if initialisation fails.
    """
    try:
        from src.models import get_model
    except ImportError as exc:
        import logging
        logging.getLogger(__name__).warning(
            "Model dependencies not available (%s) — monitor will run deterministic-only.", exc
        )
        return None

    try:
        return get_model(backend=backend, gemini_model=gemini_model)
    except Exception as exc:
        import logging
        logging.getLogger(__name__).warning(
            "Could not initialize %s monitor model (%s).", backend, exc
        )
        return None


def _has_gemini_key() -> bool:
    return bool(os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"))


def _parse_args() -> argparse.Namespace:
    argv = sys.argv[1:]
    # Backward compatibility for old command shape:
    # python -m src.agent_core monitor --launch ...
    if argv and argv[0] == "monitor":
        argv = argv[1:]

    parser = argparse.ArgumentParser(
        description="XPU_Agents monitor CLI (attach or launch)",
        epilog="Examples: --launch python train.py   OR   --pid 12345",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--launch", nargs="+", help="Command to launch and monitor")
    group.add_argument("--pid", type=int, help="PID of an existing process to attach to")
    group.add_argument("--name", type=str, help="Process name to find and attach to")
    parser.add_argument("--interval", type=float, default=10.0, help="Polling interval in seconds (default: 10)")
    parser.add_argument("--log", action="append", default=[], help="Log file path to watch (repeatable)")
    parser.add_argument("--watch-dir", action="append", default=[], help="Directory to monitor for disk usage (repeatable)")
    parser.add_argument("--keyword", action="append", default=[], help="Watch keyword in logs (repeatable)")
    parser.add_argument("--storage-threshold", type=float, default=90.0, help="Disk usage %% alert threshold (default: 90)")
    parser.add_argument("--max-duration", type=float, default=None, help="Max expected duration in seconds")
    parser.add_argument("--expected-output", action="append", default=[], help="Expected output file (repeatable)")
    parser.add_argument(
        "--allow-child-name", action="append", default=[],
        help="Allowed child process name (repeatable, case-insensitive). Use '*' to allow any child.",
    )
    parser.add_argument(
        "--allow-any-child", action="store_true",
        help="Allow any spawned child process (disable SUBPROCESS_SPAWNED warnings).",
    )
    parser.add_argument("--ntfy-topic", default="xpu-monitor", help="ntfy.sh topic (default: xpu-monitor)")
    parser.add_argument("--ntfy-server", default="https://ntfy.sh", help="ntfy server URL")
    parser.add_argument("--reports-dir", default="reports", help="Report output directory (default: reports)")
    parser.add_argument("--no-dashboard", action="store_true", help="Disable live dashboard (log-only mode)")
    parser.add_argument(
        "--llm-mode",
        choices=["local", "gemini", "local-then-gemini", "deterministic"],
        default="local-then-gemini",
        help="LLM strategy: local only, Gemini only, local+Gemini fallback, or deterministic-only",
    )
    parser.add_argument(
        "--gemini-model",
        default=os.environ.get("XPUAGENTS_GEMINI_MODEL", "gemini-2.5-flash-lite"),
        help=(
            "Gemini model id for gemini/local-then-gemini modes "
            "(e.g. gemini-2.5-flash-lite or gemini-2.5-flash)."
        ),
    )

    args = parser.parse_args(argv)
    if args.launch is not None and len(args.launch) == 0:
        parser.error("--launch requires a command after it (example: --launch python train.py)")
    return args


def main():
    _run_monitor_mode(_parse_args())


# ── Monitor mode ──────────────────────────────────────────────────────────────

def _run_monitor_mode(args: argparse.Namespace):
    """Run monitor with deterministic pipeline: LLM generates text, Python orchestrates."""
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logger = logging.getLogger(__name__)

    from src.event_detector import Severity
    from src.monitor import ProcessMonitor
    from src.audit import AuditWriter, EventCoalescer
    from src.models import check_backend_health, try_restart_llamacpp_server

    # Build lightweight model handles (no agent, no tools)
    local_model = None
    gemini_model = None
    if args.llm_mode in ("local", "local-then-gemini"):
        local_model = build_monitor_model(
            backend="llamacpp",
            gemini_model=args.gemini_model,
        )
    if args.llm_mode in ("gemini", "local-then-gemini") and _has_gemini_key():
        gemini_model = build_monitor_model(
            backend="gemini",
            gemini_model=args.gemini_model,
        )

    if local_model is None and gemini_model is None and args.llm_mode != "deterministic":
        logger.warning("No LLM available. Running deterministic-only mode.")

    backend_health_state = {"down_logged": False}
    audit_writer = AuditWriter()
    event_coalescer = EventCoalescer(window_s=30.0)

    # Will be linked to the dashboard's DashboardState (if dashboard is used)
    dashboard_state = None

    def _update_dashboard(audit_rec):
        """Push audit results into the dashboard state (if attached)."""
        if dashboard_state is None:
            return
        dashboard_state.backend_ok = audit_rec.backend_ok
        if audit_rec.report_path:
            dashboard_state.reports_written += 1
        if audit_rec.ntfy_http_status is not None:
            dashboard_state.notifications_sent += 1
        if audit_rec.used_fallback:
            dashboard_state.fallback_calls += 1
        if getattr(audit_rec, "backend_restart_attempted", False):
            dashboard_state.restarts += 1

    def _build_deterministic_report(state, filtered_events, log_summary, storage):
        """Build a plain markdown report body without LLM."""
        event_lines = [
            f"- [{e.severity.name}] {e.event_type.value}: {e.message}"
            for e in filtered_events
        ]
        parts = [
            "## Snapshot",
            f"- PID: {state.pid}",
            f"- Command: `{state.command}`",
            f"- Elapsed: {state.elapsed_s:.0f}s",
            f"- CPU: {state.cpu_pct:.1f}%",
            f"- RSS: {(state.rss_bytes or 0) / 1e6:.1f}MB",
            f"- Exit code: {state.exit_code if state.process_exited else 'running'}",
            "",
            "## Events",
            *event_lines,
        ]
        if storage:
            parts.extend([
                "",
                "## Storage",
                f"- Path: {storage.path}",
                f"- Used: {storage.usage_pct:.1f}%",
                f"- Free: {storage.free_bytes / 1e9:.1f}GB",
            ])
        if log_summary:
            error_lines = getattr(log_summary, "error_lines", []) or []
            tracebacks = getattr(log_summary, "tracebacks", []) or []
            if error_lines or tracebacks:
                parts.extend(["", "## Log Excerpts"])
                for line in error_lines[:5]:
                    parts.append(f"- `{str(line)[:200]}`")
                for tb in tracebacks[:2]:
                    parts.append(f"\n```\n{str(tb)[:500]}\n```")
        return "\n".join(parts)

    def _build_notification_message(state, filtered_events, max_severity):
        """Build a deterministic notification title + message (no LLM needed)."""
        process_name = _sanitize_process_name(state.command or "process")
        primary = filtered_events[0]
        title = f"{max_severity.name}: {process_name} {primary.event_type.value}"
        msg_parts = [
            f"{state.command or 'process'} (PID {state.pid})",
            primary.message,
            f"elapsed={state.elapsed_s:.0f}s",
        ]
        if state.process_exited:
            msg_parts.append(f"exit={state.exit_code}")
        message = " | ".join(msg_parts)
        return title, message

    def on_events(events, state, log_summary, storage):
        """Pipeline: gather context → single LLM call → parse report+notification → save → send.

        Fallback rules (both report AND notification come from the same source):
        1. LLM succeeds + both sections parsed → LLM report + LLM notification brief
        2. LLM succeeds + notification missing → LLM report + Executive Summary extract
        3. LLM fails or parse returns None → deterministic report + deterministic notification
        """
        import logging as _log
        _logger = _log.getLogger(__name__)
        for e in events:
            _logger.info("[%s] %s - %s", e.severity.name, e.event_type.value, e.message)
        max_severity = max(e.severity for e in events)
        has_completion = any(
            e.severity in (Severity.SUCCESS, Severity.PARTIAL) for e in events
        )
        if max_severity < Severity.WARNING and not has_completion:
            return  # INFO-only cycle, skip

        # -- Event coalescing --
        filtered_events, was_coalesced = event_coalescer.filter(events)
        if not filtered_events:
            _logger.debug("All events coalesced (debounced) - skipping cycle.")
            return

        # -- Begin audit record --
        audit_rec = audit_writer.begin_cycle(filtered_events, state, log_summary, storage)
        audit_rec.coalesced = was_coalesced

        # Step 1: Build structured observation context
        observation = _build_monitor_observation(
            state=state,
            filtered_events=filtered_events,
            log_summary=log_summary,
            storage=storage,
        )
        audit_rec.observation_sent = observation

        # Step 2: Single LLM call → parse into report_body + notification_brief
        report_body = None
        notification_brief = None
        llm_succeeded = False

        if args.llm_mode in ("local", "local-then-gemini") and local_model is not None:
            backend_ok, backend_msg = check_backend_health("llamacpp")
            audit_rec.backend_ok = backend_ok

            if not backend_ok:
                _logger.warning("llama.cpp backend down (%s) - attempting restart...", backend_msg)
                audit_rec.backend_restart_attempted = True
                restart_ok, restart_msg = try_restart_llamacpp_server()
                audit_rec.backend_restart_success = restart_ok
                if restart_ok:
                    _logger.info("llama.cpp restarted: %s", restart_msg)
                    backend_ok = True
                    audit_rec.backend_ok = True
                else:
                    _logger.warning("llama.cpp restart failed: %s", restart_msg)

            if not backend_ok and not backend_health_state["down_logged"]:
                _logger.warning("Local LLM unavailable; will try fallback path.")
                backend_health_state["down_logged"] = True
            if backend_ok:
                backend_health_state["down_logged"] = False
                try:
                    audit_rec.llm_called = True
                    raw_output = _generate_report_text(local_model, observation)
                    report_body, notification_brief = _parse_llm_output(raw_output)
                    if report_body is not None:
                        llm_succeeded = True
                    else:
                        _logger.warning("Local LLM output missing ===REPORT=== delimiters")
                        audit_rec.llm_error = "Missing ===REPORT=== delimiters in output"
                except Exception as exc:
                    _logger.error("Local LLM text generation failed: %s", exc)
                    audit_rec.llm_error = str(exc)

        if not llm_succeeded and args.llm_mode in ("gemini", "local-then-gemini") and gemini_model is not None:
            try:
                audit_rec.llm_called = True
                raw_output = _generate_report_text(gemini_model, observation)
                report_body, notification_brief = _parse_llm_output(raw_output)
                if report_body is not None:
                    llm_succeeded = True
                    audit_rec.backend_ok = True
                else:
                    _logger.warning("Gemini output missing ===REPORT=== delimiters")
                    audit_rec.llm_error = (
                        f"{audit_rec.llm_error or ''} | gemini: missing delimiters".strip(" |")
                    )
            except Exception as exc:
                _logger.error("Gemini text generation failed: %s", exc)
                audit_rec.llm_error = f"{audit_rec.llm_error or ''} | gemini: {exc}".strip(" |")

        # Case 2: LLM report succeeded but notification brief missing → extract from summary
        if llm_succeeded and notification_brief is None:
            notification_brief = _extract_executive_summary(report_body)

        # Case 3: Full deterministic fallback (both report AND notification)
        if not llm_succeeded:
            audit_rec.used_fallback = True
            report_body = _build_deterministic_report(state, filtered_events, log_summary, storage)
            notification_brief = None  # force deterministic notification below

        # Step 3: Save report to disk
        report_res = _write_report_fallback(
            reports_dir=args.reports_dir,
            process_name=state.command or "process",
            status=max_severity.name,
            title="Monitor event summary",
            body=report_body,
        )
        _logger.info(report_res)
        if "written:" in report_res:
            audit_rec.report_path = report_res.split("written:", 1)[-1].strip()
        audit_rec.report_status = max_severity.name

        # Step 4: Send notification
        # Title is ALWAYS deterministic (structural metadata)
        ntfy_title, ntfy_det_message = _build_notification_message(
            state, filtered_events, max_severity
        )
        # Message body: LLM notification_brief if available, else deterministic
        ntfy_message = notification_brief if notification_brief else ntfy_det_message
        notif_res, ntfy_status = _send_ntfy_fallback(
            server=args.ntfy_server,
            topic=args.ntfy_topic,
            title=ntfy_title,
            message=ntfy_message,
            priority=max_severity.ntfy_priority,
            tags=max_severity.emoji_tag,
        )
        _logger.info(notif_res)
        audit_rec.ntfy_http_status = ntfy_status
        audit_rec.ntfy_response = notif_res

        _update_dashboard(audit_rec)
        audit_writer.commit(audit_rec)

    # -- Build and launch monitor --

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

    use_dashboard = sys.stdout.isatty() and not args.no_dashboard

    if use_dashboard:
        from src.dashboard import MonitorDashboard
        dash_backend = "deterministic"
        dash_model = "deterministic"
        if args.llm_mode == "local":
            dash_backend = "llamacpp"
            dash_model = "qwen"
        elif args.llm_mode == "gemini":
            dash_backend = "gemini"
            dash_model = "gemini"
        elif args.llm_mode == "local-then-gemini":
            dash_backend = "llamacpp→gemini"
            dash_model = "qwen/gemini"
        dash = MonitorDashboard(pm, backend=dash_backend, model=dash_model)
        dashboard_state = dash.ds  # link closure to dashboard state
        dash.run()
    else:
        pm.run()


if __name__ == "__main__":
    main()
