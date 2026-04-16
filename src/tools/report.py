"""Structured markdown report writer.

Writes per-process reports under ``reports/<process_name>/`` with naming
convention ``{process}_{timestamp}_{STATUS}.md``.
"""

from __future__ import annotations

import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from smolagents import Tool


def _sanitize_name(name: str) -> str:
    """Turn a process command into a safe directory/file name."""
    name = name.strip()
    parts = name.split() if name else []
    if not parts:
        base = "unknown"
    else:
        # Prefer script/module name when command starts with a Python interpreter.
        first = Path(parts[0]).stem.lower()
        if first.startswith("python") and len(parts) > 1:
            candidate = parts[1]
            # Skip flags such as "-m" / "-u" and use the next argument when present.
            if candidate.startswith("-") and len(parts) > 2:
                candidate = parts[2]
            base = Path(candidate).stem
        else:
            base = Path(parts[0]).stem
    name = base
    name = re.sub(r"[^\w\-.]", "_", name)
    return name[:80] or "process"


class ReportWriterTool(Tool):
    name = "write_report"
    description = (
        "Write a structured Markdown report for a monitored process event. "
        "Reports are written to the reports directory, one subfolder per process."
    )
    inputs = {
        "process_name": {
            "type": "string",
            "description": "Process command or label (e.g. 'python train.py')",
            "nullable": True,
        },
        "status": {
            "type": "string",
            "description": "Event status: SUCCESS | PARTIAL | WARNING | CRITICAL | INFO",
            "nullable": True,
        },
        "title": {
            "type": "string",
            "description": "Report title (e.g. 'Training Run Completed')",
            "nullable": True,
        },
        "body": {
            "type": "string",
            "description": "Full markdown body of the report",
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(self, reports_dir: str = "reports", **kwargs):
        super().__init__(**kwargs)
        self._reports_dir = Path(reports_dir)

    def forward(
        self,
        process_name: str = "process",
        status: str = "INFO",
        title: str = "Monitor event summary",
        body: str = "",
    ) -> str:
        now = datetime.now(timezone.utc)
        ts = now.strftime("%Y%m%d_%H%M%S")
        safe_name = _sanitize_name(process_name)
        status_upper = status.strip().upper()

        if status_upper not in ("SUCCESS", "PARTIAL", "WARNING", "CRITICAL", "INFO"):
            status_upper = "INFO"

        # Create directory
        proc_dir = self._reports_dir / safe_name
        proc_dir.mkdir(parents=True, exist_ok=True)

        filename = f"{safe_name}_{ts}_{status_upper}.md"
        filepath = proc_dir / filename

        # Build report
        header = self._build_header(title, process_name, status_upper, now)
        normalized_body = self._normalize_body(body)
        content = f"{header}\n\n{normalized_body}\n"

        filepath.write_text(content, encoding="utf-8")
        return f"Report written: {filepath}"

    def _normalize_body(self, body: str) -> str:
        """Ensure the report body is substantive and follows the required sections."""
        text = (body or "").strip()
        if not text:
            text = "No analysis provided by model."

        required_sections = [
            "## Executive Summary",
            "## What Happened (Timeline)",
            "## Evidence",
            "## Likely Root Cause",
            "## Impact",
            "## Recommended Actions (Next 15 Minutes)",
            "## Follow-up Prevention",
        ]

        # If model output is thin or misses structure, scaffold it while preserving content.
        missing = [h for h in required_sections if h not in text]
        if len(text) < 300 or missing:
            summary_line = text.splitlines()[0].strip() if text else "No summary provided."
            evidence_line = text if len(text) < 700 else text[:700].rstrip() + "..."
            return "\n\n".join(
                [
                    "## Executive Summary\n" + summary_line,
                    "## What Happened (Timeline)\n- See observation context for event order and timing.",
                    "## Evidence\n- " + evidence_line.replace("\n", "\n- "),
                    "## Likely Root Cause\n- Primary hypothesis: insufficient evidence to determine confidently from this run.\n- Confidence: low",
                    "## Impact\n- Impact should be derived from process exit state, severity, and affected outputs.",
                    "## Recommended Actions (Next 15 Minutes)\n1. Reproduce with verbose logging enabled.\n2. Validate failing metric or error line against recent code changes.\n3. Re-run workload after fix and compare key metrics.",
                    "## Follow-up Prevention\n- Add alert thresholds and regression checks for this failure mode.",
                ]
            )

        return text

    def _build_header(
        self,
        title: str,
        process_name: str,
        status: str,
        timestamp: datetime,
    ) -> str:
        emoji = {
            "SUCCESS": "✅",
            "PARTIAL": "⚠️",
            "WARNING": "🟡",
            "CRITICAL": "🔴",
            "INFO": "ℹ️",
        }.get(status, "📝")

        return (
            f"# {emoji} {title}\n\n"
            f"| Field | Value |\n"
            f"|-------|-------|\n"
            f"| Process | `{process_name}` |\n"
            f"| Status | **{status}** |\n"
            f"| Timestamp | {timestamp.isoformat()} |\n"
        )
