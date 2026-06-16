"""Deterministic local RCA investigator."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from alecto_agent.evidence import EvidenceRecord
from alecto_agent.runbooks import Runbook


@dataclass
class RCAReport:
    summary: str
    likely_root_cause: str
    confidence: str
    supporting_evidence: list[str] = field(default_factory=list)
    rejected_alternatives: list[str] = field(default_factory=list)
    next_actions: list[str] = field(default_factory=list)
    raw_evidence_refs: list[str] = field(default_factory=list)
    root_cause_label: str = "undetermined"

    def to_markdown(self) -> str:
        def lines(items: list[str]) -> str:
            return "\n".join(f"- {item}" for item in items) if items else "- None"

        return "\n".join(
            [
                "# RCA Report",
                "",
                "## Summary",
                self.summary,
                "",
                "## Likely Root Cause",
                self.likely_root_cause,
                "",
                "## Confidence",
                self.confidence,
                "",
                "## Supporting Evidence",
                lines(self.supporting_evidence),
                "",
                "## Rejected Alternatives",
                lines(self.rejected_alternatives),
                "",
                "## Next Actions",
                lines(self.next_actions),
                "",
                "## Raw Evidence References",
                lines(self.raw_evidence_refs),
                "",
            ]
        )

    def schema_valid(self) -> bool:
        required = [
            self.summary,
            self.likely_root_cause,
            self.confidence,
            self.supporting_evidence,
            self.next_actions,
            self.raw_evidence_refs,
        ]
        return all(bool(item) for item in required)


class Investigator:
    """Build an evidence-backed RCA from local monitor facts."""

    def investigate(
        self,
        *,
        evidence: list[EvidenceRecord],
        events: list[dict[str, Any]],
        state: dict[str, Any],
        log_summary: dict[str, Any] | None = None,
        storage: dict[str, Any] | None = None,
        runbooks: list[Runbook] | None = None,
        prior_incidents: list[Any] | None = None,
        backend_failure: str | None = None,
    ) -> RCAReport:
        log_summary = log_summary or {}
        storage = storage or {}
        runbooks = runbooks or []
        prior_incidents = prior_incidents or []
        event_types = {str(e.get("event_type", "")) for e in events}
        exit_code = state.get("exit_code")
        command = state.get("command") or "process"
        evidence_refs = [record.id for record in evidence]
        supporting = [f"{record.id}: {record.summary}" for record in evidence[:8]]

        label = "completed_with_issues"
        root = "The run completed with warnings that need review."
        confidence = "medium"
        actions = ["Review the supporting evidence and rerun with the same monitor settings after remediation."]
        rejected = ["No stronger alternative was supported by the available local evidence."]

        text_blob = json.dumps(
            {"events": events, "state": state, "logs": log_summary, "storage": storage},
            default=str,
        ).lower()

        if backend_failure:
            label = "llamacpp_backend_down"
            root = "The local llama.cpp backend was unavailable, so monitor analysis used deterministic RCA fallback."
            actions = ["Start or repair the local llama.cpp server, then rerun the incident if LLM analysis is needed."]
            confidence = "high"
        elif "PROCESS_CRASHED" in event_types:
            label = "process_crashed"
            root = f"{command} crashed abruptly, likely due to a signal or runtime termination."
            actions = ["Inspect the crash signal, recent stderr, and any OS/GPU driver events around the timestamp."]
            confidence = "high"
        elif exit_code not in (None, 0):
            label = "nonzero_exit"
            root = f"{command} exited with non-zero code {exit_code}."
            actions = ["Reproduce the command locally and inspect the final stderr/log lines before exit."]
            confidence = "high"
        elif "MEMORY_LEAK" in event_types:
            label = "memory_growth"
            root = "RSS grew monotonically across polls, consistent with a memory leak or unbounded allocation pattern."
            actions = ["Capture heap or allocation telemetry around the growth window and reduce batch/cache sizes if applicable."]
            confidence = "medium"
        elif "STORAGE_THRESHOLD" in event_types:
            label = "storage_pressure"
            root = "Watched storage crossed the configured usage threshold."
            actions = ["Free space or redirect temporary/checkpoint output before rerunning the workload."]
            confidence = "high"
        elif "MISSING_OUTPUT" in event_types:
            label = "missing_output"
            root = "The process exited but one or more expected output artifacts were not produced."
            actions = ["Check output path configuration and permissions, then rerun with expected-output monitoring enabled."]
            confidence = "medium"
        elif "LOG_ERROR" in event_types or "TEST_FAILURE" in event_types:
            label = "log_error"
            if "out of memory" in text_blob or "oom" in text_blob:
                label = "out_of_memory"
                root = "Log evidence points to an out-of-memory failure."
                actions = ["Lower memory pressure by reducing context, batch size, parallelism, or cache size."]
                confidence = "high"
            else:
                root = "The strongest signal is error or failure text in the workload logs."
                actions = ["Fix the logged exception/failing test first, then rerun under the monitor."]
                confidence = "medium"
        elif "NETWORK_ACCESS" in event_types:
            label = "network_access"
            root = "The process opened an unexpected network connection."
            actions = ["Confirm whether the destination is expected; add an allowlist only after verifying intent."]
            confidence = "medium"
        elif any(e.get("severity") == "SUCCESS" for e in events):
            label = "clean_completion"
            root = "The monitored process completed successfully."
            confidence = "high"
            actions = ["No remediation required."]
            rejected = ["Crash, storage pressure, and log-error hypotheses were not supported."]

        if runbooks:
            names = ", ".join(runbook.name for runbook in runbooks[:3])
            supporting.append(f"Matched runbook(s): {names}")
            actions.append(f"Apply the matched local runbook guidance: {names}.")

        if prior_incidents:
            refs = ", ".join(getattr(incident, "run_id", "") for incident in prior_incidents[:3])
            supporting.append(f"Similar prior incident(s): {refs}")

        summary = f"{command} produced {len(events)} event(s); RCA label: {label}."
        return RCAReport(
            summary=summary,
            likely_root_cause=root,
            confidence=confidence,
            supporting_evidence=supporting,
            rejected_alternatives=rejected,
            next_actions=actions,
            raw_evidence_refs=evidence_refs,
            root_cause_label=label,
        )

