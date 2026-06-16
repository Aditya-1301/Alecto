from __future__ import annotations

import json
from pathlib import Path

from alecto_agent.evidence import EvidenceWriter, make_evidence_id
from alecto_agent.event_detector import Event, EventType, Severity
from alecto_agent.incidents import IncidentMemory, incident_fingerprint
from alecto_agent.investigator import Investigator
from alecto_agent.monitor import MonitorState
from alecto_agent.runbooks import load_runbooks, match_runbooks


def test_evidence_record_serialization_and_stable_id(tmp_path):
    payload = {"exit_code": 1, "command": "python flaky_tests.py"}
    assert make_evidence_id("run1", "process", 1, payload) == make_evidence_id("run1", "process", 1, payload)

    writer = EvidenceWriter(tmp_path, "run1")
    record = writer.add("process", "process exited", payload, timestamp=1.0)
    loaded = json.loads((tmp_path / "run1" / "evidence.jsonl").read_text(encoding="utf-8"))
    assert loaded["id"] == record.id
    assert loaded["payload"]["exit_code"] == 1


def test_runbook_matching_by_event_keyword_exit_and_process(tmp_path):
    runbook = tmp_path / "crash.md"
    runbook.write_text(
        """---
name: Crash
event_types: [PROCESS_CRASHED]
keywords: [out of memory]
process_names: [python]
exit_codes: [137]
---
body
""",
        encoding="utf-8",
    )
    runbooks = load_runbooks(tmp_path)
    matches = match_runbooks(
        runbooks,
        {
            "events": [{"event_type": "LOG_ERROR"}],
            "command": "python train.py",
            "exit_code": 137,
            "text": "RuntimeError: out of memory",
        },
    )
    assert matches[0].name == "Crash"
    assert "Crash" in [m.name for m in matches]


def test_runbook_keywords_do_not_match_structural_json_keys(tmp_path):
    runbook = tmp_path / "network.md"
    runbook.write_text(
        """---
name: Network
event_types: [NETWORK_ACCESS]
keywords: [connection, socket, http, https]
---
body
""",
        encoding="utf-8",
    )
    runbooks = load_runbooks(tmp_path)

    matches = match_runbooks(
        runbooks,
        {
            "events": [{"event_type": "PROCESS_EXITED"}],
            "command": "python clean_success.py",
            "exit_code": 0,
            "text": "{'network_connections': []}",
            "search_text": "Process completed successfully",
        },
    )

    assert matches == []


def test_investigator_crash_and_backend_down(tmp_path):
    writer = EvidenceWriter(tmp_path, "run2")
    evidence = [writer.add("events", "crash event", {"events": ["PROCESS_CRASHED"]})]
    report = Investigator().investigate(
        evidence=evidence,
        events=[{"event_type": "PROCESS_CRASHED", "severity": "CRITICAL"}],
        state={"command": "python fail.py", "exit_code": -9},
    )
    assert report.root_cause_label == "process_crashed"
    assert evidence[0].id in report.raw_evidence_refs

    backend_report = Investigator().investigate(
        evidence=evidence,
        events=[{"event_type": "LOG_ERROR", "severity": "WARNING"}],
        state={"command": "python fail.py", "exit_code": 0},
        backend_failure="connection refused",
    )
    assert backend_report.root_cause_label == "llamacpp_backend_down"


def test_incident_memory_insert_and_retrieve(tmp_path):
    db = tmp_path / "incidents.db"
    events = [{"event_type": "LOG_ERROR"}]
    memory = IncidentMemory(db)
    fp = memory.insert(
        run_id="run1",
        events=events,
        root_cause_label="log_error",
        summary="summary",
        evidence_snippets=["e1"],
        report_path="reports/run1/rca_report.md",
        command="python fail.py",
    )
    assert fp == incident_fingerprint(events, "log_error", "python fail.py")
    matches = memory.retrieve_similar(events=events, root_cause_label="log_error", command="python fail.py")
    assert matches
    assert matches[0].run_id == "run1"


def test_incident_memory_requires_root_cause_for_similarity(tmp_path):
    db = tmp_path / "incidents.db"
    memory = IncidentMemory(db)
    memory.insert(
        run_id="old_failure",
        events=[{"event_type": "LOG_ERROR"}],
        root_cause_label="log_error",
        summary="summary",
        evidence_snippets=["e1"],
        report_path="reports/old_failure/rca_report.md",
        command="python fail.py",
    )

    matches = memory.retrieve_similar(
        events=[{"event_type": "PROCESS_EXITED"}],
        command="python clean.py",
    )

    assert matches == []


def test_monitor_state_import_smoke():
    event = Event(EventType.LOG_ERROR, Severity.WARNING, "error")
    state = MonitorState(pid=1, command="python test.py")
    assert event.event_type.value == "LOG_ERROR"
    assert state.command == "python test.py"
