"""SQLite-backed local incident memory."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def incident_fingerprint(events: list[dict[str, Any]], root_cause_label: str, command: str = "") -> str:
    event_types = sorted(str(e.get("event_type", "")) for e in events)
    command_name = Path(command.split()[0]).name.lower() if command else ""
    raw = json.dumps(
        {"events": event_types, "root_cause": root_cause_label, "command": command_name},
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


@dataclass
class Incident:
    run_id: str
    fingerprint: str
    root_cause_label: str
    summary: str
    report_path: str
    profile: str = ""
    created_at: float = 0.0


class IncidentMemory:
    """Small SQLite store for completed local monitor runs."""

    def __init__(self, db_path: str | Path = "data/incidents.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS incidents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    fingerprint TEXT NOT NULL,
                    root_cause_label TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    evidence_json TEXT NOT NULL,
                    profile TEXT NOT NULL,
                    report_path TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_incidents_fingerprint ON incidents(fingerprint)")

    def insert(
        self,
        *,
        run_id: str,
        events: list[dict[str, Any]],
        root_cause_label: str,
        summary: str,
        evidence_snippets: list[str],
        report_path: str,
        profile: str = "",
        command: str = "",
    ) -> str:
        fingerprint = incident_fingerprint(events, root_cause_label, command)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO incidents (
                    run_id, fingerprint, root_cause_label, summary,
                    evidence_json, profile, report_path, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    fingerprint,
                    root_cause_label,
                    summary,
                    json.dumps(evidence_snippets, default=str),
                    profile,
                    report_path,
                    time.time(),
                ),
            )
        return fingerprint

    def retrieve_similar(
        self,
        *,
        events: list[dict[str, Any]],
        root_cause_label: str = "",
        command: str = "",
        limit: int = 3,
    ) -> list[Incident]:
        event_types = {str(e.get("event_type", "")) for e in events}
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT run_id, fingerprint, root_cause_label, summary, profile, report_path, created_at
                FROM incidents
                ORDER BY created_at DESC
                LIMIT 100
                """
            ).fetchall()

        target_fp = incident_fingerprint(events, root_cause_label, command) if root_cause_label else ""
        matches: list[Incident] = []
        for run_id, fp, label, summary, profile, report_path, created_at in rows:
            if target_fp and fp == target_fp:
                matches.append(Incident(run_id, fp, label, summary, report_path, profile, created_at))
            elif root_cause_label and root_cause_label == label:
                matches.append(Incident(run_id, fp, label, summary, report_path, profile, created_at))
            elif event_types and not root_cause_label:
                matches.append(Incident(run_id, fp, label, summary, report_path, profile, created_at))
            if len(matches) >= limit:
                break
        return matches[:limit]
