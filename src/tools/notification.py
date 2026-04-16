"""Push notification tool via ntfy.sh.

Sends HTTP POST requests to a ntfy topic.  Supports public ntfy.sh
(no API key) and self-hosted instances (optional basic auth).
"""

from __future__ import annotations

import re
import time
from typing import Optional

import requests
from smolagents import Tool


class NotificationTool(Tool):
    name = "send_notification"
    description = (
        "Send a push notification to a mobile device via ntfy.sh. "
        "Use this when a monitored process finishes, crashes, or hits an anomaly."
    )
    inputs = {
        "title": {"type": "string", "description": "Short notification title (e.g. 'Training Complete')"},
        "message": {
            "type": "string",
            "description": "Notification body — concise summary of what happened. If omitted, title is used.",
            "nullable": True,
        },
        "priority": {
            "type": "string",
            "description": "Urgency 1-5 (1=min, 2=low, 3=default, 4=high, 5=urgent). Use 5 for crashes.",
            "nullable": True,
        },
        "status": {
            "type": "string",
            "description": "Optional severity/status label (SUCCESS, PARTIAL, WARNING, CRITICAL).",
            "nullable": True,
        },
        "tags": {
            "type": "string",
            "description": "Comma-separated emoji shortcodes (e.g. 'white_check_mark,rocket')",
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(
        self,
        topic: str,
        server: str = "https://ntfy.sh",
        username: str | None = None,
        password: str | None = None,
        rate_limit_s: float = 60.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._topic = topic
        self._server = server.rstrip("/")
        self._auth = (username, password) if username else None
        self._rate_limit_s = rate_limit_s
        # Track last send time per event-type key to enforce rate limiting
        self._last_sent: dict[str, float] = {}
        # Audit: last HTTP response metadata (read by AuditWriter)
        self._last_http_status: int | None = None
        self._last_response_body: str | None = None

    def forward(
        self,
        title: str,
        message: Optional[str] = None,
        priority: Optional[str] = None,
        status: Optional[str] = None,
        tags: Optional[str] = None,
    ) -> str:
        # Recover from malformed model output where message is appended into title as XML-like text.
        raw_title = str(title or "").strip()
        raw_message = str(message or "").strip()
        if "<parameter=message>" in raw_title and not raw_message:
            parts = raw_title.split("<parameter=message>", 1)
            raw_title = parts[0].strip()
            raw_message = parts[1].strip()

        # Notification headers reject newlines/control chars.
        clean_title = re.sub(r"[\r\n\t]+", " ", raw_title).strip()
        clean_title = re.sub(r"\s+", " ", clean_title)
        clean_message = re.sub(r"[\r\n\t]+", " ", raw_message).strip()
        clean_message = re.sub(r"\s+", " ", clean_message)
        if not clean_title:
            clean_title = "Monitor event"

        # Rate limiting: key on (title) to avoid spamming same event
        rate_key = clean_title.lower()
        now = time.time()
        last = self._last_sent.get(rate_key, 0)
        if now - last < self._rate_limit_s:
            return f"Rate limited — notification '{clean_title}' was sent {now - last:.0f}s ago (limit: {self._rate_limit_s:.0f}s)"

        headers = {
            "Title": clean_title[:256],
        }
        # Tolerate LLM argument formats: priority as string and/or status label.
        pri_val: int | None = None
        if priority is not None:
            try:
                pri_val = int(str(priority).strip())
            except (TypeError, ValueError):
                pri_val = None
        if pri_val is None and status:
            pri_val = {
                "SUCCESS": 2,
                "PARTIAL": 3,
                "WARNING": 3,
                "CRITICAL": 5,
                "INFO": 1,
            }.get(str(status).strip().upper())
        if pri_val is not None:
            headers["Priority"] = str(max(1, min(5, pri_val)))
        if tags:
            headers["Tags"] = tags

        url = f"{self._server}/{self._topic}"
        body = (clean_message or clean_title or "Monitor event").strip()[:4096]  # ntfy max message length

        try:
            resp = requests.post(
                url,
                data=body.encode("utf-8"),
                headers=headers,
                auth=self._auth,
                timeout=10,
            )
            resp.raise_for_status()
            self._last_sent[rate_key] = now
            self._last_http_status = resp.status_code
            self._last_response_body = resp.text[:512]
            return f"Notification sent: {clean_title}"
        except requests.RequestException as e:
            self._last_http_status = getattr(getattr(e, "response", None), "status_code", None)
            self._last_response_body = str(e)[:512]
            return f"Notification failed: {e}"
