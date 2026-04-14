"""Push notification tool via ntfy.sh.

Sends HTTP POST requests to a ntfy topic.  Supports public ntfy.sh
(no API key) and self-hosted instances (optional basic auth).
"""

from __future__ import annotations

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
        "message": {"type": "string", "description": "Notification body — concise summary of what happened"},
        "priority": {
            "type": "integer",
            "description": "Urgency 1-5 (1=min, 2=low, 3=default, 4=high, 5=urgent). Use 5 for crashes.",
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

    def forward(
        self,
        title: str,
        message: str,
        priority: Optional[int] = None,
        tags: Optional[str] = None,
    ) -> str:
        # Rate limiting: key on (title) to avoid spamming same event
        rate_key = title.strip().lower()
        now = time.time()
        last = self._last_sent.get(rate_key, 0)
        if now - last < self._rate_limit_s:
            return f"Rate limited — notification '{title}' was sent {now - last:.0f}s ago (limit: {self._rate_limit_s:.0f}s)"

        headers = {
            "Title": title[:256],
        }
        if priority is not None:
            headers["Priority"] = str(max(1, min(5, int(priority))))
        if tags:
            headers["Tags"] = tags

        url = f"{self._server}/{self._topic}"
        body = message[:4096]  # ntfy max message length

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
            return f"Notification sent: {title}"
        except requests.RequestException as e:
            return f"Notification failed: {e}"
