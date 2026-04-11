"""Shell command tool with strict allowlist safety guardrails."""

import subprocess
import shlex
import re

from smolagents import Tool

# Commands that are allowed to execute
ALLOWED_COMMANDS = {
    "systeminfo",
    "get-process",
    "get-service",
    "ipconfig",
    "dir",
    "type",
    "tasklist",
    "get-netadapter",
    "get-volume",
    "get-date",
    "hostname",
    "whoami",
    "get-computerinfo",
    "get-childitem",
    "get-content",
    "get-disk",
    "get-psdrive",
    "ping",
    "nslookup",
    "tracert",
    "netstat",
}

# Patterns that are never allowed (case-insensitive)
BLOCKED_PATTERNS = [
    r"\brm\b",
    r"\bdel\b",
    r"\bremove-item\b",
    r"\bformat\b",
    r"\breg\b",
    r"\bnet\s+user\b",
    r"\binvoke-webrequest\b",
    r"\binvoke-restmethod\b",
    r"\bstart-process\b",
    r"\binvoke-expression\b",
    r"\biex\b",
    r"\bset-executionpolicy\b",
    r"\bstop-computer\b",
    r"\brestart-computer\b",
    r"\bclear-content\b",
    r"\bnew-item\b",
    r"\bset-content\b",
    r"\bout-file\b",
    r"[|;].*\b(rm|del|remove)\b",
]

TIMEOUT_SECONDS = 10


class ShellCommandTool(Tool):
    name = "run_shell"
    description = (
        "Execute a PowerShell command on the local system. "
        "Only read-only / monitoring commands are allowed. "
        "Use for system information, process listing, network status, etc."
    )
    inputs = {"command": {"type": "string", "description": "The PowerShell command to run"}}
    output_type = "string"

    def forward(self, command: str) -> str:
        # Safety: check allowlist
        base_cmd = command.strip().split()[0].lower() if command.strip() else ""
        if base_cmd not in ALLOWED_COMMANDS:
            return f"BLOCKED: '{base_cmd}' is not in the allowed command list."

        # Safety: check blocklist patterns
        for pattern in BLOCKED_PATTERNS:
            if re.search(pattern, command, re.IGNORECASE):
                return f"BLOCKED: Command matches a restricted pattern."

        try:
            result = subprocess.run(
                ["powershell", "-NoProfile", "-Command", command],
                capture_output=True,
                text=True,
                timeout=TIMEOUT_SECONDS,
            )
            output = result.stdout.strip()
            if result.returncode != 0:
                error = result.stderr.strip()
                return f"Error (exit {result.returncode}):\n{error}" if error else f"Error (exit {result.returncode})"
            return output[:4000] if output else "(no output)"
        except subprocess.TimeoutExpired:
            return f"TIMEOUT: Command exceeded {TIMEOUT_SECONDS}s limit."
