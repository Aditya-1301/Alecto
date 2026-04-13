"""Shell command tool with strict allowlist safety guardrails."""

import re
import subprocess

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
    "get-eventlog",
    "get-wmiobject",
    "get-ciminstance",
    "get-localuser",
    "get-localgroup",
    "get-netipaddress",
    "get-nettcpconnection",
    "get-netudpendpoint",
    "get-physicaldisk",
    "get-counter",
    "measure-object",
    "select-object",
    "where-object",
    "sort-object",
    "format-table",
    "format-list",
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

TIMEOUT_SECONDS = 15

# Patterns that indicate the model wrapped the command in a powershell invocation.
# We strip these so the model can write either style and we handle it correctly.
_POWERSHELL_WRAPPER = re.compile(
    r'^powershell(?:\.exe)?\s+(?:-noprofile\s+)?(?:-noninteractive\s+)?'
    r'(?:-executionpolicy\s+\S+\s+)?(?:-(?:command|c)\s+)',
    re.IGNORECASE,
)


def _normalize_command(command: str) -> str:
    """Strip any 'powershell -Command ...' wrapper the model might add.

    The tool already runs commands via powershell internally; if the model
    adds the wrapper itself, the first word becomes 'powershell' which fails
    the allowlist check. This strips that outer wrapper transparently.
    """
    cmd = command.strip()
    m = _POWERSHELL_WRAPPER.match(cmd)
    if m:
        cmd = cmd[m.end():]
        # Strip surrounding quotes added by -Command "..."
        if (cmd.startswith('"') and cmd.endswith('"')) or \
           (cmd.startswith("'") and cmd.endswith("'")):
            cmd = cmd[1:-1]
    return cmd.strip()


class ShellCommandTool(Tool):
    name = "run_shell"
    description = (
        "Run a read-only PowerShell command on the local system and return its output. "
        "Pass the PowerShell expression directly — do NOT prefix with 'powershell' or 'powershell -Command'. "
        "Examples of correct usage:\n"
        "  Get-Process | Sort-Object CPU -Descending | Select-Object -First 10\n"
        "  Get-Process | Measure-Object | Select-Object -ExpandProperty Count\n"
        "  Get-NetTcpConnection -State Established | Measure-Object | Select-Object -ExpandProperty Count\n"
        "  systeminfo\n"
        "  tasklist\n"
        "Only read-only / monitoring commands are permitted."
    )
    inputs = {
        "command": {
            "type": "string",
            "description": (
                "The PowerShell expression to run. "
                "Write it directly, e.g. 'Get-Process | Measure-Object | Select-Object -ExpandProperty Count'. "
                "Do NOT wrap in 'powershell -Command \"...\"'."
            ),
        }
    }
    output_type = "string"

    def forward(self, command: str) -> str:
        # Strip any powershell -Command wrapper the model may have added
        command = _normalize_command(command)

        # Safety: check blocklist first (before allowlist, catches piped attacks)
        for pattern in BLOCKED_PATTERNS:
            if re.search(pattern, command, re.IGNORECASE):
                return "BLOCKED: Command matches a restricted pattern."

        # Safety: extract the first verb and check allowlist.
        # For pipeline expressions like "Get-Process | Sort-Object ...", the first
        # word is the leading cmdlet which must be in the allowlist.
        base_cmd = command.strip().split()[0].lower().rstrip(";") if command.strip() else ""
        if base_cmd not in ALLOWED_COMMANDS:
            allowed_sorted = ", ".join(sorted(ALLOWED_COMMANDS))
            return (
                f"BLOCKED: '{base_cmd}' is not in the allowed command list.\n"
                f"Allowed commands: {allowed_sorted}"
            )

        try:
            result = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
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

