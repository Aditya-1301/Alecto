"""Anti-loop guardrails: step callbacks and validators for smolagents."""

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from smolagents.monitoring import AgentLogger, LogLevel
from smolagents.utils import AgentError

_SILENT_LOGGER = AgentLogger(level=LogLevel.OFF)
LOGS_DIR = Path(__file__).resolve().parent.parent / "logs"


def check_answer_not_empty(answer, memory=None, agent=None):
    """Reject empty or whitespace-only final answers."""
    return answer is not None and str(answer).strip() != ""


class LoopDetector:
    """Step callback that detects repeated tool calls and forces termination.

    Three independent heuristics:
    - max_identical: raise if the same (name, args) pair appears N times in a row.
    - max_per_tool:  raise if any single tool name is called more than N times total
                     within one agent run (catches near-duplicate looping where args
                     differ slightly each call, e.g. progressive backslash-escaping).
    - max_no_action: raise after N consecutive steps with no tool call and no final answer.

    Raises AgentError (not StopIteration) so that Python's generator protocol
    does not convert it to RuntimeError (PEP 479, Python 3.7+).
    """

    def __init__(self, max_identical: int = 2, max_no_action: int = 2, max_per_tool: int = 3):
        self.max_identical = max_identical
        self.max_no_action = max_no_action
        self.max_per_tool = max_per_tool
        self._history: list[tuple[str, str]] = []
        self._per_tool_count: dict[str, int] = {}
        self._no_action_count = 0

    def __call__(self, step):
        tool_calls = getattr(step, "tool_calls", None) or []
        tool_name = getattr(step, "tool_name", None)

        if tool_calls or tool_name:
            self._no_action_count = 0
            for tc in (tool_calls or []):
                name = getattr(tc, "name", None) or getattr(tc, "tool_name", str(tc))
                args = str(getattr(tc, "arguments", getattr(tc, "tool_arguments", "")))
                self._history.append((name, args))

                # Per-tool-name cap (catches near-identical looping with changing args)
                count = self._per_tool_count.get(name, 0) + 1
                self._per_tool_count[name] = count
                if count > self.max_per_tool:
                    raise AgentError(
                        f"Tool overuse: '{name}' has been called {count} times "
                        f"(limit {self.max_per_tool}). Forcing stop — answer from "
                        f"results already obtained.",
                        _SILENT_LOGGER,
                    )

            if tool_name and not tool_calls:
                tool_args = str(getattr(step, "tool_arguments", ""))
                self._history.append((tool_name, tool_args))
                count = self._per_tool_count.get(tool_name, 0) + 1
                self._per_tool_count[tool_name] = count
                if count > self.max_per_tool:
                    raise AgentError(
                        f"Tool overuse: '{tool_name}' has been called {count} times "
                        f"(limit {self.max_per_tool}). Forcing stop — answer from "
                        f"results already obtained.",
                        _SILENT_LOGGER,
                    )

            if len(self._history) >= self.max_identical:
                recent = self._history[-self.max_identical:]
                if all(call == recent[0] for call in recent):
                    name = recent[0][0]
                    raise AgentError(
                        f"Loop detected: '{name}' called {self.max_identical} times "
                        f"with identical arguments. Forcing stop.",
                        _SILENT_LOGGER,
                    )
        elif not getattr(step, "is_final_answer", False):
            self._no_action_count += 1
            if self._no_action_count >= self.max_no_action:
                raise AgentError(
                    f"No tool action for {self.max_no_action} consecutive steps. Forcing stop.",
                    _SILENT_LOGGER,
                )


class StepCollector:
    """Step callback that records all steps for UI display and JSONL tracing."""

    def __init__(self):
        self.steps: list = []
        self._trace_path = None
        try:
            LOGS_DIR.mkdir(parents=True, exist_ok=True)
            # Use an explicit UTC timestamp in the filename for readability.
            session_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            self._trace_path = LOGS_DIR / f"agent_trace_{session_id}.jsonl"
        except Exception:
            pass

    def __call__(self, step):
        self.steps.append(step)
        if self._trace_path:
            try:
                step_data = {"t": time.time()}
                if hasattr(step, "tool_calls") and step.tool_calls:
                    step_data["tool_calls"] = [
                        {
                            "name": getattr(tc, "name", getattr(tc, "tool_name", str(tc))),
                            "arguments": getattr(tc, "arguments", getattr(tc, "tool_arguments", "")),
                        }
                        for tc in step.tool_calls
                    ]
                if hasattr(step, "observations") and step.observations is not None:
                    step_data["observation"] = step.observations
                if getattr(step, "is_final_answer", False):
                    step_data["final_answer"] = True
                if getattr(step, "error", None):
                    step_data["error"] = str(step.error)

                # Skip writing if the step carries no meaningful content beyond timestamp
                if len(step_data) <= 1:
                    return

                with open(self._trace_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(step_data, default=str) + "\n")
            except Exception:
                pass
