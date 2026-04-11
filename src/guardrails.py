"""Anti-loop guardrails: step callbacks and validators for smolagents."""


def check_answer_not_empty(answer, memory=None, agent=None):
    """Reject empty or whitespace-only final answers."""
    return answer is not None and str(answer).strip() != ""


class LoopDetector:
    """Step callback that detects repeated tool calls and forces termination."""

    def __init__(self, max_identical: int = 2, max_no_action: int = 2):
        self.max_identical = max_identical
        self.max_no_action = max_no_action
        self._history: list[tuple[str, str]] = []
        self._no_action_count = 0

    def __call__(self, step):
        # smolagents ActionStep uses .tool_calls (list) in newer versions
        tool_calls = getattr(step, "tool_calls", None) or []
        # Older versions used .tool_name directly
        tool_name = getattr(step, "tool_name", None)

        if tool_calls or tool_name:
            self._no_action_count = 0
            for tc in (tool_calls or []):
                name = getattr(tc, "name", None) or getattr(tc, "tool_name", str(tc))
                args = str(getattr(tc, "arguments", getattr(tc, "tool_arguments", "")))
                self._history.append((name, args))
            if tool_name and not tool_calls:
                tool_args = str(getattr(step, "tool_arguments", ""))
                self._history.append((tool_name, tool_args))

            # Check for identical consecutive calls
            if len(self._history) >= self.max_identical:
                recent = self._history[-self.max_identical:]
                if all(call == recent[0] for call in recent):
                    name = recent[0][0]
                    raise StopIteration(
                        f"Loop detected: '{name}' called {self.max_identical} times "
                        f"with identical arguments. Forcing stop."
                    )
        elif not getattr(step, "is_final_answer", False):
            self._no_action_count += 1
            if self._no_action_count >= self.max_no_action:
                raise StopIteration(
                    f"No tool action for {self.max_no_action} consecutive steps. Forcing stop."
                )
