"""Unit tests for anti-loop guardrails (no backend required)."""
import pytest

from smolagents.utils import AgentError

from src.guardrails import check_answer_not_empty, LoopDetector, StepCollector


# ─────────────────────────────────────────────────────────────────────────────
# check_answer_not_empty
# ─────────────────────────────────────────────────────────────────────────────

class TestCheckAnswerNotEmpty:
    def test_normal_answer_passes(self):
        assert check_answer_not_empty("Here is the answer.") is True

    def test_whitespace_only_rejected(self):
        assert check_answer_not_empty("   ") is False

    def test_empty_string_rejected(self):
        assert check_answer_not_empty("") is False

    def test_none_rejected(self):
        assert check_answer_not_empty(None) is False

    def test_newline_only_rejected(self):
        assert check_answer_not_empty("\n\n") is False

    def test_zero_string_passes(self):
        assert check_answer_not_empty("0") is True


# ─────────────────────────────────────────────────────────────────────────────
# LoopDetector helpers
# ─────────────────────────────────────────────────────────────────────────────

class _FakeToolCall:
    """Minimal stand-in for a smolagents tool call object."""
    def __init__(self, name: str, arguments: str = ""):
        self.name = name
        self.arguments = arguments


class _FakeStep:
    """Minimal stand-in for a smolagents step object."""
    def __init__(
        self,
        tool_calls=None,
        tool_name=None,
        tool_arguments="",
        is_final_answer=False,
    ):
        self.tool_calls = tool_calls or []
        self.tool_name = tool_name
        self.tool_arguments = tool_arguments
        self.is_final_answer = is_final_answer


# ─────────────────────────────────────────────────────────────────────────────
# LoopDetector
# ─────────────────────────────────────────────────────────────────────────────

class TestLoopDetector:
    def test_single_call_no_error(self):
        ld = LoopDetector(max_identical=2)
        step = _FakeStep(tool_calls=[_FakeToolCall("web_search", '{"query":"test"}')])
        # Should not raise
        ld(step)

    def test_two_different_calls_no_error(self):
        ld = LoopDetector(max_identical=2)
        ld(_FakeStep(tool_calls=[_FakeToolCall("web_search", '{"query":"first"}')]))
        ld(_FakeStep(tool_calls=[_FakeToolCall("web_search", '{"query":"second"}')]))

    def test_identical_calls_raises_agent_error(self):
        ld = LoopDetector(max_identical=2)
        step = _FakeStep(tool_calls=[_FakeToolCall("web_search", '{"query":"same"}')])
        ld(step)  # first call — OK
        with pytest.raises(AgentError, match="Loop detected"):
            ld(step)  # second identical — should raise

    def test_three_identical_with_max_3(self):
        ld = LoopDetector(max_identical=3)
        step = _FakeStep(tool_calls=[_FakeToolCall("run_shell", "dir")])
        ld(step)
        ld(step)
        with pytest.raises(AgentError, match="Loop detected"):
            ld(step)

    def test_no_action_raises_agent_error(self):
        ld = LoopDetector(max_no_action=2)
        empty_step = _FakeStep()  # no tool_calls, no tool_name, not final
        ld(empty_step)  # count = 1
        with pytest.raises(AgentError, match="No tool action"):
            ld(empty_step)  # count = 2 → raise

    def test_no_action_resets_after_tool_call(self):
        ld = LoopDetector(max_no_action=2)
        empty = _FakeStep()
        tool = _FakeStep(tool_calls=[_FakeToolCall("web_search", "q")])
        ld(empty)      # no-action count = 1
        ld(tool)       # resets no-action count to 0
        ld(empty)      # no-action count = 1 (not 2) — should not raise

    def test_final_answer_step_does_not_increment_no_action(self):
        ld = LoopDetector(max_no_action=2)
        final = _FakeStep(is_final_answer=True)
        ld(final)  # is_final_answer=True — should not increment
        ld(final)  # would raise if counted; should not


# ─────────────────────────────────────────────────────────────────────────────
# StepCollector
# ─────────────────────────────────────────────────────────────────────────────

class TestStepCollector:
    def test_collects_steps(self):
        sc = StepCollector()
        steps = [
            _FakeStep(tool_calls=[_FakeToolCall("web_search", "q1")]),
            _FakeStep(tool_calls=[_FakeToolCall("run_shell", "dir")]),
            _FakeStep(is_final_answer=True),
        ]
        for s in steps:
            sc(s)
        assert len(sc.steps) == 3

    def test_starts_empty(self):
        sc = StepCollector()
        assert sc.steps == []

    def test_steps_in_order(self):
        sc = StepCollector()
        s1 = _FakeStep(tool_name="web_search")
        s2 = _FakeStep(tool_name="run_shell")
        sc(s1)
        sc(s2)
        assert sc.steps[0] is s1
        assert sc.steps[1] is s2
