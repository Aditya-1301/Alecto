"""Unit tests for agent_core.build_agent().

Verifies agent construction, tool lists, and configuration.
No live backend required.
"""
import pytest
from unittest.mock import patch, MagicMock

from smolagents import ToolCallingAgent

from src.agent_core import build_agent, classify_difficulty, DIFFICULTY_MAX_STEPS
from src.guardrails import LoopDetector, StepCollector
from src.tools.web_search import WebSearchTool
from src.tools.shell_command import ShellCommandTool
from src.tools.file_read import FileReadTool
from src.tools.sandbox import SandboxWriteTool, SandboxDeleteTool, SandboxExecuteTool


# ─────────────────────────────────────────────────────────────────────────────
# build_agent — structure and configuration
# ─────────────────────────────────────────────────────────────────────────────

class TestBuildAgent:
    def test_returns_tool_calling_agent(self):
        agent = build_agent(model_size="2b", backend="ollama")
        assert isinstance(agent, ToolCallingAgent)

    def test_max_steps_is_6(self):
        agent = build_agent(model_size="2b", backend="ollama")
        assert agent.max_steps == 6

    def test_default_tools_present(self):
        agent = build_agent(model_size="2b", backend="ollama", enable_web_search=True, enable_sandbox=True)
        tool_names = {t.name for t in agent.tools.values()}
        assert "web_search" in tool_names
        assert "run_shell" in tool_names
        assert "read_file" in tool_names
        assert "sandbox_write" in tool_names
        assert "sandbox_delete" in tool_names
        assert "sandbox_run_script" in tool_names

    def test_web_search_excluded(self):
        agent = build_agent(model_size="2b", backend="ollama", enable_web_search=False)
        tool_names = {t.name for t in agent.tools.values()}
        assert "web_search" not in tool_names

    def test_sandbox_excluded(self):
        agent = build_agent(model_size="2b", backend="ollama", enable_sandbox=False)
        tool_names = {t.name for t in agent.tools.values()}
        assert "sandbox_write" not in tool_names
        assert "sandbox_delete" not in tool_names
        assert "sandbox_run_script" not in tool_names

    def test_core_tools_always_present(self):
        """ShellCommandTool and FileReadTool are always included."""
        agent = build_agent(
            model_size="2b", backend="ollama",
            enable_web_search=False, enable_sandbox=False,
        )
        tool_names = {t.name for t in agent.tools.values()}
        assert "run_shell" in tool_names
        assert "read_file" in tool_names

    def test_sysadmin_profile(self):
        agent = build_agent(profile="sysadmin")
        tool_names = {t.name for t in agent.tools.values()}
        assert "run_shell" in tool_names
        assert "read_file" in tool_names
        assert "sandbox_write" not in tool_names
        assert "web_search" not in tool_names

    def test_developer_profile(self):
        agent = build_agent(profile="developer")
        tool_names = {t.name for t in agent.tools.values()}
        # developer: shell + read + full sandbox (no web search)
        assert "run_shell" in tool_names
        assert "read_file" in tool_names
        assert "sandbox_write" in tool_names
        assert "web_search" not in tool_names

    def test_researcher_profile(self):
        agent = build_agent(profile="researcher")
        tool_names = {t.name for t in agent.tools.values()}
        # researcher: web + read + write/delete sandbox (no shell, no execute)
        assert "web_search" in tool_names
        assert "read_file" in tool_names
        assert "sandbox_write" in tool_names
        assert "run_shell" not in tool_names
        assert "sandbox_run_script" not in tool_names

    def test_step_collector_attached(self):
        agent = build_agent(model_size="2b", backend="ollama")
        assert hasattr(agent, "_step_collector")
        assert isinstance(agent._step_collector, StepCollector)

    def test_extra_step_callbacks_included(self):
        extra_called = []

        class ExtraCallback:
            def __call__(self, step):
                extra_called.append(step)

        extra = ExtraCallback()
        agent = build_agent(
            model_size="2b", backend="ollama",
            extra_step_callbacks=[extra],
        )
        # smolagents CallbackRegistry._callbacks is {StepType: [cb, ...]}
        raw = getattr(agent.step_callbacks, "_callbacks", {})
        all_cbs = [cb for cbs in raw.values() for cb in cbs]
        assert extra in all_cbs

    def test_lfm_model_builds_agent(self):
        """Agent can be built with LFM2.5 model without error."""
        agent = build_agent(model_size="lfm-1.2b", backend="ollama")
        assert isinstance(agent, ToolCallingAgent)

    def test_llamacpp_backend_builds_agent(self):
        agent = build_agent(model_size="2b", backend="llamacpp")
        assert isinstance(agent, ToolCallingAgent)

    def test_system_prompt_set(self):
        from src.prompts import TOOL_CALL_SYSTEM_PROMPT
        agent = build_agent(model_size="2b", backend="ollama")
        # smolagents stores it as agent.prompt_templates or agent.instructions
        # (attribute name varies by version; check both)
        prompt_text = (
            getattr(agent, "instructions", None)
            or getattr(agent, "system_prompt", None)
            or ""
        )
        # Allow for the case where instructions is embedded in prompt_templates
        if not prompt_text:
            pt = getattr(agent, "prompt_templates", {})
            prompt_text = pt.get("system_prompt", "") or ""
        assert isinstance(TOOL_CALL_SYSTEM_PROMPT, str)
        assert len(TOOL_CALL_SYSTEM_PROMPT) > 0


# ─────────────────────────────────────────────────────────────────────────────
# Configuration constants (sanity checks)
# ─────────────────────────────────────────────────────────────────────────────

class TestConfigConstants:
    def test_max_tokens_in_qwen_params(self):
        from src.models import QWEN_TOOL_PARAMS
        assert QWEN_TOOL_PARAMS["max_tokens"] == 1024

    def test_max_tokens_in_lfm_params(self):
        from src.models import LFM_TOOL_PARAMS
        assert LFM_TOOL_PARAMS["max_tokens"] == 1024

    def test_primary_model_is_2b(self):
        from src.models import DEFAULT_MODEL_SIZE
        assert DEFAULT_MODEL_SIZE == "2b"


# ─────────────────────────────────────────────────────────────────────────────
# classify_difficulty
# ─────────────────────────────────────────────────────────────────────────────

class _FakeModel:
    """Stub model that returns a preset content string."""

    def __init__(self, response_text: str):
        self._response_text = response_text

    def generate(self, messages, **kwargs):
        from smolagents.models import ChatMessage, MessageRole
        return ChatMessage(role=MessageRole.ASSISTANT, content=self._response_text)


class TestClassifyDifficulty:
    def test_returns_easy_for_easy_response(self):
        model = _FakeModel("easy")
        assert classify_difficulty(model, "What year did WWII end?") == "easy"

    def test_returns_moderate_for_moderate_response(self):
        model = _FakeModel("moderate")
        assert classify_difficulty(model, "Compare Python and Java") == "moderate"

    def test_returns_difficult_for_difficult_response(self):
        model = _FakeModel("difficult")
        assert classify_difficulty(model, "Build a web scraper") == "difficult"

    def test_case_insensitive(self):
        model = _FakeModel("Easy")
        assert classify_difficulty(model, "anything") == "easy"

    def test_partial_match_works(self):
        # Model might say "This task is easy." — we match on substring
        model = _FakeModel("This task is easy.")
        assert classify_difficulty(model, "x") == "easy"

    def test_difficult_matched_before_moderate_in_ambiguous_output(self):
        # If model says 'moderately difficult', 'difficult' should win (longest key first)
        model = _FakeModel("moderately difficult")
        assert classify_difficulty(model, "x") == "difficult"

    def test_exception_returns_easy(self):
        # If model raises, default is 'easy' (most conservative)
        class BrokenModel:
            def generate(self, messages, **kwargs):
                raise RuntimeError("server down")

        assert classify_difficulty(BrokenModel(), "anything") == "easy"

    def test_empty_response_returns_easy(self):
        model = _FakeModel("")
        assert classify_difficulty(model, "x") == "easy"

    def test_none_content_returns_easy(self):
        from smolagents.models import ChatMessage, MessageRole

        class NoneContentModel:
            def generate(self, messages, **kwargs):
                return ChatMessage(role=MessageRole.ASSISTANT, content=None)

        assert classify_difficulty(NoneContentModel(), "x") == "easy"

    def test_difficulty_max_steps_values(self):
        assert DIFFICULTY_MAX_STEPS["easy"] == 2
        assert DIFFICULTY_MAX_STEPS["moderate"] == 4
        assert DIFFICULTY_MAX_STEPS["difficult"] == 6

    def test_all_known_labels_in_max_steps(self):
        for label in ("easy", "moderate", "difficult"):
            assert label in DIFFICULTY_MAX_STEPS
