"""XPU_Agents — Main agent orchestration.

Usage:
    python -m src.agent_core "What is the weather in Berlin?"
    python -m src.agent_core --interactive
"""

import argparse
import sys

from smolagents import ToolCallingAgent

from src.models import get_model
from src.prompts import TOOL_CALL_SYSTEM_PROMPT
from src.guardrails import check_answer_not_empty, LoopDetector
from src.tools.web_search import WebSearchTool
from src.tools.shell_command import ShellCommandTool
from src.tools.file_read import FileReadTool


def build_agent(model_size: str | None = None) -> ToolCallingAgent:
    """Construct the primary tool-calling agent."""
    model = get_model() if model_size is None else get_model(model_size=model_size)
    tools = [
        WebSearchTool(),
        ShellCommandTool(),
        FileReadTool(),
    ]
    loop_detector = LoopDetector(max_identical=2, max_no_action=2)
    agent = ToolCallingAgent(
        tools=tools,
        model=model,
        instructions=TOOL_CALL_SYSTEM_PROMPT,
        max_steps=6,
        planning_interval=None,
        final_answer_checks=[check_answer_not_empty],
        step_callbacks=[loop_detector],
    )
    return agent


def run_once(agent: ToolCallingAgent, task: str) -> str:
    """Run a single task and return the result."""
    result = agent.run(task)
    return str(result)


def interactive(agent: ToolCallingAgent):
    """Simple REPL for interactive agent usage."""
    print("XPU_Agents interactive mode (type 'quit' to exit)")
    print("=" * 50)
    while True:
        try:
            task = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        if not task or task.lower() in ("quit", "exit", "q"):
            print("Bye.")
            break
        try:
            result = run_once(agent, task)
            print(f"\n{result}")
        except Exception as e:
            print(f"\nError: {e}")


def main():
    parser = argparse.ArgumentParser(description="XPU_Agents — Local multi-agent system")
    parser.add_argument("task", nargs="?", help="Task to execute (omit for interactive mode)")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive REPL mode")
    parser.add_argument("--model-size", "-m", default=None, help="Model size: 0.8b, 2b, 4b")
    args = parser.parse_args()

    agent = build_agent(model_size=args.model_size)

    if args.interactive or not args.task:
        interactive(agent)
    else:
        result = run_once(agent, args.task)
        print(result)


if __name__ == "__main__":
    main()
