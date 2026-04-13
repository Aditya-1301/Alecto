"""Web search tool using DuckDuckGo (no API key needed)."""

from smolagents import Tool
from ddgs import DDGS


class WebSearchTool(Tool):
    name = "web_search"
    description = (
        "Search the internet using DuckDuckGo. Use this ONLY for questions requiring "
        "current web information (news, online docs, weather, prices, external services, etc.). "
        "Do NOT use this for questions about local files, processes, or this machine. "
        "Results are snippet previews — answer from them directly without searching again."
    )
    inputs = {"query": {"type": "string", "description": "The search query"}}
    output_type = "string"

    def forward(self, query: str) -> str:
        lines = []

        # ── 1. Try instant/direct answers first (returns structured facts for
        #        queries like "weather london", "what is 40 celsius in fahrenheit") ──
        try:
            with DDGS() as ddgs:
                answers = list(ddgs.answers(query))
            if answers:
                lines.append("=== Direct answer ===")
                for a in answers[:2]:
                    text = a.get("text") or a.get("answer") or ""
                    url  = a.get("url",  a.get("href", ""))
                    if text:
                        lines.append(f"{text}")
                    if url:
                        lines.append(f"Source: {url}")
                lines.append("")
        except Exception:
            pass  # answers() is best-effort; fall through to text results

        # ── 2. Standard text search ────────────────────────────────────────
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=5))
        except Exception as exc:
            if lines:
                return "\n".join(lines)
            return f"Search failed: {exc}"

        if not results and not lines:
            return "No results found."

        if results:
            lines.append("=== Web results (snippet previews) ===")
            for i, r in enumerate(results, 1):
                lines.append(f"[{i}] {r['title']}")
                lines.append(f"    {r['href']}")
                if r.get("body"):
                    lines.append(f"    {r['body']}")
                lines.append("")

        return "\n".join(lines).strip()

