"""Web search tool using DuckDuckGo (no API key needed)."""

from smolagents import Tool
from ddgs import DDGS


class WebSearchTool(Tool):
    name = "web_search"
    description = "Search the web using DuckDuckGo. Returns top results as text."
    inputs = {"query": {"type": "string", "description": "The search query"}}
    output_type = "string"

    def forward(self, query: str) -> str:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))
        if not results:
            return "No results found."
        lines = []
        for r in results:
            lines.append(f"**{r['title']}**\n{r['href']}\n{r['body']}\n")
        return "\n".join(lines)
