"""MCP server (stdio): lets Claude Desktop, Claude Code or any MCP client search the textbook.

    python -m grammar_agent.mcp_server
"""
from mcp.server.fastmcp import FastMCP

from .knowledge import KnowledgeBase, format_sections

mcp = FastMCP("german-grammar")
kb = KnowledgeBase()


@mcp.tool()
def search_grammar(query: str, top_k: int = 3) -> str:
    """Search the German grammar textbook. Returns the best sections with their section ids."""
    return format_sections(kb.search(query, max(1, min(top_k, 5))))


@mcp.tool()
def list_sections() -> list[str]:
    """List all textbook sections as 'id title'."""
    return [f"{s['id']} {s['title']}" for s in kb.sections]


if __name__ == "__main__":
    mcp.run()
