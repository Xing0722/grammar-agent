"""The knowledge base: build the index once, search it, hand it to the graph and to MCP."""
from functools import cached_property

from langchain_core.tools import BaseTool, tool

from . import config
from .retrieval.chunking import build_chunks
from .retrieval.index import build_index, load_jsonl, make_embedder
from .retrieval.retrieve import retrieve


class KnowledgeBase:
    def __init__(self, sections: str | None = None, embed_model: str | None = None,
                 top_k: int = 3):
        self.sections_file = sections or config.sections_path()
        self.embed_model = embed_model or config.embed_model()
        self.top_k = top_k
        self.mode = "bm25" if self.embed_model == "none" else "hybrid"

    @cached_property
    def sections(self) -> list[dict]:
        return load_jsonl(self.sections_file)

    @cached_property
    def index(self):
        chunks = build_chunks(self.sections, 500, 80)
        return build_index(chunks, make_embedder(self.embed_model), False, config.INDEX_DIR)

    def search(self, query: str, top_k: int | None = None) -> list[dict]:
        return retrieve(self.index, query, self.mode, top_k or self.top_k)


def format_sections(sections: list[dict]) -> str:
    if not sections:
        return "没有检索到任何小节。"
    return "\n\n".join(
        f"【资料 {s['section_id']} · {s['title']}】\n" + "\n".join(s["texts"]) for s in sections
    )


def make_search_tool(kb: KnowledgeBase) -> BaseTool:
    @tool(response_format="content_and_artifact")
    def search_grammar(query: str) -> tuple[str, list[dict]]:
        """检索德语语法教材。query 用中文或德语写,尽量包含具体的语法点和德语词。"""
        hits = kb.search(query)
        return format_sections(hits), hits

    return search_grammar
