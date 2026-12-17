"""The LangGraph workflow.

    START -> agent <-> tools            the model decides what to search for
               |  \
               |   fallback             it did not search: search with the raw question
               v     /
             answer <---+               structured output, from the retrieved sections only
               |        |
             check -----+               citations invalid or missing: try once more
               |
              END

With agentic=False the graph starts at `fallback`, which makes it a plain RAG pipeline to
compare the agent against.

The answer step gets a fresh prompt (rules + sections + question) instead of the tool-call
history, so it behaves the same whatever message format a provider uses for tools.
"""
import operator
import time
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from .knowledge import KnowledgeBase, format_sections, make_search_tool
from .llm import LLM
from .schemas import GrammarAnswer

MAX_AGENT_TURNS = 3      # how often the model may ask for another search
MAX_ANSWER_ATTEMPTS = 2  # first answer plus one correction

SEARCH_PROMPT = (
    "你在为一个德语语法问题查资料。调用 search_grammar 检索教材;问题很短或很口语时,"
    "改写成包含语法术语的检索词。资料够用后停止调用工具。不要直接回答问题。"
)
ANSWER_PROMPT = (
    "你是德语语法学习助手。只能根据【资料】回答,不要使用资料以外的知识。"
    "citations 只能填【资料】里出现的小节号。资料里没有答案时,found=false,"
    "answer 写“资料中没有找到相关内容”,citations 留空。"
)


class State(TypedDict, total=False):
    question: str
    messages: Annotated[list[AnyMessage], add_messages]
    fallback_sections: list[dict]
    agent_turns: int
    attempts: int
    result: GrammarAnswer | None
    problem: str
    input_tokens: Annotated[int, operator.add]
    output_tokens: Annotated[int, operator.add]


def _usage(message) -> dict:
    u = getattr(message, "usage_metadata", None) or {}
    return {"input_tokens": u.get("input_tokens", 0), "output_tokens": u.get("output_tokens", 0)}


def collect_sections(state: State) -> list[dict]:
    """All sections the run has seen, in the order they were found. A section that several
    searches return keeps every distinct chunk, so a later search can add text to it."""
    seen: dict[str, dict] = {}

    def add(section: dict) -> None:
        known = seen.get(section["section_id"])
        if known is None:
            seen[section["section_id"]] = {**section, "chunk_ids": list(section["chunk_ids"]),
                                           "texts": list(section["texts"])}
            return
        for chunk_id, text in zip(section["chunk_ids"], section["texts"], strict=True):
            if chunk_id not in known["chunk_ids"]:
                known["chunk_ids"].append(chunk_id)
                known["texts"].append(text)

    for m in state.get("messages", []):
        if isinstance(m, ToolMessage):
            for s in m.artifact or []:
                add(s)
    for s in state.get("fallback_sections", []):
        add(s)
    return list(seen.values())


def build_graph(llm: LLM, kb: KnowledgeBase, agentic: bool = True):
    """agentic=False is the baseline: search once with the raw question, same answer and check steps."""
    search = make_search_tool(kb)
    searcher = llm.with_tools([search])
    answerer = llm.structured(GrammarAnswer)

    def agent(state: State):
        history = state.get("messages", [])
        first = [HumanMessage(state["question"])] if not history else []
        reply: AIMessage = searcher.invoke([SystemMessage(SEARCH_PROMPT), *history, *first])
        return {"messages": [*first, reply], "agent_turns": state.get("agent_turns", 0) + 1, **_usage(reply)}

    def after_agent(state: State) -> str:
        if state["messages"][-1].tool_calls:
            return "tools"
        return "answer" if collect_sections(state) else "fallback"

    def after_tools(state: State) -> str:
        return "agent" if state["agent_turns"] < MAX_AGENT_TURNS else "answer"

    def fallback(state: State):
        return {"fallback_sections": kb.search(state["question"])}

    def answer(state: State):
        user = f"{format_sections(collect_sections(state))}\n\n【问题】\n{state['question']}"
        if state.get("problem"):
            user += f"\n\n【上一次回答的问题,请改正】\n{state['problem']}"
        out = answerer.invoke([SystemMessage(ANSWER_PROMPT), HumanMessage(user)])
        return {"result": out["parsed"], "attempts": state.get("attempts", 0) + 1, **_usage(out["raw"])}

    def check(state: State):
        result = state.get("result")
        if result is None:
            return {"problem": "输出不符合要求的结构。"}
        available = {s["section_id"] for s in collect_sections(state)}
        invalid = [c for c in result.citations if c not in available]
        if invalid:
            return {"problem": f"引用了没有检索到的小节 {invalid};只能引用 {sorted(available)}。"}
        if result.found and not result.citations:
            return {"problem": "回答没有给出任何引用。"}
        return {"problem": ""}

    def after_check(state: State) -> str:
        return "answer" if state["problem"] and state["attempts"] < MAX_ANSWER_ATTEMPTS else END

    g = StateGraph(State)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode([search]))
    g.add_node("fallback", fallback)
    g.add_node("answer", answer)
    g.add_node("check", check)
    g.add_edge(START, "agent" if agentic else "fallback")
    g.add_conditional_edges("agent", after_agent, ["tools", "answer", "fallback"])
    g.add_conditional_edges("tools", after_tools, ["agent", "answer"])
    g.add_edge("fallback", "answer")
    g.add_edge("answer", "check")
    g.add_conditional_edges("check", after_check, ["answer", END])
    return g.compile()


def run(graph, question: str, model: str) -> dict:
    """One question in, one flat record out (used by the CLI, the run log and the evaluation)."""
    start = time.perf_counter()
    state = graph.invoke({"question": question}, config={"tags": [model], "metadata": {"model": model}})
    result = state.get("result")
    queries = [c["args"].get("query", "") for m in state["messages"]
               if isinstance(m, AIMessage) for c in m.tool_calls]
    return {
        "model": model,
        "question": question,
        "found": bool(result and result.found),
        "answer": result.answer if result else "",
        "citations": result.citations if result else [],
        "retrieved": [s["section_id"] for s in collect_sections(state)],
        "queries": queries,
        "attempts": state.get("attempts", 0),
        "problem": state.get("problem", ""),
        "input_tokens": state.get("input_tokens", 0),
        "output_tokens": state.get("output_tokens", 0),
        "latency_s": round(time.perf_counter() - start, 3),
    }
