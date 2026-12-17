"""Graph behaviour with a scripted model: no network, no keys."""
from langchain_core.messages import AIMessage

from grammar_agent import config
from grammar_agent.graph import build_graph, collect_sections, run
from grammar_agent.knowledge import KnowledgeBase
from grammar_agent.schemas import GrammarAnswer

DEMO = str(config.ROOT / "data/demo/sections.jsonl")


class Scripted:
    """Stands in for llm.LLM: replays prepared search turns and answers."""

    def __init__(self, turns, answers):
        self.turns, self.answers, self.prompts = list(turns), list(answers), []

    def with_tools(self, tools):
        outer = self

        class Searcher:
            def invoke(self, messages):
                return outer.turns.pop(0)

        return Searcher()

    def structured(self, schema):
        outer = self

        class Answerer:
            def invoke(self, messages):
                outer.prompts.append(messages[-1].content)
                return {"raw": AIMessage(""), "parsed": outer.answers.pop(0), "parsing_error": None}

        return Answerer()


def call(query):
    return AIMessage("", tool_calls=[{"name": "search_grammar", "args": {"query": query}, "id": query}])


def ask(turns, answers):
    llm = Scripted(turns, answers)
    graph = build_graph(llm, KnowledgeBase(DEMO, "hash"))
    return run(graph, "mit 后面要接什么格?", "scripted:test"), llm


def test_tool_call_then_cited_answer():
    record, _ = ask([call("mit Dativ 介词"), AIMessage("enough")],
                    [GrammarAnswer(found=True, answer="与格", citations=["demo-2"])])
    assert record["queries"] == ["mit Dativ 介词"]
    assert "demo-2" in record["retrieved"]
    assert record["attempts"] == 1 and record["problem"] == ""


def test_model_that_does_not_search_falls_back_to_the_question():
    record, _ = ask([AIMessage("I know this")], [GrammarAnswer(found=False, answer="没有")])
    assert record["queries"] == [] and record["retrieved"]


def test_invented_citation_is_corrected_once():
    record, llm = ask([call("mit"), AIMessage("")],
                      [GrammarAnswer(found=True, answer="x", citations=["9.9"]),
                       GrammarAnswer(found=True, answer="与格", citations=["demo-2"])])
    assert record["attempts"] == 2 and record["problem"] == ""
    assert "9.9" in llm.prompts[1]


def test_gives_up_after_two_attempts_and_says_why():
    bad = GrammarAnswer(found=True, answer="x", citations=[])
    record, _ = ask([call("mit"), AIMessage("")], [bad, bad])
    assert record["attempts"] == 2 and record["problem"]


def test_search_turns_are_limited():
    record, _ = ask([call("a mit"), call("b Dativ"), call("c Akkusativ")],
                    [GrammarAnswer(found=False, answer="没有")])
    assert len(record["queries"]) == 3


def test_baseline_skips_the_agent():
    llm = Scripted([], [GrammarAnswer(found=True, answer="与格", citations=["demo-2"])])
    graph = build_graph(llm, KnowledgeBase(DEMO, "hash"), agentic=False)
    record = run(graph, "mit 后面要接什么格?", "scripted:test")
    assert record["queries"] == [] and record["retrieved"]


def test_later_search_adds_chunks_to_a_known_section_without_duplicates():
    first = {"section_id": "1.1", "chunk_ids": ["1.1#0"], "texts": ["a"], "title": "t"}
    second = {"section_id": "1.1", "chunk_ids": ["1.1#0", "1.1#1"], "texts": ["a", "b"], "title": "t"}
    from langchain_core.messages import ToolMessage
    state = {"messages": [ToolMessage("x", tool_call_id="1", artifact=[first]),
                          ToolMessage("y", tool_call_id="2", artifact=[second])]}
    (merged,) = collect_sections(state)
    assert merged["texts"] == ["a", "b"] and first["texts"] == ["a"]   # inputs are not mutated
