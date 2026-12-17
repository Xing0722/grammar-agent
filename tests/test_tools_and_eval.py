import asyncio
import sys

import pytest
from langchain_mcp_adapters.client import MultiServerMCPClient

from grammar_agent import config
from grammar_agent.evaluate import coverage, intervals_markdown, score
from grammar_agent.llm import load_llm
from grammar_agent.runlog import connect, log, report


def test_unknown_provider_is_rejected():
    with pytest.raises(ValueError):
        load_llm("nope:model")


def test_scores():
    assert coverage("Dativ 和 aus", [["与格", "Dativ"], ["bei"]]) == 0.5
    record = {"retrieved": ["6.3"], "citations": [], "answer": "与格"}
    assert score(record, {"gold": ["6.3"], "key_points": [["与格"]]}) == {
        "gold_retrieved": 1, "cited_gold": 0, "coverage": 1.0}
    assert score(record, {"query": "out of scope"}) == {}


def test_sql_report_counts_refusals_and_errors(tmp_path):
    db = str(tmp_path / "r.sqlite")
    base = {"model": "m", "found": False, "attempts": 1, "queries": [], "retrieved": [], "citations": [],
            "problem": "", "input_tokens": 1, "output_tokens": 1, "latency_s": 1.0}
    log(db, "b", base, "out_of_scope", "o1")
    log(db, "b", {**base, "found": True}, "out_of_scope", "o2")
    log(db, "b", {"model": "m", "error": "boom"}, "answerable", "q1")
    row = report(db, "b")[0]
    assert row["correct_refusal"] == 0.5 and row["errors"] == 1


def test_mcp_server_over_stdio():
    async def go():
        client = MultiServerMCPClient({"grammar": {
            "transport": "stdio", "command": sys.executable, "args": ["-m", "grammar_agent.mcp_server"],
            "env": {"GRAMMAR_SECTIONS": str(config.ROOT / "data/demo/sections.jsonl"),
                    "GRAMMAR_EMBED_MODEL": "hash", "PYTHONPATH": str(config.ROOT)}}})
        tools = {t.name: t for t in await client.get_tools()}
        return tools.keys(), await tools["search_grammar"].ainvoke({"query": "mit Dativ"})

    names, result = asyncio.run(go())
    assert {"search_grammar", "list_sections"} <= set(names)
    assert "demo-" in str(result)


def test_question_without_key_points_is_not_scored_as_zero():
    record = {"retrieved": ["6.3"], "citations": ["6.3"], "answer": "与格"}
    assert score(record, {"gold": ["6.3"]})["coverage"] is None
    with pytest.raises(ValueError):
        coverage("与格", [])


def test_columns_are_added_to_an_old_database(tmp_path):
    import sqlite3
    db = str(tmp_path / "old.sqlite")
    sqlite3.connect(db).execute("CREATE TABLE runs (id INTEGER PRIMARY KEY, batch TEXT)").connection.commit()
    columns = {r[1] for r in connect(db).execute("PRAGMA table_info(runs)")}
    assert {"answer", "queries"} <= columns


def test_intervals_table_compares_models_on_the_same_questions(tmp_path):
    db = str(tmp_path / "r.sqlite")
    base = {"found": True, "attempts": 1, "queries": ["q"], "retrieved": ["1"], "citations": ["1"],
            "problem": "", "input_tokens": 1, "output_tokens": 1, "latency_s": 1.0, "answer": "a"}
    for qid, good in [("q1", 1.0), ("q2", 1.0), ("q3", 0.0)]:
        log(db, "b", {**base, "model": "A"}, "answerable", qid, coverage=good, cited_gold=1, gold_retrieved=1)
        log(db, "b", {**base, "model": "B"}, "answerable", qid, coverage=0.0, cited_gold=1, gold_retrieved=1)
    table = intervals_markdown(db, "b", ["A", "B"])
    assert "| key_point_coverage | A | 0.667" in table and "-0.667" in table


def test_evaluate_end_to_end_offline(tmp_path, monkeypatch):
    """The whole evaluation path (graph, scoring, SQLite, report, intervals) with a stub model."""
    import json

    from langchain_core.messages import AIMessage

    from grammar_agent import evaluate as ev
    from grammar_agent.schemas import GrammarAnswer

    class Stub:
        def with_tools(self, tools):
            return type("S", (), {"invoke": lambda self, m: AIMessage("")})()

        def structured(self, schema):
            def invoke(messages):
                found = "Dativ" in messages[-1].content or "mit" in messages[-1].content
                answer = GrammarAnswer(found=found, answer="与格 Dativ" if found else "资料中没有找到相关内容",
                                       citations=["demo-2"] if found else [])
                return {"raw": AIMessage(""), "parsed": answer, "parsing_error": None}
            return type("A", (), {"invoke": staticmethod(invoke)})()

    questions = tmp_path / "q.jsonl"
    questions.write_text(json.dumps({"id": "d1", "query": "mit 后面要接什么格?", "gold": ["demo-2"],
                                     "key_points": [["与格", "Dativ"]]}) + "\n", encoding="utf-8")
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "results" / "runs.sqlite"))
    monkeypatch.setattr(ev, "load_llm", lambda spec: Stub())
    monkeypatch.setenv("GRAMMAR_EMBED_MODEL", "hash")
    monkeypatch.setenv("GRAMMAR_SECTIONS", str(config.ROOT / "data/demo/sections.jsonl"))
    ev.main(["--models", "stub:a", "--questions", str(questions), "--oos", "", "--baseline", "--repeats", "2"])
    report_md = (tmp_path / "results" / "compare_models.md").read_text(encoding="utf-8")
    assert "stub:a (no agent)" in report_md and "key_point_coverage" in report_md
    summary = json.loads((tmp_path / "results" / "compare_models.json").read_text(encoding="utf-8"))
    assert summary["repeats"] == 2 and summary["n_answerable"] == 1
