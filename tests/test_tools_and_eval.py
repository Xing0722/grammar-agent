import asyncio
import sys

import pytest
from langchain_mcp_adapters.client import MultiServerMCPClient

from grammar_agent import config
from grammar_agent.evaluate import coverage, score
from grammar_agent.llm import load_llm
from grammar_agent.runlog import log, report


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
