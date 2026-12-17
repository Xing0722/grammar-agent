# grammar-agent

A LangGraph agent that answers questions about a German grammar textbook (written in Chinese), with a
model-agnostic LLM layer, so that the same graph and the same questions can be used to compare models.

It builds on the retrieval code of [german-grammar-rag](https://github.com/Xing0722/German-grammar-rag)
(BM25 + bge-m3 dense retrieval, fused with reciprocal rank fusion), where retrieval is evaluated separately.

## The graph

```
START ─▶ agent ⇄ tools            the model rewrites the question and searches (at most 3 turns)
           │
           ├─▶ fallback           it did not search: search with the raw question
           ▼
        answer                    structured output (found, answer, citations)
           ▼
        check ──▶ answer          invalid or missing citations: one correction
           ▼
          END
```

## What is in it

| | Where |
|---|---|
| Model-agnostic layer (`provider:model`: DeepSeek, Claude, OpenAI, Ollama) | `grammar_agent/llm.py` |
| LangGraph workflow, tool calling, structured output | `grammar_agent/graph.py` |
| MCP server (`search_grammar`, `list_sections`) | `grammar_agent/mcp_server.py` |
| Run log in SQLite, model comparison as one SQL query | `grammar_agent/runlog.py` |
| Evaluation without a judge model | `grammar_agent/evaluate.py` |
| Tracing | LangSmith, switched on through `.env` |

## Quickstart

Python 3.10 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[embed,dev]"        # or: pip install -r requirements-embed.txt -r requirements-dev.txt
cp .env.example .env                 # add the API keys you have
pytest                               # offline, no keys needed
python -m grammar_agent.cli "mit 后面要接什么格?" --model deepseek:deepseek-flash
python -m grammar_agent.evaluate --models deepseek:deepseek-flash anthropic:claude-haiku-5-5 --baseline --repeats 3
python -m grammar_agent.mcp_server
```

The textbook is copyrighted and not in the repository. Without `data/sections.jsonl` the agent runs on a
six-section demo corpus (use `--questions data/eval/demo_generation_questions.jsonl --oos ""` to evaluate on it).

## Design decisions

- **LangGraph instead of a chain.** Two loops are needed: the model may search again, and an answer with invalid
  citations is redone once. Both are bounded (`MAX_AGENT_TURNS`, `MAX_ANSWER_ATTEMPTS`).
- **The answer step gets a fresh prompt, not the tool-call history.** Providers format tool calls differently;
  rebuilding the prompt makes the answer step identical for every model, which a comparison needs.
  The cost is that the answer step does not see why the model searched what it searched.
- **Hybrid retrieval, BM25 tokenizer without stopword removal.** In a grammar book `der/dem/mit/nach` are the
  topic of the questions, so a standard stopword list would delete the content.
- **Citation check against what was retrieved.** Cheap and deterministic. It rules out invented section numbers,
  not unsupported sentences (see Limitations).

## Evaluation

For answerable questions: share of expected key points found in the answer, whether a gold section was cited
and retrieved, wrong refusals. For questions the book cannot answer: share correctly refused. For every run:
citation validity, latency and tokens. `--baseline` repeats the run without the search agent, to check whether
the extra model calls are worth their cost. `--repeats N` runs every question N times, because model output
varies between runs. The report gives a 95% bootstrap interval per metric (questions are resampled, so repeats
of one question do not count as independent) and the paired difference to the first model; a difference whose
interval contains 0 is not a finding. Answers and search queries are stored in the local, git-ignored
`results/runs.sqlite` for error analysis, for example the questions two models both get wrong:

```sql
SELECT question_id FROM runs WHERE batch = ? AND kind = 'answerable' AND coverage < 0.5
GROUP BY question_id HAVING COUNT(DISTINCT model) = (SELECT COUNT(DISTINCT model) FROM runs WHERE batch = ?);
```

Retrieval results (BM25, dense and hybrid) are reported in
[german-grammar-rag](https://github.com/Xing0722/German-grammar-rag). This repository does not report
answer quality for any model.

## Data protection

Every hosted provider (`deepseek`, `anthropic`, `openai`) receives the question and the retrieved textbook
excerpts, and LangSmith tracing, if switched on, stores them as well. No personal data is involved, but the
excerpts are copyrighted: use your own copy of the book, and check the provider's terms and server location
before using other material. `ollama:<model>` runs fully on your machine and sends nothing anywhere.

## Limitations

- Models are not run under identical settings: DeepSeek is set to temperature 0, the other providers use their
  defaults. Use `--repeats` and read differences together with their intervals.
- The questions were drafted with an LLM; labels and key points are not fully reviewed by a person.
- Key points are matched as strings, which misses paraphrases.
- The citation check shows that a cited section was retrieved, not that it supports the sentence.
- A model that searches several times sees more sections, so `gold_retrieved` has to be read together with `sections_seen`.
- One textbook with 52 sections and a few dozen questions: small differences between models are noise.

## License

MIT for the code and the demo corpus (see `LICENSE`). The textbook is not included and not covered.
