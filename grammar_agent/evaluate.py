"""Run the same questions through several models and compare them.

    python -m grammar_agent.evaluate --models deepseek:deepseek-flash anthropic:claude-haiku-5-5

Scores need no judge model: key-point string matching, citation checks and refusals on
questions the textbook cannot answer. Every run goes to SQLite; the summary is one SQL query.
"""
import argparse
import json
from pathlib import Path

from . import config
from .graph import build_graph, run
from .knowledge import KnowledgeBase
from .llm import load_llm
from .retrieval.index import load_jsonl
from .runlog import METRICS, log, new_batch, report, scores_by_question
from .stats import mean_ci, paired_diff_ci


def coverage(answer: str, key_points: list) -> float:
    """Share of key points for which at least one accepted spelling occurs in the answer."""
    if not key_points:
        raise ValueError("a question without key points has no coverage score")
    text = answer.lower()
    groups = [[kp] if isinstance(kp, str) else kp for kp in key_points]
    return sum(any(alt.lower() in text for alt in g) for g in groups) / len(groups)


def score(record: dict, question: dict) -> dict:
    gold = set(question.get("gold", []))
    if not gold:                       # out-of-scope question: only the refusal matters
        return {}
    return {
        "gold_retrieved": int(bool(gold & set(record["retrieved"]))),
        "cited_gold": int(bool(gold & set(record["citations"]))),
        # a question without key points still counts for retrieval and citation, just not for coverage
        "coverage": coverage(record["answer"], question["key_points"]) if question.get("key_points") else None,
    }


def evaluate(graph, model: str, questions: list, out_of_scope: list, db: str, batch: str) -> None:
    jobs = [("answerable", q) for q in questions] + [("out_of_scope", q) for q in out_of_scope]
    for i, (kind, q) in enumerate(jobs, 1):
        try:
            record = run(graph, q["query"], model)
        except Exception as e:         # one failed call must not lose the whole run
            record = {"model": model, "error": f"{type(e).__name__}: {e}"[:500]}
        scores = {} if "error" in record else score(record, q)
        log(db, batch, record, kind, q["id"], **scores)
        print(f"  {model} {i}/{len(jobs)} {q['id']}" + (f"  ERROR {record['error']}" if "error" in record else ""))


def intervals_markdown(db: str, batch: str, labels: list[str]) -> str:
    """Mean and 95% bootstrap interval per model and metric, plus the paired difference to the first model."""
    lines = ["| metric | model | mean [95% CI] | questions | difference to first [95% CI] |", "|---|---|---|---|---|"]
    for metric in METRICS:
        by_model = scores_by_question(db, batch, metric)
        for label in labels:
            groups = by_model.get(label)
            if not groups:
                continue
            mean, lo, hi = mean_ci(groups)
            diff = "–"
            if label != labels[0] and by_model.get(labels[0]):
                d, dlo, dhi = paired_diff_ci(groups, by_model[labels[0]])
                diff = f"{d:+.3f} [{dlo:+.3f}, {dhi:+.3f}]"
            lines.append(f"| {metric} | {label} | {mean:.3f} [{lo:.3f}, {hi:.3f}] | {len(groups)} | {diff} |")
    return "\n".join(lines) + "\n"


def to_markdown(rows: list[dict]) -> str:
    def cell(v):
        return "–" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))

    metrics = [k for k in rows[0] if k != "model"]
    lines = ["| metric | " + " | ".join(r["model"] for r in rows) + " |",
             "|---" * (len(rows) + 1) + "|"]
    lines += [f"| {m} | " + " | ".join(cell(r[m]) for r in rows) + " |" for m in metrics]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=[config.DEFAULT_MODEL])
    p.add_argument("--questions", default=str(config.ROOT / "data/eval/generation_questions.jsonl"))
    p.add_argument("--oos", default=str(config.ROOT / "data/eval/oos_questions.jsonl"))
    p.add_argument("--baseline", action="store_true",
                   help="also run each model without the search agent (plain RAG), to see what the agent adds")
    p.add_argument("--repeats", type=int, default=1,
                   help="run every question N times (model output varies between runs)")
    p.add_argument("--limit", type=int, help="only the first N questions of each file (cheap trial run)")
    args = p.parse_args(argv)

    questions = load_jsonl(args.questions)[: args.limit]
    oos = (load_jsonl(args.oos) if args.oos else [])[: args.limit]      # --oos "" = no refusal questions
    kb = KnowledgeBase()
    print(f"corpus: {kb.sections_file}  retrieval: {kb.mode} ({kb.embed_model})")
    Path(config.DB_PATH).parent.mkdir(exist_ok=True)
    batch = new_batch()
    labels: list[str] = []
    for model in args.models:
        llm = load_llm(model)
        variants = [(model, True)] + ([(f"{model} (no agent)", False)] if args.baseline else [])
        for label, agentic in variants:
            labels.append(label)
            graph = build_graph(llm, kb, agentic)
            for _ in range(args.repeats):
                evaluate(graph, label, questions, oos, config.DB_PATH, batch)

    rows = report(config.DB_PATH, batch)
    table = to_markdown(rows) + "\n" + intervals_markdown(config.DB_PATH, batch, labels)
    out = Path(config.DB_PATH).parent
    (out / "compare_models.md").write_text(table, encoding="utf-8")
    (out / "compare_models.json").write_text(json.dumps(
        {"batch": batch, "retrieval": kb.mode, "embed_model": kb.embed_model,
         "repeats": args.repeats, "n_answerable": len(questions), "n_out_of_scope": len(oos), "rows": rows}, indent=2),
        encoding="utf-8")
    print("\n" + table)


if __name__ == "__main__":
    main()
