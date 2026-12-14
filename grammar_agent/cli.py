"""Ask one question:  python -m grammar_agent.cli "dem 什么时候用" --model deepseek:deepseek-flash"""
import argparse
from pathlib import Path

from . import config
from .graph import build_graph, run
from .knowledge import KnowledgeBase
from .llm import load_llm
from .runlog import log, new_batch


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("question")
    p.add_argument("--model", default=config.DEFAULT_MODEL, help="provider:model")
    args = p.parse_args()

    graph = build_graph(load_llm(args.model), KnowledgeBase())
    record = run(graph, args.question, args.model)
    Path(config.DB_PATH).parent.mkdir(exist_ok=True)
    log(config.DB_PATH, new_batch(), record)

    print("检索词:", record["queries"] or "(模型没有调用工具,用原问题检索)")
    print("检索到:", record["retrieved"])
    print("\n" + record["answer"])
    print("\n引用:", record["citations"])
    if record["problem"]:
        print("⚠", record["problem"])
    print(f"[{record['model']} · {record['latency_s']}s · "
          f"{record['input_tokens']}+{record['output_tokens']} tokens]")


if __name__ == "__main__":
    main()
