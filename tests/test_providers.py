"""The real LangChain provider classes against a local fake server: checks the whole
wiring (tool binding, structured output, token counts) without keys or cost."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from grammar_agent import config
from grammar_agent.graph import build_graph, run
from grammar_agent.knowledge import KnowledgeBase
from grammar_agent.llm import load_llm

ANSWER = {"found": True, "answer": "mit 后面接与格", "citations": ["demo-2"]}
requests: list[tuple[str, dict]] = []


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        requests.append((self.path, body))
        names = [t.get("name") or t["function"]["name"] for t in body.get("tools", [])]
        searching = "search_grammar" in names
        searched = any(m["role"] == "tool" or "tool_result" in json.dumps(m["content"]) for m in body["messages"])
        if "/messages" in self.path:                                   # Anthropic format
            if searching and not searched:
                content, stop = [{"type": "tool_use", "id": "t1", "name": "search_grammar",
                                  "input": {"query": "mit Dativ"}}], "tool_use"
            else:
                content, stop = [{"type": "text", "text": json.dumps(ANSWER, ensure_ascii=False)}], "end_turn"
            reply = {"id": "m1", "type": "message", "role": "assistant", "model": body["model"],
                     "content": content, "stop_reason": stop, "usage": {"input_tokens": 10, "output_tokens": 5}}
        else:                                                          # OpenAI format
            message = {"role": "assistant", "content": "done"}
            if names and not (searching and searched):
                name = names[0]
                args = {"query": "mit Dativ"} if searching else ANSWER
                message = {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "c1", "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}]}
            reply = {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                     "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def server(monkeypatch):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_port}"
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test")
    monkeypatch.setenv("DEEPSEEK_API_BASE", url)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
    requests.clear()
    yield url
    httpd.shutdown()


@pytest.mark.parametrize("spec", ["deepseek:deepseek-flash", "anthropic:claude-haiku-5-5"])
def test_same_graph_runs_on_both_providers(server, spec):
    kb = KnowledgeBase(str(config.ROOT / "data/demo/sections.jsonl"), "hash")
    record = run(build_graph(load_llm(spec), kb), "mit 后面要接什么格?", spec)
    assert record["queries"] == ["mit Dativ"]
    assert record["citations"] == ["demo-2"] and record["problem"] == ""
    assert record["input_tokens"] == 30 and record["output_tokens"] == 15
    if spec.startswith("deepseek"):
        assert requests[0][1]["thinking"] == {"type": "disabled"}


def test_missing_api_key_is_reported_before_any_request(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        load_llm("deepseek:deepseek-flash")
