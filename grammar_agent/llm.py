"""Model-agnostic LLM layer: one "provider:model" string in, a LangChain chat model out.

This is the only module that knows about providers. Each provider differs in two ways
that matter to the graph, and both are recorded here:
  * constructor arguments (keys, base URL, thinking mode, temperature)
  * which structured-output method works reliably
"""
import os
from collections.abc import Callable
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel

from . import config  # noqa: F401  (importing it loads .env)


def _deepseek(model: str) -> BaseChatModel:
    from langchain_deepseek import ChatDeepSeek

    # Thinking is on by default. It is switched off so that temperature applies and
    # tool-call turns do not have to send reasoning_content back to the API.
    return ChatDeepSeek(model=model, temperature=0, max_retries=3,
                        extra_body={"thinking": {"type": "disabled"}})


def _anthropic(model: str) -> BaseChatModel:
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(model=model, max_tokens=2000, max_retries=3)


def _openai(model: str) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=model, max_retries=3)


def _ollama(model: str) -> BaseChatModel:
    from langchain_ollama import ChatOllama

    # Ollama's default context window can be too small for several textbook sections
    # and drops the overflow without an error, so set it explicitly.
    return ChatOllama(model=model, temperature=0, num_ctx=16384)


@dataclass(frozen=True)
class Provider:
    build: Callable[[str], BaseChatModel]
    structured_method: str
    key_variable: str | None


PROVIDERS = {
    "deepseek": Provider(_deepseek, "function_calling", "DEEPSEEK_API_KEY"),
    "anthropic": Provider(_anthropic, "json_schema", "ANTHROPIC_API_KEY"),
    "openai": Provider(_openai, "json_schema", "OPENAI_API_KEY"),
    "ollama": Provider(_ollama, "json_schema", None),   # local model, no key
}


@dataclass(frozen=True)
class LLM:
    spec: str
    chat: BaseChatModel
    structured_method: str

    def with_tools(self, tools: list):
        return self.chat.bind_tools(tools)

    def structured(self, schema):
        """Returns {"raw": AIMessage, "parsed": schema | None, "parsing_error": ...}."""
        return self.chat.with_structured_output(schema, method=self.structured_method, include_raw=True)


def load_llm(spec: str) -> LLM:
    provider_name, _, model = spec.partition(":")
    if provider_name not in PROVIDERS or not model:
        raise ValueError(f"model must look like provider:model with provider in {sorted(PROVIDERS)}, got {spec!r}")
    provider = PROVIDERS[provider_name]
    if provider.key_variable and not os.environ.get(provider.key_variable):
        raise RuntimeError(f"{spec}: {provider.key_variable} is not set (put it in .env, see .env.example)")
    return LLM(spec, provider.build(model), provider.structured_method)
