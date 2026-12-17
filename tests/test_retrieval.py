"""Chunking, tokenizer and ranking: the parts that decide what the model gets to see."""
import pytest

from grammar_agent import config
from grammar_agent.knowledge import KnowledgeBase
from grammar_agent.retrieval.chunking import build_chunks, split_section
from grammar_agent.retrieval.retrieve import MODES, retrieve, rrf
from grammar_agent.retrieval.tokenize_zh_de import tokenize

DEMO = str(config.ROOT / "data/demo/sections.jsonl")


def section(text: str, sid: str = "1.1") -> dict:
    return {"id": sid, "title": "Titel", "text": text, "page_start": 1, "page_end": 1}


def test_tokenizer_keeps_german_words_whole():
    assert tokenize("Abhängigkeiten über Straße") == ["abhängigkeiten", "über", "straße"]


def test_tokenizer_handles_mixed_chinese_and_german():
    tokens = tokenize("介词 mit 后面接与格")
    assert "mit" in tokens and "介词" in tokens


def test_stopwords_are_kept_by_default_because_they_are_the_content():
    assert "mit" in tokenize("mit dem Auto")
    assert "mit" not in tokenize("mit dem Auto", drop_stopwords=True)


def test_chunks_never_split_a_line_and_carry_their_heading():
    lines = [f"Zeile {i}: " + "x" * 40 for i in range(30)]
    chunks = split_section(section("\n".join(lines)), max_chars=200, overlap=60)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk["text"].startswith("[1.1] Titel\n")
        body = chunk["text"].split("\n")[1:]
        assert all(line in lines for line in body)


def test_consecutive_chunks_overlap():
    lines = [f"Zeile {i}: " + "y" * 30 for i in range(20)]
    chunks = split_section(section("\n".join(lines)), max_chars=200, overlap=80)
    first, second = (c["text"].split("\n")[1:] for c in chunks[:2])
    assert first[-1] in second          # the end of one chunk is repeated at the start of the next
    assert second[0] != first[0]


def test_overlong_line_is_hard_split():
    chunks = split_section(section("z" * 1200), max_chars=500, overlap=50)
    assert len(chunks) == 3


def test_overlap_must_be_smaller_than_chunk():
    with pytest.raises(AssertionError):
        split_section(section("a"), max_chars=100, overlap=100)


def test_chunk_ids_are_unique_across_sections():
    chunks = build_chunks([section("a\nb", "1.1"), section("c\nd", "1.2")])
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)


def test_rrf_rewards_agreement_between_rankings():
    assert set(rrf([[1, 2, 3], [3, 2, 9]])[:2]) == {2, 3}      # 1 and 9 each appear in one ranking only


def test_rrf_with_one_ranking_keeps_its_order():
    assert rrf([[5, 4, 3]]) == [5, 4, 3]


def test_retrieval_returns_each_section_once_best_first():
    kb = KnowledgeBase(DEMO, "hash")
    hits = retrieve(kb.index, "mit Dativ", "hybrid", top_sections=3)
    ids = [h["section_id"] for h in hits]
    assert len(ids) == len(set(ids)) and [h["rank"] for h in hits] == list(range(1, len(hits) + 1))


def test_bm25_only_mode_needs_no_embedder():
    kb = KnowledgeBase(DEMO, "none")
    assert kb.mode == "bm25" and kb.search("mit Dativ")


def test_bm25_returns_nothing_without_word_overlap():
    assert KnowledgeBase(DEMO, "none").search("qqqq zzzz") == []


def test_unknown_mode_is_rejected():
    kb = KnowledgeBase(DEMO, "hash")
    assert "bm25" in MODES
    with pytest.raises(ValueError):
        retrieve(kb.index, "mit", "nope")
