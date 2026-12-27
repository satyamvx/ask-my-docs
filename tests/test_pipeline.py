from pathlib import Path

import pytest

from rag.bm25 import BM25
from rag.chunking import chunk_document
from rag.config import Settings
from rag.embeddings import HashEmbedder
from rag.pipeline import REFUSAL, Pipeline

DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(scope="module")
def rag():
    pipeline = Pipeline(Settings(database_url="", api_key=""))
    pipeline.ingest(DATA)
    return pipeline


def test_chunks_keep_section_and_size():
    chunks = chunk_document("a.md", "# Fees\n" + "The fee is due. " * 100, HashEmbedder())
    assert len(chunks) > 1
    assert all(c.section == "Fees" and len(c.text) <= 700 for c in chunks)


def test_bm25_ranks_matching_document_first():
    scores = BM25(["library books", "hostel rules"]).scores("hostel")
    assert scores[1] > scores[0]


def test_answer_has_citation(rag):
    result = rag.ask("What is the revaluation fee?")
    assert "800" in result["answer"]
    assert result["citations"][0]["section"] == "Revaluation"


def test_refuses_unrelated_question(rag):
    result = rag.ask("Who won the cricket world cup?")
    assert result["answer"] == REFUSAL
    assert result["citations"] == []


def test_reingest_does_not_duplicate(rag):
    before = len(rag.chunks)
    rag.ingest(DATA)
    assert len(rag.chunks) == before
