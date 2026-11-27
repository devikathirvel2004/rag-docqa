"""Offline tests: fake embeddings + fake LLM, so no Ollama/OpenAI is needed."""
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.ingest import ingest_path, load_documents, split_documents
from app.rag import NO_ANSWER, answer_question, format_context
from app.vectorstore import get_vectorstore

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "sample_docs"


@pytest.fixture()
def store(tmp_path):
    return get_vectorstore(
        embeddings=DeterministicFakeEmbedding(size=64),
        persist_dir=str(tmp_path / "chroma"),
        collection="test",
    )


def test_load_and_split_documents():
    docs = load_documents(SAMPLES)
    assert {d.metadata["source"] for d in docs} == {"leave_policy.md", "it_support_faq.md"}
    chunks = split_documents(docs)
    assert len(chunks) >= len(docs)


def test_load_documents_missing_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path)


def test_ingest_and_answer_returns_sources(store):
    n = ingest_path(SAMPLES, vectorstore=store)
    assert n > 0
    llm = FakeListChatModel(responses=["24 days of annual leave [1]"])
    result = answer_question("How many days of annual leave?", vectorstore=store, llm=llm, k=3)
    assert "24" in result["answer"]
    assert len(result["sources"]) == 3
    assert result["latency_ms"] >= 0


def test_empty_store_returns_no_answer(store):
    result = answer_question("anything?", vectorstore=store,
                             llm=FakeListChatModel(responses=["should not be called"]))
    assert result["answer"] == NO_ANSWER
    assert result["sources"] == []


def test_format_context_numbers_sources():
    from langchain_core.documents import Document

    ctx = format_context([Document(page_content="hello", metadata={"source": "a.pdf", "page": 0})])
    assert ctx.startswith("[1] (source: a.pdf, page 1)")


def test_pdf_loading_keeps_page_numbers(tmp_path):
    from reportlab.pdfgen import canvas

    pdf = tmp_path / "doc.pdf"
    c = canvas.Canvas(str(pdf))
    c.drawString(72, 750, "Page one text about refunds.")
    c.showPage()
    c.drawString(72, 750, "Page two text about shipping.")
    c.save()
    docs = load_documents(pdf)
    assert [d.metadata["page"] for d in docs] == [0, 1]
    assert docs[0].metadata["source"] == "doc.pdf"


def test_api_ask_and_health(store, monkeypatch):
    from fastapi.testclient import TestClient

    from app import api

    ingest_path(SAMPLES, vectorstore=store)
    llm = FakeListChatModel(responses=["24 days [1]"])
    monkeypatch.setattr(
        api, "answer_question",
        lambda q, k=None: answer_question(q, vectorstore=store, llm=llm, k=k),
    )
    client = TestClient(api.app)
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/ask", json={"question": "How many leave days?"})
    assert r.status_code == 200 and r.json()["sources"]
    assert client.post("/ask", json={"question": "x"}).status_code == 422
    bad = client.post("/ingest", files={"file": ("x.exe", b"abc")})
    assert bad.status_code == 400
