"""
RagVault — API Tests
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

import pytest
from fastapi.testclient import TestClient
from main import app, Base, engine, SessionLocal, CHUNK_STRATEGIES, TfidfEngine

client = TestClient(app)

SAMPLE_TEXT = """
Machine learning is a subset of artificial intelligence. It focuses on building systems that learn from data.
Deep learning is a type of machine learning. It uses neural networks with many layers.
Natural language processing deals with text and speech. It enables machines to understand human language.
Computer vision processes images and videos. It can identify objects, faces, and scenes.
Reinforcement learning trains agents through rewards. It is used in robotics and game playing.
"""

@pytest.fixture(autouse=True)
def clean_db():
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    yield
    Base.metadata.drop_all(engine)


class TestRoot:
    def test_root(self):
        r = client.get("/")
        assert r.status_code == 200
        assert r.json()["app"] == "RagVault"
        assert "strategies" in r.json()


class TestDocuments:
    def test_create_document(self):
        r = client.post("/api/documents", json={"title": "Test Doc", "content": SAMPLE_TEXT, "strategy": "sentence"})
        assert r.status_code == 200
        data = r.json()
        assert data["title"] == "Test Doc"
        assert data["chunk_count"] > 0
        assert data["strategy"] == "sentence"

    def test_create_all_strategies(self):
        for strat in ["fixed", "sentence", "paragraph"]:
            r = client.post("/api/documents", json={"title": f"Doc {strat}", "content": SAMPLE_TEXT, "strategy": strat})
            assert r.status_code == 200
            assert r.json()["chunk_count"] > 0

    def test_invalid_strategy(self):
        r = client.post("/api/documents", json={"title": "Bad", "content": "test", "strategy": "invalid"})
        assert r.status_code == 400

    def test_list_documents(self):
        for i in range(3):
            client.post("/api/documents", json={"title": f"Doc {i}", "content": SAMPLE_TEXT})
        r = client.get("/api/documents")
        assert len(r.json()) == 3

    def test_get_document(self):
        created = client.post("/api/documents", json={"title": "Detail Test", "content": SAMPLE_TEXT}).json()
        r = client.get(f"/api/documents/{created['id']}")
        assert r.status_code == 200
        data = r.json()
        assert data["title"] == "Detail Test"
        assert len(data["chunks"]) == created["chunk_count"]

    def test_get_nonexistent(self):
        r = client.get("/api/documents/9999")
        assert r.status_code == 404

    def test_delete_document(self):
        created = client.post("/api/documents", json={"title": "Delete Me", "content": SAMPLE_TEXT}).json()
        r = client.delete(f"/api/documents/{created['id']}")
        assert r.status_code == 200
        r2 = client.get(f"/api/documents/{created['id']}")
        assert r2.status_code == 404


class TestSearch:
    def test_search(self):
        client.post("/api/documents", json={"title": "ML Doc", "content": SAMPLE_TEXT})
        r = client.post("/api/search", json={"query": "machine learning neural networks", "top_k": 5})
        assert r.status_code == 200
        data = r.json()
        assert len(data["results"]) > 0
        assert all("score" in res and "text" in res for res in data["results"])

    def test_search_specific_doc(self):
        created = client.post("/api/documents", json={"title": "Specific", "content": SAMPLE_TEXT}).json()
        r = client.post("/api/search", json={"query": "deep learning", "doc_id": created["id"]})
        assert r.status_code == 200
        assert len(r.json()["results"]) > 0

    def test_search_empty(self):
        r = client.post("/api/search", json={"query": "anything"})
        assert r.status_code == 200
        assert r.json()["results"] == []


class TestAsk:
    def test_ask_question(self):
        client.post("/api/documents", json={"title": "QA Doc", "content": SAMPLE_TEXT})
        r = client.post("/api/ask", json={"query": "What is deep learning?"})
        assert r.status_code == 200
        data = r.json()
        assert "answer" in data
        assert "citations" in data
        assert len(data["citations"]) > 0

    def test_ask_no_docs(self):
        r = client.post("/api/ask", json={"query": "What is AI?"})
        assert r.status_code == 200
        assert "No documents" in r.json()["answer"]


class TestCompare:
    def test_compare_strategies(self):
        created = client.post("/api/documents", json={"title": "Compare", "content": SAMPLE_TEXT}).json()
        r = client.post("/api/compare", json={"doc_id": created["id"]})
        assert r.status_code == 200
        data = r.json()
        assert "fixed" in data["comparisons"]
        assert "sentence" in data["comparisons"]
        assert "paragraph" in data["comparisons"]
        for strat, info in data["comparisons"].items():
            assert "chunk_count" in info
            assert "avg_chunk_length" in info
            assert "sample_chunks" in info

    def test_compare_nonexistent(self):
        r = client.post("/api/compare", json={"doc_id": 9999})
        assert r.status_code == 404


class TestTfidfEngine:
    def test_fit_and_search(self):
        texts = ["machine learning is great", "deep learning uses neural networks", "natural language processing handles text"]
        engine = TfidfEngine()
        engine.fit(texts)
        results = engine.search("neural networks")
        assert len(results) > 0
        assert results[0]["text"] == "deep learning uses neural networks"

    def test_answer(self):
        texts = ["Python is a programming language", "JavaScript runs in browsers", "Rust is memory safe"]
        engine = TfidfEngine()
        engine.fit(texts)
        result = engine.answer("What is Python?")
        assert "answer" in result
        assert len(result["citations"]) > 0


class TestChunkingStrategies:
    def test_fixed_chunks(self):
        from main import chunk_fixed
        chunks = chunk_fixed(SAMPLE_TEXT, size=50, overlap=10)
        assert len(chunks) > 1

    def test_sentence_chunks(self):
        from main import chunk_sentence
        chunks = chunk_sentence(SAMPLE_TEXT, max_sentences=2)
        assert len(chunks) > 1

    def test_paragraph_chunks(self):
        from main import chunk_paragraph
        chunks = chunk_paragraph(SAMPLE_TEXT)
        assert len(chunks) >= 1
