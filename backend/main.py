"""
RagVault — AI Knowledge Base / RAG Workbench
Backend: FastAPI + SQLite + scikit-learn TF-IDF
"""
import os, json, re, math, hashlib
from datetime import datetime, timezone
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy import create_engine, Column, Integer, String, Float, Text, DateTime, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship, Session

DB_PATH = os.path.join(os.path.dirname(__file__), "ragvault.db")
engine = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()

class Document(Base):
    __tablename__ = "documents"
    id = Column(Integer, primary_key=True, autoincrement=True)
    title = Column(String(500))
    content = Column(Text)
    chunk_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    chunks = relationship("Chunk", back_populates="document", cascade="all, delete")

class Chunk(Base):
    __tablename__ = "chunks"
    id = Column(Integer, primary_key=True, autoincrement=True)
    doc_id = Column(Integer, ForeignKey("documents.id"))
    text = Column(Text)
    chunk_index = Column(Integer)
    strategy = Column(String(50))
    vector_json = Column(Text, default="[]")  # Store TF-IDF vector as JSON
    document = relationship("Document", back_populates="chunks")

class QueryLog(Base):
    __tablename__ = "query_logs"
    id = Column(Integer, primary_key=True, autoincrement=True)
    doc_id = Column(Integer, nullable=True)
    query_text = Column(Text)
    results_json = Column(Text, default="[]")
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

Base.metadata.create_all(engine)

# ── Chunking Engine ──────────────────────────────────────────────
def chunk_fixed(text: str, size: int = 200, overlap: int = 40) -> list[str]:
    """Fixed-size chunking with overlap."""
    chunks = []
    words = text.split()
    step = size - overlap
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i+size])
        if chunk.strip():
            chunks.append(chunk)
        i += max(step, 1)
    return chunks

def chunk_sentence(text: str, max_sentences: int = 5) -> list[str]:
    """Sentence-boundary chunking."""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    for i in range(0, len(sentences), max_sentences):
        chunk = " ".join(sentences[i:i+max_sentences])
        if chunk.strip():
            chunks.append(chunk)
    return chunks

def chunk_paragraph(text: str) -> list[str]:
    """Paragraph-boundary chunking."""
    chunks = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]
    return chunks if chunks else [text]

CHUNK_STRATEGIES = {
    "fixed": chunk_fixed,
    "sentence": chunk_sentence,
    "paragraph": chunk_paragraph,
}

# ── TF-IDF Engine ────────────────────────────────────────────────
class TfidfEngine:
    def __init__(self):
        self.vocab = {}
        self.idf = {}
        self.doc_vectors = []
        self.doc_texts = []

    def fit(self, texts: list[str]):
        """Build TF-IDF index from texts."""
        self.doc_texts = texts
        # Tokenize
        tokenized = []
        for text in texts:
            tokens = re.findall(r'\b[a-z]{2,}\b', text.lower())
            tokenized.append(tokens)
        # Build vocab
        df = {}
        for tokens in tokenized:
            seen = set(tokens)
            for t in seen:
                df[t] = df.get(t, 0) + 1
        n = len(texts)
        self.idf = {t: math.log((n + 1) / (df_t + 1)) + 1 for t, df_t in df.items()}
        self.vocab = {t: i for i, t in enumerate(sorted(self.idf.keys()))}
        # Build vectors
        self.doc_vectors = []
        for tokens in tokenized:
            tf = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            vec = [0.0] * len(self.vocab)
            for t, count in tf.items():
                if t in self.vocab:
                    vec[self.vocab[t]] = count * self.idf.get(t, 0)
            # Normalize
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vec = [v / norm for v in vec]
            self.doc_vectors.append(vec)
        return self

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        """Search index for query, return top_k results with scores."""
        tokens = re.findall(r'\b[a-z]{2,}\b', query.lower())
        tf = {}
        for t in tokens:
            tf[t] = tf.get(t, 0) + 1
        qvec = [0.0] * len(self.vocab)
        for t, count in tf.items():
            if t in self.vocab:
                qvec[self.vocab[t]] = count * self.idf.get(t, 0)
        norm = math.sqrt(sum(v * v for v in qvec)) or 1.0
        qvec = [v / norm for v in qvec]

        scores = []
        for i, dvec in enumerate(self.doc_vectors):
            score = sum(a * b for a, b in zip(qvec, dvec))
            if score > 0:
                scores.append({"index": i, "score": score, "text": self.doc_texts[i]})
        scores.sort(key=lambda x: x["score"], reverse=True)
        return scores[:top_k]

    def answer(self, query: str, top_k: int = 3) -> dict:
        """Simple extractive Q&A: return top chunks as answer."""
        results = self.search(query, top_k)
        if not results:
            return {"answer": "No relevant information found.", "citations": []}
        answer_parts = [r["text"] for r in results]
        return {
            "answer": " ".join(answer_parts[:2]),
            "citations": [{"text": r["text"][:200], "score": round(r["score"], 4), "chunk_index": r["index"]} for r in results]
        }

# ── FastAPI App ───────────────────────────────────────────────────
app = FastAPI(title="RagVault", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class DocCreate(BaseModel):
    title: str
    content: str
    strategy: str = "sentence"

class SearchQuery(BaseModel):
    query: str
    doc_id: Optional[int] = None
    top_k: int = 8

class AskQuery(BaseModel):
    query: str
    doc_id: Optional[int] = None

class CompareQuery(BaseModel):
    doc_id: int

# ── API Routes ───────────────────────────────────────────────────
@app.post("/api/documents")
def create_document(body: DocCreate):
    db: Session = SessionLocal()
    try:
        if body.strategy not in CHUNK_STRATEGIES:
            raise HTTPException(400, f"Unknown strategy: {body.strategy}. Use: {list(CHUNK_STRATEGIES.keys())}")
        doc = Document(title=body.title, content=body.content)
        db.add(doc)
        db.flush()
        # Chunk
        chunks = CHUNK_STRATEGIES[body.strategy](body.content)
        # Build TF-IDF for this document's chunks
        if chunks:
            engine = TfidfEngine()
            engine.fit(chunks)
        for i, chunk_text in enumerate(chunks):
            # Store a simple hash of the vector (for demo, we don't store full vectors)
            vec_hash = hashlib.md5(chunk_text.encode()).hexdigest()[:16]
            db.add(Chunk(doc_id=doc.id, text=chunk_text, chunk_index=i, strategy=body.strategy, vector_json=vec_hash))
        doc.chunk_count = len(chunks)
        db.commit()
        return {"id": doc.id, "title": doc.title, "chunk_count": doc.chunk_count, "strategy": body.strategy}
    finally:
        db.close()

@app.get("/api/documents")
def list_documents():
    db: Session = SessionLocal()
    try:
        docs = db.query(Document).order_by(Document.created_at.desc()).all()
        return [{"id": d.id, "title": d.title, "chunk_count": d.chunk_count, "created_at": d.created_at.isoformat()} for d in docs]
    finally:
        db.close()

@app.get("/api/documents/{doc_id}")
def get_document(doc_id: int):
    db: Session = SessionLocal()
    try:
        doc = db.query(Document).filter_by(id=doc_id).first()
        if not doc:
            raise HTTPException(404, "Document not found")
        chunks = [{"id": c.id, "text": c.text, "chunk_index": c.chunk_index, "strategy": c.strategy} for c in doc.chunks]
        return {"id": doc.id, "title": doc.title, "content": doc.content, "chunk_count": doc.chunk_count, "chunks": chunks, "created_at": doc.created_at.isoformat()}
    finally:
        db.close()

@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: int):
    db: Session = SessionLocal()
    try:
        doc = db.query(Document).filter_by(id=doc_id).first()
        if not doc:
            raise HTTPException(404, "Document not found")
        db.delete(doc)
        db.commit()
        return {"ok": True}
    finally:
        db.close()

@app.post("/api/search")
def search(body: SearchQuery):
    db: Session = SessionLocal()
    try:
        if body.doc_id:
            doc = db.query(Document).filter_by(id=body.doc_id).first()
            if not doc:
                raise HTTPException(404, "Document not found")
            chunks = [c.text for c in sorted(doc.chunks, key=lambda x: x.chunk_index)]
        else:
            # Search across all documents
            all_chunks = db.query(Chunk).all()
            chunks = [c.text for c in all_chunks]
        if not chunks:
            return {"results": [], "query": body.query}
        tfidf = TfidfEngine()
        tfidf.fit(chunks)
        results = tfidf.search(body.query, body.top_k)
        db.add(QueryLog(doc_id=body.doc_id, query_text=body.query, results_json=json.dumps(results[:5])))
        db.commit()
        return {"results": results, "query": body.query, "total_chunks_searched": len(chunks)}
    finally:
        db.close()

@app.post("/api/ask")
def ask(body: AskQuery):
    db: Session = SessionLocal()
    try:
        if body.doc_id:
            doc = db.query(Document).filter_by(id=body.doc_id).first()
            if not doc:
                raise HTTPException(404, "Document not found")
            chunks = [c.text for c in sorted(doc.chunks, key=lambda x: x.chunk_index)]
        else:
            all_chunks = db.query(Chunk).all()
            chunks = [c.text for c in all_chunks]
        if not chunks:
            return {"answer": "No documents indexed yet.", "citations": []}
        tfidf = TfidfEngine()
        tfidf.fit(chunks)
        result = tfidf.answer(body.query)
        result["query"] = body.query
        return result
    finally:
        db.close()

@app.post("/api/compare")
def compare_strategies(body: CompareQuery):
    db: Session = SessionLocal()
    try:
        doc = db.query(Document).filter_by(id=body.doc_id).first()
        if not doc:
            raise HTTPException(404, "Document not found")
        comparisons = {}
        for strat_name, strat_fn in CHUNK_STRATEGIES.items():
            chunks = strat_fn(doc.content)
            comparisons[strat_name] = {
                "chunk_count": len(chunks),
                "avg_chunk_length": round(sum(len(c) for c in chunks) / max(len(chunks), 1), 1),
                "sample_chunks": chunks[:3],
                "chunks": chunks,
            }
        return {"doc_id": body.doc_id, "comparisons": comparisons}
    finally:
        db.close()

@app.get("/api/health")
def health():
    return {"ok": True, "app": "RagVault", "version": "1.0.0"}

# Serve frontend
from fastapi.responses import HTMLResponse
import os as _os
_frontend_path = _os.path.join(_os.path.dirname(__file__), "..", "frontend", "index.html")

@app.get("/", response_class=HTMLResponse)
def serve_frontend():
    with open(_frontend_path) as f:
        return HTMLResponse(content=f.read())

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=9003)
