# RagVault — AI Knowledge Base / RAG Workbench

[![Tests](https://img.shields.io/badge/tests-20%2F20%20passing-brightgreen)]()
[![Python](https://img.shields.io/badge/python-3.13-blue)]()

Upload documents, chunk them with different strategies, search semantically, ask questions with citations, and compare retrieval approaches.

## ✨ Features

| Feature | Description |
|---------|-------------|
| 📄 **Document Upload** | Paste text or upload .txt/.md files |
| ✂️ **3 Chunking Strategies** | Fixed-size, sentence-boundary, paragraph |
| 🔍 **Semantic Search** | TF-IDF + cosine similarity |
| ❓ **Q&A with Citations** | Ask questions, get answers with source chunks |
| 📊 **Strategy Comparison** | Side-by-side chunking comparison |
| 📈 **Score Visualization** | Relevance bars on search results |

## 🚀 Quick Start

```bash
cd project3-rag-workbench/backend
pip install fastapi sqlalchemy pytest httpx scikit-learn
python main.py
# Open http://localhost:9003
```

## 🧪 Tests

```bash
cd project3-rag-workbench
pytest tests/ -v
# 20 tests, all passing
```

## 🛠️ Tech Stack

- **Backend**: Python 3.13, FastAPI, SQLAlchemy, scikit-learn (TF-IDF)
- **Frontend**: Vanilla JS, Canvas particles
- **NLP**: Custom TF-IDF engine with cosine similarity

## 📝 API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/documents` | Upload + index document |
| GET | `/api/documents` | List documents |
| GET | `/api/documents/{id}` | Get document with chunks |
| DELETE | `/api/documents/{id}` | Delete document |
| POST | `/api/search` | Semantic search |
| POST | `/api/ask` | Q&A with citations |
| POST | `/api/compare` | Compare chunking strategies |

## 📄 License

MIT
