# Project 3: AI Knowledge Base / RAG Workbench — "RagVault"

## One-Sentence Pitch
A full-stack app where users upload documents, chunk and index them, search semantically, ask questions with citations, and compare retrieval strategies.

## Target User
- Developers building RAG pipelines who want a visual workbench
- Researchers organizing paper collections
- Technical writers managing knowledge bases

## Core Problem
Building RAG systems requires stitching together chunking, embedding, vector DB, and retrieval — RagVault makes it visual and interactive.

## Key Features
1. **Document Upload** — Paste text or upload .txt/.md files
2. **Chunking Strategies** — Fixed-size, sentence-boundary, recursive split
3. **Semantic Search** — TF-IDF + cosine similarity (no external API needed)
4. **Q&A with Citations** — Ask questions, get answers with source chunks
5. **Retrieval Comparison** — Side-by-side comparison of chunking strategies
6. **Embedding Visualization** — 2D projection of document chunks
7. **Document Library** — Manage uploaded documents
8. **Export** — JSON export of chunks and search results

## Tech Stack
- **Backend**: Python + FastAPI + SQLite + scikit-learn (TF-IDF)
- **Frontend**: Vanilla JS + Canvas for visualization
- **NLP**: scikit-learn TfidfVectorizer, NLTK sentence tokenizer
- **Tests**: pytest

## Architecture
```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│   Browser    │────▶│  FastAPI     │────▶│   SQLite    │
│   (JS SPA)   │◀────│  Backend     │◀────│   Database  │
└─────────────┘     └──────┬───────┘     └─────────────┘
                           │
                    ┌──────┴──────┐
                    │ RAG Engine   │
                    │ - chunking   │
                    │ - TF-IDF     │
                    │ - retrieval  │
                    └─────────────┘
```

## Data Model
- **documents**: id, title, content, chunk_count, created_at
- **chunks**: id, doc_id, text, chunk_index, strategy, embedding_vector (JSON)
- **queries**: id, doc_id, query_text, results (JSON), created_at

## API Routes
- `POST /api/documents` — Upload document
- `GET /api/documents` — List documents
- `GET /api/documents/{id}` — Get document with chunks
- `DELETE /api/documents/{id}` — Delete document
- `POST /api/search` — Semantic search
- `POST /api/ask` — Q&A with citations
- `POST /api/compare` — Compare chunking strategies

## UI Screens
1. Document Library: Upload, list, delete documents
2. Document View: Chunks displayed with strategy labels
3. Search: Query input + ranked results with scores
4. Q&A: Question input + answer with highlighted citations
5. Compare: Side-by-side chunking strategy comparison
6. Visualize: 2D scatter plot of chunk embeddings

## Definition of Done
- [ ] Backend with all routes
- [ ] Chunking engine with 3 strategies
- [ ] TF-IDF search + Q&A
- [ ] Frontend with all screens
- [ ] Tests passing
- [ ] README + CI
