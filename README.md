# Document Q&A – RAG with LangChain, Chroma & Ollama

A small, production-style **Retrieval-Augmented Generation (RAG)** service. Upload PDFs / text
files, ask questions in plain English, and get answers **grounded in your documents, with
source citations**.

Runs fully **locally and free** with [Ollama](https://ollama.com), and can be switched to
**OpenAI** or **Azure OpenAI** by changing one environment variable.

## Features
- Ingestion pipeline: PDF / TXT / MD → chunking → embeddings → persistent **Chroma** vector store
- LangChain (LCEL) RAG chain with a prompt that answers **only from retrieved context** and says
  "I don't know" otherwise (reduces hallucination)
- Source citations (file, page, snippet) returned with every answer
- **FastAPI** service: `POST /ask`, `POST /ingest`, `GET /health`, auto docs at `/docs`
- Provider switch: `ollama` | `openai` | `azure` (`LLM_PROVIDER` in `.env`)
- Basic **evaluation script**: retrieval hit-rate, answer keyword check, latency
- Offline unit tests (fake embeddings + fake LLM), GitHub Actions CI, Dockerfile, request logging

## Architecture

```mermaid
flowchart LR
    A[PDF / TXT / MD] --> B[Loader + Text Splitter]
    B --> C[Embedding model]
    C --> D[(Chroma vector store)]
    Q[User question] --> E[FastAPI /ask]
    E --> F[Retriever - top-k similarity search]
    D --> F
    F --> G[Prompt: context + question]
    G --> H[LLM - Ollama / OpenAI / Azure OpenAI]
    H --> I[Answer + sources]
```

## Project structure
```
app/
  config.py        # env-based settings
  providers.py     # LLM + embedding factory (ollama / openai / azure)
  vectorstore.py   # Chroma helper
  ingest.py        # load -> split -> embed -> store (CLI)
  rag.py           # retrieval + prompt + generation
  api.py           # FastAPI endpoints
data/sample_docs/  # sample leave-policy and IT-FAQ documents
eval/              # evaluation questions + script
tests/             # offline tests
```

## Quick start (local, free with Ollama)

```bash
# 1. Install Ollama (https://ollama.com), then pull the models
ollama pull llama3.2
ollama pull nomic-embed-text

# 2. Set up the project
git clone <your-repo-url> && cd rag-docqa
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env

# 3. Ingest the sample documents
python -m app.ingest data/sample_docs

# 4. Start the API
uvicorn app.api:app --reload
```

Open **http://localhost:8000/docs** and try `POST /ask`, or use curl:

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How many days of annual leave do employees get?"}'
```

Example response shape:
```json
{
  "answer": "Full-time employees receive 24 days of paid annual leave per year [1].",
  "sources": [{"source": "leave_policy.md", "page": null, "snippet": "## Annual leave ..."}],
  "latency_ms": 1800
}
```

Add your own documents: `python -m app.ingest path/to/your.pdf` or `POST /ingest` (file upload).
Use `--reset` to clear the store first.

## Using OpenAI or Azure OpenAI instead
Edit `.env`:
```
LLM_PROVIDER=openai          # or azure
OPENAI_API_KEY=sk-...
```
For Azure, fill in `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY` and the chat/embedding
deployment names. **Re-ingest your documents after switching providers** – embeddings from
different models are not compatible (use `--reset`).

## Evaluation
```bash
python -m eval.evaluate               # retrieval hit-rate + latency (no LLM calls)
python -m eval.evaluate --with-llm    # also checks that answers contain the expected facts
```
`eval/questions.json` holds questions with the expected source file and keywords. Add your own
questions for your documents.

## Tests
```bash
pytest -q        # runs offline, no Ollama or API key needed
```

## Docker
```bash
docker build -t rag-docqa .
docker run -p 8000:8000 --add-host=host.docker.internal:host-gateway rag-docqa
```
Ollama keeps running on the host machine; the container reaches it through `host.docker.internal`.
Ingest documents via the `/ingest` endpoint after the container starts.

## Design notes / possible improvements
- **Chunking:** 800 characters with 120 overlap; tune `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K` in `.env`.
- **Next steps:** hybrid search (BM25 + vectors), a re-ranker, conversation memory, an agent
  version with LangGraph, and a larger evaluation set (e.g. RAGAS).

## License
MIT
