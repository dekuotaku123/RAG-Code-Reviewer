# RAG Code Reviewer

Context-aware code review that runs entirely on your machine. The app indexes a repository, retrieves the code
related to what you're reviewing (callers, definitions, conventions), and asks a local LLM served by
[Ollama](https://ollama.com) — `qwen3.5:4b` by default — for a structured, line-referenced review.

- **Homepage** (`/`) — overview plus a live status check of Ollama, the model and the retrieval mode.
- **Workspace** (`/workspace`) — projects, file tree, code/diff editor, streaming reviews, "ask the codebase" chat
  and review history.
- **Backend** (`/api/*`, interactive docs at `/docs`) — FastAPI + SQLite.

## Quick start

Prerequisites: Python 3.11+, Git, and Ollama running with the model pulled:

```bash
ollama pull qwen3.5:4b
```

Then start the app:

```powershell
# Windows
.\run.ps1
```

```bash
# macOS / Linux / Git Bash
./run.sh
```

Both scripts create `.venv`, install `requirements.txt`, copy `.env.example` to `.env` if needed, and serve
on <http://127.0.0.1:8000>. Manual equivalent:

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt   # .venv/bin/pip on macOS/Linux
.venv/Scripts/python -m backend.main
```

## Using the workspace

1. **+ New** project → import from a GitHub URL, a `.zip`, a local folder, or start empty.
2. Click a file in the tree (or paste code). Switch to **Diff** to review a `git diff` instead of a whole file.
3. Pick focus areas (bugs, security, performance, readability, tests), optionally add instructions,
   then **Review code** (or `Ctrl+Enter`).
4. The review streams in with severity tags. Click `line N` to highlight it in the editor, or a source chip /
   `path:start-end` reference to open that retrieved file.
5. **Ask the codebase** answers questions grounded in retrieved code; **History** keeps every review.

Toggle **Thinking** in the header to let qwen3.5 reason before answering (slower, sometimes more thorough).
Use **Scratch** mode to review code without a project (no retrieval).

## How retrieval works

```
ingest ──► chunk ──► index ──► retrieve ──► prompt ──► qwen3.5 (stream)
```

- **Ingest** (`backend/ingest.py`): git clone (`--depth 1`), zip or folder upload. Skips `node_modules`, `.git`,
  build output, lockfiles, minified and binary files, and files over 300 KB.
- **Chunk** (`backend/chunker.py`): splits files on function/class boundaries for Python, JS/TS, Go, Rust,
  Java/Kotlin/C#/Scala/Swift, C/C++, Ruby and PHP; merges small definitions up to ~60 lines and windows large ones
  with overlap. Each chunk keeps its path, line range and symbol name.
- **Retrieve** (`backend/retriever.py`): BM25 over a code-aware tokenizer (splits `camelCase`/`snake_case`), and,
  if an embedding model is configured, cosine similarity on Ollama embeddings — fused with reciprocal rank fusion.
  For a review, the code itself is the query and chunks from the same file are excluded.
- **Prompt** (`backend/prompts.py`): retrieved context + line-numbered code → Summary / Issues / Suggestions / Verdict.

### Optional: semantic (hybrid) retrieval

`qwen3.5:4b` doesn't serve embeddings, so retrieval is keyword-based by default. For hybrid retrieval, pull an
embedding model and set it in `.env`, then re-import your projects:

```bash
ollama pull nomic-embed-text
# .env
EMBED_MODEL=nomic-embed-text
```

## Configuration (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server |
| `LLM_MODEL` | `qwen3.5:4b` | Default chat/review model (switchable in the UI) |
| `EMBED_MODEL` | *(empty)* | Embedding model for hybrid retrieval |
| `NUM_CTX` | `16384` | Context window passed to Ollama |
| `TOP_K` | `6` | Retrieved chunks per request |
| `GITHUB_TOKEN` | *(empty)* | Token for cloning private GitHub repos |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Server bind address |

Data (projects, chunks, reviews) is stored in `data/app.db`.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Ollama status and models |
| GET/POST | `/api/projects` | List / create projects |
| GET/DELETE | `/api/projects/{id}` | Get / delete project |
| POST | `/api/projects/{id}/clone` | `{url, branch?}` clone and index |
| POST | `/api/projects/{id}/upload` | multipart `files` (one `.zip` or many files + `paths`) |
| GET | `/api/projects/{id}/files` | File list |
| GET/PUT/DELETE | `/api/projects/{id}/file?path=` | Read / save + re-index / delete a file |
| GET | `/api/projects/{id}/search?q=` | Inspect retrieval results |
| POST | `/api/review` | Stream a review (SSE: `sources`, `thinking`, `token`, `done`, `error`) |
| POST | `/api/chat` | Stream a codebase Q&A answer (same events) |
| GET/DELETE | `/api/reviews`, `/api/reviews/{id}` | Review history |

## Project layout

```
backend/     FastAPI app, ingestion, chunking, retrieval, prompts, Ollama client
frontend/    index.html (homepage), workspace.html, css/, js/ — no build step
tests/       pytest unit tests
```

Run the tests with `.venv/Scripts/python -m pytest` (`.venv/bin/python` on macOS/Linux).
