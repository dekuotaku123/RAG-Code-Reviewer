"""FastAPI application: REST + streaming API and static frontend."""
import asyncio
import json
import logging
import uuid
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config, db, ingest, llm, prompts, retriever

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("rag-review")

app = FastAPI(title="RAG Code Reviewer", version="1.0.0")
db.init_db()


# ---------------------------------------------------------------- models
class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)


class CloneRequest(BaseModel):
    url: str
    branch: str | None = None


class FileUpsert(BaseModel):
    path: str = Field(min_length=1, max_length=500)
    content: str


class ReviewRequest(BaseModel):
    project_id: str | None = None
    code: str = Field(min_length=1)
    kind: Literal["code", "diff"] = "code"
    path: str = ""
    language: str = ""
    focus: list[str] = []
    instructions: str = ""
    model: str | None = None
    think: bool = False


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    project_id: str | None = None
    messages: list[ChatMessage] = Field(min_length=1)
    model: str | None = None
    think: bool = False


# ---------------------------------------------------------------- helpers
def _project_or_404(project_id: str) -> dict:
    with db.connect() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Project not found")
    return dict(row)


def _project_summary(project_id: str) -> dict:
    with db.connect() as conn:
        p = conn.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
        stats = conn.execute(
            "SELECT (SELECT COUNT(*) FROM files WHERE project_id=?) AS files, "
            "(SELECT COUNT(*) FROM chunks WHERE project_id=?) AS chunks",
            (project_id, project_id),
        ).fetchone()
    return {**dict(p), "file_count": stats["files"], "chunk_count": stats["chunks"]}


async def _index(project_id: str, files: list[tuple[str, str]], skipped: int, source: str | None = None) -> dict:
    if not files:
        raise HTTPException(400, "No supported source files found.")
    if source is not None:
        with db.connect() as conn:
            conn.execute("UPDATE projects SET source=? WHERE id=?", (source, project_id))
    result = await asyncio.to_thread(ingest.index_files, project_id, files, config.EMBED_MODEL)
    return {**result, "skipped": skipped, "project": _project_summary(project_id)}


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _source_view(chunks: list[dict]) -> list[dict]:
    return [{k: c[k] for k in ("path", "start_line", "end_line", "symbol", "score")} for c in chunks]


# ---------------------------------------------------------------- health
@app.get("/api/health")
async def health():
    status = await llm.health()

    def installed(name: str) -> bool:
        return bool(name) and any(m == name or m.split(":")[0] == name for m in status["models"])

    return {
        "ollama": status["ok"],
        "ollama_url": config.OLLAMA_URL,
        "error": status.get("error"),
        "models": status["models"],
        "llm_model": config.LLM_MODEL,
        "llm_available": installed(config.LLM_MODEL),
        "embed_model": config.EMBED_MODEL,
        "embed_available": installed(config.EMBED_MODEL),
    }


# ---------------------------------------------------------------- projects
@app.get("/api/projects")
def list_projects():
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT p.*, (SELECT COUNT(*) FROM files f WHERE f.project_id=p.id) AS file_count, "
            "(SELECT COUNT(*) FROM chunks c WHERE c.project_id=p.id) AS chunk_count "
            "FROM projects p ORDER BY p.updated_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


@app.post("/api/projects")
def create_project(body: ProjectCreate):
    pid = uuid.uuid4().hex[:12]
    ts = ingest.now()
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO projects(id, name, source, created_at, updated_at) VALUES (?,?,?,?,?)",
            (pid, body.name.strip(), "", ts, ts),
        )
    return _project_summary(pid)


@app.get("/api/projects/{project_id}")
def get_project(project_id: str):
    _project_or_404(project_id)
    return _project_summary(project_id)


@app.delete("/api/projects/{project_id}")
def delete_project(project_id: str):
    _project_or_404(project_id)
    with db.connect() as conn:
        conn.execute("DELETE FROM projects WHERE id=?", (project_id,))
        conn.execute("DELETE FROM reviews WHERE project_id=?", (project_id,))
    retriever.invalidate(project_id)
    return {"deleted": project_id}


@app.post("/api/projects/{project_id}/upload")
async def upload(project_id: str, files: list[UploadFile] = File(...), paths: list[str] = Form(default=[])):
    """Upload a .zip archive or a set of files (optionally with relative paths from a folder upload)."""
    _project_or_404(project_id)
    if len(files) == 1 and (files[0].filename or "").lower().endswith(".zip"):
        data = await files[0].read()
        try:
            collected, skipped = await asyncio.to_thread(ingest.collect_from_zip, data)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(400, f"Invalid zip archive: {exc}") from exc
        return await _index(project_id, collected, skipped, source=f"zip:{files[0].filename}")
    pairs = []
    for i, f in enumerate(files):
        name = paths[i] if i < len(paths) and paths[i] else (f.filename or f"file{i}")
        pairs.append((name, await f.read()))
    collected, skipped = ingest.collect_from_pairs(pairs)
    return await _index(project_id, collected, skipped, source="upload")


@app.post("/api/projects/{project_id}/clone")
async def clone(project_id: str, body: CloneRequest):
    _project_or_404(project_id)
    try:
        collected, skipped = await asyncio.to_thread(ingest.clone_repo, body.url, body.branch)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return await _index(project_id, collected, skipped, source=body.url)


@app.get("/api/projects/{project_id}/files")
def list_files(project_id: str):
    _project_or_404(project_id)
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT path, language, size FROM files WHERE project_id=? ORDER BY path", (project_id,)
        ).fetchall()
    return [dict(r) for r in rows]


@app.get("/api/projects/{project_id}/file")
def get_file(project_id: str, path: str):
    with db.connect() as conn:
        row = conn.execute(
            "SELECT path, language, content FROM files WHERE project_id=? AND path=?", (project_id, path)
        ).fetchone()
    if not row:
        raise HTTPException(404, "File not found")
    return dict(row)


@app.put("/api/projects/{project_id}/file")
async def put_file(project_id: str, body: FileUpsert):
    """Create or update one file (e.g. after editing it in the workspace) and re-index it."""
    _project_or_404(project_id)
    path = ingest._norm(body.path)
    if not path:
        raise HTTPException(400, "Invalid path")
    return await _index(project_id, [(path, body.content)], 0)


@app.delete("/api/projects/{project_id}/file")
def delete_file(project_id: str, path: str):
    with db.connect() as conn:
        cur = conn.execute("DELETE FROM files WHERE project_id=? AND path=?", (project_id, path))
        conn.execute("UPDATE projects SET updated_at=? WHERE id=?", (ingest.now(), project_id))
    if not cur.rowcount:
        raise HTTPException(404, "File not found")
    retriever.invalidate(project_id)
    return {"deleted": path}


@app.get("/api/projects/{project_id}/search")
def search(project_id: str, q: str, k: int = 8):
    _project_or_404(project_id)
    return retriever.search(project_id, q, k=min(max(k, 1), 30))


# ---------------------------------------------------------------- review & chat (streaming)
@app.post("/api/review")
async def review(body: ReviewRequest):
    context: list[dict] = []
    if body.project_id:
        _project_or_404(body.project_id)
        query = f"{body.path}\n{body.code[:12000]}"
        context = await asyncio.to_thread(
            retriever.search, body.project_id, query, None, body.path if body.kind == "code" else None
        )
    messages = prompts.build_review_messages(
        body.code, body.kind, body.path, body.language, body.focus, context, body.instructions
    )
    model = body.model or config.LLM_MODEL
    sources = _source_view(context)

    async def gen():
        yield _sse("sources", sources)
        answer = []
        try:
            async for kind, text in llm.stream_chat(messages, model=model, think=body.think):
                if kind == "token":
                    answer.append(text)
                yield _sse(kind, text)
        except Exception as exc:  # noqa: BLE001
            log.exception("review failed")
            yield _sse("error", str(exc))
            return
        response = "".join(answer)
        with db.connect() as conn:
            cur = conn.execute(
                "INSERT INTO reviews(project_id, kind, path, request, response, sources, model, created_at) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (body.project_id, body.kind, body.path, body.code, response, json.dumps(sources), model,
                 ingest.now()),
            )
        yield _sse("done", {"review_id": cur.lastrowid})

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.post("/api/chat")
async def chat(body: ChatRequest):
    context: list[dict] = []
    question = next((m.content for m in reversed(body.messages) if m.role == "user"), "")
    if body.project_id:
        _project_or_404(body.project_id)
        context = await asyncio.to_thread(retriever.search, body.project_id, question)
    messages = prompts.build_chat_messages([m.model_dump() for m in body.messages], context)

    async def gen():
        yield _sse("sources", _source_view(context))
        try:
            async for kind, text in llm.stream_chat(messages, model=body.model, think=body.think, temperature=0.3):
                yield _sse(kind, text)
        except Exception as exc:  # noqa: BLE001
            log.exception("chat failed")
            yield _sse("error", str(exc))
            return
        yield _sse("done", {})

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


# ---------------------------------------------------------------- review history
@app.get("/api/reviews")
def list_reviews(project_id: str | None = None, limit: int = 50):
    sql = "SELECT id, project_id, kind, path, model, created_at, substr(response, 1, 240) AS preview FROM reviews"
    args: tuple = ()
    if project_id:
        sql += " WHERE project_id=?"
        args = (project_id,)
    else:
        sql += " WHERE project_id IS NULL"
    sql += " ORDER BY id DESC LIMIT ?"
    with db.connect() as conn:
        rows = conn.execute(sql, (*args, min(max(limit, 1), 200))).fetchall()
    return [dict(r) for r in rows]


@app.get("/api/reviews/{review_id}")
def get_review(review_id: int):
    with db.connect() as conn:
        row = conn.execute("SELECT * FROM reviews WHERE id=?", (review_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Review not found")
    data = dict(row)
    data["sources"] = json.loads(data["sources"] or "[]")
    return data


@app.delete("/api/reviews/{review_id}")
def delete_review(review_id: int):
    with db.connect() as conn:
        conn.execute("DELETE FROM reviews WHERE id=?", (review_id,))
    return {"deleted": review_id}


# ---------------------------------------------------------------- frontend
@app.get("/", include_in_schema=False)
def home():
    return FileResponse(config.FRONTEND_DIR / "index.html")


@app.get("/workspace", include_in_schema=False)
def workspace():
    return FileResponse(config.FRONTEND_DIR / "workspace.html")


app.mount("/", StaticFiles(directory=config.FRONTEND_DIR), name="static")


def run() -> None:
    import uvicorn

    uvicorn.run("backend.main:app", host=config.HOST, port=config.PORT)


if __name__ == "__main__":
    run()
