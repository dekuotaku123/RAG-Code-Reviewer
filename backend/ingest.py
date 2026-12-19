"""Collect source files from uploads, zip archives or git repositories and index them."""
import io
import logging
import os
import shutil
import stat
import subprocess
import tempfile
import zipfile
from array import array
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from . import config, db, llm, retriever
from .chunker import chunk_file, detect_language, should_skip

log = logging.getLogger(__name__)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _decode(data: bytes) -> str | None:
    if b"\x00" in data[:8000]:
        return None  # binary
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def _norm(path: str) -> str:
    parts = [p for p in path.replace("\\", "/").split("/") if p not in ("", ".", "..")]
    return "/".join(parts)


def _strip_common_root(files: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Drop a single top-level folder shared by every file (typical of zips and folder uploads)."""
    if len(files) < 2:
        return files
    firsts = {p.split("/", 1)[0] for p, _ in files}
    if len(firsts) == 1 and all("/" in p for p, _ in files):
        return [(p.split("/", 1)[1], c) for p, c in files]
    return files


def collect_from_pairs(pairs: list[tuple[str, bytes]]) -> tuple[list[tuple[str, str]], int]:
    files, skipped = [], 0
    for name, data in pairs:
        path = _norm(name)
        if not path or should_skip(path) or len(data) > config.MAX_FILE_BYTES:
            skipped += 1
            continue
        text = _decode(data)
        if text is None:
            skipped += 1
            continue
        files.append((path, text))
        if len(files) >= config.MAX_FILES:
            break
    return _strip_common_root(files), skipped


def collect_from_zip(data: bytes) -> tuple[list[tuple[str, str]], int]:
    pairs = []
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for info in zf.infolist():
            if info.is_dir() or info.file_size > config.MAX_FILE_BYTES:
                continue
            if should_skip(info.filename):
                continue
            pairs.append((info.filename, zf.read(info)))
            if len(pairs) >= config.MAX_FILES:
                break
    return collect_from_pairs(pairs)


def collect_from_dir(root: Path) -> tuple[list[tuple[str, str]], int]:
    pairs = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d.lower() not in {"node_modules", ".git"} and not d.startswith(".")]
        for fn in filenames:
            full = Path(dirpath) / fn
            rel = full.relative_to(root).as_posix()
            if should_skip(rel):
                continue
            try:
                if full.stat().st_size > config.MAX_FILE_BYTES:
                    continue
                pairs.append((rel, full.read_bytes()))
            except OSError:
                continue
            if len(pairs) >= config.MAX_FILES:
                return collect_from_pairs(pairs)
    return collect_from_pairs(pairs)


def _rmtree(path: str) -> None:
    def onerror(func, p, _exc):  # git marks pack files read-only on Windows
        os.chmod(p, stat.S_IWRITE)
        func(p)

    shutil.rmtree(path, onexc=onerror)


def validate_repo_url(url: str) -> str:
    url = url.strip()
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password:
        raise ValueError("Use an https:// git URL, e.g. https://github.com/owner/repo")
    return url


def clone_repo(url: str, branch: str | None = None) -> tuple[list[tuple[str, str]], int]:
    url = validate_repo_url(url)
    clone_url = url
    if config.GITHUB_TOKEN and urlparse(url).netloc.lower() == "github.com":
        clone_url = url.replace("https://", f"https://x-access-token:{config.GITHUB_TOKEN}@", 1)
    tmp = tempfile.mkdtemp(prefix="rag-review-")
    try:
        cmd = ["git", "clone", "--depth", "1", "--single-branch"]
        if branch:
            cmd += ["--branch", branch]
        cmd += ["--", clone_url, tmp]
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=env)
        if proc.returncode != 0:
            err = proc.stderr.replace(config.GITHUB_TOKEN, "***") if config.GITHUB_TOKEN else proc.stderr
            raise RuntimeError(f"git clone failed: {err.strip()[-400:]}")
        return collect_from_dir(Path(tmp))
    finally:
        _rmtree(tmp)


def index_files(project_id: str, files: list[tuple[str, str]], embed_model: str = "") -> dict:
    """Insert or replace files in a project, chunk them and (optionally) embed the chunks."""
    use_embeddings = bool(embed_model) and llm.embedding_available(embed_model)
    total_chunks = 0
    with db.connect() as conn:
        for path, text in files:
            language = detect_language(path) or "text"
            conn.execute("DELETE FROM files WHERE project_id=? AND path=?", (project_id, path))
            cur = conn.execute(
                "INSERT INTO files(project_id, path, language, content, size) VALUES (?,?,?,?,?)",
                (project_id, path, language, text, len(text)),
            )
            file_id = cur.lastrowid
            chunks = chunk_file(path, text, language)
            vectors: list[list[float] | None] = [None] * len(chunks)
            if use_embeddings and chunks:
                try:
                    for start in range(0, len(chunks), 16):
                        batch = chunks[start:start + 16]
                        inputs = [f"{c.path} {c.symbol}\n{c.content}"[:6000] for c in batch]
                        for j, vec in enumerate(llm.embed_sync(inputs, embed_model)):
                            vectors[start + j] = vec
                except Exception as exc:  # noqa: BLE001
                    log.warning("Embedding failed for %s: %s", path, exc)
            conn.executemany(
                "INSERT INTO chunks(project_id, file_id, path, language, start_line, end_line, symbol, content, "
                "embedding) VALUES (?,?,?,?,?,?,?,?,?)",
                [
                    (project_id, file_id, c.path, c.language, c.start_line, c.end_line, c.symbol, c.content,
                     array("f", v).tobytes() if v else None)
                    for c, v in zip(chunks, vectors)
                ],
            )
            total_chunks += len(chunks)
        conn.execute(
            "UPDATE projects SET updated_at=?, embed_model=? WHERE id=?",
            (now(), embed_model if use_embeddings else "", project_id),
        )
    retriever.invalidate(project_id)
    return {"files": len(files), "chunks": total_chunks, "embeddings": use_embeddings}
