"""Hybrid retrieval: code-aware BM25 plus optional dense embeddings, fused with RRF."""
import math
import re
import threading
from array import array
from collections import Counter
from dataclasses import dataclass

from . import config, db, llm

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_SUBWORD = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+")
STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "it", "for", "on", "with", "as", "at", "by",
    "be", "this", "that", "if", "else", "return", "self", "this", "var", "let", "const", "def", "function",
    "new", "true", "false", "none", "null", "nil", "import", "from", "public", "private", "static", "void",
    "int", "str", "string", "class", "end", "do", "then", "not", "in", "is",
}


def tokenize(text: str) -> list[str]:
    """Tokenize code: keep identifiers whole and also split camelCase / snake_case parts."""
    out: list[str] = []
    for tok in _IDENT.findall(text):
        low = tok.lower()
        if len(low) < 2 or low in STOPWORDS:
            continue
        out.append(low)
        parts = _SUBWORD.findall(tok)
        if len(parts) > 1:
            out.extend(p.lower() for p in parts if len(p) > 1 and p.lower() not in STOPWORDS)
    return out


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(d) for d in docs]
        self.lens = [len(d) for d in docs]
        self.avgdl = (sum(self.lens) / len(docs)) if docs else 0.0
        df: Counter = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query_tokens: list[str], k: int) -> list[tuple[int, float]]:
        terms = [t for t in set(query_tokens) if t in self.idf]
        # Long queries (whole files) are dominated by common terms; keep the most distinctive ones.
        terms = sorted(terms, key=lambda t: -self.idf[t])[:64]
        if not terms:
            return []
        scores = []
        for i, tf in enumerate(self.tfs):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * self.lens[i] / (self.avgdl or 1))
            for t in terms:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            if s > 0:
                scores.append((i, s))
        scores.sort(key=lambda x: -x[1])
        return scores[:k]


@dataclass
class _Index:
    version: str
    ids: list[int]
    meta: list[dict]
    bm25: BM25
    vectors: list[tuple[array, float] | None]
    embed_model: str


_cache: dict[str, _Index] = {}
_lock = threading.Lock()


def _build(project_id: str) -> _Index | None:
    with db.connect() as conn:
        proj = conn.execute("SELECT updated_at, embed_model FROM projects WHERE id=?", (project_id,)).fetchone()
        if not proj:
            return None
        cached = _cache.get(project_id)
        if cached and cached.version == proj["updated_at"]:
            return cached
        rows = conn.execute(
            "SELECT id, path, language, start_line, end_line, symbol, content, embedding FROM chunks "
            "WHERE project_id=? ORDER BY id",
            (project_id,),
        ).fetchall()
    ids, meta, docs, vectors = [], [], [], []
    for r in rows:
        ids.append(r["id"])
        meta.append({k: r[k] for k in ("path", "language", "start_line", "end_line", "symbol", "content")})
        docs.append(tokenize(r["path"] + " " + r["symbol"] + " " + r["content"]))
        if r["embedding"]:
            vec = array("f")
            vec.frombytes(r["embedding"])
            vectors.append((vec, math.sqrt(sum(x * x for x in vec)) or 1.0))
        else:
            vectors.append(None)
    index = _Index(proj["updated_at"], ids, meta, BM25(docs), vectors, proj["embed_model"] or "")
    _cache[project_id] = index
    return index


def invalidate(project_id: str) -> None:
    with _lock:
        _cache.pop(project_id, None)


def search(project_id: str, query: str, k: int | None = None, exclude_path: str | None = None) -> list[dict]:
    """Return up to k chunks most relevant to ``query``, each with a fused score."""
    k = k or config.TOP_K
    with _lock:
        index = _build(project_id)
    if not index or not index.ids:
        return []

    pool = k * 4
    rankings: list[list[int]] = []
    rankings.append([i for i, _ in index.bm25.search(tokenize(query), pool)])

    if index.embed_model and any(v is not None for v in index.vectors):
        try:
            qvec = llm.embed_sync([query[:4000]], index.embed_model)[0]
            qnorm = math.sqrt(sum(x * x for x in qvec)) or 1.0
            sims = []
            for i, item in enumerate(index.vectors):
                if item is None:
                    continue
                vec, norm = item
                sims.append((i, sum(a * b for a, b in zip(qvec, vec)) / (qnorm * norm)))
            sims.sort(key=lambda x: -x[1])
            rankings.append([i for i, _ in sims[:pool]])
        except Exception:
            pass  # fall back to keyword retrieval only

    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking):
            fused[i] = fused.get(i, 0.0) + 1.0 / (60 + rank)

    results = []
    for i, score in sorted(fused.items(), key=lambda x: -x[1]):
        m = index.meta[i]
        if exclude_path and m["path"] == exclude_path:
            continue
        results.append({"id": index.ids[i], "score": round(score, 5), **m})
        if len(results) >= k:
            break
    return results
