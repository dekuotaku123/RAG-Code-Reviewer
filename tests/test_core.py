import io
import zipfile

from backend import prompts
from backend.chunker import chunk_file, detect_language, should_skip
from backend.ingest import collect_from_zip
from backend.retriever import BM25, tokenize


def test_detect_and_skip():
    assert detect_language("src/app.py") == "python"
    assert detect_language("Dockerfile") == "dockerfile"
    assert should_skip("node_modules/x/index.js")
    assert should_skip("assets/logo.png")
    assert should_skip("web/app.min.js")
    assert not should_skip("web/app.js")


def test_python_chunks_follow_definitions():
    funcs = [f"def func_{i}(x):\n" + "".join(f"    y = x + {j}\n" for j in range(25)) + "    return y\n" for i in range(4)]
    src = "import os\n\n" + "\n".join(funcs)
    chunks = chunk_file("m.py", src, "python")
    assert len(chunks) >= 2
    assert chunks[0].start_line == 1
    assert all(c.end_line - c.start_line < 60 for c in chunks)
    assert any(c.symbol == "func_2" for c in chunks)
    # every line is covered
    covered = set()
    for c in chunks:
        covered.update(range(c.start_line, c.end_line + 1))
    assert covered >= set(range(1, len(src.splitlines()) + 1))


def test_long_function_is_windowed():
    src = "def big():\n" + "".join(f"    a{i} = {i}\n" for i in range(200))
    chunks = chunk_file("b.py", src, "python", max_lines=60, overlap=8)
    assert len(chunks) >= 4
    assert chunks[-1].end_line == 201


def test_tokenize_splits_identifiers():
    toks = tokenize("def parseConfigFile(user_id): return HTTPServer")
    for t in ["parseconfigfile", "parse", "config", "file", "user_id", "user", "httpserver"]:
        assert t in toks


def test_bm25_ranks_relevant_doc_first():
    docs = [tokenize(t) for t in [
        "def connect_database(url): return engine",
        "def render_template(name, ctx): return html",
        "class UserRepository: def get_user(self, user_id): query database",
    ]]
    bm = BM25(docs)
    top = bm.search(tokenize("get_user database"), 3)
    assert top[0][0] == 2


def test_zip_ingest_strips_root_and_filters():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("repo-main/src/a.py", "print('a')\n")
        zf.writestr("repo-main/node_modules/x.js", "x")
        zf.writestr("repo-main/logo.png", b"\x89PNG\x00\x00")
        zf.writestr("repo-main/README.md", "# hi\n")
    files, _ = collect_from_zip(buf.getvalue())
    assert sorted(p for p, _ in files) == ["README.md", "src/a.py"]


def test_review_prompt_contains_numbered_code_and_context():
    ctx = [{"path": "lib/db.py", "start_line": 1, "end_line": 3, "symbol": "connect", "language": "python",
            "content": "def connect(): pass"}]
    msgs = prompts.build_review_messages("a = 1\nb = 2", "code", "x.py", "python", ["bugs"], ctx, "")
    user = msgs[1]["content"]
    assert "lib/db.py:1-3" in user and "2 | b = 2" in user and "correctness" in user
