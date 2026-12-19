"""Language detection and structure-aware chunking of source files."""
import re
from dataclasses import dataclass
from pathlib import PurePosixPath

LANG_BY_EXT = {
    ".py": "python", ".pyi": "python",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript", ".tsx": "typescript",
    ".java": "java", ".kt": "kotlin", ".kts": "kotlin", ".scala": "scala",
    ".go": "go", ".rs": "rust",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".cc": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp",
    ".cs": "csharp", ".rb": "ruby", ".php": "php", ".swift": "swift",
    ".sh": "shell", ".bash": "shell", ".ps1": "powershell",
    ".sql": "sql", ".r": "r", ".lua": "lua", ".dart": "dart",
    ".html": "html", ".htm": "html", ".css": "css", ".scss": "css", ".vue": "vue", ".svelte": "svelte",
    ".json": "json", ".yaml": "yaml", ".yml": "yaml", ".toml": "toml", ".xml": "xml",
    ".md": "markdown", ".rst": "text", ".txt": "text", ".ini": "ini", ".cfg": "ini",
    ".gradle": "groovy", ".tf": "hcl",
}
SPECIAL_FILES = {"dockerfile": "dockerfile", "makefile": "makefile", "cmakelists.txt": "cmake"}

IGNORED_DIRS = {
    ".git", "node_modules", ".venv", "venv", "env", "__pycache__", "dist", "build", "out", "target",
    ".next", ".nuxt", ".idea", ".vscode", ".mypy_cache", ".pytest_cache", ".tox", "coverage",
    "vendor", "bin", "obj", ".gradle", ".cache", "site-packages",
}
IGNORED_FILES = {"package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "cargo.lock", "go.sum"}

_C_LIKE_DEF = (
    r"^\s{0,4}(?:(?:public|private|protected|internal|static|final|abstract|override|virtual|async|"
    r"export|default|inline|extern|const|unsafe|pub(?:\(\w+\))?|partial|sealed|open|suspend)\s+)*"
)
BOUNDARIES = {
    "python": re.compile(r"^\s{0,4}(?:async\s+def|def|class)\s+(?P<name>\w+)"),
    "javascript": re.compile(
        r"^\s{0,4}(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function\*?\s+(?P<name>\w+)|class\s+(?P<name2>\w+)|"
        r"(?:const|let|var)\s+(?P<name3>\w+)\s*=\s*(?:async\s*)?(?:function|\([^)]*\)\s*=>|\w+\s*=>))"
    ),
    "go": re.compile(r"^func\s+(?:\([^)]*\)\s*)?(?P<name>\w+)|^type\s+(?P<name2>\w+)\s+(?:struct|interface)"),
    "rust": re.compile(_C_LIKE_DEF + r"(?:fn|struct|enum|trait|impl(?:<[^>]*>)?)\s+(?P<name>\w+)"),
    "java": re.compile(_C_LIKE_DEF + r"(?:class|interface|enum|record|[\w<>\[\],.?]+)\s+(?P<name>\w+)\s*[({<]"),
    "ruby": re.compile(r"^\s{0,4}(?:def|class|module)\s+(?:self\.)?(?P<name>\w+)"),
    "php": re.compile(_C_LIKE_DEF + r"(?:function|class|interface|trait)\s+(?P<name>\w+)"),
    "c": re.compile(r"^(?:[\w*]+\s+)+\**(?P<name>\w+)\s*\([^;]*$"),
}
BOUNDARIES["typescript"] = BOUNDARIES["javascript"]
for _lang in ("kotlin", "scala", "csharp", "swift", "dart"):
    BOUNDARIES[_lang] = BOUNDARIES["java"]
BOUNDARIES["cpp"] = BOUNDARIES["c"]

_CONTROL_WORDS = {"if", "for", "while", "switch", "return", "catch", "else", "new", "sizeof"}


@dataclass
class Chunk:
    path: str
    language: str
    start_line: int  # 1-based, inclusive
    end_line: int    # 1-based, inclusive
    symbol: str
    content: str


def detect_language(path: str) -> str | None:
    p = PurePosixPath(path.replace("\\", "/"))
    name = p.name.lower()
    if name in SPECIAL_FILES:
        return SPECIAL_FILES[name]
    return LANG_BY_EXT.get(p.suffix.lower())


def should_skip(path: str) -> bool:
    parts = [part.lower() for part in path.replace("\\", "/").split("/")]
    if any(part in IGNORED_DIRS for part in parts[:-1]):
        return True
    name = parts[-1]
    if name in IGNORED_FILES or name.endswith((".min.js", ".min.css", ".map")):
        return True
    return detect_language(path) is None


def _match_name(pattern: re.Pattern, line: str) -> str | None:
    m = pattern.match(line)
    if not m:
        return None
    name = next((v for k, v in m.groupdict().items() if v), None)
    if not name or name in _CONTROL_WORDS:
        return None
    return name


def chunk_file(path: str, text: str, language: str, max_lines: int = 60, overlap: int = 8) -> list[Chunk]:
    """Split a file into chunks that follow top-level definitions where possible.

    Small adjacent definitions are merged until ``max_lines`` is reached; oversized
    definitions are split into overlapping windows.
    """
    lines = text.splitlines()
    if not lines:
        return []
    pattern = BOUNDARIES.get(language)

    starts = [0]
    if pattern:
        starts += [i for i, line in enumerate(lines) if i > 0 and _match_name(pattern, line)]
    segments = [(s, e) for s, e in zip(starts, starts[1:] + [len(lines)])]

    spans: list[tuple[int, int]] = []
    cur_s, cur_e = segments[0]
    for s, e in segments[1:]:
        if e - cur_s <= max_lines:
            cur_e = e
        else:
            spans.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    spans.append((cur_s, cur_e))

    chunks: list[Chunk] = []
    step = max(1, max_lines - overlap)
    for s, e in spans:
        windows = [(s, e)] if e - s <= max_lines else [
            (ws, min(ws + max_lines, e)) for ws in range(s, e, step) if ws < e and (ws == s or e - ws > overlap)
        ]
        for ws, we in windows:
            body = lines[ws:we]
            if not "".join(body).strip():
                continue
            symbol = ""
            if pattern:
                symbol = next((n for n in (_match_name(pattern, ln) for ln in body) if n), "")
            chunks.append(Chunk(path, language, ws + 1, we, symbol, "\n".join(body)))
    return chunks
