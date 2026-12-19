"""Application configuration, read from environment variables and an optional .env file."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env_file(ROOT / ".env")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3.5:4b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "").strip()
NUM_CTX = int(os.getenv("NUM_CTX", "16384"))
TOP_K = int(os.getenv("TOP_K", "6"))
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "").strip()

DATA_DIR = Path(os.getenv("DATA_DIR", str(ROOT / "data")))
DB_PATH = DATA_DIR / "app.db"
FRONTEND_DIR = ROOT / "frontend"

HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))

# Ingestion limits
MAX_FILE_BYTES = 300_000
MAX_FILES = 3000
MAX_CODE_CHARS = 40_000      # largest code/diff sent for review
MAX_CONTEXT_CHARS = 14_000   # retrieved context budget per prompt
