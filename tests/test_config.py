import os
from pathlib import Path
import backend.config as config

def test_config_defaults_and_types():
    assert isinstance(config.ROOT, Path)
    assert isinstance(config.OLLAMA_URL, str)
    assert isinstance(config.LLM_MODEL, str)
    assert isinstance(config.EMBED_MODEL, str)
    assert isinstance(config.NUM_CTX, int)
    assert isinstance(config.TOP_K, int)
    assert isinstance(config.GITHUB_TOKEN, str)
    assert isinstance(config.DATA_DIR, Path)
    assert isinstance(config.DB_PATH, Path)
    assert isinstance(config.FRONTEND_DIR, Path)
    assert isinstance(config.HOST, str)
    assert isinstance(config.PORT, int)
    assert isinstance(config.MAX_FILE_BYTES, int)
    assert isinstance(config.MAX_FILES, int)
    assert isinstance(config.MAX_CODE_CHARS, int)
    assert isinstance(config.MAX_CONTEXT_CHARS, int)

def test_load_env_file(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("# comment\n\nTEST_VAR_CONFIG=hello_world\nQUOTED=\"val\"\n", encoding="utf-8")
    config._load_env_file(env_file)
    assert os.getenv("TEST_VAR_CONFIG") == "hello_world"
    assert os.getenv("QUOTED") == "val"

def test_load_env_file_missing(tmp_path):
    missing = tmp_path / "nonexistent"
    # Should not raise any error
    config._load_env_file(missing)
