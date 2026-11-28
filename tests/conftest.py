import copy
from pathlib import Path

import pytest

from src.bench import runner
from src.llms import DiskCache

FIX = Path(__file__).parent / "fixtures"


def pytest_addoption(parser):
    parser.addoption("--run-live", action="store_true", help="run tests that need a live Ollama")


def pytest_configure(config):
    config.addinivalue_line("markers", "live: needs a running Ollama (opt-in with --run-live)")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--run-live"):
        skip = pytest.mark.skip(reason="needs --run-live")
        for it in items:
            if "live" in it.keywords:
                it.add_marker(skip)


@pytest.fixture
def cfg():
    c = runner.load_config()
    c = copy.deepcopy(c)
    c["retrieval"]["chunk_files"] = {"fixed": str(FIX / "chunks_article.jsonl"), "article": str(FIX / "chunks_article.jsonl")}
    return c


@pytest.fixture
def cache(tmp_path):
    return DiskCache(tmp_path / "cache")
