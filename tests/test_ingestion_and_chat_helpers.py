# Tests for ingestion chunking helpers and chat context formatting.

import sys
import types

# Minimal openai stub so importing src.services.chat doesn't require the
# real openai package at test collection time.
openai_mod = types.ModuleType("openai")
openai_mod.OpenAI = lambda *a, **k: None
sys.modules["openai"] = openai_mod

# Minimal bs4 stub so importing HTML ingestor won't fail when BeautifulSoup
# isn't available at collection time. This allows unit tests to import the
# ingestion module without installing `beautifulsoup4` if desired.
bs4_mod = types.ModuleType("bs4")


def _FakeBeautifulSoup(*args, **kwargs):
    class _S:
        def get_text(self, separator="\n", strip=True):
            return ""

    return _S()


bs4_mod.BeautifulSoup = _FakeBeautifulSoup
sys.modules["bs4"] = bs4_mod

# Minimal pypdf stub to avoid importing the real PDF reader during collection.
pypdf_mod = types.ModuleType("pypdf")


class _FakePdfReader:
    def __init__(self, *a, **k):
        pass


pypdf_mod.PdfReader = _FakePdfReader
sys.modules["pypdf"] = pypdf_mod

from src.services.chat import _format_context
from src.services.ingestion import _chunk_text, _make_id
from src.services.retrieval import RetrievedChunk


# Ensure text is split into at least one chunk using the given size/overlap.
def test_chunk_text_basic():
    text = (
        "This is a test string that will be chunked. It has multiple sentences "
        "and should produce overlapping chunks."
    )
    chunks = _chunk_text(text, size=30, overlap=10)
    assert isinstance(chunks, list)
    assert len(chunks) >= 1


# IDs produced for the same inputs are stable and deterministic.
def test_make_id_stability():
    id1 = _make_id("some text here", "sourceA", 0)
    id2 = _make_id("some text here", "sourceA", 0)
    assert id1 == id2
    assert isinstance(id1, str)


# The context formatter numbers chunks and includes source metadata.
def test_format_context_numbers_and_sources():
    chunks = [
        RetrievedChunk(id="1", text="Alpha text.", score=0.1, source="s1"),
        RetrievedChunk(id="2", text="Beta text.", score=0.2, source=None),
    ]
    formatted = _format_context(chunks)
    assert "[1] Alpha text" in formatted
    assert "(source: s1)" in formatted
    assert "[2] Beta text" in formatted
