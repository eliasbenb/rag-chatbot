import pytest

# Import from your base and new recursive files
from src.adapter.chunker.base import create_chunker, get_chunker_class
from src.adapter.chunker.recursive import RecursiveCharacterChunker


def test_chunker_registration():
    """Test if the chunker is correctly registered with its key."""
    chunker_cls = get_chunker_class("recursive")
    assert chunker_cls is not None
    assert chunker_cls is RecursiveCharacterChunker

    instance = create_chunker("recursive")
    assert isinstance(instance, RecursiveCharacterChunker)


def test_simple_chunking_no_overlap():
    """Test basic chunking where splits are merged without overlap."""
    text = "one. two. three. four."
    # Splits: ["one. ", "two. ", "three. ", "four."] (lens 5, 5, 7, 6)
    chunker = RecursiveCharacterChunker(
        chunk_size=10, chunk_overlap=0, separators=[". "]
    )
    chunks = chunker.chunk(text)
    
    # "one. " + "two. " = 10 (fits)
    # "three. " = 7 (fits)
    # "four." = 6 (fits)
    expected = ["one. two. ", "three. ", "four."]
    assert chunks == expected


def test_chunking_with_overlap():
    """Test the core logic of merging with overlap."""
    text = "a. b. c. d. e. f. "
    # All splits are "x. " (len 3)
    chunker = RecursiveCharacterChunker(
        chunk_size=8, chunk_overlap=4, separators=[". "]
    )
    chunks = chunker.chunk(text)
    
    # "a. b. " (len 6)
    # "b. c. " (len 6) - "b. " is the overlap
    # "c. d. " (len 6) - "c. " is the overlap
    # "d. e. " (len 6) - "d. " is the overlap
    # "e. f. " (len 6) - "e. " is the overlap
    expected = ["a. b. ", "b. c. ", "c. d. ", "d. e. ", "e. f. "]
    assert chunks == expected


def test_recursive_behavior():
    """Test that the chunker uses secondary separators if a chunk is too large."""
    # This text is 28 chars. Primary split "\n\n" will fail chunk_size=20.
    text = "Paragraph one. Still p1.\n\nParagraph two. Still p2."
    separators = ["\n\n", ". "]
    chunker = RecursiveCharacterChunker(
        chunk_size=20, chunk_overlap=0, separators=separators
    )
    chunks = chunker.chunk(text)
    
    # It first splits by "\n\n": ["Paragraph one. Still p1.\n\n", "Paragraph two. Still p2."]
    # Both are > 20, so they are recursively split by ". ":
    # 1. "Paragraph one. " (15)
    # 2. "Still p1.\n\n" (13)
    # 3. "Paragraph two. " (15)
    # 4. "Still p2." (10)
    # The merge logic (size 20) will keep them separate.
    expected = [
        "Paragraph one. ",
        "Still p1.\n\n",
        "Paragraph two. ",
        "Still p2.",
    ]
    assert chunks == expected


def test_keep_separator_false():
    """Test with the keep_separator flag set to False."""
    text = "a. b. c"  # Remove the trailing period
    chunker = RecursiveCharacterChunker(
        chunk_size=5, chunk_overlap=0, separators=["."], keep_separator=False # Change separator
    )
    # Splits: ["a", " b", " c"] (after " ".strip())
    # The provided code's regex split is complex. Let's trace it.
    # text.split(separator) -> ["a", " b", " c"]
    # Merged: "a b c" (len 5)
    chunks = chunker.chunk(text)
    assert chunks == ["a b c"]


def test_length_function():
    """Test using a custom length function (e.g., token counting)."""
    # This function counts words
    def token_len(text: str) -> int:
        return len(text.split())

    text = "one two three. four five six."
    # Splits: ["one two three. ", "four five six."]
    # Word lengths: 3, 3
    chunker = RecursiveCharacterChunker(
        chunk_size=4,  # 4 words
        chunk_overlap=1,  # 1 word
        separators=[". "],
        length_function=token_len,
    )
    chunks = chunker.chunk(text)
    
    # "one two three. " (3 words)
    # "four five six." (3 words) - Overlap fails, new chunk
    expected = ["one two three. ", "four five six."]
    assert chunks == expected


def test_text_smaller_than_chunk_size():
    """Test that text smaller than the chunk size returns as a single chunk."""
    text = "This is a short text."
    chunker = RecursiveCharacterChunker(chunk_size=1000, chunk_overlap=100)
    chunks = chunker.chunk(text)
    assert chunks == [text]
    assert len(chunks) == 1


def test_invalid_config_raises_error():
    """Test that overlap larger than chunk size raises a ValueError."""
    with pytest.raises(ValueError, match="must be smaller than"):
        RecursiveCharacterChunker(chunk_size=100, chunk_overlap=200)


def test_no_separators_fallback(caplog):
    """Test that a large block of text with no valid separators (except the
    default "") is split by character.
    """
    text = "ThisIsAReallyLongWordWithNoSeparators"
    # The default separators ["\n\n", "\n", " ", ""] will be used.
    # It will fail \n\n, \n, " " and finally split by ""
    chunker = RecursiveCharacterChunker(chunk_size=10, chunk_overlap=2)
    chunks = chunker.chunk(text)

    # "ThisIsARea" (10)
    # "ReallyLong" (10) - Overlap "ea"
    # "LongWordWi" (10) - Overlap "ng"
    # ...
    expected = [
    "ThisIsARea",
    "eallyLongW",
    "gWordWithN",
    "hNoSeparat",
    "ators",
    ]
    assert chunks == expected
    # No warning should be logged because the "" separator works
    assert "Text chunk is too large" not in caplog.text


def test_oversized_split_warning(caplog):
    """Test that a warning is logged if a split is still too large
    and no more separators are left.
    """
    text = "ThisIsAReallyLongWordWithNoSeparators"
    # Use custom separators that *don't* include ""
    chunker = RecursiveCharacterChunker(
        chunk_size=10, chunk_overlap=0, separators=["\n", " "]
    )
    chunks = chunker.chunk(text)
    
    # The recursive split will fail on "\n" and " ", and have no more
    # separators to try. It will return the full text as one split.
    assert chunks == [text]
    # It should log a warning
    assert "Text chunk is too large" in caplog.text
    # The merge function will also log a warning
    assert "Created a chunk larger than" in caplog.text