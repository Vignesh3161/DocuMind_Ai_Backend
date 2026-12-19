import pytest

from documind.services import chunk_service
from documind.services.chunk_service import chunk_pages, count_tokens
from documind.services.pdf_service import ExtractedPage


def _long_text(words: int) -> str:
    return " ".join(f"word{index}" for index in range(words))


def test_single_page_produces_chunk_with_page_numbers() -> None:
    chunks = chunk_pages([ExtractedPage(number=1, text="Hello policy world.")])

    assert len(chunks) == 1
    assert chunks[0].page_start == 1
    assert chunks[0].page_end == 1
    assert chunks[0].content == "Hello policy world."
    assert chunks[0].token_count == count_tokens("Hello policy world.")
    assert len(chunks[0].content_hash) == 64


def test_chunks_can_span_pages() -> None:
    chunks = chunk_pages(
        [
            ExtractedPage(number=1, text="The policy applies to"),
            ExtractedPage(number=2, text="all full-time employees."),
        ]
    )

    assert len(chunks) == 1
    assert chunks[0].page_start == 1
    assert chunks[0].page_end == 2
    assert "The policy applies to" in chunks[0].content
    assert "all full-time employees." in chunks[0].content


def test_long_document_respects_token_cap_and_maps_pages() -> None:
    chunks = chunk_pages(
        [
            ExtractedPage(number=1, text=_long_text(700)),
            ExtractedPage(number=2, text=_long_text(700)),
        ]
    )

    assert len(chunks) >= 3
    assert all(chunk.token_count <= 500 for chunk in chunks)
    assert all(chunk.page_start <= chunk.page_end for chunk in chunks)
    assert {chunk.page_start for chunk in chunks} == {1, 2}
    assert chunks[0].page_start == 1
    assert chunks[-1].page_end == 2


def test_overlap_repeats_content_between_adjacent_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(chunk_service.settings, "chunk_size_tokens", 20)
    monkeypatch.setattr(chunk_service.settings, "chunk_overlap_tokens", 10)

    sentences = [f"Unique sentence number {index}." for index in range(20)]
    chunks = chunk_pages([ExtractedPage(number=1, text=" ".join(sentences))])

    assert len(chunks) >= 3
    assert all(chunk.token_count <= 20 for chunk in chunks)
    assert any(
        sentence in chunks[0].content and sentence in chunks[1].content
        for sentence in sentences
    )


def test_tiny_trailing_chunk_is_merged() -> None:
    chunks = chunk_pages(
        [
            ExtractedPage(number=1, text=_long_text(480)),
            ExtractedPage(number=2, text="Tiny ending."),
        ]
    )

    assert all(chunk.token_count > 0 for chunk in chunks)
    assert chunks[-1].content.endswith("Tiny ending.")


def test_empty_pages_produce_no_chunks() -> None:
    assert chunk_pages([]) == []
    assert chunk_pages([ExtractedPage(number=1, text="   \n\n  ")]) == []


def test_content_hash_is_deterministic() -> None:
    page = ExtractedPage(number=1, text="Repeatable content for hashing.")
    first = chunk_pages([page])
    second = chunk_pages([page])

    assert [chunk.content_hash for chunk in first] == [
        chunk.content_hash for chunk in second
    ]
