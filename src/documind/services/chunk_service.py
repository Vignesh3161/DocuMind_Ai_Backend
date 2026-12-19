"""Token-aware recursive text chunking with cross-page provenance.

Pages are concatenated with blank-line separators so sentences that span a page
boundary stay in one chunk. Every chunk keeps the character span it came from,
which is mapped back to 1-based page numbers for citations.
"""

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass

import tiktoken

from documind.core.config import get_settings
from documind.services.pdf_service import ExtractedPage

settings = get_settings()

CHUNKER_VERSION = "v1"
_MIN_CHUNK_TOKENS = 50
_SEPARATORS = ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ")

_encoder = tiktoken.get_encoding("cl100k_base")

_Span = tuple[int, int]


@dataclass(frozen=True, slots=True)
class TextChunk:
    content: str
    token_count: int
    page_start: int
    page_end: int
    content_hash: str


@dataclass(frozen=True, slots=True)
class _Piece:
    start: int
    end: int
    text: str
    tokens: int


@dataclass(frozen=True, slots=True)
class _PageRange:
    number: int
    start: int
    end: int


def count_tokens(text: str) -> int:
    return len(_encoder.encode(text, disallowed_special=()))


def _split_spans(
    text: str,
    base: int,
    max_tokens: int,
    separators: tuple[str, ...],
) -> list[_Span]:
    """Split `text` into ordered spans that each fit within `max_tokens`."""
    if not text.strip():
        return []
    if count_tokens(text) <= max_tokens:
        return [(base, base + len(text))]

    if not separators:
        # Last resort: hard cut on token boundaries.
        tokens = _encoder.encode(text, disallowed_special=())
        spans: list[_Span] = []
        cursor = base
        for start in range(0, len(tokens), max_tokens):
            piece = _encoder.decode(tokens[start : start + max_tokens])
            if piece:
                spans.append((cursor, cursor + len(piece)))
                cursor += len(piece)
        return spans

    separator = separators[0]
    spans = []
    cursor = 0
    while True:
        index = text.find(separator, cursor)
        if index == -1:
            tail = text[cursor:]
            if tail:
                spans.extend(
                    _split_spans(tail, base + cursor, max_tokens, separators[1:])
                )
            break

        end = index + len(separator)
        piece = text[cursor:end]
        spans.extend(
            _split_spans(piece, base + cursor, max_tokens, separators[1:])
        )
        cursor = end
    return spans


def _pack(
    pieces: list[_Piece],
    max_tokens: int,
    overlap_tokens: int,
) -> list[_Span]:
    """Greedily pack pieces, repeating a trailing window as overlap."""
    spans: list[_Span] = []
    current: list[_Piece] = []
    current_tokens = 0

    for piece in pieces:
        if current and current_tokens + piece.tokens > max_tokens:
            spans.append((current[0].start, current[-1].end))

            overlap: list[_Piece] = []
            overlap_count = 0
            for previous in reversed(current):
                if overlap_count + previous.tokens > overlap_tokens:
                    break
                overlap.insert(0, previous)
                overlap_count += previous.tokens

            # A single large piece can still consume the whole window.
            if overlap_count + piece.tokens > max_tokens:
                overlap = []
                overlap_count = 0

            current = overlap
            current_tokens = overlap_count

        current.append(piece)
        current_tokens += piece.tokens

    if current:
        spans.append((current[0].start, current[-1].end))
    return spans


def _merge_tiny(
    spans: list[_Span],
    full_text: str,
    max_tokens: int,
) -> list[_Span]:
    """Fold small chunks into the previous one when it still fits."""
    merged: list[_Span] = []
    for start, end in spans:
        if merged and count_tokens(full_text[start:end]) < _MIN_CHUNK_TOKENS:
            previous_start, _ = merged[-1]
            combined = full_text[previous_start:end]
            if count_tokens(combined) <= max_tokens:
                merged[-1] = (previous_start, end)
                continue
        merged.append((start, end))
    return merged


def _page_span(ranges: list[_PageRange], start: int, end: int) -> tuple[int, int]:
    overlapping = [item for item in ranges if item.end > start and item.start < end]
    if not overlapping:
        # Whitespace-only span: attribute it to the nearest page.
        nearest = min(ranges, key=lambda item: min(abs(item.start - start), abs(item.end - end)))
        return nearest.number, nearest.number
    return overlapping[0].number, overlapping[-1].number


def _join_pages(pages: list[ExtractedPage]) -> tuple[str, list[_PageRange]]:
    parts: list[str] = []
    ranges: list[_PageRange] = []
    cursor = 0

    for index, page in enumerate(pages):
        if index:
            parts.append("\n\n")
            cursor += 2
        ranges.append(_PageRange(page.number, cursor, cursor + len(page.text)))
        parts.append(page.text)
        cursor += len(page.text)

    return "".join(parts), ranges


def chunk_pages(pages: Iterable[ExtractedPage]) -> list[TextChunk]:
    page_list = list(pages)
    full_text, ranges = _join_pages(page_list)
    if not full_text.strip() or not ranges:
        return []

    max_tokens = settings.chunk_size_tokens
    raw_spans = _split_spans(full_text, 0, max_tokens, _SEPARATORS)
    pieces = [
        _Piece(start, end, full_text[start:end], count_tokens(full_text[start:end]))
        for start, end in raw_spans
        if full_text[start:end].strip()
    ]

    spans = _merge_tiny(
        _pack(pieces, max_tokens, settings.chunk_overlap_tokens),
        full_text,
        max_tokens,
    )

    chunks: list[TextChunk] = []
    for start, end in spans:
        content = full_text[start:end].strip()
        if not content:
            continue

        page_start, page_end = _page_span(ranges, start, end)
        tokens = count_tokens(content)

        # Safety net: never store a chunk above the token cap.
        if tokens > max_tokens:
            encoded = _encoder.encode(content, disallowed_special=())
            for offset in range(0, len(encoded), max_tokens):
                piece = _encoder.decode(encoded[offset : offset + max_tokens]).strip()
                if not piece:
                    continue
                chunks.append(
                    TextChunk(
                        content=piece,
                        token_count=count_tokens(piece),
                        page_start=page_start,
                        page_end=page_end,
                        content_hash=_hash(piece),
                    )
                )
            continue

        chunks.append(
            TextChunk(
                content=content,
                token_count=tokens,
                page_start=page_start,
                page_end=page_end,
                content_hash=_hash(content),
            )
        )

    return chunks


def _hash(content: str) -> str:
    return hashlib.sha256(f"{content}\x00{CHUNKER_VERSION}".encode()).hexdigest()
