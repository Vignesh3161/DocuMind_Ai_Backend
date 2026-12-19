import pytest

from documind.services.pdf_service import (
    PdfProcessingError,
    ScannedPdfError,
    extract_pdf,
    inspect_pdf,
)
from tests.factories import make_encrypted_pdf, make_pdf, make_scanned_pdf


def test_inspect_pdf_returns_page_count() -> None:
    assert inspect_pdf(make_pdf(pages=3)) == 3


def test_inspect_pdf_rejects_invalid_bytes() -> None:
    with pytest.raises(PdfProcessingError):
        inspect_pdf(b"definitely not a pdf")


def test_inspect_pdf_rejects_encrypted_pdf() -> None:
    with pytest.raises(PdfProcessingError, match="Password-protected"):
        inspect_pdf(make_encrypted_pdf())


def test_extract_pdf_returns_normalized_pages() -> None:
    result = extract_pdf(make_pdf(pages=2, label="handbook"))

    assert result.total_pages == 2
    assert result.total_chars > 0
    assert result.looks_scanned is False
    assert [page.number for page in result.pages] == [1, 2]
    assert "handbook page 1 of 2" in result.pages[0].text
    assert "handbook page 2 of 2" in result.pages[1].text


def test_extract_pdf_rejects_scanned_documents() -> None:
    with pytest.raises(ScannedPdfError, match="scanned"):
        extract_pdf(make_scanned_pdf())


def test_extract_pdf_rejects_encrypted_documents() -> None:
    with pytest.raises(PdfProcessingError, match="Password-protected"):
        extract_pdf(make_encrypted_pdf())
