import pytest

from documind.services import ingestion_service, pdf_service
from documind.services.pdf_service import (
    ExtractedPage,
    ExtractionResult,
    PdfProcessingError,
    ScannedPdfError,
    ocr_pdf,
)
from tests.factories import make_pdf, make_scanned_pdf


def test_ocr_pdf_reads_a_scanned_document(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        pdf_service, "_ocr_page_text", lambda page: "Recognised policy text"
    )

    result = ocr_pdf(make_scanned_pdf())

    assert result.ocr_applied is True
    assert result.total_pages == 1
    assert result.pages[0].text == "Recognised policy text"
    assert result.total_chars > 0


def test_ocr_pdf_only_reads_sparse_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    data = make_pdf(pages=2, label="existing")
    base = ExtractionResult(
        pages=[
            ExtractedPage(number=1, text="Existing text layer " * 4),
            ExtractedPage(number=2, text=""),
        ],
        total_chars=len("Existing text layer " * 4),
        looks_scanned=True,
    )
    calls: list[int] = []

    def fake_ocr(page: object) -> str:
        calls.append(1)
        return "OCR text for the scanned page"

    monkeypatch.setattr(pdf_service, "_ocr_page_text", fake_ocr)

    result = ocr_pdf(data, base=base)

    assert len(calls) == 1
    assert result.ocr_applied is True
    assert result.pages[0].text.startswith("Existing text layer")
    assert result.pages[1].text == "OCR text for the scanned page"


def test_ocr_pdf_reports_a_missing_tesseract(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(page: object) -> str:
        raise RuntimeError("No OCR support: Tesseract not installed")

    monkeypatch.setattr(pdf_service, "_ocr_page_text", boom)

    with pytest.raises(ScannedPdfError, match="scanned PDF"):
        ocr_pdf(make_scanned_pdf())


def test_ocr_pdf_respects_the_page_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pdf_service.settings, "ocr_max_pages", 1)

    with pytest.raises(PdfProcessingError, match="more than 1"):
        ocr_pdf(make_scanned_pdf(pages=2))


def test_ingestion_uses_ocr_when_there_is_no_text_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recognized = ExtractionResult(
        pages=[ExtractedPage(number=1, text="OCR recognised this paragraph.")],
        total_chars=len("OCR recognised this paragraph."),
        looks_scanned=False,
        ocr_applied=True,
    )

    def no_text(data: bytes) -> ExtractionResult:
        raise ScannedPdfError("No extractable text was found; scanned PDF")

    monkeypatch.setattr(ingestion_service.settings, "ocr_enabled", True)
    monkeypatch.setattr(ingestion_service, "extract_pdf", no_text)
    monkeypatch.setattr(ingestion_service, "ocr_pdf", lambda data, base=None: recognized)

    extraction, chunks = ingestion_service._extract(b"%PDF-1.4")

    assert extraction.ocr_applied is True
    assert chunks


def test_ingestion_rejects_scans_when_ocr_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_text(data: bytes) -> ExtractionResult:
        raise ScannedPdfError("No extractable text was found; scanned PDF")

    monkeypatch.setattr(ingestion_service.settings, "ocr_enabled", False)
    monkeypatch.setattr(ingestion_service, "extract_pdf", no_text)

    with pytest.raises(ScannedPdfError):
        ingestion_service._extract(b"%PDF-1.4")


def test_ingestion_keeps_partial_text_when_sparse_ocr_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    partial = ExtractionResult(
        pages=[ExtractedPage(number=1, text="A cover page with some words on it.")],
        total_chars=len("A cover page with some words on it."),
        looks_scanned=True,
    )

    def sparse_ocr(data: bytes, *, base: ExtractionResult | None = None) -> ExtractionResult:
        raise PdfProcessingError("Tesseract is unavailable")

    monkeypatch.setattr(ingestion_service.settings, "ocr_enabled", True)
    monkeypatch.setattr(ingestion_service, "extract_pdf", lambda data: partial)
    monkeypatch.setattr(ingestion_service, "ocr_pdf", sparse_ocr)

    extraction, chunks = ingestion_service._extract(b"%PDF-1.4")

    assert extraction is partial
    assert extraction.ocr_applied is False
    assert chunks
