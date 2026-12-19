# PyMuPDF's annotations are incomplete; its constructors are flagged as untyped.
# mypy: disable-error-code="no-untyped-call"

"""PDF validation and per-page text extraction."""

import re
from dataclasses import dataclass

import pymupdf

from documind.core.config import get_settings

settings = get_settings()


class PdfProcessingError(Exception):
    """A PDF problem that should be surfaced to the user."""


class ScannedPdfError(PdfProcessingError):
    """The PDF has no extractable text layer (likely a scan)."""


@dataclass(frozen=True, slots=True)
class ExtractedPage:
    number: int
    text: str


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    pages: list[ExtractedPage]
    total_chars: int
    looks_scanned: bool
    ocr_applied: bool = False

    @property
    def total_pages(self) -> int:
        return len(self.pages)


def _normalize(text: str) -> str:
    text = text.replace("\x00", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def inspect_pdf(data: bytes) -> int:
    """Validate PDF bytes for upload and return the page count."""
    try:
        pdf = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise PdfProcessingError("File is not a valid PDF") from exc

    with pdf:
        if pdf.needs_pass:
            raise PdfProcessingError("Password-protected PDFs are not supported")
        pages = int(pdf.page_count)

    if pages == 0:
        raise PdfProcessingError("The PDF contains no pages")
    if pages > settings.max_pdf_pages:
        raise PdfProcessingError(
            f"PDF has {pages} pages; the limit is {settings.max_pdf_pages}"
        )
    return pages


def extract_pdf(data: bytes) -> ExtractionResult:
    """Extract normalized text for every page of a PDF."""
    try:
        pdf = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise PdfProcessingError("The PDF could not be opened") from exc

    with pdf:
        if pdf.needs_pass:
            raise PdfProcessingError("Password-protected PDFs are not supported")

        pages = [
            ExtractedPage(
                number=index,
                text=_normalize(pdf.load_page(index - 1).get_text("text") or ""),
            )
            for index in range(1, int(pdf.page_count) + 1)
        ]

    total_chars = sum(len(page.text) for page in pages)
    if total_chars == 0:
        raise ScannedPdfError(
            "No extractable text was found. This looks like a scanned PDF; "
            "OCR is disabled or unavailable."
        )

    looks_scanned = total_chars < max(10, len(pages) * 10)
    return ExtractionResult(
        pages=pages,
        total_chars=total_chars,
        looks_scanned=looks_scanned,
    )


def _ocr_page_text(page: pymupdf.Page) -> str:
    """Render one page and read it with the Tesseract binary PyMuPDF invokes."""
    textpage = page.get_textpage_ocr(dpi=settings.ocr_dpi, full=True)
    return _normalize(page.get_text("text", textpage=textpage) or "")


def ocr_pdf(data: bytes, *, base: ExtractionResult | None = None) -> ExtractionResult:
    """OCR pages that have no/short text and merge them with any text layer.

    ``base`` is the result of a normal extraction. When supplied, pages with at
    least ``OCR_MIN_CHARS_PER_PAGE`` characters are kept as-is and only sparse
    pages are rendered and OCR'd. Passing ``base=None`` OCRs every page.
    """
    try:
        pdf = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise PdfProcessingError("The PDF could not be opened") from exc

    with pdf:
        if pdf.needs_pass:
            raise PdfProcessingError("Password-protected PDFs are not supported")

        page_count = int(pdf.page_count)
        if page_count == 0:
            raise PdfProcessingError("The PDF contains no pages")
        if page_count > settings.max_pdf_pages:
            raise PdfProcessingError(
                f"PDF has {page_count} pages; the limit is {settings.max_pdf_pages}"
            )
        if base is not None and len(base.pages) != page_count:
            base = None

        existing_text = {
            index: base.pages[index - 1].text if base is not None else ""
            for index in range(1, page_count + 1)
        }
        needs_ocr = [
            index
            for index, text in existing_text.items()
            if len(text) < settings.ocr_min_chars_per_page
        ]
        if len(needs_ocr) > settings.ocr_max_pages:
            raise PdfProcessingError(
                "This PDF needs OCR on more than "
                f"{settings.ocr_max_pages} pages; split it or raise OCR_MAX_PAGES"
            )

        pages: list[ExtractedPage] = []
        for index in range(1, page_count + 1):
            if index not in needs_ocr:
                pages.append(ExtractedPage(number=index, text=existing_text[index]))
                continue

            page = pdf.load_page(index - 1)
            try:
                text = _ocr_page_text(page)
            except Exception as exc:
                raise ScannedPdfError(
                    "No extractable text was found. This looks like a scanned PDF "
                    "and OCR could not run. Install Tesseract or disable OCR."
                ) from exc
            pages.append(ExtractedPage(number=index, text=text))

    total_chars = sum(len(page.text) for page in pages)
    if total_chars == 0:
        raise ScannedPdfError(
            "No extractable text was found. This looks like a scanned PDF; "
            "OCR did not recognise any text."
        )

    return ExtractionResult(
        pages=pages,
        total_chars=total_chars,
        looks_scanned=total_chars < max(10, len(pages) * 10),
        ocr_applied=bool(needs_ocr),
    )
