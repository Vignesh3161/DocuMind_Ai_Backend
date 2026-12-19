"""Small helpers for generating PDF fixtures in tests."""

import pymupdf


def make_pdf(pages: int = 1, label: str = "test") -> bytes:
    document = pymupdf.open()
    for page_number in range(1, pages + 1):
        page = document.new_page()
        page.insert_text((72, 72), f"{label} page {page_number} of {pages}")
    data = document.tobytes()
    document.close()
    return data


def make_encrypted_pdf(label: str = "secret") -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), f"{label} encrypted content")
    data = document.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner-password",
        user_pw="user-password",
    )
    document.close()
    return data


def make_scanned_pdf(pages: int = 1) -> bytes:
    """A PDF page with no text layer, simulating a scan."""
    document = pymupdf.open()
    for _ in range(pages):
        document.new_page()
    data = document.tobytes()
    document.close()
    return data
