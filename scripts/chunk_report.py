"""Print a chunk-size distribution for a PDF.

Usage:
    .venv/bin/python scripts/chunk_report.py path/to/document.pdf
"""

import argparse
import statistics
from pathlib import Path

from documind.services.chunk_service import chunk_pages
from documind.services.pdf_service import extract_pdf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help="PDF file to analyse")
    args = parser.parse_args()

    result = extract_pdf(args.pdf.read_bytes())
    chunks = chunk_pages(result.pages)
    if not chunks:
        print(f"{args.pdf}: no chunks produced")
        return

    sizes = [chunk.token_count for chunk in chunks]
    print(f"{args.pdf.name}: {len(chunks)} chunks from {result.total_pages} pages")
    print(f"  tokens  min={min(sizes)}  median={statistics.median(sizes)}  max={max(sizes)}")
    print(f"  pages   {chunks[0].page_start}..{chunks[-1].page_end}")
    for chunk in chunks:
        print(
            f"  #{chunk.token_count:>4} tokens  p{chunk.page_start}-{chunk.page_end}"
            f"  {chunk.content[:60]!r}"
        )


if __name__ == "__main__":
    main()
