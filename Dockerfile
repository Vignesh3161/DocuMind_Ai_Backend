FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# libmagic is required by python-magic for upload validation; tesseract powers
# the OCR fallback for scanned PDFs (PyMuPDF invokes the binary).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libmagic1 tesseract-ocr \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system documind \
    && useradd --system --gid documind --home-dir /app --no-create-home documind

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip && pip install .

COPY alembic.ini ./
COPY migrations ./migrations
RUN chown -R documind:documind /app

USER documind

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/healthz')" || exit 1

CMD ["sh", "-c", "alembic upgrade head && exec uvicorn documind.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
