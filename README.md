# DocuMind AI — Backend

Production-ready **FastAPI + Celery + pgvector** backend for **DocuMind AI** — a private PDF RAG assistant with hybrid search, SSE-streamed answers, page-level citations, OCR fallback, and token/cost analytics.

---

## Architecture Overview

```text
Client (React / Vite SPA)
   │
   ├──► FastAPI (uvicorn) ──► Supabase Postgres (pgvector HNSW + GIN full-text)
   │         │             └► Cloudinary / S3 (Private PDF storage + signed URLs)
   │         │             └► Gemini / OpenAI (Embeddings + Streaming Chat)
   │         ▼
   │    Upstash Redis (documents queue)
   │         │
   ├──► Celery Worker ──► PyMuPDF + Tesseract OCR ──► Chunking ──► Embeddings ──► Postgres
   └──► Celery Beat   ──► Scheduled maintenance (expired refresh-token cleanup)
```

---

## Tech Stack

| Layer | Technology |
| --- | --- |
| **API Framework** | FastAPI, Uvicorn, Pydantic Settings v2, SlowAPI |
| **Database & Search** | PostgreSQL (`pgvector` HNSW cosine + PostgreSQL `tsvector` GIN + RRF + reranker) |
| **ORM & Migrations** | SQLAlchemy 2 (async `asyncpg` for API, sync `psycopg` for workers), Alembic (`0011` head) |
| **Task Queue** | Celery + Redis (`Upstash` TLS `rediss://` or local Redis) |
| **PDF & OCR** | PyMuPDF (`pymupdf`), `python-magic`, Tesseract OCR (`tesseract-ocr`) |
| **Object Storage** | Cloudinary (`STORAGE_BACKEND=cloudinary`) or S3 / MinIO (`STORAGE_BACKEND=s3`) |
| **AI Providers** | Google Gemini (`gemini-3.5-flash-lite`, `gemini-embedding-001`) or OpenAI |
| **Observability** | Structured JSON logging (`structlog`), `/healthz`, `/readyz`, `/metrics` (Prometheus), optional Sentry |

---

## Prerequisites

- **Python** `3.12+`
- **PostgreSQL** with `pgvector` extension (Supabase or Docker)
- **Redis** (Upstash `rediss://` or Docker)
- **Object Storage**: Cloudinary or S3 / MinIO
- **AI Key**: Google Gemini (`GEMINI_API_KEY`) or OpenAI (`OPENAI_API_KEY`)
- **System Packages** (for bare-metal Linux / non-Docker): `tesseract-ocr` and `libmagic1`

---

## 1. Local Setup (Without Docker)

Recommended when connecting to **Supabase**, **Upstash**, **Cloudinary**, and **Gemini**:

### Install dependencies & Tesseract OCR

```bash
# Ubuntu / Debian system packages (for scanned PDF OCR & MIME validation)
sudo apt update && sudo apt install -y tesseract-ocr libmagic1

# Create virtualenv & install package
make install
```

<details>
<summary>Manual setup (without Make)</summary>

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

</details>

### Configure `.env`

Create `.env` in this directory (never commit real secrets — [`.gitignore`](.gitignore) excludes `.env`):

```env
APP_NAME=DocuMind AI
APP_ENV=development
LOG_LEVEL=INFO
FRONTEND_ORIGIN=http://localhost:5173
ALLOWED_HOSTS=*

JWT_SECRET=dev-only-change-me-to-a-long-random-string
JWT_ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=30
REFRESH_TOKEN_EXPIRE_DAYS=14
REFRESH_COOKIE_NAME=documind_refresh
REFRESH_COOKIE_SAMESITE=lax
RATE_LIMIT_ENABLED=true

# Database (use Supabase Session Pooler on port 5432 for IPv4 compatibility)
DATABASE_URL=postgresql+asyncpg://postgres.<project-ref>:<password>@aws-0-<region>.pooler.supabase.com:5432/postgres?ssl=require
DATABASE_URL_SYNC=postgresql+psycopg://postgres.<project-ref>:<password>@aws-0-<region>.pooler.supabase.com:5432/postgres?sslmode=require

# Redis / Celery
REDIS_URL=rediss://default:<password>@<host>:6379?ssl_cert_reqs=required
CELERY_BROKER_URL=rediss://default:<password>@<host>:6379?ssl_cert_reqs=required
CELERY_RESULT_BACKEND=rediss://default:<password>@<host>:6379?ssl_cert_reqs=required
CELERY_QUEUE_NAME=documents

# AI Provider (Gemini)
AI_PROVIDER=gemini
GEMINI_API_KEY=<your-gemini-api-key>
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
GEMINI_EMBEDDING_PRICE_PER_MILLION_TOKENS=0.15
GEMINI_CHAT_MODEL=gemini-3.5-flash-lite
GEMINI_THINKING_LEVEL=minimal
GEMINI_CHAT_MAX_TOKENS=2048
GEMINI_CHAT_INPUT_PRICE_PER_MILLION_TOKENS=0.30
GEMINI_CHAT_OUTPUT_PRICE_PER_MILLION_TOKENS=2.50

# Storage (Cloudinary)
STORAGE_BACKEND=cloudinary
CLOUDINARY_CLOUD_NAME=<cloud-name>
CLOUDINARY_API_KEY=<api-key>
CLOUDINARY_API_SECRET=<api-secret>
CLOUDINARY_FOLDER=DocuMind
CLOUDINARY_DOWNLOAD_EXPIRE_SECONDS=900

# OCR
OCR_ENABLED=true
OCR_DPI=300
OCR_MIN_CHARS_PER_PAGE=40
OCR_MAX_PAGES=50
```

Validate your `.env` and Pydantic settings:

```bash
make env-check
```

### Run locally (3 terminals)

```bash
# Run migrations once
make migrate

# Terminal 1 — FastAPI server (http://localhost:8000/docs)
make api

# Terminal 2 — Celery worker (required to process uploaded PDFs from Queued -> Ready)
make worker

# Terminal 3 — Celery beat scheduler (optional in dev; daily token purge)
make beat
```

---

## 2. Local Infrastructure with Docker Compose

To run local PostgreSQL (`pgvector`), Redis, and MinIO containers instead of cloud services:

```bash
make up        # Start postgres, redis, minio containers
make migrate   # Apply Alembic migrations
make api       # Start FastAPI
make worker    # Start Celery worker
```

See [`docker-compose.yml`](docker-compose.yml) and [`Dockerfile`](Dockerfile).

---

## 3. Production Deployment (Render / Docker / VPS)

This repository runs migrations automatically at startup via [`start.sh`](start.sh), so **no Pre-Deploy Command is needed** (compatible with Render Free Tier where Pre-Deploy Command is locked).

### What [`start.sh`](start.sh) does

```sh
#!/bin/sh
set -e
alembic upgrade head
exec uvicorn documind.main:app --host 0.0.0.0 --port "${PORT:-10000}"
```

### Deploying Web Service on Render

| Field | Option A: Docker *(Recommended — includes Tesseract OCR)* | Option B: Python 3 Native *(No OCR binary)* |
| --- | --- | --- |
| **Root Directory** | *(blank)* | *(blank)* |
| **Language** | `Docker` | `Python 3` |
| **Build Command** | *(handled by [`Dockerfile`](Dockerfile))* | `pip install --upgrade pip && pip install .` |
| **Docker / Start Command** | `/app/start.sh` *(or leave blank)* | `./start.sh` |
| **Pre-Deploy Command** | *(leave blank)* | *(leave blank)* |
| **Health Check Path** | `/healthz` | `/healthz` |

> [!TIP]
> **Blueprint deploy**: [`render.yaml`](render.yaml) defines the production `documind-api` Docker Web Service (and commented `documind-worker` / `documind-beat` worker services).

### Critical Production Environment Variables

In Render **Environment**, set these overrides on top of your database/Redis/AI/storage keys:

| Variable | Production Value | Why |
| --- | --- | --- |
| `APP_ENV` | `production` | Enables JSON logs, HSTS, and production secret checks |
| `JWT_SECRET` | Random `32+` char string | Dev defaults are blocked in production |
| `ALLOWED_HOSTS` | `<your-service>.onrender.com` | Wildcard `*` is blocked in production |
| `FRONTEND_ORIGIN` | `https://<your-frontend-domain>` | Exact CORS origin (no trailing slash) |
| `REFRESH_COOKIE_SAMESITE` | `none` | Required for cross-domain HTTPS refresh cookies (`lax` if same-site) |
| `TRUSTED_PROXIES` | `*` | Reads client IP from `X-Forwarded-For` behind reverse proxies |
| `RATE_LIMIT_STORAGE_URI` | `memory://` | Fast single-instance rate limit (omit to share via `REDIS_URL`) |
| `DATABASE_URL` | `postgresql+asyncpg://postgres.<ref>:<pass>@aws-0-<region>.pooler.supabase.com:5432/postgres?ssl=require` | **Must use IPv4 Session Pooler** on Render (`:5432`) |
| `DATABASE_URL_SYNC` | `postgresql+psycopg://postgres.<ref>:<pass>@aws-0-<region>.pooler.supabase.com:5432/postgres?sslmode=require` | **Must use IPv4 Session Pooler** on Render (`:5432`) |

Validate strict production configuration locally before deploying:

```bash
.venv/bin/python scripts/check_env.py --strict-prod
```

### Worker & Beat Services (Background Processing)

Deploy these as separate background services using the same image and environment variables:

- **Celery Worker** (scales horizontally; processes uploaded PDFs, OCR, chunking, embeddings):
  ```bash
  celery -A documind.workers.celery_app worker --loglevel=info --concurrency=2
  ```
- **Celery Beat** (**1 replica only**; purges expired refresh tokens):
  ```bash
  celery -A documind.workers.celery_app beat --loglevel=info
  ```

---

## 4. Scanned PDF OCR Behavior

- Controlled by `OCR_ENABLED=true`, `OCR_DPI=300`, `OCR_MIN_CHARS_PER_PAGE=40`, `OCR_MAX_PAGES=50`.
- When normal extraction finds `0` characters (`ScannedPdfError`), [`ocr_pdf`](src/documind/services/pdf_service.py) runs Tesseract OCR via PyMuPDF across all pages (up to `OCR_MAX_PAGES`).
- When a PDF has sparse embedded text (`looks_scanned=True`), only pages below `OCR_MIN_CHARS_PER_PAGE` characters are OCR'd and merged with the existing text.

---

## 5. API Endpoints

| Area | Endpoints |
| --- | --- |
| **Observability** | `GET /healthz`, `GET /readyz`, `GET /metrics` |
| **Auth** | `POST /api/auth/register`, `POST /api/auth/login`, `POST /api/auth/refresh`, `POST /api/auth/logout`, `GET /api/auth/me` |
| **Documents** | `POST /api/documents`, `GET /api/documents`, `GET /api/documents/{id}`, `GET /api/documents/{id}/download`, `POST /api/documents/{id}/reprocess`, `POST /api/documents/{id}/summary`, `DELETE /api/documents/{id}` |
| **Search** | `POST /api/search` |
| **Chat** | `POST /api/chat/ask`, `POST /api/chat/ask/stream` (SSE), `GET/POST /api/chat/conversations`, `PATCH/DELETE /api/chat/conversations/{id}`, `GET /api/chat/conversations/{id}/messages` |
| **Usage** | `GET /api/usage/summary?days=30&tz_offset_minutes=0` |

Interactive Swagger docs are served at `/docs`.

---

## 6. Quality Checks, Migrations & Scripts

```bash
make lint                                       # ruff check . + mypy src
make test                                       # pytest
.venv/bin/alembic upgrade head --sql > /dev/null
```

### Database Migrations (head: `0011`)

```bash
.venv/bin/alembic upgrade head
.venv/bin/alembic revision --autogenerate -m "describe change"
```

### Utility & Evaluation Scripts

- Validate config: `.venv/bin/python scripts/check_env.py`
- Inspect PDF chunking: `.venv/bin/python scripts/chunk_report.py path/to/document.pdf`
- Re-embed stored PDFs: `.venv/bin/python scripts/reembed.py [--document-id <uuid>]`
- Retrieval recall check: `.venv/bin/python scripts/eval_retrieval.py --user-email you@example.com`
- Full RAG eval:
  ```bash
  make eval ARGS="--dataset scripts/eval/questions.example.jsonl --email you@example.com --password supersecret"
  ```
  See [`docs/RAG_EVAL.md`](docs/RAG_EVAL.md) for dataset format and quality targets.

---

## 7. Deployment Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `/bin/sh: 1: alembic upgrade head && ...: not found` (`status 127`) | Chained `&&` command pasted into Render's Docker Command field | Set Render **Docker Command** to `/app/start.sh` (or leave blank to use `Dockerfile` `CMD`) |
| `OSError: [Errno 101] Network is unreachable` | Direct Supabase host (`db.<ref>.supabase.co`) is IPv6-only; Render uses IPv4 | Switch `DATABASE_URL` & `DATABASE_URL_SYNC` to Supabase **Session Pooler** (`aws-0-<region>.pooler.supabase.com:5432`) |
| Uploads stay `Queued` forever | Celery worker is not running | Start `celery -A documind.workers.celery_app worker --loglevel=info --concurrency=2` |
| `401 Unauthorized` on refresh across domains | Browser blocks cross-site `lax` cookies | Set `REFRESH_COOKIE_SAMESITE=none` and `FRONTEND_ORIGIN=https://<your-frontend>` |
