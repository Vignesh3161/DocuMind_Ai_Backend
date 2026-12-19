# DocuMind AI — Backend

Standalone FastAPI + Celery backend service for DocuMind AI.

## Prerequisites

- **Python** 3.12+ (project virtualenv in `.venv`)
- **PostgreSQL** with `pgvector` (e.g., Supabase or local Docker Postgres)
- **Redis** for Celery broker/backend and optional multi-replica rate limiting (e.g., Upstash `rediss://` or local Redis)
- **Object Storage**: **Cloudinary** (`STORAGE_BACKEND=cloudinary`) or S3-compatible storage / MinIO (`STORAGE_BACKEND=s3`)
- **AI Provider**: **Google Gemini** (`AI_PROVIDER=gemini`, `GEMINI_API_KEY`) or **OpenAI** (`AI_PROVIDER=openai`, `OPENAI_API_KEY`)
- **Tesseract OCR** (`tesseract-ocr` binary on `PATH` for scanned PDF ingestion) and `libmagic1`

## 1. Install Dependencies & System Packages

Create the virtual environment and install the backend package:

```bash
make install
```

Or manually:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

### Tesseract OCR (Scanned PDFs)

Scanned or image-only PDFs are detected during ingestion (`pdf_service.py` / `ingestion_service.py`) and processed page-by-page using PyMuPDF's Tesseract binding (`page.get_textpage_ocr(...)`):

- **Ubuntu / Debian (bare metal / VPS)**:
  ```bash
  sudo apt update && sudo apt install -y tesseract-ocr libmagic1
  tesseract --version
  ```
- **Docker**: [`Dockerfile`](Dockerfile) installs `tesseract-ocr` and `libmagic1` automatically.

OCR behavior is controlled in `.env`:

```env
OCR_ENABLED=true
OCR_DPI=300
OCR_MIN_CHARS_PER_PAGE=40
OCR_MAX_PAGES=50
```

- When `extract_pdf` finds `0` characters (`ScannedPdfError`) and `OCR_ENABLED=true`, `ocr_pdf` runs OCR on all pages (up to `OCR_MAX_PAGES`).
- When a PDF has a sparse text layer (`looks_scanned=True`), only pages with fewer than `OCR_MIN_CHARS_PER_PAGE` characters are OCR'd and merged with the existing text.

## 2. Environment Configuration (`.env`)

Copy [`.env.example`](.env.example) to `.env` (never commit real secrets):

```bash
cp .env.example .env
```

Key settings in `.env`:

- **Database**: `DATABASE_URL` (`postgresql+asyncpg://...`) and `DATABASE_URL_SYNC` (`postgresql+psycopg://...`)
- **Redis / Celery**: `REDIS_URL`, `CELERY_BROKER_URL`, `CELERY_RESULT_BACKEND`, `RATE_LIMIT_STORAGE_URI`
- **AI Provider**:
  - Gemini: `AI_PROVIDER=gemini`, `GEMINI_API_KEY`, `GEMINI_CHAT_MODEL` (recommended `gemini-3.5-flash-lite` with `GEMINI_THINKING_LEVEL=minimal`), `GEMINI_EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS`
  - OpenAI: `AI_PROVIDER=openai`, `OPENAI_API_KEY`, `CHAT_MODEL`, `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS`
- **Storage**:
  - Cloudinary: `STORAGE_BACKEND=cloudinary`, `CLOUDINARY_CLOUD_NAME`, `CLOUDINARY_API_KEY`, `CLOUDINARY_API_SECRET`, `CLOUDINARY_FOLDER`
  - S3 / MinIO: `STORAGE_BACKEND=s3`, `S3_ENDPOINT_URL`, `S3_ACCESS_KEY_ID`, `S3_SECRET_ACCESS_KEY`, `S3_BUCKET`, `S3_REGION`
- **CORS / Frontend integration**: `FRONTEND_ORIGIN` (e.g., `http://localhost:5173` locally or `https://app.yourdomain.com` in production) and optional `CORS_ORIGINS`.

Validate `.env` against [`.env.example`](.env.example) and Pydantic `Settings`:

```bash
make env-check
# Strict production validation:
.venv/bin/python scripts/check_env.py --strict-prod
```

## 3. Running Locally (Without Docker)

When using managed services (e.g., Supabase Postgres, Upstash Redis, Cloudinary, Gemini API):

1. Validate environment and apply migrations:
   ```bash
   make env-check
   make migrate
   ```
2. Start the FastAPI server (Terminal 1):
   ```bash
   make api
   ```
3. Start the Celery worker (Terminal 2 — processes uploaded PDFs, OCR, chunking, embeddings):
   ```bash
   make worker
   ```
4. Start the Celery beat scheduler (Terminal 3 — runs daily refresh-token cleanup; keep at most one instance):
   ```bash
   make beat
   ```

API endpoints:

- Interactive API docs: `http://localhost:8000/docs`
- Liveness probe: `http://localhost:8000/healthz`
- Readiness probe (DB, Redis, Storage): `http://localhost:8000/readyz`
- Prometheus metrics: `http://localhost:8000/metrics`

## 4. Running with Docker Compose

For local PostgreSQL (`pgvector`), Redis, and MinIO (or full containerized backend):

```bash
make up
make migrate
make api
make worker
```

See [`docker-compose.yml`](docker-compose.yml) and [`Dockerfile`](Dockerfile).

## 5. Production Deployment

Deploy **3 services** from the same `backend/` image (Docker automatically includes `tesseract-ocr` and `libmagic1`; on a bare Linux VPS install them with `sudo apt install -y tesseract-ocr libmagic1`):

1. **API service** (public HTTPS, healthcheck `/readyz` or `/healthz`):
   ```bash
   /app/start.sh
   ```
   - Runs `alembic upgrade head` and starts `uvicorn` on `${PORT:-10000}` via [`start.sh`](start.sh).
   - **Render Docker tip**: Leave **Docker Command** blank (or set it strictly to `/app/start.sh` — never paste `&&` or `$PORT` into Render's Docker Command box). If a service was previously created as a Python runtime and switched to Docker, recreate it as a fresh **Docker** Web Service or deploy via [`render.yaml`](render.yaml) so no hidden `Start Command` remains.
   - **Supabase IPv4 tip**: Render containers use IPv4 outbound networking, while Supabase's direct `db.<ref>.supabase.co:5432` host defaults to IPv6. Use Supabase's **Session Pooler** URL (`...pooler.supabase.com:5432`) for `DATABASE_URL` and `DATABASE_URL_SYNC` on Render.
2. **Celery Worker** (horizontal scaling supported):
   ```bash
   celery -A documind.workers.celery_app worker --loglevel=info --concurrency=2
   ```
3. **Celery Beat** (run **1 replica only**):
   ```bash
   celery -A documind.workers.celery_app beat --loglevel=info
   ```

Required production environment variables:

- `APP_ENV=production`
- `JWT_SECRET` (random string of at least `32` characters)
- `ALLOWED_HOSTS=api.yourdomain.com` (wildcard `*` is rejected in production)
- `FRONTEND_ORIGIN=https://app.yourdomain.com`
- `REFRESH_COOKIE_SAMESITE=none` when frontend and backend are on different domains over HTTPS (`lax` if same-site)
- `TRUSTED_PROXIES=*` (or your load balancer CIDR) so rate limiting uses `X-Forwarded-For`
- `RATE_LIMIT_STORAGE_URI` (leave blank to share limits via `REDIS_URL`, or set `memory://` for single-replica speed)

Verify before deploying:

```bash
.venv/bin/python scripts/check_env.py --strict-prod
```

## 6. Quality Checks

```bash
make lint
make test
.venv/bin/alembic upgrade head --sql > /dev/null
```

## 7. Database Migrations

```bash
.venv/bin/alembic upgrade head
.venv/bin/alembic revision --autogenerate -m "describe change"
```

The current Alembic head is `0011`.

## 8. Utility & Evaluation Scripts

- Validate environment: `.venv/bin/python scripts/check_env.py`
- Inspect PDF chunking: `.venv/bin/python scripts/chunk_report.py path/to/document.pdf`
- Re-embed stored documents: `.venv/bin/python scripts/reembed.py [--document-id <uuid>]`
- Retrieval recall evaluation: `.venv/bin/python scripts/eval_retrieval.py --user-email you@example.com`
- End-to-end RAG evaluation:
  ```bash
  make eval ARGS="--dataset scripts/eval/questions.example.jsonl --email you@example.com --password supersecret"
  ```

See [`docs/RAG_EVAL.md`](docs/RAG_EVAL.md) for dataset format, metrics, and targets.
