#!/bin/sh
set -e

echo "Starting DocuMind API..."
echo "Running database migrations..."
alembic upgrade head

echo "Starting FastAPI..."
exec uvicorn documind.main:app --host 0.0.0.0 --port "${PORT:-10000}"
