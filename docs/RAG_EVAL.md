# RAG evaluation

DocuMind ships a small, dependency-free harness for measuring retrieval quality
against your own documents. It answers questions through the real
`POST /api/chat/ask` pipeline, so it exercises embedding, retrieval, prompting,
citation mapping, and refusal together.

## What it measures

| Metric | Meaning |
| --- | --- |
| `recall_at_k` | Share of questions whose cited sources include the expected document (and page, when supplied). |
| `citation_validity` | Share of answers whose `[n]` markers all map to a retrieved source. |
| `refusal_rate` | Share of answers that returned the canned "couldn't find that" response. |

The script exits non-zero when `recall_at_k` falls below `--min-recall`
(default `0.8`), which makes it usable as a release gate.

## Dataset format

One JSON object per line:

```json
{"question": "What is the annual leave allowance?", "document": "handbook.pdf", "page": 4}
{"question": "How do I request reimbursement?", "document": "handbook.pdf", "page": 9}
{"question": "Who approves travel?"}
```

- `question` (required) — the prompt sent to `/api/chat/ask`.
- `document` (optional) — must equal the stored `file_name`.
- `page` (optional) — 1-based page that contains the answer.

Start from [`scripts/eval/questions.example.jsonl`](../scripts/eval/questions.example.jsonl)
and replace the cases with questions about documents you have uploaded.

## Running it

With the API and worker running and your documents processed:

```bash
# Uses a bearer token, or logs in with email/password.
make eval ARGS="--dataset scripts/eval/questions.example.jsonl \
  --email you@example.com --password supersecret"

# Or reuse a token / point at a deployed API.
make eval ARGS="--dataset scripts/eval/questions.example.jsonl \
  --base-url https://api.example.com --token $DOCUMIND_TOKEN --json-out /tmp/rag-eval.json"

# Compare vector-only retrieval against the hybrid + reranked default.
make eval ARGS="--dataset scripts/eval/questions.example.jsonl \
  --email you@example.com --password supersecret --no-hybrid --no-rerank"
```

`--json-out` writes the per-question results and summary for CI artifacts.
`--top-k` controls retrieval depth, and `--no-hybrid` / `--no-rerank` let you
compare vector-only and fused retrieval on the same dataset.

## Baseline and targets

For a healthy corpus the project targets:

- `recall_at_k` ≥ **0.80**
- `citation_validity` = **1.00** (server-side sanitation guarantees this)
- `refusal_rate` ≤ **0.20** on answerable sets

If recall is low, check, in order: PDF text extraction (raise `OCR_DPI` or confirm
Tesseract is installed for scanned pages), chunk size/overlap,
`RETRIEVAL_MIN_SIMILARITY`, and whether the expected page actually contains the
answer.
