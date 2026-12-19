# Retrieval eval set (direct database harness)

> The preferred end-to-end evaluation is the HTTP harness at
> [`scripts/rag_eval.py`](../scripts/rag_eval.py) with a JSONL dataset
> ([`scripts/eval/questions.example.jsonl`](../scripts/eval/questions.example.jsonl)).
> It exercises the real `/api/chat/ask` pipeline and reports recall@k, citation validity
> and refusal rate. See [`docs/RAG_EVAL.md`](../../docs/RAG_EVAL.md).
>
> This folder documents the older direct-database retrieval-only harness
> [`scripts/eval_retrieval.py`](../scripts/eval_retrieval.py), which is still useful for
> fast recall@k checks without an LLM call.

## Direct retrieval harness

`eval_retrieval.py` embeds each query and checks whether a chunk from the expected
document and page lands in the top-k results. It does not call an LLM.

1. Upload the documents the eval refers to.
2. Copy `retrieval_qa.example.json` to `retrieval_qa.json`.
3. Add 10–20 questions. Use the exact stored `file_name` and the page that contains the
   answer:

```json
[
  {
    "query": "What is the refund window?",
    "document": "handbook.pdf",
    "page": 4
  }
]
```

4. Run it as the document owner:

```bash
.venv/bin/python scripts/eval_retrieval.py --user-email you@example.com
```

Use `--top-k` to change the cut-off and `--target` to change the required recall (default
`0.8`). The script prints a PASS/FAIL line per question and exits non-zero when recall
falls below the target.

If obvious questions miss, check extraction/OCR quality, `CHUNK_SIZE_TOKENS`,
`CHUNK_OVERLAP_TOKENS`, `HNSW_EF_SEARCH`, `RETRIEVAL_MIN_SIMILARITY` and the hybrid/rerank
settings.
