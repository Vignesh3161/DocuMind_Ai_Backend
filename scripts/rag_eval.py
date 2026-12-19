#!/usr/bin/env python3
"""Small retrieval-evaluation harness for DocuMind.

The dataset is JSONL, one case per line:

    {"question": "How many leave days do employees get?",
     "document": "handbook.pdf", "page": 4}

It calls the non-streaming chat endpoint and reports:

* recall@k — % of questions whose cited sources include the expected
  document (and page, when provided)
* citation validity — % of answers whose [n] markers all map to a real source
* refusal rate — answers that fell back to the canned refusal

Usage:
    python scripts/rag_eval.py --dataset scripts/eval/questions.example.jsonl \
        --email you@example.com --password supersecret

Or pass a bearer token with --token / DOCUMIND_TOKEN.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

REFUSAL = "I couldn't find that in your documents."
_CITATION = re.compile(r"\[(\d+)\]")


@dataclass(frozen=True, slots=True)
class Case:
    question: str
    document: str | None = None
    page: int | None = None


@dataclass(frozen=True, slots=True)
class Result:
    case: Case
    hit: bool
    citations_valid: bool
    refused: bool
    source_count: int


def _request(
    url: str,
    *,
    payload: dict[str, object] | None = None,
    token: str | None = None,
    method: str = "POST",
) -> dict[str, object]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            return json.load(response)  # type: ignore[no-any-return]
    except urllib.error.HTTPError as exc:  # pragma: no cover - CLI helper
        detail = exc.read().decode("utf-8", "replace")
        raise SystemExit(f"HTTP {exc.code} from {url}: {detail}") from exc
    except urllib.error.URLError as exc:  # pragma: no cover - CLI helper
        raise SystemExit(f"Could not reach {url}: {exc.reason}") from exc


def _login(base_url: str, email: str, password: str) -> str:
    payload = _request(
        f"{base_url}/api/auth/login",
        payload={"email": email, "password": password},
    )
    token = payload.get("access_token")
    if not isinstance(token, str):
        raise SystemExit("Login did not return an access token")
    return token


def _load_cases(path: Path) -> Iterable[Case]:
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{number}: invalid JSON ({exc})") from exc
            if "question" not in row:
                raise SystemExit(f"{path}:{number}: missing 'question'")
            yield Case(
                question=str(row["question"]),
                document=row.get("document"),
                page=row.get("page"),
            )


def _evaluate(
    base_url: str,
    token: str,
    case: Case,
    *,
    top_k: int,
    hybrid: bool,
    rerank: bool,
) -> Result:
    payload = _request(
        f"{base_url}/api/chat/ask",
        payload={
            "question": case.question,
            "top_k": top_k,
            "hybrid": hybrid,
            "rerank": rerank,
        },
        token=token,
    )
    answer = str(payload.get("answer", ""))
    sources = payload.get("sources") or []
    if not isinstance(sources, list):
        sources = []

    def _matches(source: dict[str, object]) -> bool:
        if case.document is not None and source.get("document") != case.document:
            return False
        return not (case.page is not None and source.get("page") != case.page)

    hit = any(_matches(source) for source in sources if isinstance(source, dict))
    citations = [int(match) for match in _CITATION.findall(answer)]
    citations_valid = all(1 <= index <= len(sources) for index in citations)
    refused = answer.strip() == REFUSAL
    return Result(
        case=case,
        hit=hit,
        citations_valid=citations_valid,
        refused=refused,
        source_count=len(sources),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--token", default=os.environ.get("DOCUMIND_TOKEN"))
    parser.add_argument("--email")
    parser.add_argument("--password")
    parser.add_argument("--min-recall", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--no-hybrid", action="store_true")
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)

    base_url = args.base_url.rstrip("/")
    token = args.token
    if not token:
        if not args.email or not args.password:
            parser.error("provide --token or --email/--password")
        token = _login(base_url, args.email, args.password)

    cases = list(_load_cases(args.dataset))
    if not cases:
        raise SystemExit("Dataset is empty")

    results = [
        _evaluate(
            base_url,
            token,
            case,
            top_k=args.top_k,
            hybrid=not args.no_hybrid,
            rerank=not args.no_rerank,
        )
        for case in cases
    ]
    recall = sum(result.hit for result in results) / len(results)
    citation_validity = sum(result.citations_valid for result in results) / len(results)
    refusal_rate = sum(result.refused for result in results) / len(results)

    print(f"{'question':50} {'hit':>4} {'cites':>6} {'sources':>8}")
    print("-" * 74)
    for result in results:
        question = result.case.question[:48]
        print(
            f"{question:50} {'yes' if result.hit else 'no':>4} "
            f"{'ok' if result.citations_valid else 'bad':>6} {result.source_count:>8}"
        )

    summary = {
        "cases": len(results),
        "recall_at_k": round(recall, 4),
        "citation_validity": round(citation_validity, 4),
        "refusal_rate": round(refusal_rate, 4),
        "min_recall": args.min_recall,
        "top_k": args.top_k,
        "hybrid": not args.no_hybrid,
        "reranked": not args.no_rerank,
    }
    print("\n" + json.dumps(summary, indent=2))

    if args.json_out:
        args.json_out.write_text(
            json.dumps({"summary": summary, "results": [
                {
                    "question": result.case.question,
                    "document": result.case.document,
                    "page": result.case.page,
                    "hit": result.hit,
                    "citations_valid": result.citations_valid,
                    "refused": result.refused,
                    "source_count": result.source_count,
                }
                for result in results
            ]}, indent=2),
            encoding="utf-8",
        )

    return 0 if recall >= args.min_recall else 1


if __name__ == "__main__":
    sys.exit(main())
