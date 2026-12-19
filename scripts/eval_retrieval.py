"""Measure retrieval recall@k for a labelled Q/A set.

The eval file is a JSON list of objects:

    [
      {"query": "What is the refund window?", "document": "handbook.pdf", "page": 4},
      ...
    ]

Usage:
    .venv/bin/python scripts/eval_retrieval.py --user-email you@example.com
    .venv/bin/python scripts/eval_retrieval.py --eval-file eval/retrieval_qa.json --top-k 5
"""

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select

from documind.core.config import get_settings
from documind.db.models.user import User
from documind.db.session import AsyncSessionLocal
from documind.services.vector_search_service import SearchHit, search_chunks

DEFAULT_EVAL_FILE = Path(__file__).resolve().parent.parent / "eval" / "retrieval_qa.json"


@dataclass(frozen=True, slots=True)
class EvalItem:
    query: str
    document: str
    page: int


def _load_items(path: Path) -> list[EvalItem]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path} must be a non-empty JSON list")

    items: list[EvalItem] = []
    for index, entry in enumerate(raw, start=1):
        if not isinstance(entry, dict):
            raise ValueError(f"Entry {index} must be an object")
        try:
            items.append(
                EvalItem(
                    query=str(entry["query"]),
                    document=str(entry["document"]),
                    page=int(entry["page"]),
                )
            )
        except KeyError as exc:
            raise ValueError(f"Entry {index} is missing {exc.args[0]!r}") from exc
    return items


def _is_match(hit: SearchHit, item: EvalItem) -> bool:
    return (
        hit.file_name == item.document
        and hit.page_start <= item.page <= hit.page_end
    )


async def _run(
    eval_file: Path,
    user_email: str,
    top_k: int,
    min_similarity: float | None,
    target: float,
) -> int:
    if not eval_file.exists():
        print(
            f"Eval file not found: {eval_file}\n"
            "Copy eval/retrieval_qa.example.json to eval/retrieval_qa.json and edit it.",
            file=sys.stderr,
        )
        return 2

    items = _load_items(eval_file)
    settings = get_settings()
    threshold = (
        settings.retrieval_min_similarity if min_similarity is None else min_similarity
    )

    passed = 0
    async with AsyncSessionLocal() as session:
        user = await session.scalar(select(User).where(User.email == user_email))
        if user is None:
            print(f"No user found with email {user_email!r}", file=sys.stderr)
            return 2

        for item in items:
            hits, _ = await search_chunks(
                session,
                user,
                query=item.query,
                top_k=top_k,
                min_similarity=threshold,
            )
            match = next((hit for hit in hits if _is_match(hit, item)), None)
            status = "PASS" if match is not None else "FAIL"
            if match is not None:
                passed += 1
                location = (
                    f"{match.file_name} p.{match.page_start}"
                    f"-{match.page_end} (score {match.score:.3f})"
                )
            else:
                location = "not in top-k"
            print(f"[{status}] {item.query!r} -> {location}")

    recall = passed / len(items)
    print(
        f"\nRecall@{top_k}: {passed}/{len(items)} = {recall:.1%} "
        f"(target {target:.0%})"
    )
    return 0 if recall >= target else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=DEFAULT_EVAL_FILE,
        help="Path to the JSON eval set",
    )
    parser.add_argument("--user-email", required=True, help="Owner of the documents")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=None,
        help="Override RETRIEVAL_MIN_SIMILARITY",
    )
    parser.add_argument(
        "--target",
        type=float,
        default=0.8,
        help="Required recall@k (default 0.8)",
    )
    args = parser.parse_args()

    raise SystemExit(
        asyncio.run(
            _run(
                args.eval_file,
                args.user_email,
                args.top_k,
                args.min_similarity,
                args.target,
            )
        )
    )


if __name__ == "__main__":
    main()
