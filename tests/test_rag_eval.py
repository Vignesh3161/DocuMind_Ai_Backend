import importlib.util
import sys
from pathlib import Path
from types import ModuleType

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "rag_eval.py"


def _load_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("rag_eval", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Register before executing so dataclasses can resolve their module.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_dataset_loader_skips_comments_and_parses_fields(tmp_path: Path) -> None:
    module = _load_module()
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text(
        "# comment\n\n"
        '{"question": "Q1", "document": "a.pdf", "page": 3}\n'
        '{"question": "Q2"}\n',
        encoding="utf-8",
    )

    cases = list(module._load_cases(dataset))

    assert [case.question for case in cases] == ["Q1", "Q2"]
    assert cases[0].document == "a.pdf"
    assert cases[0].page == 3
    assert cases[1].document is None


def test_evaluate_flags_valid_citations_and_page_hits(monkeypatch) -> None:
    module = _load_module()
    case = module.Case(question="Q1", document="a.pdf", page=3)
    monkeypatch.setattr(
        module,
        "_request",
        lambda *args, **kwargs: {
            "answer": "The answer is here [1].",
            "sources": [{"document": "a.pdf", "page": 3}],
        },
    )

    result = module._evaluate(
        "http://api", "token", case, top_k=8, hybrid=True, rerank=True
    )

    assert result.hit is True
    assert result.citations_valid is True
    assert result.refused is False
    assert result.source_count == 1
