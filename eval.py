from __future__ import annotations

import argparse
import asyncio
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from app.config.settings import get_settings
from app.core.services import AppServices
from app.generation.generator import build_context

ROOT = Path(__file__).resolve().parent
logger = logging.getLogger("eval")


@dataclass
class EvalItemResult:
    id: str
    question: str
    expected_documents: list[str]
    retrieved_documents: list[str]
    reciprocal_rank: float
    recall_at_5: bool
    no_answer: bool
    correct_refusal: bool
    status: str | None = None
    answer: str | None = None
    faithfulness: float | None = None
    answer_relevance: float | None = None
    judge_error: str | None = None


def retrieval_metrics(retrieved: list[str], expected: list[str]) -> tuple[bool, float]:
    if not expected:
        return False, 0.0
    recall = set(expected).issubset(retrieved[:5])
    reciprocal_rank = 0.0
    for rank, filename in enumerate(retrieved, start=1):
        if filename in expected:
            reciprocal_rank = 1.0 / rank
            break
    return recall, reciprocal_rank


def heuristic_refusal(answer: str, status: str | None) -> bool:
    if status == "not_found":
        return True
    lowered = answer.lower()
    return any(marker in lowered for marker in ("нет достаточной информации", "нет информации", "не найдена"))


async def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    dataset_path = Path(args.dataset)
    items = json.loads(dataset_path.read_text(encoding="utf-8"))
    if len(items) < 30:
        raise ValueError("Evaluation set must contain at least 30 questions")
    if sum(bool(item["no_answer"]) for item in items) / len(items) != 0.2:
        raise ValueError("Exactly 20% of evaluation questions must have no answer")

    settings = get_settings()
    if not args.retrieval_only and not settings.llm_api_key:
        raise RuntimeError("LLM_API_KEY is required for generation eval; use --retrieval-only for search-only metrics")
    services = AppServices.create(settings)
    results: list[EvalItemResult] = []
    try:
        await services.initialize()
        if args.ingest:
            ingestion = await services.ingestion.ingest(remove_missing=True)
            if ingestion.errors:
                raise RuntimeError(f"Ingestion failed: {ingestion.errors}")
        for index, item in enumerate(items, start=1):
            expected = item["expected_documents"]
            roles = item.get("roles", ["employee"])
            retrieval = await services.retriever.search(item["question"], roles=roles)
            retrieved = list(dict.fromkeys(chunk.chunk.filename for chunk in retrieval.candidate_chunks))
            recall, rr = retrieval_metrics(retrieved, expected)
            result = EvalItemResult(item["id"], item["question"], expected, retrieved, rr, recall,
                                    bool(item["no_answer"]), False)
            if not args.retrieval_only:
                assert services.rag is not None
                answer = await services.rag.ask(
                    user_id=f"eval:{item['id']}", session_id=f"eval:{args.run_name}:{item['id']}",
                    question=item["question"], roles=roles
                )
                result.status = answer.status
                result.answer = answer.answer
                result.correct_refusal = bool(item["no_answer"]) and heuristic_refusal(answer.answer, answer.status)
                if not item["no_answer"]:
                    result.correct_refusal = False
                if not args.no_judge:
                    try:
                        judgement = await judge_answer(services, item, answer.answer, retrieval.chunks)
                        result.faithfulness = float(judgement["faithfulness"])
                        result.answer_relevance = float(judgement["answer_relevance"])
                        # A judge decision is preferred, but a deterministic status/refusal remains a fallback.
                        result.correct_refusal = bool(judgement.get("correct_refusal", result.correct_refusal))
                    except Exception as exc:  # noqa: BLE001 - record provider/judge errors per item and continue
                        result.judge_error = str(exc)
                        logger.warning("Judge failed for %s: %s", item["id"], exc)
            else:
                result.correct_refusal = bool(item["no_answer"]) and retrieval.below_threshold
            results.append(result)
            print(f"[{index:02d}/{len(items)}] {item['id']}: recall@5={recall}, rr={rr:.3f}, status={result.status or '-'}", flush=True)
    finally:
        await services.close()
    return summarize(results)


async def judge_answer(services: AppServices, item: dict[str, Any], answer: str, chunks) -> dict[str, Any]:
    prompt = (services.settings.prompts_dir / "judge_ru.md").read_text(encoding="utf-8")
    user = (
        f"no_answer={str(item['no_answer']).lower()}\n"
        f'<question>\n"""\n{item["question"]}\n"""\n</question>\n'
        f'<reference_answer>\n"""\n{item["reference_answer"]}\n"""\n</reference_answer>\n'
        f'<context>\n{build_context(chunks)}\n</context>\n'
        f'<answer>\n"""\n{answer}\n"""\n</answer>'
    )
    response = await services.llm.complete(
        prompt, user, model=services.settings.judge_model or services.settings.llm_model,
        max_tokens=250, temperature=0, json_mode=True
    )
    return json.loads(response.text)


def summarize(results: list[EvalItemResult]) -> dict[str, Any]:
    answerable = [item for item in results if not item.no_answer]
    refusal_items = [item for item in results if item.no_answer]
    judged = [item for item in results if item.faithfulness is not None]
    relevant = [item for item in results if item.answer_relevance is not None]
    metrics = {
        "questions": len(results),
        "recall_at_5": sum(item.recall_at_5 for item in answerable) / len(answerable) if answerable else 0.0,
        "mrr": sum(item.reciprocal_rank for item in answerable) / len(answerable) if answerable else 0.0,
        "correct_refusal_rate": sum(item.correct_refusal for item in refusal_items) / len(refusal_items) if refusal_items else 0.0,
        "faithfulness": sum(item.faithfulness for item in judged) / len(judged) if judged else None,
        "answer_relevance": sum(item.answer_relevance for item in relevant) / len(relevant) if relevant else None,
        "judged_answers": len(judged),
    }
    return {"metrics": metrics, "items": [asdict(item) for item in results]}


def print_table(metrics: dict[str, Any]) -> None:
    print("\nEvaluation metrics")
    print("+----------------------+----------+")
    print("| Metric               | Value    |")
    print("+----------------------+----------+")
    for key, value in metrics.items():
        if isinstance(value, float):
            rendered = f"{value:.4f}"
        else:
            rendered = str(value)
        print(f"| {key:<20} | {rendered:>8} |")
    print("+----------------------+----------+")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and grounded generation")
    parser.add_argument("--dataset", default=str(ROOT / "eval" / "questions.json"))
    parser.add_argument("--ingest", action="store_true", help="Reindex documents before evaluation")
    parser.add_argument("--retrieval-only", action="store_true", help="Skip answer generation and LLM judge")
    parser.add_argument("--no-judge", action="store_true", help="Generate answers without LLM-as-judge")
    parser.add_argument("--output", default=str(ROOT / "eval" / "results.json"))
    parser.add_argument("--run-name", default="default")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    report = asyncio.run(evaluate(args))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print_table(report["metrics"])
    print(f"Detailed results: {output}")


if __name__ == "__main__":
    main()
