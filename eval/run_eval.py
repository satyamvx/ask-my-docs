"""Run: python -m eval.run_eval [--min-hit 0.9]"""
import argparse
import json
import statistics
import sys
from pathlib import Path

from rag.config import Settings
from rag.llm import chat
from rag.pipeline import REFUSAL, Pipeline

ROOT = Path(__file__).resolve().parent.parent


def judge(settings: Settings, result: dict) -> bool:
    sources = "\n".join(c["text"] for c in result["citations"])
    verdict, _ = chat(settings, "Reply YES if every claim in the answer is supported by the sources, else NO.",
                      f"Sources:\n{sources}\n\nAnswer: {result['answer']}")
    return verdict.strip().upper().startswith("YES")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-hit", type=float, default=0.0, help="fail if hit rate is lower")
    args = parser.parse_args()

    settings = Settings()
    rag = Pipeline(settings)
    rag.ingest(ROOT / "data")
    cases = [json.loads(x) for x in (ROOT / "eval/questions.jsonl").read_text().splitlines()]
    use_llm = bool(settings.api_key and settings.llm_model)

    hits, ranks, correct, refused, faithful, latency, cost, failures = [], [], [], [], [], [], 0.0, []
    for case in cases:
        result = rag.ask(case["question"])
        latency.append(result["latency_ms"])
        cost += result["cost_usd"]
        said_no = result["answer"] == REFUSAL
        if case["section"] is None:
            refused.append(said_no)
            if not said_no:
                failures.append((case["question"], result["answer"]))
            continue
        sections = [r["section"] for r in result["retrieved"]]
        hits.append(case["section"] in sections)
        ranks.append(1 / (sections.index(case["section"]) + 1) if case["section"] in sections else 0)
        correct.append(case["expected"].lower() in result["answer"].lower())
        if not correct[-1]:
            failures.append((case["question"], result["answer"]))
        if use_llm and not said_no:
            faithful.append(judge(settings, result))

    report = {
        "mode": "llm" if use_llm else "offline-extractive",
        "questions": len(cases),
        "retrieval_hit_rate": round(statistics.mean(hits), 3),
        "mrr": round(statistics.mean(ranks), 3),
        "answer_accuracy": round(statistics.mean(correct), 3),
        "refusal_accuracy": round(statistics.mean(refused), 3),
        "faithfulness": round(statistics.mean(faithful), 3) if faithful else None,
        "p50_latency_ms": statistics.median(latency),
        "p95_latency_ms": sorted(latency)[int(0.95 * len(latency)) - 1],
        "answer_cost_usd": round(cost, 6),
    }
    print(json.dumps(report, indent=2))
    for question, answer in failures:
        print(f"FAIL: {question} -> {answer}")
    return 0 if report["retrieval_hit_rate"] >= args.min_hit else 1


if __name__ == "__main__":
    sys.exit(main())
