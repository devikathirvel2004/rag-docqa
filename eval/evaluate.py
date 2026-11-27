"""Basic evaluation of the RAG pipeline.

Metrics
  * retrieval hit rate: is the expected source document among the top-k retrieved chunks?
  * answer keyword rate (with --with-llm): does the generated answer contain the expected facts?
  * average latency

Usage:
    python -m eval.evaluate                # retrieval only (fast, no LLM calls)
    python -m eval.evaluate --with-llm     # also generate and check answers
"""
import argparse
import json
import time
from pathlib import Path

from app import config
from app.rag import answer_question
from app.vectorstore import get_vectorstore


def run(questions_file: str, with_llm: bool, k: int) -> dict:
    items = json.loads(Path(questions_file).read_text(encoding="utf-8"))
    vs = get_vectorstore()
    hits = kw_hits = 0
    latencies = []

    for item in items:
        q = item["question"]
        t0 = time.perf_counter()
        docs = vs.similarity_search(q, k=k)
        hit = any(d.metadata.get("source") == item["expected_source"] for d in docs)
        hits += hit
        line = f"[{'HIT ' if hit else 'MISS'}] {q}"

        if with_llm:
            result = answer_question(q, vectorstore=vs, k=k)
            ok = all(kw.lower() in result["answer"].lower() for kw in item["expected_keywords"])
            kw_hits += ok
            line += f"  -> answer {'OK' if ok else 'CHECK'}: {result['answer'][:80]!r}"
        latencies.append((time.perf_counter() - t0) * 1000)
        print(line)

    n = len(items)
    summary = {
        "questions": n,
        "retrieval_hit_rate": round(hits / n, 3),
        "avg_latency_ms": round(sum(latencies) / n),
    }
    if with_llm:
        summary["answer_keyword_rate"] = round(kw_hits / n, 3)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default="eval/questions.json")
    parser.add_argument("--with-llm", action="store_true")
    parser.add_argument("--k", type=int, default=config.TOP_K)
    args = parser.parse_args()
    print("\nSummary:", json.dumps(run(args.questions, args.with_llm, args.k), indent=2))
