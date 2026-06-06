"""Measure hybrid baseline vs protected cross-encoder rerank retrieval.

Usage:
    python measure_rerank.py

Outputs:
    - rerank_metrics.json
    - rerank_per_query_results.jsonl
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import weaviate
from sentence_transformers import SentenceTransformer

from rerank import cross_encoder_rerank
from retrieval_helpers import CLASS_NAME, hybrid_search

WEAVIATE_URL = "http://localhost:8080"
EVAL_PATH = Path("data/retrieval_eval.jsonl")

K_IN = 50
K_OUT = 5
ALPHA = 0.5

# Protect the strongest hybrid results, then let rerank fill the remaining slot.
# With K_OUT=5 and PROTECTED_HYBRID_TOP_N=4:
# final result = hybrid top 4 + best non-duplicate cross-encoder result.
PROTECTED_HYBRID_TOP_N = 4


def load_eval_rows(path: Path) -> list[dict]:
    """Load the labeled retrieval evaluation set."""
    with path.open() as f:
        return [json.loads(line) for line in f]


def reciprocal_rank(results: list[str], gold_doc_id: str) -> float:
    """Return 1/rank if the gold doc appears in results; otherwise 0."""
    try:
        return 1.0 / (results.index(gold_doc_id) + 1)
    except ValueError:
        return 0.0


def recall_hit(results: list[str], gold_doc_id: str) -> int:
    """Return 1 if the gold doc appears in the returned top-k list; otherwise 0."""
    return int(gold_doc_id in results)


def merge_hybrid_and_rerank(
    hybrid_ids: list[str],
    reranked_ids: list[str],
    k_out: int = K_OUT,
    protected_hybrid_top_n: int = PROTECTED_HYBRID_TOP_N,
) -> list[str]:
    """Conservatively merge hybrid and cross-encoder results.

    Why:
        The hybrid baseline is already strong. Pure cross-encoder reranking can
        accidentally push good hybrid top-5 results out of the final top-5.

    Strategy:
        1. Keep the top-N hybrid results.
        2. Fill the remaining slots with the best cross-encoder results.
        3. If still short, fill from hybrid results as fallback.
    """
    if k_out <= 0:
        return []

    results: list[str] = []
    protected_n = min(protected_hybrid_top_n, k_out)

    # 1. Protect strongest hybrid results.
    for doc_id in hybrid_ids[:protected_n]:
        if doc_id not in results:
            results.append(doc_id)

    # 2. Fill remaining slots with cross-encoder ranking.
    for doc_id in reranked_ids:
        if len(results) >= k_out:
            break
        if doc_id not in results:
            results.append(doc_id)

    # 3. Fallback: fill from hybrid results if needed.
    for doc_id in hybrid_ids:
        if len(results) >= k_out:
            break
        if doc_id not in results:
            results.append(doc_id)

    return results[:k_out]


def fetch_candidates(client: weaviate.Client, doc_ids: list[str]) -> list[dict]:
    """Resolve doc IDs to the {doc_id, text} shape required by cross_encoder_rerank."""
    candidates: list[dict] = []
    seen: set[str] = set()

    for doc_id in doc_ids:
        if doc_id in seen:
            continue

        seen.add(doc_id)

        where_filter = {
            "path": ["doc_id"],
            "operator": "Equal",
            "valueText": doc_id,
        }

        res = (
            client.query.get(CLASS_NAME, ["doc_id", "text"])
            .with_where(where_filter)
            .with_limit(1)
            .do()
        )

        items = res.get("data", {}).get("Get", {}).get(CLASS_NAME, []) or []

        if not items:
            continue

        item = items[0]
        text = item.get("text")

        if text:
            candidates.append(
                {
                    "doc_id": item.get("doc_id", doc_id),
                    "text": text,
                }
            )

    return candidates


def timed_hybrid(
    client: weaviate.Client,
    query: str,
    embedder,
    k: int,
) -> tuple[list[str], float]:
    """Run hybrid_search and return (results, elapsed_ms)."""
    start = time.perf_counter()
    results = hybrid_search(client, query, k=k, embedder=embedder, alpha=ALPHA)
    elapsed_ms = (time.perf_counter() - start) * 1000
    return results, elapsed_ms


def timed_resolve(
    client: weaviate.Client,
    doc_ids: list[str],
) -> tuple[list[dict], float]:
    """Resolve document IDs to text candidates and return (candidates, elapsed_ms)."""
    start = time.perf_counter()
    candidates = fetch_candidates(client, doc_ids)
    elapsed_ms = (time.perf_counter() - start) * 1000
    return candidates, elapsed_ms


def timed_rerank(
    query: str,
    candidates: list[dict],
) -> tuple[list[str], float]:
    """Run cross_encoder_rerank and return the full candidate ranking.

    Important:
        We ask for len(candidates), not K_OUT, because the merge step needs a
        full reranked list so it can fill slots after protecting hybrid results.
    """
    start = time.perf_counter()
    results = cross_encoder_rerank(query, candidates, k_out=len(candidates))
    elapsed_ms = (time.perf_counter() - start) * 1000
    return results, elapsed_ms


def average(values: list[float]) -> float:
    """Safe mean helper."""
    return statistics.mean(values) if values else 0.0


def summarize(rows: list[dict]) -> dict:
    """Aggregate metrics and average latencies across all queries."""
    baseline_recall = average([row["baseline_hit"] for row in rows])
    rerank_recall = average([row["rerank_hit"] for row in rows])

    baseline_mrr = average([row["baseline_rr"] for row in rows])
    rerank_mrr = average([row["rerank_rr"] for row in rows])

    baseline_latency = average([row["baseline_hybrid_ms"] for row in rows])
    rerank_total_latency = average([row["rerank_total_ms"] for row in rows])

    return {
        "num_queries": len(rows),
        "settings": {
            "k_in": K_IN,
            "k_out": K_OUT,
            "alpha": ALPHA,
            "protected_hybrid_top_n": PROTECTED_HYBRID_TOP_N,
        },
        "hybrid_baseline": {
            "recall@5": baseline_recall,
            "mrr": baseline_mrr,
            "avg_latency_ms": baseline_latency,
        },
        "hybrid_plus_protected_rerank": {
            "recall@5": rerank_recall,
            "mrr": rerank_mrr,
            "avg_stage1_hybrid_ms": average([row["rerank_hybrid_ms"] for row in rows]),
            "avg_resolve_ms": average([row["resolve_ms"] for row in rows]),
            "avg_stage2_cross_encoder_ms": average([row["cross_encoder_ms"] for row in rows]),
            "avg_total_latency_ms": rerank_total_latency,
        },
        "delta": {
            "recall@5": rerank_recall - baseline_recall,
            "mrr": rerank_mrr - baseline_mrr,
            "latency_ms": rerank_total_latency - baseline_latency,
        },
    }


def main() -> None:
    if not EVAL_PATH.exists():
        raise SystemExit(f"Missing eval file: {EVAL_PATH}")

    client = weaviate.Client(WEAVIATE_URL)
    if not client.is_ready():
        raise SystemExit(f"Weaviate not ready at {WEAVIATE_URL}")

    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    eval_rows = load_eval_rows(EVAL_PATH)

    # Warm up the embedder and cross-encoder so first-query startup time is not counted.
    warmup_query = eval_rows[0]["query"]
    warmup_ids, _ = timed_hybrid(client, warmup_query, embedder, k=K_IN)
    warmup_candidates, _ = timed_resolve(client, warmup_ids[:5])

    if warmup_candidates:
        cross_encoder_rerank(
            warmup_query,
            warmup_candidates,
            k_out=min(K_OUT, len(warmup_candidates)),
        )

    per_query_rows: list[dict] = []

    for i, row in enumerate(eval_rows, start=1):
        query = row["query"]
        gold_doc_id = row["gold_doc_id"]

        # Baseline: lab-style hybrid search returning top 5 directly.
        baseline_results, baseline_ms = timed_hybrid(
            client=client,
            query=query,
            embedder=embedder,
            k=K_OUT,
        )

        # Rerank pipeline:
        # 1. retrieve K_IN candidates with hybrid search
        # 2. fetch their text
        # 3. rank all candidates with cross-encoder
        # 4. protect hybrid top-N and fill remaining slots from rerank
        candidate_ids, rerank_hybrid_ms = timed_hybrid(
            client=client,
            query=query,
            embedder=embedder,
            k=K_IN,
        )

        candidates, resolve_ms = timed_resolve(client, candidate_ids)

        raw_rerank_results, cross_encoder_ms = timed_rerank(
            query=query,
            candidates=candidates,
        )

        final_rerank_results = merge_hybrid_and_rerank(
            hybrid_ids=candidate_ids[:K_OUT],
            reranked_ids=raw_rerank_results,
            k_out=K_OUT,
            protected_hybrid_top_n=PROTECTED_HYBRID_TOP_N,
        )

        total_ms = rerank_hybrid_ms + resolve_ms + cross_encoder_ms

        per_query_rows.append(
            {
                "i": i,
                "query": query,
                "query_type": row.get("query_type"),
                "gold_doc_id": gold_doc_id,
                "baseline_results": baseline_results,
                "raw_rerank_results": raw_rerank_results[:K_OUT],
                "rerank_results": final_rerank_results,
                "baseline_hit": recall_hit(baseline_results, gold_doc_id),
                "rerank_hit": recall_hit(final_rerank_results, gold_doc_id),
                "baseline_rr": reciprocal_rank(baseline_results, gold_doc_id),
                "rerank_rr": reciprocal_rank(final_rerank_results, gold_doc_id),
                "baseline_hybrid_ms": baseline_ms,
                "rerank_hybrid_ms": rerank_hybrid_ms,
                "resolve_ms": resolve_ms,
                "cross_encoder_ms": cross_encoder_ms,
                "rerank_total_ms": total_ms,
            }
        )

        current = per_query_rows[-1]

        print(
            f"[{i:02d}/{len(eval_rows)}] "
            f"baseline_hit={current['baseline_hit']} "
            f"rerank_hit={current['rerank_hit']} "
            f"total_ms={total_ms:.1f}"
        )

    summary = summarize(per_query_rows)

    with open("rerank_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    with open("rerank_per_query_results.jsonl", "w") as f:
        for row in per_query_rows:
            f.write(json.dumps(row) + "\n")

    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2))
    print("\nWrote rerank_metrics.json and rerank_per_query_results.jsonl")


if __name__ == "__main__":
    main()