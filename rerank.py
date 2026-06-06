"""Module 8 — Thursday Stretch (Honors Track): Cross-Encoder Re-Ranking.

Add a cross-encoder re-ranking stage to the lab's hybrid retriever and
evaluate the cost/benefit. Cross-encoders score (query, passage) pairs
jointly rather than independently — they produce a more discriminative
ranking, but at a real latency cost.

Use cross-encoder/ms-marco-MiniLM-L-6-v2 from sentence-transformers.
"""

from __future__ import annotations

import weaviate

from retrieval_helpers import CLASS_NAME, hybrid_search

CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Cache the model so we do not reload it on every function call.
_CROSS_ENCODER = None


def _get_cross_encoder():
    """Load the cross-encoder once, then reuse it for future calls."""
    global _CROSS_ENCODER

    if _CROSS_ENCODER is None:
        from sentence_transformers import CrossEncoder

        _CROSS_ENCODER = CrossEncoder(CROSS_ENCODER_MODEL)

    return _CROSS_ENCODER


def cross_encoder_rerank(query: str, candidates: list[dict], k_out: int = 5) -> list[str]:
    """Re-rank candidate documents using a cross-encoder.

    Args:
        query: The user/search query.
        candidates: A list of dictionaries. Each candidate must contain:
            - "doc_id": document identifier
            - "text": document text to score against the query
        k_out: Number of top document IDs to return.

    Returns:
        A list of doc_id strings ordered from most relevant to least relevant.
    """
    if not candidates or k_out <= 0:
        return []

    ce = _get_cross_encoder()

    # Build (query, passage) pairs for the cross-encoder.
    pairs = [(query, candidate["text"]) for candidate in candidates]

    # Higher score means the candidate is more relevant to the query.
    scores = ce.predict(pairs)

    # Sort candidate indexes by score, descending.
    ranked_indexes = sorted(
        range(len(candidates)),
        key=lambda i: float(scores[i]),
        reverse=True,
    )

    # Return only the top-k document IDs.
    top_indexes = ranked_indexes[:k_out]
    return [candidates[i]["doc_id"] for i in top_indexes]


def _fetch_candidate_by_doc_id(client: weaviate.Client, doc_id: str) -> dict | None:
    """Fetch one document from Weaviate and return the fields needed by the reranker."""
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
        return None

    item = items[0]
    text = item.get("text")

    if not text:
        return None

    return {
        "doc_id": item.get("doc_id", doc_id),
        "text": text,
    }


def rerank_search(
    client: weaviate.Client,
    query: str,
    embedder,
    k_in: int = 50,
    k_out: int = 5,
) -> list[str]:
    """Two-stage retriever: hybrid retrieve k_in, cross-encoder re-rank to k_out.

    Stage 1: hybrid_search(client, query, k_in, embedder, alpha=0.5) -> list[doc_id]
    Stage 2: resolve each doc_id back to {"doc_id": ..., "text": ...} via Weaviate
    Stage 3: cross_encoder_rerank(query, candidates, k_out)

    Return the ordered list of doc_id strings, length <= k_out.
    """
    if k_in <= 0 or k_out <= 0:
        return []

    # Stage 1: retrieve candidate document IDs with the hybrid retriever.
    candidate_doc_ids = hybrid_search(
        client=client,
        query=query,
        k=k_in,
        embedder=embedder,
        alpha=0.5,
    )

    if not candidate_doc_ids:
        return []

    # Stage 2: fetch the text for each document ID so the cross-encoder can score it.
    candidates: list[dict] = []
    seen_doc_ids: set[str] = set()

    for doc_id in candidate_doc_ids:
        # Avoid duplicate candidates if the retriever ever returns repeated IDs.
        if doc_id in seen_doc_ids:
            continue

        seen_doc_ids.add(doc_id)

        candidate = _fetch_candidate_by_doc_id(client, doc_id)

        if candidate is not None:
            candidates.append(candidate)

    if not candidates:
        return []

    # Stage 3: re-rank the retrieved candidates and return the top document IDs.
    return cross_encoder_rerank(
        query=query,
        candidates=candidates,
        k_out=k_out,
    )