# Rerank Report — Module 8 Thursday Stretch

## Setup

- Hybrid `k_in`: 50
- Re-ranked `k_out`: 5
- Hybrid alpha: 0.5
- Cross-encoder model: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Hardware: Ubuntu Linux laptop, Python 3.12.3, CPU execution

## Metrics Table

| Pipeline | recall@5 | MRR | per-query latency (ms) |
|---|---:|---:|---:|
| Hybrid baseline | 0.8333 | 0.6683 | 16.94 |
| Pure hybrid + cross-encoder rerank | 0.7833 | 0.6228 | 304.71 |
| Protected hybrid + rerank experiment | 0.8333 | 0.6683 | 336.25 |

For the protected rerank experiment, average stage latency was: hybrid retrieval 17.31 ms, document-text resolution 100.57 ms, cross-encoder scoring 218.38 ms, total 336.25 ms/query. The protected version keeps the top hybrid results and only lets the cross-encoder fill remaining slots; it was measured as an analysis variant, not as the main implementation.

## When Does Re-Ranking Pay Off?

On this 60-query set, pure cross-encoder re-ranking did not pay off. It reduced recall@5 from 0.8333 to 0.7833 and MRR from 0.6683 to 0.6228 while adding about 288 ms/query over the hybrid baseline.

The reranker did help some paraphrastic queries. For example, on “Should organizations penalize developers for the amount of defect reports filed against code they worked on?”, the hybrid baseline missed the gold document, while the reranker surfaced `programmers:154733` into the final top 5. It also helped “i have lost my images by deleting them but now i want them back” by surfacing `android:36521`.

However, it also hurt cases where the hybrid baseline already had the gold document at rank 5. For example, on the `.htaccess` redirect query, the baseline included `webmasters:20302`, but the reranked output pushed it out. This means the cross-encoder was not consistently better than the hybrid first-stage ranker on this corpus.

## Latency Overhead

The pure rerank pipeline increased latency from 16.68 ms/query to 304.71 ms/query. The protected rerank variant matched baseline quality, but increased latency from 16.94 ms/query to 336.25 ms/query, an overhead of 319.32 ms/query. Most of the added cost came from scoring 50 query-document pairs with the cross-encoder, plus resolving document text from Weaviate.

## At What Corpus Size or Query Volume Does It Stop Being Worth It?

For this corpus and hardware, re-ranking stops being worth it immediately: it did not improve recall@5 or MRR enough to justify the extra latency. At 1 QPS, the protected pipeline spends about 336 ms of compute per second just on retrieval. At 3 QPS, it would consume roughly one full CPU-second per second, making the cross-encoder the bottleneck. I would only deploy this approach for low-volume, high-value queries where a measurable quality lift appears. For higher traffic or larger corpora, I would use caching, reduce `k_in`, batch scoring, or move to a learned/lightweight re-ranker.
