from functools import lru_cache

from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient, models

from src.retrieval.indexer import (
    COLLECTION_NAME,
    DENSE_MODEL_NAME,
    SPARSE_MODEL_NAME,
)

RERANKER_MODEL_NAME = "Xenova/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def _get_models() -> tuple[TextEmbedding, SparseTextEmbedding, TextCrossEncoder]:
    return (
        TextEmbedding(model_name=DENSE_MODEL_NAME),
        SparseTextEmbedding(model_name=SPARSE_MODEL_NAME),
        TextCrossEncoder(model_name=RERANKER_MODEL_NAME),
    )


def _build_filter(
    only_active: bool = True,
    category: str | None = None,
) -> models.Filter | None:
    conditions: list[models.Condition] = []
    if only_active:
        conditions.append(
            models.FieldCondition(
                key="is_active",
                match=models.MatchValue(value=True),
            )
        )
    if category:
        conditions.append(
            models.FieldCondition(
                key="category",
                match=models.MatchValue(value=category),
            )
        )
    return models.Filter(must=conditions) if conditions else None


def hybrid_search_sops(
    client: QdrantClient,
    query: str,
    top_k: int = 4,
    prefetch_limit: int = 12,
    only_active: bool = True,
    category: str | None = None,
) -> list[dict]:
    """Retrieve and re-rank SOP chunks with strict pre-retrieval version filtering."""
    dense_model, sparse_model, reranker = _get_models()

    dense_query = next(dense_model.embed([query])).tolist()
    sparse_raw = next(sparse_model.embed([query]))
    sparse_query = models.SparseVector(
        indices=sparse_raw.indices.tolist(),
        values=sparse_raw.values.tolist(),
    )

    q_filter = _build_filter(only_active=only_active, category=category)

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            models.Prefetch(
                query=dense_query,
                using="dense",
                filter=q_filter,
                limit=prefetch_limit,
            ),
            models.Prefetch(
                query=sparse_query,
                using="sparse",
                filter=q_filter,
                limit=prefetch_limit,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=prefetch_limit,
        with_payload=True,
    )

    candidates = [pt.payload for pt in response.points if pt.payload]
    if not candidates:
        return []

    docs_to_rank = [f"{c['section_path']}\n{c['raw_text']}" for c in candidates]
    scores = list(reranker.rerank(query, docs_to_rank))

    ranked = []
    for payload, score in zip(candidates, scores):
        ranked.append({**payload, "rerank_score": round(float(score), 4)})

    ranked.sort(key=lambda x: x["rerank_score"], reverse=True)
    return ranked[:top_k]