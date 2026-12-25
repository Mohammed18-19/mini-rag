
from src.embeddings import embed_chunks
from src.vector_store import collection
from src.bm25_index import retrieve_bm25


def retrieve_chunks(
    query: str,
    top_k: int = 3,
    candidate_k: int = 20,
    rrf_k: int = 60,
) -> list[dict]:
    """
    Hybrid retrieval:
    Dense Search + BM25 + Reciprocal Rank Fusion.
    """

    if not query.strip():
        return []

    if top_k <= 0 or candidate_k <= 0:
        raise ValueError("top_k and candidate_k must be positive")

    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")

    count = collection.count()

    if count == 0:
        return []

    candidate_k = min(candidate_k, count)

    # 1. Dense Search
    query_embedding = embed_chunks([query])[0]

    dense_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=candidate_k,
        include=["documents", "metadatas", "distances"],
    )

    dense_ranked = []

    for i, chunk_id in enumerate(dense_results["ids"][0]):
        dense_ranked.append({
            "id": chunk_id,
            "text": dense_results["documents"][0][i],
            "metadata": dense_results["metadatas"][0][i],
            "distance": dense_results["distances"][0][i],
        })

    # 2. BM25 Search
    sparse_ranked = retrieve_bm25(
        query=query,
        top_k=candidate_k,
    )

    # 3. Reciprocal Rank Fusion
    fused = {}

    for ranked_list in [dense_ranked, sparse_ranked]:
        for rank, chunk in enumerate(ranked_list, start=1):
            chunk_id = chunk["id"]

            if chunk_id not in fused:
                fused[chunk_id] = {
                    **chunk,
                    "rrf_score": 0.0,
                }

            fused[chunk_id]["rrf_score"] += (
                1.0 / (rrf_k + rank)
            )

            if "distance" in chunk:
                fused[chunk_id]["distance"] = chunk["distance"]

            if "bm25_score" in chunk:
                fused[chunk_id]["bm25_score"] = chunk["bm25_score"]

    # 4. Return highest-ranked chunks
    results = sorted(
        fused.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )

    return results[:top_k]
