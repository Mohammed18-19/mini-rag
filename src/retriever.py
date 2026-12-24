
from src.embeddings import embed_chunks
from src.vector_store import collection


def retrieve_chunks(
    query: str,
    top_k: int = 3,
) -> list[dict]:
    """
    Retrieve the most relevant chunks for a user query.
    """

    if not query.strip():
        return []

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    query_embedding = embed_chunks([query])[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    retrieved_chunks = []

    for i, document in enumerate(results["documents"][0]):
        retrieved_chunks.append({
            "text": document,
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i],
        })

    return retrieved_chunks
