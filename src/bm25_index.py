
import re

from rank_bm25 import BM25Okapi

from src.vector_store import collection


_bm25 = None
_cached_ids = None
_cached_documents = None


def tokenize(text: str) -> list[str]:
    """Normalize text and split it into searchable terms."""
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def get_bm25_index():
    """
    Build or reuse a BM25 index from existing ChromaDB documents.
    Rebuild when document IDs or contents change.
    """
    global _bm25, _cached_ids, _cached_documents

    data = collection.get(
        include=["documents", "metadatas"]
    )

    ids = data["ids"]
    documents = data["documents"] or []
    metadatas = data["metadatas"] or []

    if not documents:
        return None, [], [], []

    if ids != _cached_ids or documents != _cached_documents:
        tokenized_documents = [
            tokenize(doc or "") for doc in documents
        ]

        valid = [
            (doc_id, doc, metadata, tokens)
            for doc_id, doc, metadata, tokens
            in zip(ids, documents, metadatas, tokenized_documents)
            if tokens
        ]

        if not valid:
            return None, [], [], []

        _cached_ids = [item[0] for item in valid]
        _cached_documents = [item[1] for item in valid]

        _bm25 = BM25Okapi([
            item[3] for item in valid
        ])

        return (
            _bm25,
            _cached_ids,
            _cached_documents,
            [item[2] for item in valid],
        )

    return (
        _bm25,
        _cached_ids,
        _cached_documents,
        metadatas,
    )


def retrieve_bm25(query: str, top_k: int = 20) -> list[dict]:
    if not query.strip() or top_k <= 0:
        return []

    bm25, ids, documents, metadatas = get_bm25_index()

    if bm25 is None:
        return []

    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    scores = bm25.get_scores(query_tokens)

    # Avoid returning documents with no matching query terms.
    query_terms = set(query_tokens)
    candidates = [
        i for i, doc in enumerate(documents)
        if query_terms.intersection(tokenize(doc))
    ]

    ranked = sorted(
        candidates,
        key=lambda i: scores[i],
        reverse=True,
    )[:top_k]

    return [
        {
            "id": ids[i],
            "text": documents[i],
            "metadata": metadatas[i],
            "bm25_score": float(scores[i]),
        }
        for i in ranked
    ]
