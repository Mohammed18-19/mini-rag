
from pathlib import Path

import chromadb


PROJECT_ROOT = Path(__file__).resolve().parent.parent
VECTORSTORE_PATH = PROJECT_ROOT / "vectorstore"
COLLECTION_NAME = "morocco_legal_docs"


client = chromadb.PersistentClient(
    path=str(VECTORSTORE_PATH)
)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},
)


def store_chunks(
    chunks: list[str],
    embeddings: list[list[float]],
    metadatas: list[dict] | None = None,
) -> None:
    """
    Store text chunks, embeddings, and metadata in ChromaDB.
    """

    if len(chunks) != len(embeddings):
        raise ValueError("Chunks and embeddings must have the same length")

    if not chunks:
        return

    if metadatas is None:
        metadatas = [
            {"chunk_index": i}
            for i in range(len(chunks))
        ]

    if len(chunks) != len(metadatas):
        raise ValueError("Chunks and metadata must have the same length")

    ids = [f"chunk-{i}" for i in range(len(chunks))]

    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    print(f"Stored {len(chunks)} chunks in ChromaDB.")


def get_collection_count() -> int:
    return collection.count()
