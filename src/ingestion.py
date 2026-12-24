
from pathlib import Path

from src.loader import load_document
from src.chunker import chunk_text
from src.embeddings import embed_chunks
from src.vector_store import store_chunks


def ingest_document(file_path: str) -> int:
    """
    Load a document, split it into chunks,
    generate embeddings, and store everything in ChromaDB.
    """

    documents = load_document(file_path)

    all_chunks = []
    all_metadatas = []

    for document in documents:
        chunks = chunk_text(document["text"])

        for chunk in chunks:
            all_chunks.append(chunk)
            all_metadatas.append(document["metadata"])

    if not all_chunks:
        print("No text chunks found.")
        return 0

    embeddings = embed_chunks(all_chunks)

    store_chunks(
        chunks=all_chunks,
        embeddings=embeddings,
        metadatas=all_metadatas,
    )

    print(f"Successfully ingested {len(all_chunks)} chunks.")

    return len(all_chunks)
