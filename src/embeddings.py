
import ollama

EMBEDDING_MODEL = "bge-m3"
BATCH_SIZE = 8


def embed_chunks(chunks: list[str]) -> list[list[float]]:
    """
    Generate embeddings using BGE-M3 in smaller batches.
    """

    if not chunks:
        return []

    all_embeddings = []

    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]

        response = ollama.embed(
            model=EMBEDDING_MODEL,
            input=batch,
        )

        all_embeddings.extend(response.embeddings)

        print(
            f"Embedded {min(i + len(batch), len(chunks))}"
            f"/{len(chunks)} chunks."
        )

    return all_embeddings
