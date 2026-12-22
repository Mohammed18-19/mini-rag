import ollama


def generate_embeddings(chunks, model="bge-m3"):
    """
    Generate embeddings for document chunks using Ollama.
    """

    embedded_chunks = []

    for chunk in chunks:
        text = chunk["text"]

        response = ollama.embed(
            model=model,
            input=text
        )

        embedding = response["embeddings"][0]

        embedded_chunks.append({
            "text": text,
            "metadata": chunk["metadata"].copy(),
            "embedding": embedding
        })

    return embedded_chunks
