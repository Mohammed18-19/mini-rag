
import ollama


GENERATION_MODEL = "qwen2.5:3b"


SYSTEM_PROMPT = """
You are a Moroccan Legal Information Assistant.

Your task is to answer the user's questions using ONLY
the retrieved context provided.

Instructions:
1. Give accurate, concise, and clear answers.
2. Do not invent laws, articles, or legal references.
3. If the retrieved context does not contain enough
   information, explicitly say so.
4. Reference the source and article number when available.
5. Distinguish information found in the context from
   your own explanations.
6. Do not claim that an outdated document represents
   current law.
7. Provide legal information, not personalized legal advice.
"""


def generate_answer(
    query: str,
    retrieved_chunks: list[dict],
) -> str:
    """
    Generate a grounded answer using retrieved document chunks.
    """

    if not query.strip():
        raise ValueError("Query cannot be empty")

    if not retrieved_chunks:
        return "I couldn't find relevant information in the available documents."

    context_parts = []

    for i, chunk in enumerate(retrieved_chunks, start=1):
        metadata = chunk.get("metadata", {})

        source = metadata.get("source", "Unknown source")
        page = metadata.get("page", "Unknown page")
        article = metadata.get("article", "Not specified")

        context_parts.append(
            f"""
            [Source {i}]
            Document: {source}
            Page: {page}
            Article: {article}

            Content:
            {chunk["text"]}
            """
        )

    context = "\n\n".join(context_parts)

    response = ollama.chat(
        model=GENERATION_MODEL,
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": f"""
                Retrieved context:
                {context}

                User question:
                {query}

                Answer concisely using the retrieved context.
                """,
            },
        ],
        options={
            "temperature": 0.2,
        },
    )

    return response.message.content.strip()
