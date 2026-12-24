
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_text(
    text: str,
    chunk_size: int = 2000,
    chunk_overlap: int = 200,
) -> list[str]:
    """
    Split legal text while preserving article boundaries.
    """

    if not text or not text.strip():
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Invalid chunk_overlap")

    # Detect article headings.
    pattern = r"(?m)^\s*Article\s+(?:One|\d+)\b"

    parts = re.split(pattern, text, flags=re.IGNORECASE)
    headings = re.findall(pattern, text, flags=re.IGNORECASE)

    articles = []

    for i, heading in enumerate(headings):
        article = heading.strip() + "\n" + parts[i + 1].strip()
        articles.append(article)

    # If no articles are detected, use ordinary recursive chunking.
    if not articles:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        return splitter.split_text(text)

    # Preserve complete articles whenever possible.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []

    for article in articles:
        if len(article) <= chunk_size:
            chunks.append(article)
        else:
            chunks.extend(splitter.split_text(article))

    return chunks
