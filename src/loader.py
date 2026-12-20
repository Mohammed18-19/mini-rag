
from pathlib import Path
import pymupdf


def build_document(text, source, file_type, **metadata):
    """Build a standardized document record."""

    return {
        "text": text,
        "metadata": {
            "source": source,
            "file_type": file_type,
            **metadata
        }
    }


def load_pdf(file_path):
    """Extract text from PDF pages."""

    path = Path(file_path)
    documents = []

    with pymupdf.open(path) as pdf:
        for page in pdf:
            text = page.get_text("text", sort=True)

            if not text.strip():
                continue

            documents.append(
                build_document(
                    text=text,
                    source=path.name,
                    file_type="pdf",
                    modality="text",
                    page=page.number + 1
                )
            )

    return documents


def load_txt(file_path):
    """Load a plain-text document."""

    path = Path(file_path)
    text = path.read_text(encoding="utf-8")

    return [
        build_document(
            text=text,
            source=path.name,
            file_type="txt",
            modality="text"
        )
    ]


def load_document(file_path):
    """Detect the file type and use the appropriate loader."""

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    extension = path.suffix.lower()

    if extension == ".pdf":
        return load_pdf(path)

    if extension == ".txt":
        return load_txt(path)

    raise ValueError(f"Unsupported file format: {extension}")