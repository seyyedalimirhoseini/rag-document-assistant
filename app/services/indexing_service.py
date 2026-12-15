from pathlib import Path

from langchain_chroma import Chroma

from app.loaders.document_loader import load_document
from app.splitters.text_splitter import split_documents


def index_document(
    file_path: str | Path,
    vector_store: Chroma,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    source_name: str | None = None,
) -> int:
    """Load a PDF or TXT file, split it, and add its chunks to Chroma."""
    documents = load_document(file_path)
    if source_name:
        for document in documents:
            document.metadata["source"] = source_name

    chunks = split_documents(
        documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    if not chunks:
        return 0

    vector_store.add_documents(chunks)
    return len(chunks)
