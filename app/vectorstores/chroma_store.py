from pathlib import Path

from langchain_core.embeddings import Embeddings
from langchain_chroma import Chroma


def get_vector_store(
    embedding_model: Embeddings,
    persist_directory: str | Path = "data/chroma",
    collection_name: str = "rag_documents",
) -> Chroma:
    """Create or open a persistent Chroma collection."""
    return Chroma(
        collection_name=collection_name,
        embedding_function=embedding_model,
        persist_directory=str(persist_directory),
    )
