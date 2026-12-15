from langchain_core.retrievers import BaseRetriever
from langchain_chroma import Chroma


def get_retriever(
    vector_store: Chroma,
    k: int = 3,
) -> BaseRetriever:
    """Create a similarity-search retriever returning at most k documents."""
    if k <= 0:
        raise ValueError("k must be greater than zero")

    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )
