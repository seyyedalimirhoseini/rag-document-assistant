from pathlib import Path
from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings


@lru_cache(maxsize=1)
def get_embedding_model() -> Embeddings:
    """Create a Persian and English embedding model that runs locally on CPU."""
    cache_folder = Path(__file__).resolve().parents[2] / ".cache" / "huggingface"
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        cache_folder=str(cache_folder),
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
