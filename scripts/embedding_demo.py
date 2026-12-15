import numpy as np

from app.embeddings.embedding_model import get_embedding_model


def cosine_similarity(vector_a: list[float], vector_b: list[float]) -> float:
    """Calculate cosine similarity between two embedding vectors."""
    a = np.asarray(vector_a, dtype=np.float32)
    b = np.asarray(vector_b, dtype=np.float32)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator == 0:
        raise ValueError("Cosine similarity is undefined for a zero vector")
    return float(np.dot(a, b) / denominator)


def main() -> None:
    embedding_model = get_embedding_model()

    query_vector = embedding_model.embed_query("شرایط فسخ قرارداد")
    document_vectors = embedding_model.embed_documents(
        [
            "شرایط فسخ قرارداد در ماده پنجم مشخص شده است.",
            "امروز هوا بسیار خوب است.",
        ]
    )
    print(f"Query embedding dimensions: {len(query_vector)}")
    print(f"Document embeddings: {len(document_vectors)} × {len(document_vectors[0])}")

    texts = [
        "شرایط فسخ قرارداد چیست؟",
        "در چه شرایطی می‌توان قرارداد را فسخ کرد؟",
        "امروز وضعیت آب و هوا چگونه است؟",
    ]
    vectors = embedding_model.embed_documents(texts)
    related_similarity = cosine_similarity(vectors[0], vectors[1])
    unrelated_similarity = cosine_similarity(vectors[0], vectors[2])

    print(f"Related sentence similarity:   {related_similarity:.4f}")
    print(f"Unrelated sentence similarity: {unrelated_similarity:.4f}")
    print(f"Related pair is more similar:  {related_similarity > unrelated_similarity}")


if __name__ == "__main__":
    main()
