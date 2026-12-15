from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings

from app.services.indexing_service import index_document
from app.vectorstores.chroma_store import get_vector_store


def test_create_vector_store(tmp_path) -> None:
    vector_store = get_vector_store(
        embedding_model=FakeEmbeddings(size=384),
        persist_directory=tmp_path / "chroma",
    )

    assert isinstance(vector_store, Chroma)


def test_index_txt_document(tmp_path) -> None:
    path = tmp_path / "document.txt"
    path.write_text("0123456789" * 3, encoding="utf-8")
    vector_store = get_vector_store(
        embedding_model=FakeEmbeddings(size=384),
        persist_directory=tmp_path / "chroma",
    )

    indexed_count = index_document(
        path,
        vector_store,
        chunk_size=10,
        chunk_overlap=0,
    )

    assert indexed_count == 3
    assert vector_store._collection.count() == 3


def test_preserve_metadata(tmp_path) -> None:
    path = tmp_path / "source.txt"
    path.write_text("A short source document.", encoding="utf-8")
    vector_store = get_vector_store(
        embedding_model=FakeEmbeddings(size=384),
        persist_directory=tmp_path / "chroma",
    )

    assert index_document(path, vector_store) == 1
    result = vector_store.similarity_search("source", k=1)[0]

    assert result.metadata["source"] == str(path)


def test_persistence(tmp_path) -> None:
    persist_directory = tmp_path / "chroma"
    embedding_model = FakeEmbeddings(size=384)
    first_store = get_vector_store(embedding_model, persist_directory)
    original = Document(
        page_content="A document that should persist.",
        metadata={"source": "persistent.txt"},
    )
    first_store.add_documents([original], ids=["persisted-document"])

    reopened_store = get_vector_store(embedding_model, persist_directory)
    results = reopened_store.get_by_ids(["persisted-document"])

    assert len(results) == 1
    assert results[0].page_content == original.page_content
    assert results[0].metadata == original.metadata


def test_similarity_search(tmp_path) -> None:
    vector_store = get_vector_store(
        embedding_model=FakeEmbeddings(size=384),
        persist_directory=tmp_path / "chroma",
    )
    vector_store.add_documents(
        [
            Document(page_content="فسخ قرارداد در ماده پنجم."),
            Document(page_content="شرایط پایان قرارداد."),
            Document(page_content="هوا امروز آفتابی است."),
        ]
    )

    results = vector_store.similarity_search("شرایط فسخ قرارداد", k=2)

    assert len(results) == 2
    assert all(isinstance(document, Document) for document in results)


def test_empty_document(tmp_path) -> None:
    path = tmp_path / "empty.txt"
    path.write_text("", encoding="utf-8")
    vector_store = get_vector_store(
        embedding_model=FakeEmbeddings(size=384),
        persist_directory=tmp_path / "chroma",
    )

    assert index_document(path, vector_store) == 0
    assert vector_store._collection.count() == 0
