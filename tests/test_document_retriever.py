import asyncio

import pytest
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings
from langchain_core.retrievers import BaseRetriever

from app.retrievers.document_retriever import get_retriever
from app.vectorstores.chroma_store import get_vector_store


def make_vector_store(tmp_path, documents: list[Document]) -> Chroma:
    vector_store = get_vector_store(
        embedding_model=FakeEmbeddings(size=384),
        persist_directory=tmp_path / "chroma",
    )
    if documents:
        vector_store.add_documents(documents)
    return vector_store


def test_retriever_creation(tmp_path) -> None:
    vector_store = make_vector_store(tmp_path, [])

    retriever = get_retriever(vector_store)

    assert isinstance(retriever, BaseRetriever)


def test_retriever_returns_documents(tmp_path) -> None:
    vector_store = make_vector_store(
        tmp_path,
        [Document(page_content="Contract termination terms.")],
    )
    retriever = get_retriever(vector_store)

    documents = retriever.invoke("contract terms")

    assert len(documents) == 1
    assert isinstance(documents[0], Document)


def test_retriever_respects_k(tmp_path) -> None:
    vector_store = make_vector_store(
        tmp_path,
        [Document(page_content=f"Document {number}") for number in range(4)],
    )
    retriever = get_retriever(vector_store, k=2)

    documents = retriever.invoke("document")

    assert len(documents) == 2


@pytest.mark.parametrize("k", [0, -1])
def test_invalid_k(tmp_path, k: int) -> None:
    vector_store = make_vector_store(tmp_path, [])

    with pytest.raises(ValueError, match="k"):
        get_retriever(vector_store, k=k)


def test_async_retrieval(tmp_path) -> None:
    vector_store = make_vector_store(
        tmp_path,
        [Document(page_content="A document available for async retrieval.")],
    )
    retriever = get_retriever(vector_store)

    documents = asyncio.run(retriever.ainvoke("async retrieval"))

    assert len(documents) == 1
    assert isinstance(documents[0], Document)
