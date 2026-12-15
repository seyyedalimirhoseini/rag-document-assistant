import pytest
from langchain_core.documents import Document

from app.splitters.text_splitter import split_documents


def test_split_long_document() -> None:
    document = Document(
        page_content=(
            "First paragraph: this text explains how document splitting works. "
            "It should be divided into several manageable chunks.\n\n"
            "Second paragraph: recursive splitting tries paragraph and line "
            "boundaries before falling back to smaller separators.\n\n"
            "Third paragraph: each resulting chunk should stay within the "
            "configured size while retaining its original context."
        )
    )

    chunks = split_documents([document], chunk_size=70, chunk_overlap=10)

    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= 70 for chunk in chunks)


def test_short_document() -> None:
    document = Document(page_content="A short document.")

    chunks = split_documents([document], chunk_size=100, chunk_overlap=10)

    assert len(chunks) == 1
    assert chunks[0].page_content == document.page_content


def test_preserve_metadata() -> None:
    metadata = {"source": "contract.pdf", "page": 2}
    document = Document(
        page_content="A sentence to split. " * 20,
        metadata=metadata,
    )

    chunks = split_documents([document], chunk_size=40, chunk_overlap=5)

    assert len(chunks) > 1
    assert all(chunk.metadata == metadata for chunk in chunks)


def test_empty_documents() -> None:
    assert split_documents([]) == []


@pytest.mark.parametrize("chunk_size", [0, -1])
def test_invalid_chunk_size(chunk_size: int) -> None:
    with pytest.raises(ValueError, match="chunk_size"):
        split_documents([Document(page_content="text")], chunk_size=chunk_size)


@pytest.mark.parametrize("chunk_overlap", [-1, 10])
def test_invalid_chunk_overlap(chunk_overlap: int) -> None:
    with pytest.raises(ValueError, match="chunk_overlap"):
        split_documents(
            [Document(page_content="text")],
            chunk_size=10,
            chunk_overlap=chunk_overlap,
        )
