from pathlib import Path

import pytest
from langchain_core.documents import Document
from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
)

from app.loaders.document_loader import load_document


def test_load_txt_success(tmp_path: Path) -> None:
    path = tmp_path / "document.txt"
    content = "سلام دنیا!\nاین یک سند فارسی برای آزمایش است."
    path.write_text(content, encoding="utf-8")

    documents = load_document(path)

    assert len(documents) == 1
    assert isinstance(documents[0], Document)
    assert documents[0].page_content == content
    assert documents[0].metadata["source"] == str(path)


def test_load_pdf_success(tmp_path: Path) -> None:
    path = tmp_path / "document.pdf"
    texts = ["Hello from page one.", "Hello from page two."]
    writer = PdfWriter()
    for text in texts:
        page = writer.add_blank_page(width=612, height=792)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("ascii"))
        page[NameObject("/Contents")] = stream
    with path.open("wb") as pdf_file:
        writer.write(pdf_file)

    documents = load_document(str(path))

    assert len(documents) == 2
    for index, document in enumerate(documents):
        assert isinstance(document, Document)
        assert document.page_content.strip() == texts[index]
        assert document.metadata["source"] == str(path)
        assert document.metadata["page"] == index


def test_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_document(tmp_path / "missing.txt")


def test_unsupported_extension(tmp_path: Path) -> None:
    path = tmp_path / "document.csv"
    path.write_text("name,value\nexample,1", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported document extension"):
        load_document(path)


def test_uppercase_extension(tmp_path: Path) -> None:
    path = tmp_path / "document.TXT"
    content = "این فایل پسوند بزرگ دارد."
    path.write_text(content, encoding="utf-8")

    documents = load_document(path)

    assert len(documents) == 1
    assert isinstance(documents[0], Document)
    assert documents[0].page_content == content
    assert documents[0].metadata["source"] == str(path)
