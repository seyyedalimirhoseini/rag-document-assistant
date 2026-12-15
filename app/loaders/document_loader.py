from pathlib import Path

from langchain_core.documents import Document

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
)


def load_document(file_path: str | Path) -> list[Document]:
    """
    Load a PDF or TXT document.

    Requirements:
    - Support .pdf and .txt files.
    - Raise FileNotFoundError for missing files.
    - Raise ValueError for unsupported extensions.
    - Preserve source metadata.
    - Return LangChain Document objects.
    """
    path =Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Document file not found: {path}")
    extension =path.suffix.lower()
    if extension  == ".pdf":
        return PyPDFLoader(str(path)).load()
    if extension  ==".txt":
        return TextLoader(str(path),encoding="utf-8").load()
    raise ValueError(f"Unsupported document extension: {extension}")