import logging
from pathlib import Path
from uuid import UUID, uuid4

import chromadb
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from app.chains.rag_chain import answer_question
from app.embeddings.embedding_model import get_embedding_model
from app.providers.llm import get_llm
from app.retrievers.document_retriever import get_retriever
from app.services.indexing_service import index_document
from app.vectorstores.chroma_store import get_vector_store


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS_DIRECTORY = PROJECT_ROOT / "data" / "documents"
CHROMA_DIRECTORY = PROJECT_ROOT / "data" / "chroma"

app = FastAPI(title="RAG Document Assistant", version="1.0.0")
logger = logging.getLogger(__name__)


class AskRequest(BaseModel):
    document_id: str
    question: str


def _delete_collection(document_id: str) -> None:
    if not CHROMA_DIRECTORY.exists():
        return
    try:
        client = chromadb.PersistentClient(path=str(CHROMA_DIRECTORY))
        client.delete_collection(name=document_id)
    except Exception:
        # Cleanup should not mask the original upload/indexing error.
        pass


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/upload")
def upload_document(file: UploadFile = File(...)) -> dict[str, object]:
    filename = file.filename or "uploaded_document"
    extension = Path(filename).suffix.lower()
    if extension not in {".pdf", ".txt"}:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Upload a PDF or TXT file.",
        )

    document_id = uuid4().hex
    stored_path = DOCUMENTS_DIRECTORY / f"{document_id}{extension}"
    try:
        content = file.file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        DOCUMENTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
        stored_path.write_bytes(content)

        vector_store = get_vector_store(
            get_embedding_model(),
            persist_directory=CHROMA_DIRECTORY,
            collection_name=document_id,
        )
        chunks_count = index_document(
            stored_path,
            vector_store,
            source_name=filename,
        )
        if chunks_count == 0:
            _delete_collection(document_id)
            stored_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=400,
                detail="The file contains no extractable text.",
            )

        return {
            "document_id": document_id,
            "filename": filename,
            "chunks_count": chunks_count,
            "message": "Document indexed successfully",
        }
    except HTTPException:
        stored_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        logger.exception("Failed to upload and index %r", filename)
        stored_path.unlink(missing_ok=True)
        _delete_collection(document_id)
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while indexing the document.",
        ) from exc


@app.post("/ask")
def ask(request: AskRequest) -> dict[str, object]:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    try:
        document_id = UUID(request.document_id).hex
    except (ValueError, AttributeError):
        raise HTTPException(status_code=404, detail="Document not found.") from None

    if not CHROMA_DIRECTORY.exists():
        raise HTTPException(status_code=404, detail="Document not found.")

    try:
        client = chromadb.PersistentClient(path=str(CHROMA_DIRECTORY))
        try:
            client.get_collection(name=document_id)
        except chromadb.errors.NotFoundError:
            raise HTTPException(
                status_code=404,
                detail="Document not found.",
            ) from None

        vector_store = get_vector_store(
            get_embedding_model(),
            persist_directory=CHROMA_DIRECTORY,
            collection_name=document_id,
        )
        retriever = get_retriever(vector_store)
        return answer_question(question, retriever, get_llm())
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed to answer question for document %s", document_id)
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while answering the question.",
        ) from exc
