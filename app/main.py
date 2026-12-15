import argparse
import sys
from pathlib import Path
from uuid import uuid4

from app.chains.rag_chain import answer_question
from app.embeddings.embedding_model import get_embedding_model
from app.providers.llm import get_llm
from app.retrievers.document_retriever import get_retriever
from app.services.indexing_service import index_document
from app.vectorstores.chroma_store import get_vector_store


def run_rag(
    file_path: str | Path,
    question: str,
    debug_retrieval: bool = False,
) -> dict:
    """Index one document and answer one question using the full RAG pipeline."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Document file not found: {path}")

    embedding_model = get_embedding_model()
    vector_store = get_vector_store(
        embedding_model,
        collection_name=f"rag_run_{uuid4().hex}",
    )
    index_document(path, vector_store)
    retriever = get_retriever(vector_store)
    if debug_retrieval:
        documents = retriever.invoke(question)
        for index, document in enumerate(documents, start=1):
            print(f"\n--- Chunk {index} ---")
            print("Metadata:", document.metadata)
            print("Content:", document.page_content[:1000])

    llm = get_llm()
    result = answer_question(question, retriever, llm)
    print("DEBUG Sources:", result.get("sources"))
    return result


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Ask a question about a PDF using retrieval-augmented generation."
    )
    parser.add_argument("file_path", type=Path, help="Path to a PDF or TXT document")
    parser.add_argument("question", help="Question to answer from the document")
    parser.add_argument(
        "--debug-retrieval",
        action="store_true",
        help="Print retrieved chunks before generating the answer",
    )
    args = parser.parse_args()

    result = run_rag(
        args.file_path,
        args.question,
        debug_retrieval=args.debug_retrieval,
    )
    print(f"Question:\n{result['question']}\n")
    print(f"Answer:\n{result['answer']}\n")
    print("Sources:")
    if not result["sources"]:
        print("No sources found.")
    for source in result["sources"]:
        location = str(source.get("source", "unknown"))
        if source.get("page") is not None:
            location += f" - Page {source['page']}"
        print(f"{source['id']}. {location}")


if __name__ == "__main__":
    main()
