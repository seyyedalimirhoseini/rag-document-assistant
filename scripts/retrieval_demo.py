import argparse
import asyncio

from app.embeddings.embedding_model import get_embedding_model
from app.retrievers.document_retriever import get_retriever
from app.vectorstores.chroma_store import get_vector_store


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieve relevant indexed documents.")
    parser.add_argument("question", help="Question to search for in the documents")
    parser.add_argument("--k", type=int, default=3, help="Maximum document count")
    parser.add_argument("--persist-directory", default="data/chroma")
    args = parser.parse_args()
    if args.k <= 0:
        parser.error("--k must be greater than zero")

    vector_store = get_vector_store(
        get_embedding_model(), persist_directory=args.persist_directory
    )
    retriever = get_retriever(vector_store, k=args.k)
    sync_documents = retriever.invoke(args.question)
    async_documents = asyncio.run(retriever.ainvoke(args.question))

    for mode, documents in (("Sync", sync_documents), ("Async", async_documents)):
        print(f"\n{mode} retrieval:")
        if not documents:
            print("No documents found. Index documents in this collection first.")
        for number, document in enumerate(documents, start=1):
            print(f"\nDocument {number}")
            print(f"Text: {document.page_content}")
            print(f"Metadata: {document.metadata}")


if __name__ == "__main__":
    main()
