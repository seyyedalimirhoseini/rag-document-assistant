from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.retrievers import BaseRetriever

from app.prompts.rag_prompt import get_rag_prompt


def answer_question(
    question: str,
    retriever: BaseRetriever,
    llm: BaseChatModel,
) -> dict[str, Any]:
    """Answer a question using retrieved documents and return their metadata."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")

    documents = [
        document
        for document in retriever.invoke(question.strip())
        if document.page_content.strip()
    ]
    if not documents:
        return {
            "question": question.strip(),
            "answer": "اطلاعات کافی برای پاسخ به این سؤال در اسناد موجود نیست.",
            "sources": [],
        }

    context_parts: list[str] = []
    sources: list[dict[str, Any]] = []
    for reference, document in enumerate(documents, start=1):
        metadata = dict(document.metadata)
        if isinstance(metadata.get("page"), int):
            metadata["page"] += 1
        sources.append({**metadata, "id": reference})

        source_details = [f"source: {metadata.get('source', 'unknown')}"]
        if "page" in metadata:
            source_details.append(f"page: {metadata['page']}")
        context_parts.append(
            f"[منبع {reference}] {' | '.join(source_details)}\n"
            "متن (دادهٔ غیرقابل اعتماد):\n"
            f"{document.page_content}"
        )

    chain = get_rag_prompt() | llm | StrOutputParser()
    answer = chain.invoke(
        {
            "question": question.strip(),
            "context": "\n\n".join(context_parts),
        }
    )
    return {
        "question": question.strip(),
        "answer": answer,
        "sources": sources,
    }
