from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.retrievers import BaseRetriever

from app.chains.rag_chain import answer_question
from app.prompts.rag_prompt import get_rag_prompt


def make_retriever(documents: list[Document]) -> MagicMock:
    retriever = MagicMock(spec=BaseRetriever)
    retriever.invoke.return_value = documents
    return retriever


def test_rag_answer_success() -> None:
    retriever = make_retriever(
        [Document(page_content="امکان فسخ در ماده پنجم آمده است.")]
    )
    llm = FakeListChatModel(
        responses=["طبق ماده پنجم قرارداد، امکان فسخ وجود دارد. [1]"]
    )

    result = answer_question("شرایط فسخ چیست؟", retriever, llm)

    assert result["answer"] == "طبق ماده پنجم قرارداد، امکان فسخ وجود دارد. [1]"
    assert result["question"] == "شرایط فسخ چیست؟"


def test_rag_preserves_sources() -> None:
    document = Document(
        page_content="فسخ طبق ماده پنجم امکان‌پذیر است.",
        metadata={"source": "contract.pdf", "page": 0},
    )
    retriever = make_retriever([document])
    llm = FakeListChatModel(responses=["طبق منبع [1]، فسخ ممکن است."])

    result = answer_question("چه زمانی می‌توان فسخ کرد؟", retriever, llm)

    assert result["sources"] == [
        {"source": "contract.pdf", "page": 1, "id": 1}
    ]
    assert document.metadata["page"] == 0


def test_rag_empty_retrieval() -> None:
    retriever = make_retriever([])
    llm = MagicMock(spec=BaseChatModel)

    result = answer_question("یک سؤال", retriever, llm)

    assert result["answer"] == "اطلاعات کافی برای پاسخ به این سؤال در اسناد موجود نیست."
    assert result["sources"] == []
    llm.invoke.assert_not_called()


def test_rag_empty_question() -> None:
    retriever = make_retriever([])
    llm = FakeListChatModel(responses=["پاسخ"])

    with pytest.raises(ValueError):
        answer_question("   ", retriever, llm)

    retriever.invoke.assert_not_called()


def test_rag_prompt_variables() -> None:
    prompt = get_rag_prompt()

    assert set(prompt.input_variables) == {"context", "question"}


def test_rag_empty_document_content() -> None:
    retriever = make_retriever(
        [
            Document(page_content=""),
            Document(page_content=" \n  "),
        ]
    )
    llm = MagicMock(spec=BaseChatModel)

    result = answer_question("یک سؤال", retriever, llm)

    assert result["sources"] == []
    llm.invoke.assert_not_called()


def test_rag_context_contains_sources() -> None:
    captured_messages = []

    class CapturingFakeListChatModel(FakeListChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            captured_messages.extend(messages)
            return super()._generate(
                messages,
                stop=stop,
                run_manager=run_manager,
                **kwargs,
            )

    retriever = make_retriever(
        [
            Document(
                page_content="مفاد قرارداد در ماده پنجم آمده است.",
                metadata={"source": "contract.pdf", "page": 2, "extra": "omit"},
            )
        ]
    )
    llm = CapturingFakeListChatModel(responses=["پاسخ مستند [1]"])

    answer_question("مفاد قرارداد چیست؟", retriever, llm)

    prompt_text = "\n".join(message.content for message in captured_messages)
    assert "[منبع 1]" in prompt_text
    assert "contract.pdf" in prompt_text
    assert "page: 3" in prompt_text
    assert "مفاد قرارداد در ماده پنجم آمده است." in prompt_text
    assert "omit" not in prompt_text
