"""RAG chain: retrieve relevant chunks -> build prompt -> generate a grounded answer."""
import logging
import time

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app import config
from app.providers import get_llm
from app.vectorstore import get_vectorstore

logger = logging.getLogger(__name__)

NO_ANSWER = "I don't know based on the provided documents."

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a careful assistant that answers questions using ONLY the context "
            "below. If the answer is not in the context, reply exactly: "
            f"\"{NO_ANSWER}\" Do not use outside knowledge. Keep answers concise and "
            "mention the source number(s) like [1] or [2] that support your answer.",
        ),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)


def format_context(docs) -> str:
    parts = []
    for i, d in enumerate(docs, start=1):
        page = d.metadata.get("page")
        loc = f", page {page + 1}" if isinstance(page, int) else ""
        parts.append(f"[{i}] (source: {d.metadata.get('source', 'unknown')}{loc})\n{d.page_content}")
    return "\n\n".join(parts)


def answer_question(question: str, vectorstore=None, llm=None, k: int | None = None) -> dict:
    """Return {"answer", "sources", "latency_ms"} for a question."""
    start = time.perf_counter()
    vs = vectorstore or get_vectorstore()
    docs = vs.similarity_search(question, k=k or config.TOP_K)
    logger.info("Retrieved %d chunks for question: %s", len(docs), question)

    if not docs:
        return {"answer": NO_ANSWER, "sources": [],
                "latency_ms": round((time.perf_counter() - start) * 1000)}

    chain = PROMPT | (llm or get_llm()) | StrOutputParser()
    answer = chain.invoke({"context": format_context(docs), "question": question})

    sources = [
        {
            "source": d.metadata.get("source", "unknown"),
            "page": d.metadata.get("page"),
            "snippet": d.page_content[:200].replace("\n", " "),
        }
        for d in docs
    ]
    latency = round((time.perf_counter() - start) * 1000)
    logger.info("Answered in %d ms", latency)
    return {"answer": answer.strip(), "sources": sources, "latency_ms": latency}
