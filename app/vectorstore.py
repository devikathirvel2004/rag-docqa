"""Chroma vector store helper."""
from langchain_chroma import Chroma

from app import config
from app.providers import get_embeddings


def get_vectorstore(embeddings=None, persist_dir: str | None = None,
                    collection: str | None = None) -> Chroma:
    return Chroma(
        collection_name=collection or config.COLLECTION_NAME,
        embedding_function=embeddings or get_embeddings(),
        persist_directory=persist_dir or config.CHROMA_DIR,
    )
