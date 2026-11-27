"""Ingestion: load documents -> split into chunks -> embed -> store in Chroma.

Usage:
    python -m app.ingest data/sample_docs
    python -m app.ingest path/to/file.pdf --reset
"""
import argparse
import logging
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import config
from app.vectorstore import get_vectorstore

logger = logging.getLogger(__name__)

SUPPORTED = {".pdf", ".txt", ".md"}


def _load_pdf(f: Path) -> list[Document]:
    """One Document per PDF page (page number kept in metadata)."""
    reader = PdfReader(str(f))
    return [
        Document(page_content=page.extract_text() or "", metadata={"page": i})
        for i, page in enumerate(reader.pages)
        if (page.extract_text() or "").strip()
    ]


def _load_text(f: Path) -> list[Document]:
    return [Document(page_content=f.read_text(encoding="utf-8"), metadata={})]


def load_documents(path: str | Path) -> list[Document]:
    """Load one file or every supported file in a folder."""
    path = Path(path)
    files = [path] if path.is_file() else sorted(
        f for f in path.rglob("*") if f.suffix.lower() in SUPPORTED
    )
    if not files:
        raise FileNotFoundError(f"No supported files (.pdf/.txt/.md) found in {path}")

    docs: list[Document] = []
    for f in files:
        if f.suffix.lower() == ".pdf":
            loaded = _load_pdf(f)
        elif f.suffix.lower() in {".txt", ".md"}:
            loaded = _load_text(f)
        else:
            logger.warning("Skipping unsupported file: %s", f)
            continue
        for d in loaded:
            d.metadata["source"] = f.name  # keep just the file name for citations
        docs.extend(loaded)
        logger.info("Loaded %s (%d page/sections)", f.name, len(loaded))
    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    return splitter.split_documents(docs)


def ingest_path(path: str | Path, reset: bool = False, vectorstore=None) -> int:
    """Ingest documents and return the number of chunks stored."""
    vs = vectorstore or get_vectorstore()
    if reset:
        vs.delete_collection()
        vs = vectorstore or get_vectorstore()
        logger.info("Existing collection cleared")
    chunks = split_documents(load_documents(path))
    vs.add_documents(chunks)
    logger.info("Stored %d chunks", len(chunks))
    return len(chunks)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Ingest documents into the vector store")
    parser.add_argument("path", help="File or folder (.pdf, .txt, .md)")
    parser.add_argument("--reset", action="store_true", help="Clear the collection first")
    args = parser.parse_args()
    n = ingest_path(args.path, reset=args.reset)
    print(f"Done. {n} chunks stored in '{config.COLLECTION_NAME}'.")


if __name__ == "__main__":
    main()
