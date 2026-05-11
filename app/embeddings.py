"""
embeddings.py — Document ingestion and embedding pipeline for the Healthcare AI Assistant.
Reads documents from the data directory, chunks them, generates embeddings,
and stores them in a persistent ChromaDB vector store.
"""

import os
import logging
from typing import List

from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from app.config import settings

logger = logging.getLogger(__name__)


def ingest_documents(
    data_path: str = settings.DATA_PATH,
    chroma_path: str = settings.CHROMA_PATH,
) -> int:
    """
    Load documents from data_path, split into chunks, generate embeddings,
    and persist them in ChromaDB at chroma_path.

    Args:
        data_path: Path to the directory containing source documents (.txt, .pdf).
        chroma_path: Path to the persistent ChromaDB storage directory.

    Returns:
        The number of chunks successfully stored in the vector store.

    Raises:
        FileNotFoundError: If data_path does not exist.
        Exception: For any embedding or storage failure.
    """
    logger.info("Starting document ingestion from: %s", data_path)

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data directory not found: {data_path}")

    # ------------------------------------------------------------------ #
    # Step 1: Load all supported documents from data_path
    # ------------------------------------------------------------------ #
    raw_documents = []
    loaded_files: List[str] = []

    for filename in os.listdir(data_path):
        filepath = os.path.join(data_path, filename)

        if filename.endswith(".txt"):
            try:
                loader = TextLoader(filepath, encoding="utf-8")
                docs = loader.load()
                # Attach source metadata
                for doc in docs:
                    doc.metadata["source"] = filename
                raw_documents.extend(docs)
                loaded_files.append(filename)
                logger.debug("Loaded TXT file: %s (%d doc(s))", filename, len(docs))
            except Exception as exc:
                logger.warning("Failed to load %s: %s", filename, exc)

        elif filename.endswith(".pdf"):
            try:
                loader = PyPDFLoader(filepath)
                docs = loader.load()
                for doc in docs:
                    doc.metadata["source"] = filename
                raw_documents.extend(docs)
                loaded_files.append(filename)
                logger.debug("Loaded PDF file: %s (%d page(s))", filename, len(docs))
            except Exception as exc:
                logger.warning("Failed to load %s: %s", filename, exc)

    logger.info(
        "Files loaded: %d (%s). Total raw documents: %d",
        len(loaded_files),
        ", ".join(loaded_files),
        len(raw_documents),
    )

    if not raw_documents:
        logger.warning("No documents were loaded. Ingestion aborted.")
        return 0

    # ------------------------------------------------------------------ #
    # Step 2: Split documents into chunks
    # ------------------------------------------------------------------ #
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        length_function=len,
    )
    chunks = text_splitter.split_documents(raw_documents)

    # Attach chunk index metadata
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx

    logger.info(
        "Documents split into %d chunks (chunk_size=%d, chunk_overlap=%d)",
        len(chunks),
        settings.CHUNK_SIZE,
        settings.CHUNK_OVERLAP,
    )

    # ------------------------------------------------------------------ #
    # Step 3: Generate embeddings using HuggingFace sentence-transformers
    # ------------------------------------------------------------------ #
    logger.info("Loading embedding model: %s", settings.EMBEDDING_MODEL)
    embeddings = HuggingFaceEmbeddings(
        model_name=settings.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    logger.info("Embedding model loaded successfully.")

    # ------------------------------------------------------------------ #
    # Step 4: Store embeddings in ChromaDB with persistent storage
    # ------------------------------------------------------------------ #
    os.makedirs(chroma_path, exist_ok=True)
    logger.info("Storing chunks in ChromaDB at: %s", chroma_path)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=chroma_path,
        collection_name="healthcare_docs",
    )

    chunk_count = len(chunks)
    logger.info(
        "Ingestion complete. %d chunks stored successfully in ChromaDB.", chunk_count
    )

    return chunk_count
