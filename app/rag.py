"""
rag.py — Retrieval-Augmented Generation (RAG) pipeline for the Healthcare AI Assistant.
Handles context retrieval from ChromaDB and orchestrates the full RAG pipeline.
"""

import logging
import os
from typing import List, Dict, Any

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from app.config import settings
from app.llm import generate_answer

logger = logging.getLogger(__name__)


def retrieve_context(
    question: str,
    chroma_path: str = settings.CHROMA_PATH,
    top_k: int = settings.TOP_K_RESULTS,
) -> List[Dict[str, Any]]:
    """
    Query ChromaDB for the most relevant document chunks for a given question.

    Args:
        question: The user's query string.
        chroma_path: Path to the persistent ChromaDB storage directory.
        top_k: Number of top results to retrieve.

    Returns:
        A list of dicts, each containing:
          - text (str): The chunk content.
          - source (str): Source filename.
          - chunk_index (int/str): Index of the chunk within the document.
          - score (float): Similarity distance score (lower = more similar for L2).

    Raises:
        ValueError: If the ChromaDB collection is empty or not yet initialized.
    """
    logger.info(
        "Retrieving top-%d context chunks for question: %s", top_k, question[:80]
    )

    embeddings = HuggingFaceEmbeddings(
        model_name=settings.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    vectorstore = Chroma(
        persist_directory=chroma_path,
        embedding_function=embeddings,
        collection_name="healthcare_docs",
    )

    # Check if the collection has any documents
    collection_count = vectorstore._collection.count()
    if collection_count == 0:
        raise ValueError(
            "ChromaDB collection is empty. Please run POST /ingest first to load documents."
        )

    logger.debug("ChromaDB collection contains %d chunks.", collection_count)

    # Perform similarity search with relevance scores
    results_with_scores = vectorstore.similarity_search_with_relevance_scores(
        question, k=top_k
    )

    context_chunks = []
    for doc, score in results_with_scores:
        context_chunks.append(
            {
                "text": doc.page_content,
                "source": doc.metadata.get("source", "Unknown"),
                "chunk_index": doc.metadata.get("chunk_index", "?"),
                "score": score,
            }
        )
        logger.debug(
            "Retrieved chunk from '%s' (chunk %s) with score %.4f",
            doc.metadata.get("source", "Unknown"),
            doc.metadata.get("chunk_index", "?"),
            score,
        )

    logger.info("Retrieved %d context chunks.", len(context_chunks))
    return context_chunks


def answer_question(question: str) -> Dict[str, Any]:
    """
    Full RAG pipeline: retrieve context from ChromaDB, generate an LLM answer,
    and assess confidence based on the top similarity score.

    Args:
        question: The user's question string.

    Returns:
        A dict with:
          - answer (str): The LLM-generated response.
          - sources (list): List of dicts with 'document' and 'chunk_index'.
          - confidence (str): 'high', 'medium', or 'low' based on top score.

    Notes:
        - Confidence thresholds use cosine similarity scores (higher = more similar):
          * high   : top score > 0.8
          * medium : top score > 0.5
          * low    : top score <= 0.5
    """
    logger.info("Running full RAG pipeline for: %s", question[:80])

    # Check that ChromaDB path exists before attempting retrieval
    if not os.path.exists(settings.CHROMA_PATH):
        error_msg = (
            "Vector store not found. Please run POST /ingest to initialize the knowledge base."
        )
        logger.warning(error_msg)
        return {
            "answer": error_msg,
            "sources": [],
            "confidence": "none",
        }

    try:
        context_chunks = retrieve_context(question)
    except ValueError as exc:
        logger.warning("Retrieval failed: %s", exc)
        return {
            "answer": str(exc),
            "sources": [],
            "confidence": "none",
        }

    # Generate LLM answer from retrieved context
    answer = generate_answer(question, context_chunks)

    # Build sources list
    sources = [
        {
            "document": chunk["source"],
            "chunk_index": chunk["chunk_index"],
        }
        for chunk in context_chunks
    ]

    # Assign confidence based on top chunk similarity score
    if context_chunks:
        top_score = context_chunks[0]["score"]
        if top_score > 0.8:
            confidence = "high"
        elif top_score > 0.5:
            confidence = "medium"
        else:
            confidence = "low"
        logger.info(
            "Top similarity score: %.4f → confidence: %s", top_score, confidence
        )
    else:
        confidence = "low"

    return {
        "answer": answer,
        "sources": sources,
        "confidence": confidence,
    }
