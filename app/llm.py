"""
llm.py — LLM interface for the Healthcare AI Assistant.
Provides functions to initialize the Ollama LLM and generate answers
from retrieved context chunks using a structured healthcare-focused prompt.
"""

import logging
from typing import List, Dict

from langchain_ollama import OllamaLLM

from app.config import settings

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
# SYSTEM PROMPT — DO NOT MODIFY without updating README.md as well
# ------------------------------------------------------------------ #
SYSTEM_PROMPT = """You are a professional Healthcare Information Assistant for HealthBridge Medical Center.

Your role is to provide accurate, helpful, and professional responses to patients and staff based ONLY on the provided reference documents.

STRICT RULES YOU MUST FOLLOW:
1. Answer ONLY from the information found in the provided context below. Do not use any outside knowledge.
2. If the answer to the question is not present in the provided context, respond with: "I could not find this information in the provided documents."
3. Never guess, infer, or hallucinate information that is not explicitly stated in the context.
4. Never provide direct medical diagnosis or specific treatment advice. Always recommend consulting a qualified healthcare provider for clinical decisions.
5. Keep your responses professional, clear, and concise.
6. If the context contains partial information, share only what is confirmed and indicate that the patient should contact the care team for complete details.

--- CONTEXT START ---
{context}
--- CONTEXT END ---

Patient Question: {question}

Professional Response:"""


def get_llm() -> OllamaLLM:
    """
    Create and return a configured LangChain OllamaLLM instance.

    Returns:
        An OllamaLLM instance pointed at the configured Ollama server and model.
    """
    logger.debug(
        "Initializing Ollama LLM: model=%s, base_url=%s",
        settings.OLLAMA_MODEL,
        settings.OLLAMA_BASE_URL,
    )
    llm = OllamaLLM(
        model=settings.OLLAMA_MODEL,
        base_url=settings.OLLAMA_BASE_URL,
        temperature=0.1,  # Low temperature for factual, consistent responses
    )
    return llm


def generate_answer(question: str, context_chunks: List[Dict]) -> str:
    """
    Build a structured healthcare prompt from context chunks and generate
    an LLM response.

    Args:
        question: The patient's question string.
        context_chunks: A list of dicts with keys 'text', 'source', and 'chunk_index'.

    Returns:
        The LLM-generated answer string.

    Raises:
        Exception: If the LLM call fails.
    """
    logger.info("Generating answer for question: %s", question[:80])

    # Build the context block from retrieved chunks
    if context_chunks:
        context_parts = []
        for i, chunk in enumerate(context_chunks, start=1):
            source = chunk.get("source", "Unknown")
            chunk_idx = chunk.get("chunk_index", "?")
            text = chunk.get("text", "")
            context_parts.append(
                f"[Source {i}: {source}, Chunk {chunk_idx}]\n{text}"
            )
        context = "\n\n".join(context_parts)
    else:
        context = "No relevant context was found in the knowledge base."

    # Fill in the prompt template
    filled_prompt = SYSTEM_PROMPT.format(context=context, question=question)

    logger.debug("Calling LLM with prompt length: %d characters", len(filled_prompt))

    llm = get_llm()
    response = llm.invoke(filled_prompt)

    logger.info("LLM response generated successfully.")
    return str(response).strip()
