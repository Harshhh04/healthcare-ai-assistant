"""
agent.py — Intent router and agent logic for the Healthcare AI Assistant.
Routes incoming questions to the appropriate handler: appointment scheduling
tool (mock) or the RAG-based knowledge base pipeline.
"""

import logging
import re
from typing import Dict, Any

from app.rag import answer_question

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
# Intent constants
# ------------------------------------------------------------------ #
INTENT_APPOINTMENT = "INTENT_APPOINTMENT"
INTENT_KNOWLEDGE = "INTENT_KNOWLEDGE"

# Keywords that trigger appointment intent (case-insensitive)
APPOINTMENT_KEYWORDS = [
    "book",
    "appointment",
    "schedule",
    "slot",
    "available",
    "cancel",
    "reschedule",
    "booking",
    "visit",
    "when can i come",
    "when can i see",
]

# Department name mapping for extraction
DEPARTMENT_KEYWORDS = {
    "cardiology": "Cardiology",
    "cardiac": "Cardiology",
    "heart": "Cardiology",
    "orthopedic": "Orthopedics",
    "orthopedics": "Orthopedics",
    "bone": "Orthopedics",
    "joint": "Orthopedics",
    "general medicine": "General Medicine",
    "primary care": "General Medicine",
    "general": "General Medicine",
    "pediatric": "Pediatrics",
    "pediatrics": "Pediatrics",
    "children": "Pediatrics",
    "child": "Pediatrics",
    "kids": "Pediatrics",
}


def classify_intent(question: str) -> str:
    """
    Classify the user's question into INTENT_APPOINTMENT or INTENT_KNOWLEDGE
    based on keyword matching.

    Args:
        question: The raw question string from the user.

    Returns:
        Either INTENT_APPOINTMENT or INTENT_KNOWLEDGE as a string constant.
    """
    question_lower = question.lower()
    for keyword in APPOINTMENT_KEYWORDS:
        if keyword in question_lower:
            logger.debug("Intent classified as APPOINTMENT (matched keyword: '%s')", keyword)
            return INTENT_APPOINTMENT

    logger.debug("Intent classified as KNOWLEDGE (no appointment keywords matched).")
    return INTENT_KNOWLEDGE


def extract_department(question: str) -> str:
    """
    Extract a department name from the question text using keyword matching.

    Args:
        question: The raw question string.

    Returns:
        A department name string, or 'General Medicine' if no match is found.
    """
    question_lower = question.lower()
    for keyword, department in DEPARTMENT_KEYWORDS.items():
        if keyword in question_lower:
            logger.debug("Extracted department: %s (matched '%s')", department, keyword)
            return department
    logger.debug("No department extracted; defaulting to 'General Medicine'.")
    return "General Medicine"


def extract_date(question: str) -> str:
    """
    Attempt to extract a day or date reference from the question text.

    Looks for common patterns like 'Monday', 'tomorrow', 'next week',
    'May 15', or explicit date strings (YYYY-MM-DD, MM/DD).

    Args:
        question: The raw question string.

    Returns:
        A date/day string if found, otherwise 'Next Available'.
    """
    question_lower = question.lower()

    # Day-of-week names
    days = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    for day in days:
        if day in question_lower:
            logger.debug("Extracted date reference: %s", day.capitalize())
            return day.capitalize()

    # Relative terms
    relative_terms = ["tomorrow", "today", "next week", "this week"]
    for term in relative_terms:
        if term in question_lower:
            logger.debug("Extracted date reference: %s", term)
            return term.capitalize()

    # Month + day pattern (e.g., "May 15", "June 3rd")
    month_pattern = re.search(
        r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}(st|nd|rd|th)?\b",
        question_lower,
    )
    if month_pattern:
        logger.debug("Extracted date reference: %s", month_pattern.group(0))
        return month_pattern.group(0).title()

    # Numeric date pattern (MM/DD or YYYY-MM-DD)
    date_pattern = re.search(r"\b(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2})\b", question)
    if date_pattern:
        logger.debug("Extracted date reference: %s", date_pattern.group(0))
        return date_pattern.group(0)

    logger.debug("No date extracted; defaulting to 'Next Available'.")
    return "Next Available"


def check_available_slots(department: str, date: str) -> str:
    """
    Mock appointment slot checker. Simulates querying an appointment system.

    Args:
        department: The clinic department name.
        date: A date or day reference string.

    Returns:
        A formatted string with mock available appointment slots.
    """
    logger.info(
        "Mock appointment tool called: department='%s', date='%s'", department, date
    )
    return (
        f"I checked our appointment system. "
        f"Available slots for {department} on {date}: "
        f"10:00 AM, 2:00 PM, 4:00 PM. "
        f"Please call the front desk at (555) 800-2400 or use the HealthBridge Patient Portal "
        f"to confirm your booking."
    )


def route_question(question: str) -> Dict[str, Any]:
    """
    Main routing function. Classifies the question intent and dispatches
    to the appropriate handler (appointment tool or RAG knowledge base).

    Args:
        question: The patient's question string.

    Returns:
        A dict with:
          - answer (str): The response text.
          - sources (list): Source documents (empty for appointment intent).
          - confidence (str): Confidence level (n/a for appointment intent).
          - intent (str): The classified intent constant.
    """
    logger.info("Routing question: %s", question[:80])

    intent = classify_intent(question)

    if intent == INTENT_APPOINTMENT:
        department = extract_department(question)
        date = extract_date(question)
        answer = check_available_slots(department, date)

        return {
            "answer": answer,
            "sources": [],
            "confidence": "n/a",
            "intent": INTENT_APPOINTMENT,
        }

    # Default: INTENT_KNOWLEDGE — use RAG pipeline
    rag_result = answer_question(question)
    rag_result["intent"] = INTENT_KNOWLEDGE
    return rag_result
