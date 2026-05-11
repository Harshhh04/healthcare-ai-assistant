# Healthcare AI Assistant

A production-ready, RAG-powered healthcare information assistant built with FastAPI, LangChain, Ollama (llama3.2), ChromaDB, and sentence-transformers. Answers patient questions about discharge instructions, appointments, insurance, HIPAA, medication refills, and telehealth — grounded entirely in your own document knowledge base.

---

## 1. Project Overview

The Healthcare AI Assistant is a local-first AI service that enables patients and healthcare staff to query structured healthcare policy documents using natural language. It uses Retrieval-Augmented Generation (RAG) to ensure answers are always grounded in real documents, never hallucinated. An intent-routing agent separates appointment scheduling queries (answered by a mock scheduling tool) from knowledge queries (answered by the RAG pipeline).

**Key Features:**
- ✅ Document ingestion pipeline with chunking and embedding storage
- ✅ RAG pipeline with similarity-scored context retrieval
- ✅ Intent-based agent routing (appointments vs. knowledge)
- ✅ Confidence scoring on every answer (high / medium / low)
- ✅ Strict hallucination prevention via system prompt constraints
- ✅ FastAPI REST API with request logging and structured error handling
- ✅ Fully containerized with Docker and Docker Compose
- ✅ No hardcoded secrets — all config via `.env`

---

## 2. Tech Stack

| Layer              | Technology                                      |
|--------------------|-------------------------------------------------|
| **LLM**            | Ollama running locally · model: `llama3.2`      |
| **Embeddings**     | `sentence-transformers` · `all-MiniLM-L6-v2`   |
| **Vector Database**| ChromaDB · local persistent storage            |
| **API Framework**  | FastAPI + Uvicorn                               |
| **LLM Orchestration** | LangChain (`langchain`, `langchain-community`, `langchain-ollama`) |
| **Agent Routing**  | Custom keyword-based intent classifier          |
| **Containerization** | Docker + Docker Compose                       |

---

## 3. Architecture Diagram

```
                        ┌─────────────────────────────────────────────────────┐
                        │              Healthcare AI Assistant                 │
                        │                  (FastAPI on :8000)                  │
                        └────────────────────────┬────────────────────────────┘
                                                 │
                              ┌──────────────────▼──────────────────┐
                              │           Agent Router               │
                              │     classify_intent(question)        │
                              └──────────┬───────────────┬──────────┘
                                         │               │
                    ┌────────────────────▼──┐    ┌───────▼────────────────────┐
                    │  INTENT_APPOINTMENT   │    │    INTENT_KNOWLEDGE         │
                    │                       │    │                             │
                    │  extract_department() │    │  retrieve_context()         │
                    │  extract_date()       │    │  (ChromaDB similarity search│
                    │  check_available_     │    │   top-K chunks + scores)    │
                    │  slots() [mock tool]  │    │         │                   │
                    └───────────┬───────────┘    │  generate_answer()          │
                                │               │  (Ollama llama3.2 via       │
                                │               │   LangChain + SYSTEM_PROMPT) │
                                │               └───────────┬─────────────────┘
                                │                           │
                                └──────────┬────────────────┘
                                           │
                              ┌────────────▼────────────┐
                              │  JSON Response           │
                              │  {answer, sources,       │
                              │   confidence, intent}    │
                              └─────────────────────────┘

  Document Ingestion (POST /ingest):
  ┌──────────┐    ┌──────────────────┐    ┌───────────────────┐    ┌──────────────┐
  │ data/*.txt│───▶│ TextLoader /     │───▶│ RecursiveCharacter│───▶│ HuggingFace  │
  │ data/*.pdf│    │ PyPDFLoader      │    │ TextSplitter      │    │ Embeddings   │
  └──────────┘    └──────────────────┘    └───────────────────┘    └──────┬───────┘
                                                                           │
                                                                  ┌────────▼───────┐
                                                                  │  ChromaDB      │
                                                                  │  (vector_store)│
                                                                  └────────────────┘
```

---

## 4. Setup Instructions

### Prerequisites
- Python 3.11+
- [Ollama](https://ollama.com/download) installed and running
- Git (optional)

---

### Step 1 — Install Ollama and Pull the LLM Model

**Windows / macOS:**
Download and install Ollama from https://ollama.com/download

Once installed, pull the llama3.2 model:
```bash
ollama pull llama3.2
```

Verify Ollama is running:
```bash
ollama list
# Should show: llama3.2
```

---

### Step 2 — Clone / Navigate to the Project

```bash
cd healthcare-ai-assistant
```

---

### Step 3 — Set Up Environment Variables

Copy the example environment file and edit if needed:
```bash
# Windows (PowerShell)
Copy-Item .env.example .env

# macOS / Linux
cp .env.example .env
```

Edit `.env` if your Ollama runs on a non-default port or you want to change any settings. The defaults work out of the box for local development.

---

### Step 4 — Create a Python Virtual Environment and Install Dependencies

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# Activate (macOS / Linux)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

> **Note on PyTorch:** If you do not have a GPU, install the CPU-only version of PyTorch for a much smaller footprint:
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cpu
> pip install -r requirements.txt
> ```

---

### Step 5 — Ingest Documents into ChromaDB

Start the server first (in one terminal):
```bash
uvicorn app.main:app --reload
```

Then in a second terminal, trigger ingestion:
```bash
curl -X POST http://localhost:8000/ingest
```

Or use the PowerShell equivalent:
```powershell
Invoke-RestMethod -Uri http://localhost:8000/ingest -Method POST
```

You should see a response like:
```json
{"message": "Ingestion complete", "chunks_stored": 87}
```

Ingestion only needs to be run once (or whenever you update your data files). The embeddings are persisted to `./vector_store/`.

---

### Step 6 — Run the Server

```bash
uvicorn app.main:app --reload
```

The API is now live at: **http://localhost:8000**

Interactive API docs: **http://localhost:8000/docs**

---

### Step 7 (Optional) — Run with Docker

> Make sure Ollama is running on your host and update `.env` with:
> ```
> OLLAMA_BASE_URL=http://host.docker.internal:11434
> ```

```bash
docker-compose up --build
```

---

### Step 8 (Optional) — Run Tests

```bash
pytest tests/ -v
```

---

## 5. SYSTEM_PROMPT

This is the exact prompt template used by the LLM for every knowledge question:

```
You are a professional Healthcare Information Assistant for HealthBridge Medical Center.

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

Professional Response:
```

---

## 6. API Reference

### GET /health — Health Check

```bash
curl http://localhost:8000/health
```

**Response:**
```json
{
  "status": "ok",
  "message": "Healthcare AI Assistant is running"
}
```

---

### POST /ingest — Ingest Documents

Loads all `.txt` and `.pdf` files from the `data/` directory, generates embeddings, and stores them in ChromaDB.

```bash
curl -X POST http://localhost:8000/ingest
```

**Response:**
```json
{
  "message": "Ingestion complete",
  "chunks_stored": 87
}
```

**Error (500):**
```json
{
  "detail": "Ingestion failed: <error message>"
}
```

---

### POST /ask — Ask a Question

Send a natural language question and receive a grounded answer.

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the warning signs I should watch for after discharge?"}'
```

**PowerShell:**
```powershell
Invoke-RestMethod -Uri http://localhost:8000/ask -Method POST `
  -ContentType "application/json" `
  -Body '{"question": "What are the warning signs after discharge?"}'
```

**Response:**
```json
{
  "answer": "After discharge, you should seek immediate care (call 911) if you experience chest pain, sudden difficulty breathing, loss of consciousness, or signs of stroke...",
  "sources": [
    {"document": "discharge_instructions.txt", "chunk_index": 12}
  ],
  "confidence": "high",
  "intent": "INTENT_KNOWLEDGE"
}
```

**Validation Error (422 — empty question):**
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": ""}'
```

```json
{
  "detail": [{"msg": "Value error, question must not be empty."}]
}
```

---

## 7. Sample Questions and Answers

| # | Question | Expected Intent | Sample Answer Summary |
|---|----------|-----------------|-----------------------|
| 1 | *"What are the warning signs I should watch for after I'm discharged from the hospital?"* | INTENT_KNOWLEDGE | Lists red-flag symptoms (chest pain, stroke signs, fever, wound infection signs) from `discharge_instructions.txt` |
| 2 | *"Can I book a cardiology appointment for Monday?"* | INTENT_APPOINTMENT | "Available slots for Cardiology on Monday: 10:00 AM, 2:00 PM, 4:00 PM. Please call the front desk..." |
| 3 | *"Does HealthBridge accept Blue Cross Blue Shield insurance?"* | INTENT_KNOWLEDGE | Confirms BCBS is accepted (all individual, family, and employer-sponsored plans) per `insurance_faq.txt` |
| 4 | *"How do I request a refill for a controlled substance?"* | INTENT_KNOWLEDGE | Explains that controlled substances cannot be refilled by phone, require a new prescription, and are subject to PDMP monitoring per `medication_refill_policy.txt` |
| 5 | *"What are my rights under HIPAA to access my medical records?"* | INTENT_KNOWLEDGE | Explains the right to inspect/obtain records within 30 days, amendment rights, and how to submit a records request per `hipaa_guidelines.txt` |

---

## 8. Agent Routing Logic

The agent uses a **two-stage keyword-based router** — no external framework required.

### Stage 1 — Intent Classification (`classify_intent`)

The question is scanned for appointment-related keywords:

```
["book", "appointment", "schedule", "slot", "available", "cancel",
 "reschedule", "booking", "visit", "when can i come", "when can i see"]
```

- **Match found** → `INTENT_APPOINTMENT`
- **No match** → `INTENT_KNOWLEDGE`

### Stage 2 — Intent Dispatch

**INTENT_APPOINTMENT path:**
1. `extract_department(question)` — maps department keywords (e.g. "cardiology", "heart", "cardiac") to a canonical department name. Defaults to `"General Medicine"`.
2. `extract_date(question)` — extracts day-of-week, relative terms ("tomorrow"), or date patterns (MM/DD). Defaults to `"Next Available"`.
3. `check_available_slots(department, date)` — returns a mock response with hardcoded time slots and instructions to book via the patient portal.

**INTENT_KNOWLEDGE path:**
1. `retrieve_context(question)` — embeds the question, queries ChromaDB for top-K similar chunks, returns chunks with similarity scores.
2. `generate_answer(question, context_chunks)` — fills `SYSTEM_PROMPT` with context and calls Ollama.
3. Assigns `confidence`: `high` (score > 0.8), `medium` (score > 0.5), `low` (otherwise).

---

## 9. Limitations and Future Improvements

### Current Limitations
- **Mock appointment tool:** Appointment slot checking is simulated. A real integration with an EHR scheduling API (e.g., Epic FHIR) would be required for production.
- **No authentication:** The API endpoints are unauthenticated. Production deployments must add OAuth2 / API key middleware.
- **Local Ollama dependency:** The LLM is not containerized alongside the app. Ollama must run separately on the host.
- **Keyword-only routing:** The intent classifier uses simple keyword matching; edge cases may be misrouted. A small classifier model or LLM-based routing would be more robust.
- **No conversation memory:** Each `/ask` call is stateless. Multi-turn conversation context is not maintained.
- **English only:** No multilingual support.

### Future Improvements
- [ ] Real appointment system integration via HL7 FHIR API
- [ ] OAuth2 / JWT authentication for all endpoints
- [ ] Conversation history with session management (Redis-backed)
- [ ] LLM-based intent classification for higher accuracy
- [ ] Support for PDF structured forms and medical records
- [ ] Multilingual support (embedding model swap + translation layer)
- [ ] Streaming responses via Server-Sent Events
- [ ] Admin dashboard for document management (upload, delete, re-ingest)
- [ ] A/B testing framework for different LLM models

---

## 10. Healthcare Data Privacy Note

> ⚕️ **Important:** This project is built for demonstration and development purposes using **entirely synthetic healthcare content**. No real patient data, Protected Health Information (PHI), or Personally Identifiable Information (PII) is included anywhere in this repository.

**For production healthcare deployments:**

1. **HIPAA Compliance:** Any system handling real PHI must be HIPAA-compliant. This includes encrypted storage at rest and in transit, access controls, audit logging, and Business Associate Agreements (BAA) with all service vendors.
2. **Data Residency:** Ensure ChromaDB and Ollama data stays within your compliant infrastructure. Do not send PHI to external APIs.
3. **LLM Provider BAA:** If switching from a local Ollama model to a cloud LLM (e.g., OpenAI, Anthropic), ensure a signed BAA is in place before processing any PHI.
4. **Audit Trails:** All patient queries and system responses should be logged in an immutable audit trail for compliance review.
5. **Access Controls:** Implement role-based access control (RBAC) to restrict which staff roles can query which document collections.
6. **Security Review:** Conduct a penetration test and HIPAA Security Rule risk assessment before any production deployment.

---

## Project Structure

```
healthcare-ai-assistant/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI app, endpoints, middleware
│   ├── agent.py         # Intent router + appointment mock tool
│   ├── rag.py           # RAG pipeline: retrieval + answer generation
│   ├── embeddings.py    # Document ingestion + ChromaDB storage
│   ├── llm.py           # Ollama LLM interface + SYSTEM_PROMPT
│   └── config.py        # Settings loaded from .env
├── data/
│   ├── discharge_instructions.txt
│   ├── appointment_policy.txt
│   ├── insurance_faq.txt
│   ├── hipaa_guidelines.txt
│   ├── medication_refill_policy.txt
│   └── telehealth_guidelines.txt
├── vector_store/        # Auto-created by ChromaDB on /ingest
├── tests/
│   ├── __init__.py
│   └── test_api.py      # FastAPI TestClient integration tests
├── .env.example
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

