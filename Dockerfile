# ---------------------------------------------------------------
# Dockerfile — Healthcare AI Assistant
# ---------------------------------------------------------------
# NOTE: This container runs the FastAPI app only.
# Ollama must run on the HOST machine (not inside this container).
#
# On Mac / Windows Docker Desktop, set in your .env file:
#   OLLAMA_BASE_URL=http://host.docker.internal:11434
#
# On Linux Docker, use:
#   OLLAMA_BASE_URL=http://172.17.0.1:11434  (default Docker bridge gateway)
# ---------------------------------------------------------------

FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies needed for some Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (leverages Docker layer caching)
COPY requirements.txt .

# Install CPU-only PyTorch to keep image size manageable
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Copy application source code
COPY app/ ./app/

# Copy data files (will be overridden by volume mount in docker-compose)
COPY data/ ./data/

# Create the vector_store directory (will be overridden by volume mount)
RUN mkdir -p ./vector_store

# Expose the FastAPI port
EXPOSE 8000

# Run the FastAPI application with Uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
