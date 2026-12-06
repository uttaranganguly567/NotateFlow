# Lean production Dockerfile for the NotateFlow FastAPI Gateway.
# Designed for cloud hosts (Fly.io, Render, Cloud Run, Railway) when
# dispatching heavy GPU transcription to Modal (NOTATEFLOW_WORKER_BACKEND=modal).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install lightweight API & gateway dependencies (excluding heavy GPU/PyTorch)
RUN pip install --upgrade pip && \
    pip install \
        fastapi>=0.110.0 \
        "uvicorn[standard]>=0.27.0" \
        python-multipart>=0.0.9 \
        pydantic>=2.0.0 \
        boto3>=1.34.0 \
        modal>=0.64.0

COPY src/ /app/src/

EXPOSE 8000

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
