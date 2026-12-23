# Hallucination Guard API
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HG_MODEL_PATH=/app/backend/models/risk_model.json \
    HG_FEEDBACK_PATH=/data/feedback.jsonl \
    HG_VERIFY_MODE=process

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

# Only what the service needs: the package and the portable JSON model (no research code or data).
COPY backend/app backend/app
COPY backend/models/risk_model.json backend/models/risk_model.json

RUN useradd --create-home --uid 10001 guard && mkdir -p /data && chown guard /data
USER guard
VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

# One server process: verification parallelism comes from the HG_VERIFY_WORKERS process pool.
# `exec` so the server receives the stop signal; hosts that choose the port set PORT.
CMD ["sh", "-c", "exec uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers"]
