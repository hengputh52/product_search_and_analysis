FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    IR_DENSE=0 \
    API_HOST=0.0.0.0 \
    PORT=8000

# Install slim production dependencies first for Docker layer caching
COPY requirements.prod.txt ./
RUN pip install --no-cache-dir -r requirements.prod.txt

# Optional: pass --build-arg INSTALL_DENSE=1 when deploying on >=2 GB RAM with IR_DENSE=1
ARG INSTALL_DENSE=0
RUN if [ "$INSTALL_DENSE" = "1" ]; then \
      pip install --no-cache-dir sentence-transformers; \
    fi

# Copy application code, schema, exported catalog JSONL snapshots, and saved benchmarks
COPY product_search_analysis ./product_search_analysis
COPY db ./db
COPY data/products_*.jsonl ./data/
COPY data/benchmark ./data/benchmark

# Build the positional inverted index offline from the committed JSONL snapshots (~3 s, no DB needed)
RUN python -m product_search_analysis.search.index --from-jsonl

# Ensure data/ is writable for SQLite conversation history & IR telemetry logs
RUN chmod -R 777 /app/data

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/api/v1/health')" || exit 1

CMD ["sh", "-c", "uvicorn product_search_analysis.api.app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --limit-concurrency 32 --proxy-headers"]
