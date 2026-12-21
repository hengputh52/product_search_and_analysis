FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    ONNX_THREADS=1 \
    IR_DENSE=1 \
    DENSE_BACKEND=fastembed \
    FASTEMBED_CACHE_PATH=/opt/fastembed \
    API_HOST=0.0.0.0 \
    PORT=8000

# Install slim production dependencies (ONNX Runtime via fastembed — no PyTorch/scipy/psycopg)
COPY requirements.prod.txt ./
RUN pip install --no-cache-dir -r requirements.prod.txt

# Pre-download the lightweight ONNX all-MiniLM-L6-v2 query encoder into the image for instant startup
RUN python -c "from fastembed import TextEmbedding; TextEmbedding(model_name='sentence-transformers/all-MiniLM-L6-v2', threads=1)"
ENV HF_HUB_OFFLINE=1

# Copy application code, schema, exported catalog JSONL snapshots, benchmarks, embeddings & link graph
COPY product_search_analysis ./product_search_analysis
COPY db ./db
COPY data/products_*.jsonl ./data/
COPY data/benchmark ./data/benchmark
COPY data/index/embeddings.npz data/index/link_graph.json ./data/index/

# Build the positional inverted index offline from the committed JSONL snapshots (~3 s, no DB needed)
RUN python -m product_search_analysis.search.index --from-jsonl

# Ensure data/ is writable for SQLite conversation history & IR telemetry logs
RUN chmod -R 777 /app/data

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/api/v1/health')" || exit 1

CMD ["sh", "-c", "uvicorn product_search_analysis.api.app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --limit-concurrency 32 --proxy-headers"]
