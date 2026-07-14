# Build from the repo root: docker build -f backend/Dockerfile .
FROM python:3.11-slim

WORKDIR /app

# System libs required by Pillow/TensorFlow for image decoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    libjpeg62-turbo \
    zlib1g \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY backend/app backend/app

# Pre-built catalog: images + metadata.csv + embeddings.npy. Build these locally with
# scripts/download_dataset.py + scripts/build_index.py before building this image — we
# don't want to download the dataset or run the CNN over 1000+ images on every build.
# app/config.py resolves data/ as a sibling of backend/, matching this layout.
COPY data data

WORKDIR /app/backend
EXPOSE 8000

# Shell form so ${PORT} is expanded at runtime. Render (and most PaaS hosts) inject a
# $PORT env var and expect the app to bind to it; default to 8000 for local `docker run`.
CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}
