"""FastAPI app for the visual product search engine: GET /health, POST /search.

Model, catalog metadata, and embeddings are all loaded once at startup (see `lifespan`)
so requests only pay for a single forward pass through EfficientNetB0.
"""
import io
import logging
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from app.config import EMBEDDINGS_NPY, IMAGES_DIR, METADATA_CSV
from app.embeddings import embed_image, get_model
from app.search import top_k

logger = logging.getLogger("uvicorn")

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not METADATA_CSV.exists() or not EMBEDDINGS_NPY.exists():
        raise RuntimeError(
            "Catalog index not found. Run scripts/download_dataset.py and "
            "scripts/build_index.py before starting the server."
        )
    logger.info("Loading catalog metadata and embeddings...")
    state["metadata"] = pd.read_csv(METADATA_CSV)
    state["embeddings"] = np.load(EMBEDDINGS_NPY)
    logger.info("Loading EfficientNetB0 model...")
    get_model()
    logger.info(f"Ready. Catalog size: {len(state['metadata'])}")
    yield
    state.clear()


app = FastAPI(title="Visual Product Search Engine", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if IMAGES_DIR.exists():
    app.mount("/images", StaticFiles(directory=str(IMAGES_DIR)), name="images")


@app.get("/health")
def health():
    metadata = state.get("metadata")
    return {"status": "ok", "num_products": int(len(metadata)) if metadata is not None else 0}


@app.post("/search")
async def search(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {file.content_type}")

    contents = await file.read()
    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="Empty file.")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="File too large (max 5MB).")

    try:
        image = Image.open(io.BytesIO(contents))
        image.load()
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="File is not a valid image.")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not process image.")

    metadata = state.get("metadata")
    embeddings = state.get("embeddings")
    if metadata is None or embeddings is None:
        raise HTTPException(status_code=503, detail="Index not loaded yet.")

    query_embedding = embed_image(image)
    results = top_k(query_embedding, embeddings, metadata, k=5)
    for r in results:
        r["image_url"] = f"/images/{r['image_path'].split('/')[-1]}"

    return {"results": results}
