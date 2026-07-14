"""Shared paths and constants used across the backend app and scripts."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"
METADATA_CSV = DATA_DIR / "metadata.csv"
EMBEDDINGS_NPY = DATA_DIR / "embeddings.npy"

IMAGE_SIZE = (224, 224)
EMBEDDING_DIM = 1280
