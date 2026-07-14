"""Step 2: build the searchable index — embed every catalog image with EfficientNetB0
and save data/embeddings.npy, row-aligned with data/metadata.csv.

Usage (from backend/):
  python scripts/build_index.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import DATA_DIR, EMBEDDINGS_NPY, METADATA_CSV  # noqa: E402
from app.embeddings import embed_images  # noqa: E402

BATCH_SIZE = 32


def main():
    if not METADATA_CSV.exists():
        sys.exit(f"{METADATA_CSV} not found. Run scripts/download_dataset.py first.")

    df = pd.read_csv(METADATA_CSV)
    print(f"Embedding {len(df)} images with EfficientNetB0 (batch size {BATCH_SIZE})...")

    all_embeddings = []
    start = time.time()
    for i in range(0, len(df), BATCH_SIZE):
        batch_rows = df.iloc[i : i + BATCH_SIZE]
        images = [Image.open(DATA_DIR / p) for p in batch_rows["image_path"]]
        all_embeddings.append(embed_images(images))
        for im in images:
            im.close()
        print(f"  {min(i + BATCH_SIZE, len(df))}/{len(df)}", end="\r")

    embeddings = np.concatenate(all_embeddings, axis=0).astype(np.float32)
    elapsed = time.time() - start
    print(f"\nDone in {elapsed:.1f}s. Embeddings shape: {embeddings.shape}")

    np.save(EMBEDDINGS_NPY, embeddings)
    print(f"Saved {EMBEDDINGS_NPY}")


if __name__ == "__main__":
    main()
