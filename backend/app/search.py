"""Top-k cosine similarity search over the catalog embedding index."""
from typing import List

import numpy as np
import pandas as pd


def top_k(query_embedding: np.ndarray, embeddings: np.ndarray, metadata: pd.DataFrame, k: int = 5) -> List[dict]:
    """Return the k most similar catalog rows to a query embedding.

    Embeddings are assumed to be L2-normalized, so the dot product equals cosine similarity.
    """
    sims = embeddings @ query_embedding
    top_idxs = np.argsort(-sims)[:k]
    results = []
    for idx in top_idxs:
        row = metadata.iloc[idx]
        results.append(
            {
                "product_id": int(row["product_id"]),
                "name": row["name"],
                "category": row["category"],
                "image_path": row["image_path"],
                "score": float(sims[idx]),
            }
        )
    return results
