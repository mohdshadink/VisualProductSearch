"""Step 5: evaluate Top-5 retrieval accuracy.

Holds out a stratified test split of the catalog (test images are excluded from the
searchable index), retrieves the top-5 nearest neighbors for each test image from the
remaining catalog, and scores them against the query's category label — since individual
products rarely have duplicate photos in this dataset, "correct" means the retrieved
product shares the query's category.

Usage (from backend/):
  python scripts/evaluate.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import EMBEDDINGS_NPY, METADATA_CSV  # noqa: E402

TEST_FRACTION = 0.2
SEED = 42
K = 5
RESULTS_PATH = Path(__file__).resolve().parent / "eval_results.json"


def stratified_split(df: pd.DataFrame, test_fraction: float, seed: int) -> np.ndarray:
    """Per-category random split so every category is represented in both sets."""
    rng = np.random.RandomState(seed)
    test_mask = np.zeros(len(df), dtype=bool)
    for _, group in df.groupby("category"):
        idxs = group.index.to_numpy().copy()
        rng.shuffle(idxs)
        n_test = max(1, int(round(len(idxs) * test_fraction)))
        test_mask[idxs[:n_test]] = True
    return test_mask


def main():
    if not METADATA_CSV.exists() or not EMBEDDINGS_NPY.exists():
        sys.exit("Missing metadata.csv / embeddings.npy. Run download_dataset.py and build_index.py first.")

    df = pd.read_csv(METADATA_CSV)
    embeddings = np.load(EMBEDDINGS_NPY)
    assert len(df) == len(embeddings), "metadata.csv and embeddings.npy are out of sync"

    test_mask = stratified_split(df, TEST_FRACTION, SEED)
    train_idx = np.where(~test_mask)[0]
    test_idx = np.where(test_mask)[0]

    train_embeddings = embeddings[train_idx]
    train_categories = df["category"].to_numpy()[train_idx]
    test_embeddings = embeddings[test_idx]
    test_categories = df["category"].to_numpy()[test_idx]

    print(f"Train (searchable index): {len(train_idx)} images")
    print(f"Test (held-out queries):  {len(test_idx)} images")

    sims = test_embeddings @ train_embeddings.T  # (n_test, n_train) cosine sim (embeddings are L2-normalized)

    hits = 0
    precisions = []
    per_category_hits = {}
    per_category_totals = {}

    for i in range(len(test_idx)):
        top_k_idx = np.argsort(-sims[i])[:K]
        matched = train_categories[top_k_idx] == test_categories[i]
        hit = bool(matched.any())
        hits += int(hit)
        precisions.append(float(matched.mean()))

        cat = test_categories[i]
        per_category_totals[cat] = per_category_totals.get(cat, 0) + 1
        per_category_hits[cat] = per_category_hits.get(cat, 0) + int(hit)

    top5_hit_rate = hits / len(test_idx)
    mean_precision_at_5 = float(np.mean(precisions))
    per_category_hit_rate = {
        cat: per_category_hits[cat] / per_category_totals[cat] for cat in sorted(per_category_totals)
    }

    results = {
        "num_train": int(len(train_idx)),
        "num_test": int(len(test_idx)),
        "k": K,
        "top5_hit_rate": top5_hit_rate,
        "mean_precision_at_5": mean_precision_at_5,
        "per_category_hit_rate": per_category_hit_rate,
    }

    print(f"\nTop-5 hit rate (>=1 of 5 same category): {top5_hit_rate:.3f}")
    print(f"Mean precision@5 (avg fraction same category): {mean_precision_at_5:.3f}")
    print("\nPer-category Top-5 hit rate:")
    for cat, rate in per_category_hit_rate.items():
        print(f"  {cat:15s} {rate:.3f}")

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
