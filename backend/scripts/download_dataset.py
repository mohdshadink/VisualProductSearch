"""Step 1: Download a balanced subset of Kaggle's "Fashion Product Images (Small)" dataset
into data/images/ and write data/metadata.csv (product_id, name, category, image_path).

Requires a free Kaggle account + API token. One-time setup:
  1. https://www.kaggle.com/ -> Account settings -> "Create New Token" (downloads kaggle.json)
  2. Save it to ~/.kaggle/kaggle.json (or set KAGGLE_USERNAME / KAGGLE_KEY env vars)

Usage (from backend/):
  python scripts/download_dataset.py
"""
import shutil
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"
METADATA_CSV = DATA_DIR / "metadata.csv"

DATASET_SLUG = "paramaggarwal/fashion-product-images-small"
NUM_CATEGORIES = 18       # top-N most frequent articleType categories to keep
PER_CATEGORY_CAP = 80     # max images sampled per category
SEED = 42


def download_dataset() -> Path:
    try:
        import kagglehub
    except ImportError:
        sys.exit("kagglehub is not installed. Run: pip install -r backend/requirements.txt")

    try:
        return Path(kagglehub.dataset_download(DATASET_SLUG))
    except Exception as e:
        sys.exit(
            "Failed to download dataset from Kaggle.\n"
            "Make sure you have a Kaggle account and API token set up:\n"
            "  1. https://www.kaggle.com/ -> Account -> Create New Token\n"
            "  2. Save the downloaded kaggle.json to ~/.kaggle/kaggle.json\n"
            f"Original error: {e}"
        )


def find_file(dataset_path: Path, name: str) -> Path:
    matches = list(dataset_path.rglob(name))
    if not matches:
        sys.exit(f"Could not find {name} under {dataset_path}")
    return matches[0]


def find_images_dir(dataset_path: Path) -> Path:
    matches = [p for p in dataset_path.rglob("images") if p.is_dir()]
    if not matches:
        sys.exit(f"Could not find an images/ directory under {dataset_path}")
    return matches[0]


def sample_balanced(df: pd.DataFrame) -> pd.DataFrame:
    top_categories = df["articleType"].value_counts().head(NUM_CATEGORIES).index.tolist()
    df = df[df["articleType"].isin(top_categories)]
    samples = [
        group.sample(n=min(len(group), PER_CATEGORY_CAP), random_state=SEED)
        for _, group in df.groupby("articleType")
    ]
    return pd.concat(samples, ignore_index=True)


def main():
    print(f"Downloading dataset '{DATASET_SLUG}' from Kaggle (cached locally after first run)...")
    dataset_path = download_dataset()

    styles_csv = find_file(dataset_path, "styles.csv")
    src_images_dir = find_images_dir(dataset_path)
    print(f"Found styles.csv at {styles_csv}")
    print(f"Found images/ at {src_images_dir}")

    df = pd.read_csv(styles_csv, on_bad_lines="skip")
    df = df.dropna(subset=["id", "productDisplayName", "articleType"])

    sampled = sample_balanced(df)
    print(f"Sampled {len(sampled)} rows across {sampled['articleType'].nunique()} categories.")

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    skipped = 0
    for _, row in sampled.iterrows():
        product_id = int(row["id"])
        src_image = src_images_dir / f"{product_id}.jpg"
        if not src_image.exists():
            skipped += 1
            continue
        try:
            with Image.open(src_image) as im:
                im.verify()
        except Exception:
            skipped += 1
            continue

        dst_image = IMAGES_DIR / f"{product_id}.jpg"
        shutil.copy(src_image, dst_image)
        rows.append(
            {
                "product_id": product_id,
                "name": row["productDisplayName"],
                "category": row["articleType"],
                "image_path": f"images/{product_id}.jpg",
            }
        )

    if not rows:
        sys.exit("No valid images were copied. Aborting.")

    metadata = pd.DataFrame(rows)
    metadata.to_csv(METADATA_CSV, index=False)

    print(f"\nDone. Copied {len(rows)} images, skipped {skipped} (missing/corrupted).")
    print(f"Wrote {METADATA_CSV}")
    print("\nCategory counts:")
    print(metadata["category"].value_counts().to_string())


if __name__ == "__main__":
    main()
