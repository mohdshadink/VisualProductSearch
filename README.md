# Visual Product Search Engine

Upload a product photo, get back the Top-5 most visually similar items from a catalog —
a scoped-down "Google Lens for products" built with a pretrained CNN (EfficientNetB0) and
cosine similarity. No LLM/API keys required; the whole pipeline runs locally.

## How it works

1. Every catalog image is embedded once, offline, with **EfficientNetB0** (pretrained on
   ImageNet, classification head removed, global-average-pooled output) → a 1280-dim vector,
   L2-normalized and stored in `data/embeddings.npy`.
2. At query time, the uploaded photo is embedded the same way, and compared against every
   catalog embedding with cosine similarity (a dot product, since vectors are pre-normalized).
   The top 5 highest-scoring catalog items are returned.
3. No FAISS, no vector DB, no fine-tuning — just numpy and a pretrained feature extractor,
   kept intentionally simple and robust.

## Project structure
```
data/          catalog images + metadata + generated embeddings
backend/       FastAPI app, dataset/index/eval scripts, Dockerfile
frontend/      React (Vite) upload UI
```

## Results

Evaluated on a stratified 80/20 train/test split of the 1440-image catalog (see
[Evaluation](#5-evaluation) below). "Correct" = a retrieved item shares the query's category
(individual products rarely have duplicate photos in this dataset).

| Metric | Score |
|---|---|
| Top-5 hit rate (≥1 of 5 same category) | **96.9%** |
| Mean precision@5 (avg. fraction of the 5 results in the correct category) | **81.4%** |

Full per-category breakdown: [backend/scripts/eval_results.json](backend/scripts/eval_results.json).

## Setup

### 1. Dataset

Catalog is a balanced subset of Kaggle's [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small)
dataset — 1440 images across 18 categories, 80 images each.

One-time Kaggle auth:
1. Create a free Kaggle account if you don't have one.
2. Get an API token: Kaggle → Account settings → "Create New Token" → downloads `kaggle.json`.
3. Place it at `~/.kaggle/kaggle.json` (or set `KAGGLE_USERNAME`/`KAGGLE_KEY` env vars).

From `backend/`:
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_dataset.py
```

This populates `data/images/` and writes `data/metadata.csv` with columns
`product_id, name, category, image_path`.

> **Don't have Kaggle / want to use your own photos instead?** Skip the script above and
> populate `data/images/` and `data/metadata.csv` (same columns) by hand — the rest of the
> pipeline doesn't care where the images came from.

### 2. Build the search index

From `backend/` (same venv):
```bash
python scripts/build_index.py
```
Embeds every catalog image with EfficientNetB0 and writes `data/embeddings.npy`
(shape `(num_images, 1280)`, row order aligned to `metadata.csv`). Takes ~30s for 1440 images
on CPU.

### 3. Run the backend

From `backend/`:
```bash
uvicorn app.main:app --reload --port 8000
```
- `GET http://127.0.0.1:8000/health` → `{"status": "ok", "num_products": 1440}`
- `POST http://127.0.0.1:8000/search` → multipart upload, field name `file` → top-5 matches
- Catalog thumbnails are served at `http://127.0.0.1:8000/images/<filename>`

The backend validates uploads (content-type, size cap of 5MB, corrupt-image detection) and
returns clean 4xx errors instead of crashing on bad input.

### 4. Run the frontend

From `frontend/`:
```bash
npm install
npm run dev
```
Open `http://localhost:5173`. Drag-and-drop or click to upload a photo, then click **Search**
to see the Top-5 results grid with similarity scores. Set `VITE_API_BASE_URL` if the backend
isn't at `http://127.0.0.1:8000`.

### 5. Evaluation

From `backend/` (same venv, after step 2):
```bash
python scripts/evaluate.py
```
Holds out a stratified 20% test split (test images are excluded from the searchable index),
retrieves the top-5 nearest neighbors for each held-out image from the remaining catalog, and
scores them by category match. Prints Top-5 hit rate, mean precision@5, and a per-category
breakdown; saves the full results to `backend/scripts/eval_results.json`.

### 6. Docker (backend only)

Build the embeddings locally first (steps 1-2) — the image copies the pre-built `data/`
directory rather than downloading the dataset or running the CNN at build time.

From the repo root:
```bash
docker build -f backend/Dockerfile -t visual-product-search-backend .
docker run -p 8000:8000 visual-product-search-backend
```
The API is then available at `http://127.0.0.1:8000` as in step 3.

## Possible future improvement (not built)

The current pipeline uses off-the-shelf ImageNet features, which is why same-category items
(e.g. two different watches) can outrank the true best match. A **Siamese network**, fine-tuned
on pairs/triplets of catalog images to explicitly pull visually-similar products closer in
embedding space, would likely improve precision further — but that's a meaningful extra
training pipeline (pair mining, a training loop, a held-out validation strategy) and was
deliberately left out of this scope in favor of a working, well-evaluated baseline first.
