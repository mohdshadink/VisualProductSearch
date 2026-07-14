"""EfficientNetB0 feature extraction.

Loads the pretrained ImageNet model once (classification head removed, global-average
pooling on the output) and embeds PIL images into L2-normalized 1280-dim vectors, so
cosine similarity between embeddings reduces to a plain dot product.
"""
from typing import List

import numpy as np
from PIL import Image
from tensorflow.keras.applications.efficientnet import EfficientNetB0, preprocess_input

from app.config import IMAGE_SIZE

_model = None


def get_model():
    global _model
    if _model is None:
        _model = EfficientNetB0(include_top=False, weights="imagenet", pooling="avg")
    return _model


def embed_images(images: List[Image.Image]) -> np.ndarray:
    """Embed a batch of PIL images -> L2-normalized (N, 1280) float32 array."""
    model = get_model()
    batch = np.stack(
        [np.array(img.convert("RGB").resize(IMAGE_SIZE), dtype=np.float32) for img in images]
    )
    batch = preprocess_input(batch)
    features = model.predict(batch, verbose=0)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    norms[norms == 0] = 1e-10
    return (features / norms).astype(np.float32)


def embed_image(image: Image.Image) -> np.ndarray:
    """Embed a single PIL image -> L2-normalized 1280-dim vector."""
    return embed_images([image])[0]
