from collections.abc import Sequence
from typing import Literal

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_ID = "rustam1221/topqir-uzbek-embedding"
MODEL_REVISION = "v1.1.3"
DIMENSIONS = (384, 256, 128)

Backend = Literal["torch", "openvino", "onnx"]

BACKEND_FILES: dict[str, str] = {
    "openvino": "openvino/openvino_model_qint8.xml",
    "onnx": "onnx/model_quantized.onnx",
}


class Topqir:
    def __init__(
        self,
        backend: Backend = "torch",
        dimensions: int = 384,
        device: str | None = None,
        revision: str = MODEL_REVISION,
        model_id: str = MODEL_ID,
    ) -> None:
        if dimensions not in DIMENSIONS:
            raise ValueError(f"dimensions must be one of {DIMENSIONS}, got {dimensions}")
        if backend != "torch" and backend not in BACKEND_FILES:
            raise ValueError(f"backend must be torch, openvino or onnx, got {backend}")
        model_kwargs = {"file_name": BACKEND_FILES[backend]} if backend in BACKEND_FILES else None
        self.backend = backend
        self.dimensions = dimensions
        self.encoder = SentenceTransformer(
            model_id,
            revision=revision,
            backend=backend,
            device=device,
            truncate_dim=dimensions,
            model_kwargs=model_kwargs,
        )

    def encode(self, texts: str | Sequence[str], batch_size: int = 32, progress: bool = False) -> np.ndarray:
        single = isinstance(texts, str)
        vectors = self.encoder.encode(
            [texts] if single else list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=progress,
            convert_to_numpy=True,
        ).astype(np.float32)
        return vectors[0] if single else vectors

    def similarity(self, queries: str | Sequence[str], documents: str | Sequence[str]) -> np.ndarray:
        return np.atleast_2d(self.encode(queries)) @ np.atleast_2d(self.encode(documents)).T
