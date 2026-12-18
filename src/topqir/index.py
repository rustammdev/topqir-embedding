from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from topqir.model import Topqir


@dataclass(frozen=True)
class Hit:
    score: float
    text: str
    position: int


class SearchIndex:
    def __init__(self, model: Topqir, texts: Sequence[str], vectors: np.ndarray) -> None:
        if len(texts) != len(vectors):
            raise ValueError(f"{len(texts)} texts but {len(vectors)} vectors")
        if vectors.shape[1] != model.dimensions:
            raise ValueError(f"index has {vectors.shape[1]} dimensions, model has {model.dimensions}")
        self.model = model
        self.texts = list(texts)
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)

    @classmethod
    def build(cls, model: Topqir, texts: Sequence[str], batch_size: int = 32, progress: bool = False) -> "SearchIndex":
        return cls(model, texts, model.encode(list(texts), batch_size=batch_size, progress=progress))

    @classmethod
    def load(cls, model: Topqir, path: str | Path) -> "SearchIndex":
        with np.load(path, allow_pickle=False) as stored:
            return cls(model, stored["texts"].tolist(), stored["vectors"])

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, texts=np.array(self.texts, dtype=np.str_), vectors=self.vectors)

    def add(self, texts: Sequence[str], batch_size: int = 32) -> None:
        self.vectors = np.concatenate([self.vectors, self.model.encode(list(texts), batch_size=batch_size)])
        self.texts.extend(texts)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        return self.search_many([query], k)[0]

    def search_many(self, queries: Sequence[str], k: int = 5) -> list[list[Hit]]:
        k = min(k, len(self.texts))
        if k <= 0:
            return [[] for _ in queries]
        scores = self.model.encode(list(queries)) @ self.vectors.T
        top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        ordered = np.take_along_axis(top, np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1), axis=1)
        return [
            [Hit(float(scores[row, position]), self.texts[position], int(position)) for position in positions]
            for row, positions in enumerate(ordered)
        ]

    def __len__(self) -> int:
        return len(self.texts)
