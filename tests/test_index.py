from pathlib import Path

import numpy as np
import pytest

from topqir import SearchIndex


class FakeModel:
    dimensions = 3
    table = {
        "olma": [1.0, 0.0, 0.0],
        "nok": [0.9, 0.1, 0.0],
        "mashina": [0.0, 1.0, 0.0],
        "kitob": [0.0, 0.0, 1.0],
    }

    def encode(self, texts, batch_size: int = 32, progress: bool = False) -> np.ndarray:
        vectors = np.array([self.table[text] for text in texts], dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@pytest.fixture
def index() -> SearchIndex:
    return SearchIndex.build(FakeModel(), ["olma", "mashina", "kitob"])


def test_search_ranks_by_similarity(index: SearchIndex) -> None:
    hits = index.search("nok", k=2)
    assert [hit.text for hit in hits] == ["olma", "mashina"]
    assert hits[0].position == 0
    assert hits[0].score > hits[1].score


def test_k_larger_than_index_returns_everything(index: SearchIndex) -> None:
    assert len(index.search("olma", k=50)) == 3


def test_search_many_keeps_query_order(index: SearchIndex) -> None:
    results = index.search_many(["kitob", "mashina"], k=1)
    assert [hits[0].text for hits in results] == ["kitob", "mashina"]


def test_add_extends_the_index(index: SearchIndex) -> None:
    index.add(["nok"])
    assert len(index) == 4
    assert index.search("nok", k=1)[0].text == "nok"


def test_save_and_load_round_trip(index: SearchIndex, tmp_path: Path) -> None:
    path = tmp_path / "index.npz"
    index.save(path)
    restored = SearchIndex.load(FakeModel(), path)
    assert restored.texts == index.texts
    assert np.array_equal(restored.vectors, index.vectors)


def test_dimension_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError):
        SearchIndex(FakeModel(), ["olma"], np.ones((1, 5), dtype=np.float32))
