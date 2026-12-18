import numpy as np
import pytest

from topqir import SearchIndex, Topqir

pytestmark = pytest.mark.model

DOCUMENTS = [
    "Toshkent metrosi 1977-yilda ochilgan va Markaziy Osiyodagi birinchi metro hisoblanadi.",
    "Samarqand Amir Temur davrida saltanat poytaxti bo'lgan.",
]
CYRILLIC_QUERY = "Тошкент метроси қачон очилган?"
LATIN_QUERY = "Toshkent metrosi qachon ochilgan?"


@pytest.fixture(scope="module")
def model() -> Topqir:
    return Topqir()


def test_vectors_are_normalized(model: Topqir) -> None:
    vectors = model.encode(DOCUMENTS)
    assert vectors.shape == (2, 384)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)


def test_single_text_gives_one_vector(model: Topqir) -> None:
    assert model.encode(LATIN_QUERY).shape == (384,)


def test_cyrillic_and_latin_queries_match(model: Topqir) -> None:
    assert float(model.encode(CYRILLIC_QUERY) @ model.encode(LATIN_QUERY)) > 0.99


def test_cross_script_search_finds_the_answer(model: Topqir) -> None:
    hit = SearchIndex.build(model, DOCUMENTS).search(CYRILLIC_QUERY, k=1)[0]
    assert hit.position == 0


def test_truncated_vectors_are_normalized() -> None:
    vectors = Topqir(dimensions=128).encode(DOCUMENTS)
    assert vectors.shape == (2, 128)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)


def test_unknown_dimension_is_rejected() -> None:
    with pytest.raises(ValueError):
        Topqir(dimensions=200)
