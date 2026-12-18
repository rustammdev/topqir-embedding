import pytest

from topqir import chunk


def test_short_text_is_one_chunk() -> None:
    assert chunk("bir ikki uch", words=10, overlap=2) == ["bir ikki uch"]


def test_empty_text_gives_no_chunks() -> None:
    assert chunk("   ") == []


def test_chunks_overlap_and_cover_every_word() -> None:
    tokens = [str(i) for i in range(25)]
    chunks = chunk(" ".join(tokens), words=10, overlap=2)
    assert [c.split()[0] for c in chunks] == ["0", "8", "16"]
    assert chunks[0].split()[-2:] == chunks[1].split()[:2]
    assert {word for c in chunks for word in c.split()} == set(tokens)
    assert all(len(c.split()) <= 10 for c in chunks)


def test_no_trailing_chunk_made_only_of_overlap() -> None:
    chunks = chunk(" ".join(str(i) for i in range(18)), words=10, overlap=2)
    assert len(chunks) == 2


@pytest.mark.parametrize(("words", "overlap"), [(0, 0), (10, 10), (10, -1)])
def test_invalid_sizes_are_rejected(words: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk("matn", words=words, overlap=overlap)
