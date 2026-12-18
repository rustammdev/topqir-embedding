def chunk(text: str, words: int = 100, overlap: int = 20) -> list[str]:
    if words <= 0:
        raise ValueError("words must be positive")
    if not 0 <= overlap < words:
        raise ValueError("overlap must be at least 0 and smaller than words")
    tokens = text.split()
    if len(tokens) <= words:
        return [" ".join(tokens)] if tokens else []
    step = words - overlap
    starts = range(0, len(tokens) - overlap, step)
    return [" ".join(tokens[start : start + words]) for start in starts]
