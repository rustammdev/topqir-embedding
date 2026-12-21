import argparse
import json
from pathlib import Path

import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

from topqir.model import MODEL_ID, MODEL_REVISION

LANGUAGES = {"uz": "uzn_Latn", "ru": "rus_Cyrl", "en": "eng_Latn"}
CODE_SWITCHING = Path(__file__).with_name("code_switching.json")


class Encoder:
    def __init__(self, model: SentenceTransformer, query_prefix: str, passage_prefix: str) -> None:
        self.model = model
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix

    def _encode(self, texts: list[str], prefix: str) -> np.ndarray:
        return self.model.encode(
            [prefix + text for text in texts], batch_size=32, normalize_embeddings=True, show_progress_bar=False
        )

    def queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self.query_prefix)

    def passages(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self.passage_prefix)


class Parallel:
    def __init__(self, encoder: Encoder) -> None:
        rows = {
            language: load_dataset("facebook/belebele", config, split="test") for language, config in LANGUAGES.items()
        }
        links = sorted(set(rows["uz"]["link"]))
        position = {link: i for i, link in enumerate(links)}
        self.size = len(links)
        self.passages: dict[str, np.ndarray] = {}
        self.queries: dict[str, np.ndarray] = {}
        self.gold: dict[str, np.ndarray] = {}
        for language, data in rows.items():
            text = dict(zip(data["link"], data["flores_passage"], strict=True))
            self.passages[language] = encoder.passages([text[link] for link in links])
            self.queries[language] = encoder.queries(list(data["question"]))
            self.gold[language] = np.array([position[link] for link in data["link"]])


def percent(hits: np.ndarray) -> float:
    return round(100 * float(hits.mean()), 1)


def cross_lingual(data: Parallel) -> dict[str, float]:
    return {
        f"{query}->{passage}": percent((data.queries[query] @ data.passages[passage].T).argmax(1) == data.gold[query])
        for query in LANGUAGES
        for passage in LANGUAGES
    }


def shared_index(data: Parallel) -> dict[str, float]:
    pool = np.concatenate([data.passages[language] for language in LANGUAGES])
    return {
        query: percent((data.queries[query] @ pool.T).argmax(1) % data.size == data.gold[query]) for query in LANGUAGES
    }


def code_switching(encoder: Encoder, distractors: np.ndarray) -> dict[str, str]:
    probe = json.loads(CODE_SWITCHING.read_text())
    pool = np.concatenate([encoder.passages(probe["documents"]), distractors])
    report = {}
    for style, queries in probe["queries"].items():
        scores = encoder.queries(queries) @ pool.T
        report[style] = f"{int((scores.argmax(1) == np.arange(len(queries))).sum())}/{len(queries)}"
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Accuracy@1 when queries and passages are in different languages")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--device", default=None)
    parser.add_argument("--query-prefix", default="")
    parser.add_argument("--passage-prefix", default="")
    args = parser.parse_args()

    revision = MODEL_REVISION if args.model == MODEL_ID else None
    encoder = Encoder(
        SentenceTransformer(args.model, revision=revision, device=args.device), args.query_prefix, args.passage_prefix
    )
    data = Parallel(encoder)
    report = {
        "model": args.model,
        "cross_lingual": cross_lingual(data),
        "shared_index": shared_index(data),
        "code_switching": code_switching(encoder, data.passages["uz"]),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
