import argparse
import json

import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

from topqir.model import BACKEND_FILES, MODEL_ID, MODEL_REVISION

BELEBELE = {"belebele_uz": "uzn_Latn", "belebele_ru": "rus_Cyrl", "belebele_en": "eng_Latn"}
NEWS = "Dovud-Asadov/uzbek-embedding-dataset"
NEWS_COLUMNS = ("positive", "negative_1", "negative_2", "negative_3")

Task = tuple[list[str], list[str], np.ndarray]


def belebele(config: str) -> Task:
    rows = load_dataset("facebook/belebele", config, split="test")
    passages = sorted(set(rows["flores_passage"]))
    position = {passage: i for i, passage in enumerate(passages)}
    return list(rows["question"]), passages, np.array([position[p] for p in rows["flores_passage"]])


def uzbek_news() -> Task:
    rows = load_dataset(NEWS, split="test")
    passages = sorted({text for column in NEWS_COLUMNS for text in rows[column] if text})
    position = {passage: i for i, passage in enumerate(passages)}
    return list(rows["query"]), passages, np.array([position[p] for p in rows["positive"]])


def load_model(args: argparse.Namespace) -> SentenceTransformer:
    is_topqir = args.model == MODEL_ID
    file_name = BACKEND_FILES.get(args.backend) if is_topqir else None
    return SentenceTransformer(
        args.model,
        revision=MODEL_REVISION if is_topqir else None,
        backend=args.backend,
        device=args.device,
        truncate_dim=args.dimensions,
        model_kwargs={"file_name": file_name} if file_name else None,
    )


def accuracy_at_1(model: SentenceTransformer, task: Task, query_prefix: str, passage_prefix: str) -> float:
    queries, passages, gold = task

    def encode(texts: list[str], prefix: str) -> np.ndarray:
        return model.encode(
            [prefix + text for text in texts], batch_size=32, normalize_embeddings=True, show_progress_bar=False
        )

    scores = encode(queries, query_prefix) @ encode(passages, passage_prefix).T
    return round(100 * float((scores.argmax(1) == gold).mean()), 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Accuracy@1 on public Uzbek retrieval benchmarks")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--backend", choices=["torch", "openvino", "onnx"], default="torch")
    parser.add_argument("--dimensions", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--query-prefix", default="")
    parser.add_argument("--passage-prefix", default="")
    parser.add_argument("--tasks", nargs="+", default=[*BELEBELE, "uzbek_news"], choices=[*BELEBELE, "uzbek_news"])
    args = parser.parse_args()

    model = load_model(args)
    report: dict[str, str | float] = {"model": args.model, "backend": args.backend}
    for name in args.tasks:
        task = uzbek_news() if name == "uzbek_news" else belebele(BELEBELE[name])
        report[name] = accuracy_at_1(model, task, args.query_prefix, args.passage_prefix)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
