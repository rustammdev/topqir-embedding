import argparse
import json
import sys
from pathlib import Path

from topqir.index import SearchIndex
from topqir.model import DIMENSIONS, Topqir


def read_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_model(args: argparse.Namespace) -> Topqir:
    return Topqir(backend=args.backend, dimensions=args.dimensions)


def embed(args: argparse.Namespace) -> None:
    texts = read_lines(args.file) if args.file else [line.strip() for line in sys.stdin if line.strip()]
    for text, vector in zip(texts, load_model(args).encode(texts), strict=True):
        print(json.dumps({"text": text, "embedding": [round(float(x), 6) for x in vector]}, ensure_ascii=False))


def search(args: argparse.Namespace) -> None:
    index = SearchIndex.build(load_model(args), read_lines(args.corpus))
    for hit in index.search(args.query, args.k):
        print(f"{hit.score:.3f}\t{hit.text}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="topqir", description="Uzbek text embeddings and semantic search")
    parser.add_argument("--backend", choices=["torch", "openvino", "onnx"], default="torch")
    parser.add_argument("--dimensions", type=int, choices=DIMENSIONS, default=384)
    commands = parser.add_subparsers(dest="command", required=True)

    embed_parser = commands.add_parser("embed", help="print one JSON line with the embedding of each input line")
    embed_parser.add_argument("file", nargs="?", type=Path, help="text file, one text per line (default: stdin)")
    embed_parser.set_defaults(run=embed)

    search_parser = commands.add_parser("search", help="search a text file, one passage per line")
    search_parser.add_argument("corpus", type=Path)
    search_parser.add_argument("query")
    search_parser.add_argument("-k", type=int, default=5)
    search_parser.set_defaults(run=search)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
