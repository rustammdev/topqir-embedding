import argparse
import json
import statistics
import time

from topqir import Topqir

QUERY = "Toshkent metrosi qachon ochilgan?"
PASSAGE = (
    "Toshkent metrosi Markaziy Osiyodagi birinchi metro bo'lib, 1977-yil 6-noyabrda ochilgan. "
    "Birinchi yo'nalish Chilonzor liniyasi bo'lib, u to'qqizta bekatdan iborat edi. Metro bekatlari "
    "o'zining bezaklari bilan mashhur: har bir bekat alohida me'moriy loyiha asosida qurilgan. "
    "Bugungi kunda metro har kuni yuz minglab yo'lovchilarga xizmat ko'rsatadi."
)


def query_latency_ms(model: Topqir, rounds: int) -> float:
    model.encode(QUERY)
    timings = []
    for _ in range(rounds):
        start = time.perf_counter()
        model.encode(QUERY)
        timings.append(time.perf_counter() - start)
    return round(1000 * statistics.median(timings), 1)


def passages_per_second(model: Topqir, count: int) -> float:
    passages = [PASSAGE] * count
    model.encode(passages[:32])
    start = time.perf_counter()
    model.encode(passages)
    return round(count / (time.perf_counter() - start))


def main() -> None:
    parser = argparse.ArgumentParser(description="Query latency and indexing throughput of each Topqir file")
    parser.add_argument("--backends", nargs="+", default=["torch", "onnx", "openvino"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--passages", type=int, default=256)
    args = parser.parse_args()

    for backend in args.backends:
        model = Topqir(backend=backend, device=args.device)
        print(
            json.dumps(
                {
                    "backend": backend,
                    "device": args.device,
                    "query_ms": query_latency_ms(model, args.rounds),
                    "passages_per_second": passages_per_second(model, args.passages),
                }
            )
        )


if __name__ == "__main__":
    main()
