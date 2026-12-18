import time

from topqir import Topqir

QUERY = "Toshkent metrosi qachon ochilgan?"
ROUNDS = 50


def median_latency_ms(model: Topqir) -> float:
    model.encode(QUERY)
    timings = []
    for _ in range(ROUNDS):
        start = time.perf_counter()
        model.encode(QUERY)
        timings.append(time.perf_counter() - start)
    return 1000 * sorted(timings)[ROUNDS // 2]


for backend in ("torch", "onnx", "openvino"):
    model = Topqir(backend=backend, device="cpu")
    print(f"{backend:9s} {median_latency_ms(model):6.1f} ms per query")
