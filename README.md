<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rustammdev/topqir-embedding/main/assets/banner-dark.svg">
    <img src="https://raw.githubusercontent.com/rustammdev/topqir-embedding/main/assets/banner-light.svg" alt="Topqir: compact Uzbek text embeddings" width="720">
  </picture>
</p>

<p align="center">
  <a href="https://huggingface.co/rustam1221/topqir-uzbek-embedding"><img alt="Model on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-topqir--uzbek--embedding-ffb000"></a>
  <a href="https://huggingface.co/spaces/rustam1221/topqir-demo"><img alt="Live demo" src="https://img.shields.io/badge/Demo-try%20it%20live-2563eb"></a>
  <a href="https://github.com/rustammdev/topqir-embedding/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/rustammdev/topqir-embedding/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://pypi.org/project/topqir/"><img alt="PyPI" src="https://img.shields.io/pypi/v/topqir"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776ab">
  <a href="https://github.com/rustammdev/topqir-embedding/blob/main/LICENSE"><img alt="Code license: MIT" src="https://img.shields.io/badge/code-MIT-16a34a"></a>
  <a href="https://github.com/rustammdev/topqir-embedding/blob/main/MODEL_LICENSE"><img alt="Model license: Topqir Evaluation License" src="https://img.shields.io/badge/model-evaluation%20license-64748b"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#results">Results</a> ·
  <a href="https://github.com/rustammdev/topqir-embedding/blob/main/docs/usage.md">Usage guide</a> ·
  <a href="https://github.com/rustammdev/topqir-embedding/tree/main/examples/">Examples</a> ·
  <a href="https://github.com/rustammdev/topqir-embedding/blob/main/docs/benchmarks.md">Benchmarks</a> ·
  <a href="https://github.com/rustammdev/topqir-embedding/blob/main/docs/faq.md">FAQ</a> ·
  <a href="https://github.com/rustammdev/topqir-embedding/blob/main/README.uz.md">O'zbekcha</a>
</p>

---

**Topqir** (Uzbek for *quick-witted*) is a compact text embedding model for Uzbek semantic search and retrieval-augmented generation (RAG). It turns text into 384-dimensional vectors and reads Uzbek in Latin and Cyrillic script as one language: a query in one script finds documents written in the other.

This repository contains the `topqir` Python package, runnable examples and the scripts that reproduce the published benchmark numbers. The model weights are hosted on [Hugging Face](https://huggingface.co/rustam1221/topqir-uzbek-embedding).

## Highlights

- **Accurate on real Uzbek queries.** 58.3% accuracy@1 on natural queries over 120,000 passages, compared with 53.6% for `BAAI/bge-m3`, a model 30 times larger.
- **One language, two scripts.** Cyrillic is converted to Latin inside the tokenizer. Mixed-script corpora need no preprocessing.
- **Understands mixed Uzbek.** Uzbek queries with Russian or English words inside the sentence, in either script, find the right document.
- **Small and fast.** 68 MB as int8 OpenVINO, 4.8 ms per query on a single CPU core. No GPU needed.
- **Matryoshka vectors.** Use 384, 256 or 128 dimensions and cut index size by up to 3x.
- **Runs everywhere.** PyTorch, OpenVINO, ONNX Runtime and transformers.js (Node.js and the browser).

## Results

Accuracy@1 in percent: the share of queries for which the correct passage ranks first.

| Benchmark | Queries / passages | **Topqir** | bge-m3 | UTE-1 |
|---|---|---|---|---|
| Natural Uzbek queries | 84 / 120,000 | **58.3** | 53.6 | 47.6 |
| Natural Uzbek queries, top 3 | 84 / 120,000 | **81.0** | 70.2 | 72.6 |
| Uzbek news | 2,017 / 7,078 | 77.8 | 76.0 | **78.3** |
| Belebele, Uzbek | 900 / 488 | 83.1 | **84.8** | |
| Belebele, Russian | 900 / 488 | 75.0 | **90.0** | |
| Belebele, English | 900 / 488 | 90.6 | **91.3** | |
| Model size | | **68 MB** | 2.2 GB | |

The Belebele and Uzbek news rows can be reproduced with one command, see [Benchmarks](https://github.com/rustammdev/topqir-embedding/blob/main/docs/benchmarks.md). With 84 natural queries, the gap to bge-m3 on that benchmark is within the confidence interval. Russian is clearly weaker than in large multilingual models.

### Mixed languages

Belebele has the same 488 passages and 900 questions in every language, so a question in one language can be matched against passages in another.

| Query → passages | **Topqir** | bge-m3 |
|---|---|---|
| Uzbek → Uzbek | 83.1 | 84.8 |
| English → Uzbek | 73.6 | 79.4 |
| Uzbek → English | 71.8 | 76.9 |
| Uzbek → Russian | 63.4 | 76.3 |
| Russian → Uzbek | 54.9 | 80.6 |
| Russian → English | 57.1 | 86.8 |
| One index with all three languages, Uzbek query | 84.2 | 85.9 |
| One index with all three languages, English query | 89.9 | 90.3 |
| One index with all three languages, Russian query | 75.3 | 89.7 |

In the shared index a result counts when the correct passage is ranked first in any language. Keeping Uzbek, Russian and English documents in one index does not hurt Uzbek or English queries.

Uzbek queries with Russian or English words inside one sentence, as people type them ("Zarplatadan skolko nalog ushlab qolinadi?"), were probed with 12 hand-written questions per style against 12 Uzbek documents and 488 distractors. Queries ranked first:

| Query style | **Topqir** | bge-m3 |
|---|---|---|
| Uzbek | 12 / 12 | 12 / 12 |
| Uzbek with Russian words, Latin script | 12 / 12 | 9 / 12 |
| Uzbek with Russian words, Cyrillic script | 12 / 12 | 12 / 12 |
| Uzbek with English words | 12 / 12 | 12 / 12 |
| Russian query, Uzbek documents | 9 / 12 | 11 / 12 |

This probe is small: it shows a direction, not a proven lead.

Details and the command to reproduce: [Benchmarks](https://github.com/rustammdev/topqir-embedding/blob/main/docs/benchmarks.md#mixed-languages).

## Installation

```bash
pip install topqir
```

For CPU servers, add the int8 runtime of your choice:

```bash
pip install "topqir[openvino]"
pip install "topqir[onnx]"
```

Python 3.10 or newer. The model is downloaded from Hugging Face on first use.

## Quick start

```python
from topqir import SearchIndex, Topqir

documents = [
    "Toshkent metrosi 1977-yilda ochilgan va Markaziy Osiyodagi birinchi metro hisoblanadi.",
    "Samarqand Amir Temur davrida saltanat poytaxti bo'lgan.",
    "Orol dengizi XX asrning ikkinchi yarmida keskin qurib bordi.",
]

model = Topqir()
index = SearchIndex.build(model, documents)

for hit in index.search("Тошкент метроси қачон очилган?", k=2):
    print(f"{hit.score:.3f}  {hit.text}")
```

```text
0.773  Toshkent metrosi 1977-yilda ochilgan va Markaziy Osiyodagi birinchi metro hisoblanadi.
0.225  Samarqand Amir Temur davrida saltanat poytaxti bo'lgan.
```

The query is in Cyrillic and the documents are in Latin. No prefixes and no preprocessing are needed.

### Without this package

Topqir is a standard [Sentence Transformers](https://sbert.net) model:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("rustam1221/topqir-uzbek-embedding", revision="v1.1.4")
embeddings = model.encode(["Toshkent metrosi qachon ochilgan?"], normalize_embeddings=True)
```

## Choose a runtime

```python
model = Topqir(backend="openvino")
```

| Backend | File | Size | Latency, 1 / 4 threads | Use it when |
|---|---|---|---|---|
| `torch` (default) | `model.safetensors` | 270 MB | 12.8 / 5.8 ms | You have a GPU, or want full precision |
| `openvino` | `openvino/openvino_model_qint8.xml` | **68 MB** | 4.8 / 3.8 ms | CPU server, Intel or AMD |
| `onnx` | `onnx/model_quantized.onnx` | 69 MB | 3.9 / 2.7 ms | CPU server, or you already use ONNX Runtime |

Latency is for one query on an Intel Core Ultra 5 245KF. The int8 files score within 0.6 points of the full model on every benchmark. Measure your own hardware with [`benchmarks/speed.py`](https://github.com/rustammdev/topqir-embedding/blob/main/benchmarks/speed.py).

## More usage

**Smaller vectors.** 256 dimensions keep about 99% of the Uzbek accuracy at two thirds of the index size.

```python
model = Topqir(dimensions=256)
```

**Long documents.** The model was trained on passages of about 100 words. Split longer text first:

```python
from topqir import chunk

passages = chunk(long_text, words=100, overlap=20)
index = SearchIndex.build(model, passages)
```

**Save and load an index.**

```python
index.save("docs.npz")
index = SearchIndex.load(model, "docs.npz")
```

**Raw vectors**, for your own vector database. Vectors are L2-normalized `float32`, so a dot product is the cosine similarity.

```python
vectors = model.encode(["birinchi matn", "ikkinchi matn"])
```

**Command line.**

```bash
topqir search passages.txt "metro qachon ochilgan" -k 3
topqir --backend openvino embed passages.txt > vectors.jsonl
```

The full guide is in [docs/usage.md](https://github.com/rustammdev/topqir-embedding/blob/main/docs/usage.md).

## Examples

| Example | What it shows |
|---|---|
| [Quick start](https://github.com/rustammdev/topqir-embedding/blob/main/examples/01_quickstart.py) | Index and search, Cyrillic query over Latin documents |
| [Sentence Transformers](https://github.com/rustammdev/topqir-embedding/blob/main/examples/02_sentence_transformers.py) | The model without this package |
| [CPU int8](https://github.com/rustammdev/topqir-embedding/blob/main/examples/03_cpu_int8.py) | Latency of PyTorch, ONNX and OpenVINO on your CPU |
| [Matryoshka](https://github.com/rustammdev/topqir-embedding/blob/main/examples/04_matryoshka.py) | 256 and 128 dimensional vectors |
| [Long documents](https://github.com/rustammdev/topqir-embedding/blob/main/examples/05_long_documents.py) | Chunking before indexing |
| [RAG with Qdrant](https://github.com/rustammdev/topqir-embedding/blob/main/examples/06_rag_qdrant.py) | Vector database and prompt building |
| [API server](https://github.com/rustammdev/topqir-embedding/blob/main/examples/07_api_server.py) | Embeddings over HTTP with FastAPI |
| [JavaScript](https://github.com/rustammdev/topqir-embedding/blob/main/examples/javascript/embed.mjs) | Node.js with transformers.js |

## Model details

| | |
|---|---|
| Architecture | ModernBERT encoder, 13 layers, hidden size 384 |
| Parameters | 70.7M total: 24.9M transformer, 45.8M token embeddings |
| Output | 384 dimensions, mean pooling; Matryoshka at 256 and 128 |
| Similarity | Cosine |
| Languages | Uzbek (Latin and Cyrillic), Russian, English |
| Prefixes | None. Queries and documents are encoded the same way |
| Recommended passage length | 80 to 120 words |
| Model version | v1.1.4 |

Topqir is distilled from large multilingual embedding models and a cross-encoder reranker into a small encoder, then compressed for CPU inference. See the [model card](https://huggingface.co/rustam1221/topqir-uzbek-embedding) for data sources and attribution.

## Limitations

- **Passage length.** Trained on passages of up to 320 tokens, about 100 Uzbek words. Longer inputs are accepted but were not evaluated; use `chunk`.
- **Russian** is clearly weaker than in large multilingual models (75.0 against 90.0 for bge-m3 on Belebele). A fully Russian query against Uzbek or English documents is the weakest case (54.9 and 57.1 against 80.6 and 86.8). Russian words inside an Uzbek query are handled well.
- **Tasks.** Evaluated on retrieval only. Clustering, classification and semantic textual similarity were not measured.
- **Domain.** Training text is mostly web, news and encyclopedic. Law, medicine and other specialised domains may score lower.

## Repository layout

```text
src/topqir/     Python package: model wrapper, search index, chunking, CLI
examples/       Runnable examples, one idea per file
benchmarks/     Scripts that reproduce the published accuracy and speed numbers
docs/           Usage guide, benchmark details, FAQ
tests/          Unit tests
```

## License

- **Code** in this repository: [MIT](https://github.com/rustammdev/topqir-embedding/blob/main/LICENSE).
- **Model weights**: [Topqir Evaluation License](https://github.com/rustammdev/topqir-embedding/blob/main/MODEL_LICENSE).
  - Free for testing, benchmarking, research, teaching, personal projects that earn no revenue, and prototypes that are not in production.
  - Running the model in production for a business, selling or hosting it, and fine-tuning or distilling it for such use need a commercial license.

**Commercial license:** email [rustamm.nuriddinov@gmail.com](mailto:rustamm.nuriddinov@gmail.com) or Telegram [@rustamcomm](https://t.me/rustamcomm).

## Citation

```bibtex
@misc{topqir2026,
  title  = {Topqir: a compact Uzbek text embedding model},
  author = {rustam1221},
  year   = {2026},
  url    = {https://huggingface.co/rustam1221/topqir-uzbek-embedding}
}
```

## Acknowledgements

Topqir builds on [`hotchpotch/bekko-embedding-v1-a25m`](https://huggingface.co/hotchpotch/bekko-embedding-v1-a25m) (MIT) and learned from [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) (MIT), [`Metric-AI/UTE-1`](https://huggingface.co/Metric-AI/UTE-1) and [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3) (Apache 2.0). Training passages come from [`Digitaluz/uzbek-language-corpus`](https://huggingface.co/datasets/Digitaluz/uzbek-language-corpus) (ODC-By) and [MIRACL](https://huggingface.co/datasets/miracl/miracl) (Apache 2.0).
