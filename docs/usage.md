# Usage guide

- [Install](#install)
- [Load the model](#load-the-model)
- [Encode text](#encode-text)
- [Search](#search)
- [Long documents](#long-documents)
- [Vector size](#vector-size)
- [Vector databases](#vector-databases)
- [Command line](#command-line)
- [JavaScript](#javascript)
- [Pin a version](#pin-a-version)
- [API reference](#api-reference)

## Install

```bash
pip install "topqir @ git+https://github.com/rustammdev/topqir-embedding"
```

| Extra | Adds | Install when |
|---|---|---|
| `openvino` | OpenVINO runtime | You serve on a CPU |
| `onnx` | ONNX Runtime | You serve on a CPU and prefer ONNX |
| `benchmarks` | `datasets` | You run the scripts in `benchmarks/` |
| `examples` | FastAPI, Uvicorn, Qdrant client | You run the scripts in `examples/` |
| `dev` | pytest, ruff | You change the code |

Combine extras with commas: `"topqir[openvino,examples] @ git+https://github.com/rustammdev/topqir-embedding"`.

## Load the model

```python
from topqir import Topqir

model = Topqir()
model = Topqir(backend="openvino")
model = Topqir(backend="onnx", dimensions=256)
model = Topqir(device="cuda")
```

| Argument | Values | Default | Meaning |
|---|---|---|---|
| `backend` | `torch`, `openvino`, `onnx` | `torch` | Which model file and runtime to use |
| `dimensions` | 384, 256, 128 | 384 | Vector size |
| `device` | `cpu`, `cuda`, ... | chosen automatically | Where PyTorch runs the model |
| `revision` | a model tag | `v1.1.2` | Model version on Hugging Face |

`openvino` and `onnx` load the int8 files (68 and 69 MB). They are the right choice on a CPU: about 3 times faster than PyTorch on one thread, with accuracy within 0.6 points.

The first call downloads the model into the Hugging Face cache. Later calls work offline.

## Encode text

```python
vector = model.encode("Toshkent metrosi qachon ochilgan?")
vectors = model.encode(["birinchi matn", "ikkinchi matn"], batch_size=64)
```

- A single string returns one vector of shape `(dimensions,)`. A list returns an array of shape `(count, dimensions)`.
- Vectors are `float32` and L2-normalized. The dot product of two vectors is their cosine similarity.
- Queries and documents are encoded the same way. Do not add prefixes such as `query:`.
- Latin, Cyrillic and mixed script all work without preprocessing.

Similarity between two sets of texts:

```python
scores = model.similarity(["metro qachon ochilgan"], documents)
```

## Search

`SearchIndex` keeps the vectors in memory and searches them exactly. It is a good fit up to a few hundred thousand passages; for more, use a vector database.

```python
from topqir import SearchIndex

index = SearchIndex.build(model, passages, progress=True)

for hit in index.search("metro qachon ochilgan", k=5):
    print(hit.score, hit.position, hit.text)

results = index.search_many(["birinchi savol", "ikkinchi savol"], k=5)

index.add(["yangi matn"])
index.save("passages.npz")
index = SearchIndex.load(model, "passages.npz")
```

Load an index with a model that has the same `dimensions` it was built with. A different size raises `ValueError`.

### Reading scores

Scores are cosine similarities between -1 and 1. Their absolute level depends on the domain and on query length, so pick a cut-off from examples in your own data before filtering by score.

## Long documents

The model was trained on passages of up to 320 tokens, about 100 Uzbek words. Longer text is accepted but accuracy on it was not measured. Split documents first:

```python
from topqir import chunk

passages = chunk(document, words=100, overlap=20)
```

`chunk` splits on whitespace into pieces of at most `words` words, each sharing `overlap` words with the previous one. Keep a mapping from passage position to source document if you need to show the full document.

## Vector size

| Dimensions | Index size | Belebele uz | Belebele ru | Belebele en | Uzbek news |
|---|---|---|---|---|---|
| 384 | 100% | 83.1 | 75.0 | 90.6 | 77.8 |
| 256 | 67% | 82.4 | 73.1 | 90.1 | 75.7 |
| 128 | 33% | 78.3 | 65.8 | 87.3 | 73.0 |

Vectors are re-normalized after truncation. One million passages take about 1.5 GB at 384 dimensions and 0.5 GB at 128.

## Vector databases

Use `model.encode` and store the result with cosine or dot-product distance.

```python
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

client = QdrantClient(":memory:")
client.create_collection("docs", vectors_config=VectorParams(size=model.dimensions, distance=Distance.COSINE))
client.upsert(
    "docs",
    points=[
        PointStruct(id=i, vector=vector.tolist(), payload={"text": text})
        for i, (text, vector) in enumerate(zip(passages, model.encode(passages)))
    ],
)
found = client.query_points("docs", query=model.encode("savol").tolist(), limit=5).points
```

The full script is [`examples/06_rag_qdrant.py`](../examples/06_rag_qdrant.py). Any other database works the same way: pgvector, Milvus, Elasticsearch, FAISS.

## Command line

```bash
topqir search passages.txt "metro qachon ochilgan" -k 3
topqir embed passages.txt > vectors.jsonl
cat passages.txt | topqir --backend openvino --dimensions 256 embed
```

Input files hold one text per line. `embed` prints one JSON object per line with `text` and `embedding`.

## JavaScript

The ONNX int8 file loads in [transformers.js](https://huggingface.co/docs/transformers.js) without conversion, in Node.js and in the browser:

```js
import { pipeline } from "@huggingface/transformers";

const embed = await pipeline("feature-extraction", "rustam1221/topqir-uzbek-embedding", { dtype: "q8" });
const vectors = await embed(["Тошкент метроси қачон очилган?"], { pooling: "mean", normalize: true });
```

Cyrillic to Latin conversion also runs inside the JavaScript tokenizer. See [`examples/javascript`](../examples/javascript).

## Pin a version

Every model release is a tag on Hugging Face. The package pins `v1.1.2` by default so that an update never changes the vectors in an existing index without you asking for it.

```python
model = Topqir(revision="v1.1.2")
```

A new major version (v2) means new weights: rebuild your indexes when you move to it.

## API reference

### `Topqir(backend="torch", dimensions=384, device=None, revision="v1.1.2", model_id=...)`

| Member | Description |
|---|---|
| `encode(texts, batch_size=32, progress=False)` | Normalized `float32` vectors for a string or a list of strings |
| `similarity(queries, documents)` | Cosine similarity matrix of shape `(queries, documents)` |
| `dimensions` | Vector size |
| `backend` | Runtime in use |
| `encoder` | The underlying `SentenceTransformer`, for anything this wrapper does not cover |

### `SearchIndex`

| Member | Description |
|---|---|
| `SearchIndex.build(model, texts, batch_size=32, progress=False)` | Encode texts and create an index |
| `SearchIndex.load(model, path)` | Load an index saved with `save` |
| `save(path)` | Write texts and vectors to a compressed `.npz` file |
| `add(texts, batch_size=32)` | Encode and append more texts |
| `search(query, k=5)` | The `k` best `Hit`s for one query, best first |
| `search_many(queries, k=5)` | One list of `Hit`s per query |
| `texts`, `vectors` | The stored passages and their vectors |

### `Hit`

| Field | Description |
|---|---|
| `score` | Cosine similarity to the query |
| `text` | The passage |
| `position` | Position of the passage in the index |

### `chunk(text, words=100, overlap=20)`

Returns a list of overlapping passages of at most `words` words.
