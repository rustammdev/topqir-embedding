# Examples

Every file runs as it is. Install the extras once:

```bash
pip install "topqir[openvino,onnx,examples] @ git+https://github.com/rustammdev/topqir-embedding"
```

| File | What it shows |
|---|---|
| [`01_quickstart.py`](01_quickstart.py) | Build an index and search it, with a Cyrillic query over Latin documents |
| [`02_sentence_transformers.py`](02_sentence_transformers.py) | Use the model with plain `sentence-transformers`, without this package |
| [`03_cpu_int8.py`](03_cpu_int8.py) | Compare query latency of PyTorch, ONNX and OpenVINO on your CPU |
| [`04_matryoshka.py`](04_matryoshka.py) | Shrink the index with 256 or 128 dimensional vectors |
| [`05_long_documents.py`](05_long_documents.py) | Split a long document into overlapping chunks before indexing |
| [`06_rag_qdrant.py`](06_rag_qdrant.py) | Store vectors in Qdrant and build a RAG prompt from the retrieved passages |
| [`07_api_server.py`](07_api_server.py) | Serve embeddings over HTTP with FastAPI and the int8 OpenVINO file |
| [`javascript/embed.mjs`](javascript/embed.mjs) | Run the model in Node.js with transformers.js |

Run the API server:

```bash
uvicorn 07_api_server:app --app-dir examples --port 8000
curl -s localhost:8000/embed -H "content-type: application/json" -d '{"texts": ["salom dunyo"]}'
```

Run the JavaScript example:

```bash
cd examples/javascript
npm install
npm start
```
