# Benchmarks

Every number below is accuracy@1 in percent: the share of queries for which the correct passage is ranked first among all passages of the benchmark.

## Reproduce

```bash
pip install "topqir[benchmarks,openvino,onnx]"
python benchmarks/retrieval.py
```

```json
{"model": "rustam1221/topqir-uzbek-embedding", "backend": "torch", "belebele_uz": 83.1, "belebele_ru": 75.0, "belebele_en": 90.6, "uzbek_news": 77.8}
```

Other runtimes and vector sizes:

```bash
python benchmarks/retrieval.py --backend openvino --device cpu
python benchmarks/retrieval.py --dimensions 128 --tasks belebele_uz
```

Any Sentence Transformers model can be measured the same way. Pass the prefixes the model expects:

```bash
python benchmarks/retrieval.py --model BAAI/bge-m3
python benchmarks/retrieval.py --model intfloat/multilingual-e5-small --query-prefix "query: " --passage-prefix "passage: "
```

## Public benchmarks

| Benchmark | Source | Queries / passages |
|---|---|---|
| Belebele, Uzbek | [`facebook/belebele`](https://huggingface.co/datasets/facebook/belebele), `uzn_Latn` | 900 / 488 |
| Belebele, Russian | `rus_Cyrl` | 900 / 488 |
| Belebele, English | `eng_Latn` | 900 / 488 |
| Uzbek news | [`Dovud-Asadov/uzbek-embedding-dataset`](https://huggingface.co/datasets/Dovud-Asadov/uzbek-embedding-dataset), test split | 2,017 / 7,078 |

Belebele questions were written by people. Each question is used as a query against the 488 distinct passages of its language. The Uzbek news set was written independently of this project; its passage pool is every positive and negative passage of the test split.

## Results

| Benchmark | **Topqir** | bge-m3 | UTE-1 |
|---|---|---|---|
| Natural Uzbek queries | **58.3** | 53.6 | 47.6 |
| Natural Uzbek queries, top 3 | **81.0** | 70.2 | 72.6 |
| Uzbek news | 77.8 | 76.0 | **78.3** |
| Belebele, Uzbek | 83.1 | **84.8** | |
| Belebele, Russian | 75.0 | **90.0** | |
| Belebele, English | 90.6 | **91.3** | |
| Model size | **68 MB** | 2.2 GB | |

`bge-m3` is [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) and `UTE-1` is [`Metric-AI/UTE-1`](https://huggingface.co/Metric-AI/UTE-1).

### Natural Uzbek queries

170 queries were written without looking at any passage, in three styles: full questions, keyword searches and informal typing with typos, in both scripts. Each model searched 120,000 passages. The top results of all systems were pooled and judged blind, twice. Scores cover the 84 queries that have a clearly relevant passage.

With 84 queries the gap between Topqir and bge-m3 is within the confidence interval. Read this row as "at least as good as a model 30 times larger", not as a proven lead. This benchmark is not included in `retrieval.py`.

### Other Uzbek embedding models on Belebele (Uzbek)

| Model | Accuracy@1 |
|---|---|
| multilingual-e5-large-instruct | 86.0 |
| bge-m3 | 85.0 |
| bge-m3-uz-legal | 83.9 |
| **Topqir** | **83.1** |
| e5-uz-v3 | 79.6 |
| Uzbek-EmbeddingGemma-300M | 74.7 |
| uzbek-e5-small | 72.0 |

Scores of other models are as reported in arXiv:2612.01794; their settings may differ slightly from ours. Every model above Topqir is at least 8 times larger.

## Mixed languages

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

```bash
python benchmarks/mixed_languages.py
python benchmarks/mixed_languages.py --model BAAI/bge-m3
```

The probe questions and documents are in [`benchmarks/code_switching.json`](../benchmarks/code_switching.json).

## Runtimes

| File | Size | Belebele uz / ru / en | Uzbek news |
|---|---|---|---|
| `model.safetensors` (fp32) | 270 MB | 83.1 / 75.0 / 90.6 | 77.8 |
| `openvino/openvino_model_qint8.xml` (int8) | 68 MB | 83.2 / 74.8 / 90.4 | 77.8 |
| `onnx/model_quantized.onnx` (int8) | 69 MB | 82.8 / 75.4 / 90.2 | 77.2 |

int8 results depend slightly on the CPU's instruction set. Expect differences of a few tenths of a point between machines.

## Vector size

| Dimensions | Index size | Belebele uz | Belebele ru | Belebele en | Uzbek news |
|---|---|---|---|---|---|
| 384 | 100% | 83.1 | 75.0 | 90.6 | 77.8 |
| 256 | 67% | 82.4 | 73.1 | 90.1 | 75.7 |
| 128 | 33% | 78.3 | 65.8 | 87.3 | 73.0 |

## Speed

```bash
python benchmarks/speed.py
```

```json
{"backend": "torch", "device": "cpu", "query_ms": 12.4, "passages_per_second": 18}
{"backend": "onnx", "device": "cpu", "query_ms": 3.1, "passages_per_second": 118}
{"backend": "openvino", "device": "cpu", "query_ms": 2.8, "passages_per_second": 152}
```

`query_ms` is the median time to encode one short query. `passages_per_second` is indexing throughput on passages of about 50 words. Each runtime uses its own default threading, so run the script on the machine you plan to deploy on.

Reference figures on an Intel Core Ultra 5 245KF with a fixed thread count:

| File | 1 thread | 4 threads |
|---|---|---|
| `model.safetensors` (fp32) | 12.8 ms | 5.8 ms |
| `openvino/openvino_model_qint8.xml` (int8) | 4.8 ms | 3.8 ms |
| `onnx/model_quantized.onnx` (int8) | 3.9 ms | 2.7 ms |

On an RTX 5060 Ti in fp16, PyTorch encodes about 1,100 passages per second.
