# Changelog

Versions follow the model's version on Hugging Face.

- **Major** (v1 → v2): new weights. Vectors change, so existing indexes must be rebuilt.
- **Minor** (v1.0 → v1.1): same weights, new formats or features. Safe to update.
- **Patch** (v1.1.2 → v1.1.3): documentation or configuration only.

## 1.1.4 (2026-12-21)

- Mixed-language results: cross-lingual retrieval, one index with three languages and queries that mix languages inside one sentence.
- `benchmarks/mixed_languages.py` reproduces them.

## 1.1.3 (2026-12-18)

- Contact for commercial licenses: email and Telegram, in the README and in `MODEL_LICENSE`.

## 1.1.2 (2026-12-18)

- The package is on PyPI: `pip install topqir`.
- Model card links to this repository. The package now pins model tag `v1.1.2`; earlier tags were removed from Hugging Face.

## 1.1.1 (2026-12-18)

- First release of this repository: the `topqir` Python package, examples and benchmark scripts.
- Model card: shorter training section.

## 1.1.0 (2026-12-18)

- The model is now released under the Topqir Evaluation License: free for testing and research, commercial use needs a license.

## 1.0.1 (2026-12-18)

- Model card links to the demo Space.

## 1.0.0 (2026-12-18)

- First public release of the model: PyTorch, OpenVINO and ONNX files, each in a full and an int8 variant.
