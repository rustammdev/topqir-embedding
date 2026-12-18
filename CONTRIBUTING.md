# Contributing

Thanks for helping make Uzbek search better. Bug reports, examples for new vector databases and benchmark results on your own data are all welcome.

## Set up

```bash
git clone https://github.com/rustammdev/topqir-embedding
cd topqir-embedding
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,openvino,onnx,benchmarks,examples]"
```

## Before you open a pull request

```bash
ruff format .
ruff check .
pytest -m "not model"
pytest
```

The first `pytest` command runs in a few seconds and needs no download. The second also runs the tests that load the real model (about 270 MB on first run).

## Guidelines

- Keep examples short and runnable as they are: one file, one idea.
- Every number in the documentation must come from a script in `benchmarks/`. State the hardware next to speed figures.
- Type-annotate new code and add a test for new behaviour.

## Reporting a bad search result

The most useful report contains the query, the passage you expected, the passage that ranked first, and the runtime you used (PyTorch, OpenVINO or ONNX). Please remove private data first.

## Scope

This repository holds the inference package, examples and benchmarks. Training code is not part of it.
