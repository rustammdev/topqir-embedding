# FAQ

### Can I use Topqir in my product?

For testing, research, teaching, personal projects that earn no revenue and prototypes: yes, free of charge. Running it in production for a business, selling or hosting it, or fine-tuning it for such use needs a commercial license. Write to email [rustamm.nuriddinov@gmail.com](mailto:rustamm.nuriddinov@gmail.com) or Telegram [@rustamcomm](https://t.me/rustamcomm). The exact terms are in [MODEL_LICENSE](../MODEL_LICENSE).

The code in this repository is MIT and can be used anywhere.

### Do I need to convert Cyrillic text to Latin first?

No. The conversion happens inside the tokenizer, in Python and in JavaScript. A Cyrillic and a Latin spelling of the same sentence give nearly identical vectors.

### Do I need query or passage prefixes?

No. Encode queries and documents the same way.

### Which file should I use?

On a CPU, `backend="openvino"` or `backend="onnx"`: 68 MB, about 3 times faster than PyTorch on one thread, accuracy within 0.6 points. On a GPU, the default `backend="torch"`.

### Do I need a GPU?

No. One CPU core encodes a query in about 5 ms. A GPU helps only when you index millions of passages.

### How long can a text be?

About 100 Uzbek words works best, because the model was trained on passages of up to 320 tokens. Split longer documents with `chunk`.

### How good is Russian and English?

English is close to large multilingual models (90.6 against 91.3 for bge-m3 on Belebele). Russian is clearly weaker (75.0 against 90.0). If Russian is your main language, use a larger multilingual model.

### What about mixed languages?

Uzbek queries with Russian or English words inside the sentence work well, in Latin and in Cyrillic. Uzbek, Russian and English documents can share one index without hurting Uzbek or English queries. The weak case is a fully Russian query against documents in another language. Numbers are in [Benchmarks](benchmarks.md#mixed-languages).

### Can I use it for classification or clustering?

It was evaluated on retrieval only. It may work for other tasks, but there are no numbers for them yet.

### Will my vectors change when the model updates?

Not within a major version. The package pins a model tag, and only a new major version (v2) changes the weights. See [Pin a version](usage.md#pin-a-version).

### Is the training code available?

No. This repository holds the inference package, examples and benchmark scripts.

### How do I report a bad search result?

Open an issue with the "Search quality" template: the query, the passage you expected and the passage that ranked first. These reports directly shape the next version.
