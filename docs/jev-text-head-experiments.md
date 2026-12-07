# Jev text head experiments

The nine-class Island head uses the frozen Jev-Tiny state at `<decide>`. The three-way comparison uses the same backbone, prompt, and evaluation sets.

| Head | Original | English | Japanese | Total |
| --- | ---: | ---: | ---: | ---: |
| Source-balanced linear | 236/270 | 52/63 | 55/63 | 343/396 |
| MLP, 64 GELU units | 233/270 | 53/63 | 54/63 | 340/396 |
| Cosine 15-NN | 213/270 | 47/63 | 44/63 | 304/396 |

The desktop Release probe with the Q8_0 GGUF and source-balanced linear head scored 340/396 (85.9%). On this CUDA system, warm P95 was 22.6 ms, excluding the first prediction. At a 0.9 score threshold, it accepted 233/396 rows and classified 229 correctly. The threshold is descriptive. The first 30 original examples on CPU measured 383.4 ms warm P95, so this run does not establish CPU latency for the full corpus.

The six extension exports use 18–36 authored examples per head and have only been checked on their training data. They remain prototypes. Safety outputs require an independent false-negative evaluation and a review workflow. The desktop probe does not invoke any actions, so these metrics do not measure Decision construction or execution.

Use `train_island_intent_head.py --compare-architectures` for the HF comparison, `train_extension_heads.py` for the six prototypes, and `cargo build --release -p ai00-x-desktop --example jev_text_probe` for desktop replay. The replay reads JSONL from stdin with `id`, `expected`, and a compact JSON string in `payload`. Use the desktop runtime path through `AI00X_RUNTIME_DIR` when running the probe from the examples directory.
