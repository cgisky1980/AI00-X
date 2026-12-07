# Jev text head experiments

The nine-class Island head uses the frozen Jev-Tiny state at `<decide>`. The three-way comparison uses the same backbone, prompt, and evaluation sets.

| Head | Original | English | Japanese | Total |
| --- | ---: | ---: | ---: | ---: |
| Source-balanced linear | 236/270 | 52/63 | 55/63 | 343/396 |
| MLP, 64 GELU units | 233/270 | 53/63 | 54/63 | 340/396 |
| Cosine 15-NN | 213/270 | 47/63 | 44/63 | 304/396 |

The desktop Release probe with the Q8_0 GGUF and source-balanced linear head scored 340/396 (85.9%). On this CUDA system, warm P95 was 22.6 ms, excluding the first prediction. At a 0.9 score threshold, it accepted 233/396 rows and classified 229 correctly. The threshold is descriptive. The first 30 original examples on CPU measured 383.4 ms warm P95, so this run does not establish CPU latency for the full corpus.

The six extension exports use 18–36 authored examples per head and have only been checked on their training data. They remain prototypes. Safety outputs require an independent false-negative evaluation and a review workflow. The desktop probe does not invoke any actions, so these metrics do not measure Decision construction or execution.

## Prompt comparison

The `--compare-prompts` run fits a fresh source-balanced linear head for each prompt on the same 2,424 training examples. Results below come from the HF backbone.

| Prompt | Original | English | Japanese | Total | Clarify | Correct / accepted at ≥0.9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short instruction | 236/270 | 52/63 | 55/63 | 343/396 | 33/44 | 226/230 |
| English route definitions | 240/270 | 58/63 | 55/63 | 353/396 | 31/44 | 263/272 |
| English context and clarification | 240/270 | 58/63 | 52/63 | 350/396 | 32/44 | 253/260 |
| Chinese route definitions and context | 241/270 | 60/63 | 54/63 | 355/396 | 31/44 | 258/267 |

The Chinese prompt had the highest total accuracy in this comparison. The English route definitions correctly accepted the most examples at the fixed 0.9 threshold, with nine errors among 272 accepted examples. The short instruction had four errors among 230 accepted examples. Use a separate calibration set for threshold selection. Desktop Q8_0 figures above apply to the short instruction, and each head must be used with the prompt stored in its metadata.

## Prompt formats and separate decision heads

`--compare-prompts --more-prompts --holdout test/island-intent-prompt-holdout-v1.jsonl` compares four new prompt formats with the previous Chinese prompt on the same HF backbone. The new set contains 81 authored questions across Chinese, English, and Japanese.

| Prompt or architecture | Original | English | Japanese | New set | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous Chinese prompt | 241/270 | 60/63 | 54/63 | 72/81 | 427/477 |
| Intent groups | 243/270 | 57/63 | 54/63 | 73/81 | 427/477 |
| Paired examples | 244/270 | 58/63 | 54/63 | 76/81 | 432/477 |
| Checklist after request | 236/270 | 55/63 | 54/63 | 74/81 | 419/477 |
| Structured policy | 246/270 | 58/63 | 52/63 | 72/81 | 428/477 |
| Paired examples, binary clarification and conditional choice | 240/270 | 58/63 | 54/63 | 73/81 | 425/477 |

The binary experiment uses one shared hidden state. It learns the probability of clarification separately, and distributes the remaining probability across the eight other intents. Run the same command with `--compare-factored` to compare it with the single head. On the new set, the separate heads detected 6/9 clarification cases and the single head detected 8/9. The new set was used to compare candidates. A fresh set is needed to confirm the selected prompt independently, and desktop Q8_0 latency and accuracy remain to be measured for it.

## 4,704-row Island candidate

The third training source adds 2,280 template-authored records across Chinese, English, and Japanese. It pairs requests that differ only by required evidence, and contrasts task lookup with continuation and navigation with UI interaction. The expanded run weights the seed, v2 templates, and v3 templates equally in aggregate. The training data contains no normalized exact text matches with the 477 evaluation records.

| Paired-examples head | HF | Desktop Q8_0 | Q8_0 clarify | Q8_0 warm P95 | Q8_0 correct / accepted at ≥0.9 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2,424 rows | 432/477 | 430/477 | 42/53 | 30.6 ms | 328/339 |
| 4,704 rows | 436/477 | 433/477 | 47/53 | 30.0 ms | 327/337 |

The expanded head scored 74/81 on the latest subset in both HF and Q8_0. The CUDA timing measures the native probe after the first request and exceeds the 25 ms target.

To enable text classification on desktop, install `scripts/jev/models/island-text-head.safetensors` and `jev-tiny-heads-Q8_0.gguf` under `<models>/jev/`. `AI00_X_JEV_TEXT_MODEL` can override the GGUF path, and `AI00_X_JEV_ISLAND=0` disables the text head. Typing and voice transcripts share the router. Text JEV scores of 0.9 or higher can request semantic dispatch, which resolves task references and operation details. Explicit requests and attached materials can also enter dispatch when the local classifier is unavailable. Ordinary conversation goes directly to the reply model with recent user and assistant messages.

Candidate SHA-256: `a4009ae7c905b4c194004313b4c9d05e7e30afcff8533d1f2e2571d29a55dce6`. Refit using `--compare-prompts --more-prompts --holdout test/island-intent-prompt-holdout-v1.jsonl --extra-training scripts/jev/data/island-intent-train-v3-boundaries.jsonl`.

## Targeted boundary training

The 4,785-row experiment adds 81 authored Chinese, English, and Japanese records focused on new deliverables, project and task lookup, and desktop operation. The additional evaluation set contains 54 authored records with no normalized exact text matches against the earlier evaluation or training records.

| Model | Prior 477 | New 54 | Combined |
| --- | ---: | ---: | ---: |
| 4,704-row head, HF | 436 | 41 | 477/531 |
| 4,785-row head, HF | 431 | 48 | 479/531 |
| 4,785-row head with binary rescoring, HF | 430 | 49 | 479/531 |
| 4,704-row head, desktop Q8 | 433 | 41 | 474/531 |
| 4,785-row head, desktop Q8 | 432 | 48 | 480/531 |

Binary rescoring uses the same hidden state and only considers six selected label pairs when they are the top two and the logit gap is below 2.0. It produced no combined gain over the targeted head. At 0.9 the targeted desktop head classified 371 of 380 accepted inputs correctly. Its native CUDA warm P95 was 33.1 ms over 531 requests. The existing shadow asset remains pinned while the targeted candidate needs latency work and validation on real requests.

To reproduce, append `--targeted-training scripts/jev/data/island-intent-train-v4-targeted.jsonl --targeted-eval test/island-intent-targeted-v1.jsonl` to the preceding refit options.

Use `train_island_intent_head.py --compare-architectures` for the HF comparison, `train_extension_heads.py` for the six prototypes, and `cargo build --release -p ai00-x-desktop --example jev_text_probe` for desktop replay. The replay reads JSONL from stdin with `id`, `expected`, and a compact JSON string in `payload`. Use the desktop runtime path through `AI00X_RUNTIME_DIR` when running the probe from the examples directory.
