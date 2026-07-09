# PHQ-9 Diary-based Adaptive Screening (Prototype)

A prototype that extends a hybrid PHQ-9 item-selection method with a large language
model (LLM) that reads a free-form **daily diary** and classifies, per PHQ-9 item,
whether that symptom appeared. Items the diary already answers skip their questions;
only unmentioned items are asked. This is a companion to the depression self-screening
service **「당신의 하루는」** and the reproduction repository
[`phq9-hybrid-reproduction`](https://github.com/xxbeann/phq9-hybrid-reproduction).

## Idea

The app never asks for a 0–3 item score directly. It collects daily **O/X** answers over
two weeks, converts the frequency to a 0–3 score per item, and estimates the full 9-item
PHQ-9 total with an equal-weight estimator **T̂ = 9·Σ/5** (5 answered items → 0–27 scale).

So applying an LLM to a diary is **not** the hard problem of "quantifying depression."
It is a tractable per-item **3-way text classification**:

- **O** — the symptom appeared in today's entry (explicit or implied)
- **X** — the entry explicitly states the symptom was absent / fine
- **NA** — not mentioned. This is *missing*, **not** X. Counting silence as X would
  undercount the frequency.

Diary-filled items skip their questions, so the response burden shrinks from **9 → 5 →
0–2** questions on days the user writes a diary. Because every item is screened every day,
**q9 (suicidal ideation)** is monitored continuously and raises an immediate safety flag
regardless of the estimated score.

## Pipeline

```
diary text
  → LLM (Qwen / Gemma) per-item O / X / NA
  → adaptive Q&A (fixed 3 + random 2; skip diary-filled, ask only NA)
  → 14-day O/X frequency
  → 0–3 score conversion
  → T̂ = 9·Σ/5  →  severity level
  → q9 always-on safety flag
```

## Preliminary results (synthetic benchmark)

560 synthetic diaries (40 NHANES-derived personas × 14 days) classified per item, then
aggregated over all 15 rotation pairs. **Preliminary and synthetic** — real-user
validation is future work.

| Model | Cell acc | O recall | quad. κ | Sens ≥10 | Spec ≥10 | q9 recall | Latency (median) |
|---|---|---|---|---|---|---|---|
| Qwen3.6-35B-A3B | 0.965 | 0.983 | 0.935 | 0.963 | 0.917 | 0.875 | 0.26 s |
| Gemma-4-E4B | 0.970 | 0.986 | 0.931 | 0.980 | 0.917 | 0.875 | 1.00 s |

A **4B** model matches a **35B** model across the key metrics — evidence that on-device /
cost-efficient deployment is viable. The T̂ estimator itself is O(1) per user: the full
three-cohort exhaustive evaluation (67,298 people × 15 rotations ≈ 1M estimates) runs in
**< 10 ms** with **~2.5 MB** peak memory, so the scoring layer needs no model or server.

*κ here measures how well the diary→T̂ pipeline recovers the true severity on the synthetic
benchmark; it is not directly comparable to the scale-reproduction κ (0.86–0.89) reported
on real survey data in the thesis.*

## Circularity control

The diary **generation** model and the item **classification** model are kept separate.
A hand-written **trap set** (60 cases: negation, third-party mention, implicit expression,
figurative/hyperbolic language, euphemistic q9) is evaluated independently.

## Reproduce

Classification caches (`data/cache/*.jsonl`) are committed, so the evaluation runs
**without any API key or endpoint**:

```bash
rye sync
rye run python src/evaluate.py bench --tag qwen   # per-item discrimination
rye run python src/evaluate.py e2e   --tag qwen   # 14-day aggregate (κ, sensitivity, …)
rye run python src/demo.py --persona P31          # end-to-end demo
```

To run against **your own** endpoints, copy `.env.example` → `.env` and fill in a
Modal Managed Inference Endpoint (OpenAI Chat Completions compatible) URL, model id, and
proxy tokens.

## Layout

```
src/
  items.py       PHQ-9 item defs, O/X/NA label schema, fixed/random split
  classifier.py  diary → 9-item O/X/NA (Modal endpoint client, on-disk cache)
  adaptive.py    adaptive session: skip diary-filled items, ask only NA
  convert.py     frequency → 0–3 score, T̂ = 9·Σ/5, severity cuts
  safety.py      q9 always-on risk flag
  gen_bench.py   NHANES profiles → 14-day symptom schedule → generation specs
  evaluate.py    traps / bench / e2e evaluation
  run_eval.py    endpoint warm-up → bench → e2e driver
  plot_c2.py     result figures
  demo.py        CLI demo
data/
  traps.jsonl        60 hand-written trap cases
  bench/             synthetic benchmark (personas, specs, diaries)
  cache/             classification caches (key-free reproduction)
results/             metrics (JSON) and figures (PNG)
```

## Data provenance

Benchmark personas are derived from **NHANES** item-level responses (U.S. public domain).
Diaries are **synthetic** (LLM-written from symptom schedules). No real patient data is
included.

## License

MIT (code). See [LICENSE](LICENSE).
