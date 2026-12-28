# Full-scale Stage 3 results

250 benign GCC cases per arm. A match means objdump instruction-text equality.

| Model | Setup | Matches | Round 0 / 1 / 2 / 3 | Calls | Tokens reported | Summed case time |
|---|---|---:|---:|---:|---:|---:|
| qwen4 | kuna | 66/250 | 66 / 0 / 0 / 0 | 0 | 0 | 43.1 s |
| qwen4 | assembly+llm | 130/250 | 0 / 58 / 50 / 22 | 584 | 1,796,080 | 26,044.0 s |
| qwen4 | kuna+llm | 173/250 | 66 / 51 / 36 / 20 | 414 | 1,331,463 | 17,910.4 s |
| gemma | kuna | 66/250 | 66 / 0 / 0 / 0 | 0 | 0 | 38.0 s |
| gemma | assembly+llm | 89/250 | 0 / 56 / 25 / 8 | 613 | 1,594,116 | 15,049.6 s |
| gemma | kuna+llm | 125/250 | 66 / 34 / 21 / 4 | 463 | 1,274,331 | 10,508.2 s |
| mistral5 | kuna | 66/250 | 66 / 0 / 0 / 0 | 0 | 0 | 65.6 s |
| mistral5 | assembly+llm | 189/250 | 0 / 131 / 35 / 23 | 453 | 1,341,205 | 20,807.6 s |
| mistral5 | kuna+llm | 210/250 | 66 / 88 / 45 / 11 | 331 | 1,061,329 | 15,814.7 s |

Counts by round show the first match per case. Round 0 is the Kuna baseline. Summed case time includes concurrent requests. See the JSON summary for timeout and token-coverage counts.

## Cascade replay

Each later model starts from Kuna's output and runs only on cases without an exact match. Token counts measure inference budget.

Kuna → Mistral 5 Nano (3) → Qwen4 (2) achieved 217/250 exact matches with 407 model calls and 1,321,702 tokens. Kuna → Mistral 5 Nano (3) achieved 210/250 at a budget of at most 1.1 million tokens.

[Method and reproduction commands](STAGE3_PILOT.md#full-scale-benign-follow-up) · [Summary](stage3/full-summary.json) · [All cascade budgets](stage3/cascades.json)

### Most matches for each model order

| Setup after Kuna | Matches | Model calls | Tokens |
|---|---:|---:|---:|
| Kuna | 66/250 | 0 | 0 |
| Kuna → Gemma (3) | 125/250 | 463 | 1,274,331 |
| Kuna → Mistral 5 Nano (3) | 210/250 | 331 | 1,061,329 |
| Kuna → Qwen4 (3) | 173/250 | 414 | 1,331,463 |
| Kuna → Gemma (3) → Mistral 5 Nano (3) | 214/250 | 709 | 2,074,978 |
| Kuna → Gemma (2) → Qwen4 (3) | 184/250 | 643 | 1,946,369 |
| Kuna → Mistral 5 Nano (3) → Gemma (3) | 214/250 | 446 | 1,351,306 |
| Kuna → Mistral 5 Nano (3) → Qwen4 (2) | 217/250 | 407 | 1,321,702 |
| Kuna → Qwen4 (3) → Gemma (2) | 184/250 | 562 | 1,721,790 |
| Kuna → Qwen4 (2) → Mistral 5 Nano (3) | 217/250 | 524 | 1,699,424 |
| Kuna → Gemma (1) → Mistral 5 Nano (3) → Qwen4 (2) | 217/250 | 542 | 1,665,868 |
| Kuna → Gemma (1) → Qwen4 (2) → Mistral 5 Nano (3) | 217/250 | 641 | 1,991,696 |
| Kuna → Mistral 5 Nano (3) → Gemma (1) → Qwen4 (2) | 217/250 | 444 | 1,410,989 |
| Kuna → Mistral 5 Nano (3) → Qwen4 (2) → Gemma (1) | 217/250 | 440 | 1,401,983 |
| Kuna → Qwen4 (2) → Gemma (1) → Mistral 5 Nano (3) | 217/250 | 607 | 1,907,123 |
| Kuna → Qwen4 (2) → Mistral 5 Nano (3) → Gemma (1) | 217/250 | 557 | 1,779,705 |

### Recommended stopping points

- At most one million tokens, Kuna → Mistral 5 Nano with up to two rounds matched **199/250 (79.6%)** using **900,714 tokens**.
- Kuna → Mistral 5 Nano with up to three rounds matched **210/250 (84.0%)** using **1,061,329 tokens**.
- For maximum coverage, Kuna → Mistral 5 Nano (3) → Qwen4 (2) matched **217/250 (86.8%)** using **1,321,702 tokens**. Qwen4 added seven matches over Mistral.
- Adding Gemma (1) to that pair used **80,281 more tokens and 33 more calls** for the same 217 matches. Allowing three rounds per model also returned 217 matches, using 1,675,999 tokens.
- Qwen4 (2) → Mistral 5 Nano (3) matched the same 217 cases at **1,699,424 tokens**. Mistral (3) → Gemma (3) reached 214 matches at 1,351,306 tokens.

## Live candidate handoff validation

The live test reuses the same 250 cases, verifier, per-call cap of 1,536 tokens, and full-address assembly prompt. It runs a shared prefix of Kuna → Mistral (up to 3 rounds) → Qwen4 (up to 2) → Gemma (up to 1). Every model receives the preceding stage's latest compilable candidate and compiler feedback. A compile failure records diagnostics and preserves the last compilable candidate. Truncation and timeout consume a round. An exact match stops further calls on that case.

The report compares Mistral with one, two, and three rounds, the Qwen4 fallback with one or two rounds, and the Gemma extension. The shared prefix makes the fallback measurements paired within this live run. The earlier replay measurements used independently generated outputs and can differ because of decoding variation as well as the updated prompt context.

Run the full validation against the configured Spark services.

```sh
bash scripts/run_stage3_handoff.sh
```

The runner keeps restartable per-case checkpoints under `runs/stage3-handoff/` and writes `RESULTS.md` after all three stages validate.

[Measured live handoff results](STAGE3_HANDOFF.md)
