# Full-scale Stage 3 results

The experiment used 250 benign GCC cases per arm, with full instruction addresses in both model prompts and up to three refinement rounds per case. A match means objdump instruction-text equality.

Kuna → Qwen4 matched 173 cases (69.2%), gaining 43 matches over Qwen4 from assembly alone with 29% fewer model calls and 26% fewer reported tokens. Of the 107 matches added over Kuna alone, Qwen4 found 51 in round one, 36 in round two, and 20 in round three.

[Method and reproduction commands](STAGE3_PILOT.md#full-scale-benign-follow-up) · [Machine-readable summary](stage3/full-summary.json)

| Model | Setup | Matches | Round 0 / 1 / 2 / 3 | Calls | Tokens reported | Summed case time |
|---|---|---:|---:|---:|---:|---:|
| qwen4 | kuna | 66/250 | 66 / 0 / 0 / 0 | 0 | 0 | 43.1 s |
| qwen4 | assembly+llm | 130/250 | 0 / 58 / 50 / 22 | 584 | 1,796,080 | 26,044.0 s |
| qwen4 | kuna+llm | 173/250 | 66 / 51 / 36 / 20 | 414 | 1,331,463 | 17,910.4 s |
| gemma | kuna | 66/250 | 66 / 0 / 0 / 0 | 0 | 0 | 38.0 s |
| gemma | assembly+llm | 89/250 | 0 / 56 / 25 / 8 | 613 | 1,594,116 | 15,049.6 s |
| gemma | kuna+llm | 125/250 | 66 / 34 / 21 / 4 | 463 | 1,274,331 | 10,508.2 s |

Counts by round show the first match per case. Round 0 is the Kuna baseline. Summed case time includes concurrent requests. See the JSON summary for timeout and token-coverage counts.

## Two-model cascade replay

The replay uses the measured Kuna-first attempts at each round budget. The second model runs on cases without a match and starts from the original Kuna candidate. Each row uses the same 250 cases. This measures complementarity under an exact-match verifier. Request times come from concurrent runs and are summed as a compute proxy.

| Setup after Kuna | Round caps | Matches | Model calls | Tokens |
|---|---:|---:|---:|---:|
| Gemma | 1 | 100/250 | 184 | 491,683 |
| Qwen4 | 2 | 153/250 | 317 | 1,027,723 |
| Qwen4 | 3 | 173/250 | 414 | 1,331,463 |
| Qwen4 → Gemma | 3 + 1 | 179/250 | 491 | 1,533,122 |
| **Qwen4 → Gemma** | **3 + 2** | **184/250** | **562** | **1,721,790** |
| Qwen4 → Gemma | 3 + 3 | 184/250 | 628 | 1,887,594 |
| Gemma → Qwen4 | 3 + 3 | 184/250 | 765 | 2,278,962 |

Qwen4 with two rounds matched 153 cases on about one million tokens. For the highest observed match rate, three Qwen4 rounds followed by at most two Gemma rounds reached 73.6%. The third Gemma round consumed 165,804 tokens without adding a match. Token counts are an inference-budget proxy. Energy and dollar cost depend on the deployment.

[All replayed budgets and token Pareto flags](stage3/cascades.json). Mistral 5 Nano is in progress.
