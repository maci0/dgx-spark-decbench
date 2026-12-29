# Stage 4 · Paired Codex and Mistral refinement

Same 250 benign GCC cases, Kuna seed, and exact-disassembly verifier. The runners and generation limits differ.

| Runner | Round cap | Exact matches | Calls | Reported tokens | Calls with usage | Summed request time | Tool actions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Codex | 1 | 235/250 | 184 | 2,456,382 | 184 | 1,560.2 s | 0 |
| Codex | 2 | 237/250 | 199 | 2,653,881 | 199 | 1,665.8 s | 0 |
| Codex | 3 | 238/250 | 212 | 2,824,467 | 212 | 1,816.0 s | 0 |
| Mistral 5 Nano | 1 | 162/250 | 184 | 618,374 | 184 | 9,009.6 s | 0 |
| Mistral 5 Nano | 2 | 189/250 | 272 | 932,734 | 272 | 14,180.8 s | 0 |
| Mistral 5 Nano | 3 | 199/250 | 333 | 1,152,285 | 333 | 17,917.3 s | 0 |

At three rounds, Codex uniquely matched 39 cases and Mistral uniquely matched 0.
