# Stage 3 live model handoff

250 benign GCC cases. The verifier compares objdump instruction text.

| Stopping point | Matches | Calls | Reported tokens | Calls with usage | Summed request time |
|---|---:|---:|---:|---:|---:|
| Kuna → mistral5 (1) | 162/250 | 184 | 618,374 | 184 | 9,009.6 s |
| Kuna → mistral5 (2) | 189/250 | 272 | 932,734 | 272 | 14,180.8 s |
| Kuna → mistral5 (3) | 199/250 | 333 | 1,152,285 | 333 | 17,917.3 s |
| Kuna → mistral5 (3) → qwen4 (1) | 202/250 | 384 | 1,339,281 | 384 | 21,122.0 s |
| Kuna → mistral5 (3) → qwen4 (2) | 202/250 | 432 | 1,518,930 | 432 | 24,171.9 s |
| Kuna → mistral5 (3) → qwen4 (2) → gemma (1) | 203/250 | 480 | 1,648,146 | 480 | 25,366.9 s |
