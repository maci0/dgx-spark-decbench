# Stage 3 live model handoff

250 benign GCC cases. The verifier compares objdump instruction text.

| Stopping point | Matches | Calls | Reported tokens | Calls with usage | Summed request time |
|---|---:|---:|---:|---:|---:|
| Kuna → Mistral 5 Nano (1) | 162/250 | 184 | 618,374 | 184 | 9,009.6 s |
| Kuna → Mistral 5 Nano (2) | 189/250 | 272 | 932,734 | 272 | 14,180.8 s |
| Kuna → Mistral 5 Nano (3) | 199/250 | 333 | 1,152,285 | 333 | 17,917.3 s |
| Kuna → Mistral 5 Nano (3) → Qwen4 (1) | 202/250 | 384 | 1,339,281 | 384 | 21,122.0 s |
| Kuna → Mistral 5 Nano (3) → Qwen4 (2) | 202/250 | 432 | 1,518,930 | 432 | 24,171.9 s |
| Kuna → Mistral 5 Nano (3) → Qwen4 (2) → Gemma (1) | 203/250 | 480 | 1,648,146 | 480 | 25,366.9 s |

Kuna alone matched 66/250 (26.4%). Three Mistral 5 Nano rounds raised the live result to 199/250 (79.6%). Qwen4 added three matches in its first round and zero in its second. Gemma added one more, bringing the full run to 203/250 (81.2%). The first Qwen4 round captured three of the four fallback gains at about 1.34M tokens total.

The best independent-attempt replay reached 217/250 (86.8%). The live run used fresh model generations and handed the latest compilable candidate to each fallback. Both protocols used the same benign fixtures and verifier. Codex's official DecBench Union score comes from a separate corpus and metric.

[Interactive report](https://maci0.github.io/dgx-spark-decbench/#stage3-cascades) · [Machine-readable handoff summary](stage3/handoff-summary.json)


### Spark1 queue Stage 4

The original Spark1 queue calls its standalone Mistral 5 Nano MXFP4 DecBench arm Stage 4. That run led the local arms at 38.0% Union and scored 8.0% exact byte match. The official Codex reference scored 70.0% Union and 13.2% exact byte match on DecBench. The live handoff above uses the separate benign GCC corpus. [Spark1 queue configuration](../scripts/run_spark1_queue.sh#L55)

### Stage 4 paired Codex follow-up

The follow-up runs the installed Codex CLI (0.180.0, default model with user config ignored) on the same 250 generated cases. Codex and Mistral get the same Kuna seed, addressed disassembly, compiler feedback, and up to three rounds. The runner requests that Codex answer from the prompt alone and records any tool actions. Each call starts in an empty directory with read-only sandboxing and web search disabled.

This compares deployed workflows. Codex does not share Microagent's 1,536-token generation cap. The report records token usage, request time, and paired cases each runner uniquely matches.

```sh
bash scripts/run_stage4_codex.sh
```

The completed live Mistral run provides the paired control. The Codex follow-up checkpoints cases in `runs/stage4-codex/` and writes a validated `RESULTS.md`.
