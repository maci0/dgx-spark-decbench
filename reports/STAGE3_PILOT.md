# Stage 3 compiler-feedback pilot

The earlier DecBench ensemble numbers come from combining completed runs. This pilot measures a separate workflow on three synthetic unsigned arithmetic functions compiled at GCC `-O0` and `-O2`.

Run the Kuna baseline locally.

```sh
python scripts/stage3_pilot.py
```

Supply `--model` and `--base-url` to add two arms using the same model and round budget. The assembly arm starts from disassembly. The Kuna arm starts from the same disassembly plus Kuna's C output, and skips inference when that output already matches. After each model call, the runner recompiles and feeds compiler errors or an instruction diff into the next round. Microagent makes one text-only call per round with a 768-token generation cap and requests reasoning effort `none`. The Qwen4 endpoint still reported reasoning tokens. Truncated answers count as incomplete rounds. The runner compiles candidates to objects and compares objdump instruction text.

A match is a disassembly-text match under this toolchain. These fixtures do not measure semantic equivalence, exact object bytes, or official DecBench Union. Compare cumulative per-case wall time and token counts alongside match rate. Timing excludes model startup and includes local verification and request overhead. Kuna-assisted cost includes the Kuna baseline for each case.

Kuna 1.1025 with GCC 16.2.1 compiled all six cases and matched two, `piecewise -O0` and `bit_count -O2`. Baseline elapsed time was about 0.51 seconds across the six cases.

The prompt uses the same instruction text as the scorer. It retains branch operands but strips the address column, so the assembly-only arm receives less control-flow context than it would from a full disassembly listing. Treat the comparison as evidence for this prompt and budget.

This command uses an OpenAI-compatible Qwen4 endpoint on loopback.

```sh
MICROAGENT_API_KEY=local python scripts/stage3_pilot.py \
  --model nvidia/Qwen4-35B-A3B-NVFP4 \
  --base-url http://127.0.0.1:8001/v1 --rounds 2
```

## Measured results

| Setup | Assembly matches | Model calls | Total tokens | Wall time |
|---|---:|---:|---:|---:|
| Kuna only | 2/6 | 0 | 0 | 0.51 s |
| Gemma 4 from assembly | 0/6 | 12 | 25,872 | 131.83 s |
| Kuna → Gemma 4 | 2/6 | 8 | 17,429 | 41.39 s |
| Qwen4 from assembly | 1/6 | 12 | 33,429 | 242.07 s |
| Kuna → Qwen4 | 3/6 | 7 | 20,033 | 150.78 s |

Kuna was the cheapest setup. Qwen4 added one match on the first call for `bounded_sum -O0` and used 40% fewer tokens when seeded with Kuna. Gemma added zero matches over Kuna. The only match gained in a second round was Qwen4 from assembly on `bit_count -O2`, which Kuna already matched.

For this pilot's exact-assembly objective, start with Kuna and call Qwen4 on mismatches. The added Qwen4 match cost about 150 seconds across the six-case suite. This single run per configuration leaves the incremental match rate and time savings uncertain on a larger or more representative set.

Raw per-round records are available for [Gemma 4](stage3/gemma.jsonl) and [Qwen4](stage3/qwen4.jsonl).

## Full-scale benign follow-up

The full corpus contains 125 generated unsigned C functions across ten arithmetic and control-flow families. Each is compiled at GCC `-O0` and `-O2`, yielding 250 evaluation cases. Cases share family templates, so these are correlated observations. The prompts retain instruction addresses in both model arms. The match metric remains GCC/objdump disassembly-text equality.

The full-scale runner uses three rounds and a 1,536-token cap with the same settings for the assembly-only and Kuna-first arms. It keeps 32 resumable shards per model and defaults to eight concurrent requests per model. Kuna alone matched 66 of 250 cases and all 250 compiled on the first baseline run.

```sh
python scripts/stage3_pilot.py --full
bash scripts/run_stage3_full.sh
```

Set `STAGE3_QWEN_ENDPOINT` and `STAGE3_GEMMA_ENDPOINT` to point to ready OpenAI-compatible endpoints if they differ from the configured Spark addresses. The runner writes per-round records and a validated summary to `runs/stage3-full/`. The summary reports the sum of case latencies. Those times include concurrent work and cannot be interpreted as elapsed sweep time or GPU occupancy.
