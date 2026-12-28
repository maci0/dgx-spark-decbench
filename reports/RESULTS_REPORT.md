# DecBench 14-Arm DGX Spark Experiment Report: NVFP4 / MXFP4 / Sub-2-Bit / Looped & Dense Models

*Generated: 2026-12-28 18:50:41 +08 | Total DecBench Evaluations: 3,500 / 3,500 across 14 model arms*

## 1. Executive Summary

This study benchmarks **14 model configurations** on the official **DecBench 250-function sample-set** (`Noelo-Lab/decbench`, 223 stripped & anonymized binaries spanning 38 projects, 3 optimization levels `O0`/`O2-noinline`/`O2`, and 3 architectures `ELF64-x86-64`/`ELF32-ARM`/`PE32-i386`) across two dedicated **NVIDIA DGX Spark (GB10 Blackwell SM121, 128 GB unified memory)** systems (`spark1` and `spark2`).

Every arm runs with its **highest native context window** (up to **1,048,576 tokens**) and optimal quantized serving recipe (**NVFP4**, **MXFP4 SM121 Humming**, **1.45 bpp Neutrino-2**, and **1.0 bpp LittleBit-2**) under an identical, read-only static-inspection DecBench manual-decompilation agent harness (20-turn, 600s deadline, no malware execution), with live GPU power/memory/utilization telemetry sampled every 5 seconds.

### Pareto Frontier Winners (Local DGX Spark TCO $/Task vs DecBench Union %)

| Pareto Role | Model Arm | Union % | GED=0 % | Type=1 % | Byte=1 % | Time Spent | GPU-s / Task | Local TCO $/Task | Local TCO $/Solved | Wh / Task |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Lowest Cost / Task** | **Qwen4-35B-A3B LB2 (1.0 bpp QAT)** | **1.2%** | 1.2% | 0.0% | 0.0% | 57m 34s | 13.8s | $0.00122 | **$0.1020** | 0.372 |
| **Best Cost / Solved** | **Gemma-4-26B-A4B NVFP4 (MoE)** | **26.4%** | 22.8% | 3.6% | 3.6% | 1h 35m | 22.8s | $0.00201 | **$0.0076** | 0.531 |
| **High-Accuracy Sweet Spot** | **Qwen4-35B-A3B (NVFP4)** | **35.6%** | 32.4% | 7.2% | 4.4% | 6h 00m | 86.4s | $0.00759 | **$0.0213** | 1.857 |
| **Accuracy Leader** | **Mistral 5 Nano 95B-A7B (MXFP4 + E32/MTP-3)** | **38.0%** | 34.0% | 8.4% | 8.0% | 7h 49m | 112.6s | $0.00993 | **$0.0261** | 2.682 |

## 2. Headline DecBench Accuracy & Cost-per-Task Results (All 14 Arms, Ranked by Union %)

| Rank | Model Arm | Pareto | Completed | Max Context | Union % | GED=0 % | Type=1 % | Byte=1 % | Code % | Recompiled % | Time Spent | Wall / Task | GPU-s / Task | Out Tok / Task | Wh / Task | Local TCO $/Task | Local TCO $/Solved | Cloud $/Solved | Rel $/Solved (vs Dory 1x) |
|---:|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Mistral 5 Nano 95B-A7B (MXFP4 + E32/MTP-3)** | YES | 250/250 | 1024K | **38.0%** | 34.0% | 8.4% | 8.0% | 79.6% | 43.6% | 7h 49m | 447.4s | 112.6s | 13250 | 2.682 | $0.00993 | **$0.0261** | $0.1235 | 0.72× |
| 2 | **Qwen4-35B-A3B (NVFP4)** | YES | 250/250 | 1024K | **35.6%** | 32.4% | 7.2% | 4.4% | 85.6% | 51.2% | 6h 00m | 332.5s | 86.4s | 7252 | 1.857 | $0.00759 | **$0.0213** | $0.1012 | 0.58× |
| 3 | **Qwen4-35B-A3B NVFP4 (MTP-3 Spec)** |  | 250/250 | 1024K | **32.8%** | 29.2% | 6.4% | 5.6% | 89.2% | 50.0% | 6h 05m | 342.6s | 87.7s | 7308 | 1.826 | $0.00769 | **$0.0234** | $0.1114 | 0.64× |
| 4 | **Qwen3.8-27B Dense NVFP4 (DSpark-7)** |  | 250/250 | 256K | **27.2%** | 23.6% | 5.2% | 6.0% | 73.2% | 31.6% | 9h 05m | 510.7s | 130.9s | 10539 | 3.122 | $0.01154 | **$0.0424** | $0.2006 | 1.16× |
| 5 | **Gemma-4-26B-A4B NVFP4 (MoE)** | YES | 250/250 | 256K | **26.4%** | 22.8% | 3.6% | 3.6% | 81.2% | 57.6% | 1h 35m | 134.0s | 22.8s | 1498 | 0.531 | $0.00201 | **$0.0076** | $0.0360 | 0.21× |
| 6 | **Inkling-2-Mini 26B NVFP4 (3x Looped + DSpark)** |  | 250/250 | 1024K | **22.8%** | 19.6% | 5.6% | 4.4% | 59.2% | 29.6% | 7h 48m | 447.9s | 112.5s | 10422 | 2.626 | $0.00991 | **$0.0435** | $0.2057 | 1.19× |
| 7 | **Qwopus3.6-27B-Coder NVFP4 (MTP-3)** |  | 250/250 | 256K | **22.0%** | 20.0% | 4.0% | 3.2% | 70.4% | 33.2% | 6h 29m | 369.7s | 93.4s | 4590 | 2.260 | $0.00824 | **$0.0374** | $0.1769 | 1.03× |
| 8 | **Nemotron-3.5-Lightning 30B-A3B NVFP4 (DSpark-3)** |  | 250/250 | 1024K | **20.0%** | 16.4% | 4.8% | 1.6% | 79.2% | 34.4% | 2h 50m | 233.6s | 41.0s | 7300 | 1.075 | $0.00363 | **$0.0181** | $0.0854 | 0.50× |
| 9 | **Dory2.0-4B NVFP4 (3x Loop)** |  | 250/250 | 256K | **16.8%** | 15.6% | 3.2% | 1.2% | 66.4% | 20.8% | 6h 02m | 510.3s | 87.1s | 9334 | 2.134 | $0.00769 | **$0.0457** | $0.2161 | 1.25× |
| 10 | **Neutrino-2 26.4B (1.45 bpp)** |  | 250/250 | 128K | **16.0%** | 15.2% | 2.4% | 2.0% | 54.4% | 24.8% | 11h 05m | 474.0s | 159.8s | 6294 | 4.059 | $0.01412 | **$0.0883** | $0.4162 | 2.42× |
| 11 | **Dory2.0-4B NVFP4 (2x Loop)** |  | 250/250 | 256K | **15.6%** | 12.8% | 3.6% | 0.4% | 69.6% | 18.4% | 5h 09m | 441.2s | 74.3s | 10085 | 1.795 | $0.00655 | **$0.0420** | $0.1984 | 1.15× |
| 12 | **Dory2.0-4B NVFP4 (4x Loop)** |  | 250/250 | 256K | **14.8%** | 12.8% | 2.4% | 2.0% | 61.2% | 19.2% | 6h 11m | 527.5s | 89.0s | 9144 | 2.198 | $0.00786 | **$0.0531** | $0.2507 | 1.46× |
| 13 | **Dory2.0-4B NVFP4 (1x Loop)** |  | 250/250 | 256K | **11.2%** | 9.6% | 2.4% | 0.0% | 66.0% | 16.4% | 3h 13m | 273.5s | 46.5s | 11648 | 1.002 | $0.00409 | **$0.0365** | $0.1731 | 1.00× |
| 14 | **Qwen4-35B-A3B LB2 (1.0 bpp QAT)** | YES | 250/250 | 32K | **1.2%** | 1.2% | 0.0% | 0.0% | 3.2% | 0.4% | 57m 34s | 13.8s | 13.8s | 759 | 0.372 | $0.00122 | **$0.1020** | $0.4797 | 2.80× |

## 3. Focused Scientific Comparisons

### 3.1 NVIDIA Dory2.0-4B-NVFP4 Latent-Recurrence Loop Scaling (1x → 4x) & Looped-Model Head-to-Head

| Model Arm | Effective Layers | Loop Spec | Union % | GED=0 % | Type=1 % | Byte=1 % | Recompiled % | GPU-s / Task | Local TCO $/Task | Local TCO $/Solved |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dory2.0-4B NVFP4 (1x Loop)** | 52 | None | **11.2%** | 9.6% | 2.4% | 0.0% | 16.4% | 46.5s | $0.00409 | $0.0365 |
| **Dory2.0-4B NVFP4 (2x Loop)** | 76 | loop_draft | **15.6%** | 12.8% | 3.6% | 0.4% | 18.4% | 74.3s | $0.00655 | $0.0420 |
| **Dory2.0-4B NVFP4 (3x Loop)** | 100 | loop_draft | **16.8%** | 15.6% | 3.2% | 1.2% | 20.8% | 87.1s | $0.00769 | $0.0457 |
| **Dory2.0-4B NVFP4 (4x Loop)** | 124 | loop_draft | **14.8%** | 12.8% | 2.4% | 2.0% | 19.2% | 89.0s | $0.00786 | $0.0531 |
| **Inkling-2-Mini 26B NVFP4 (3x Looped + DSpark)** | 3× looped (26.4B / 5.4B eff.) | DSpark-8 | **22.8%** | 19.6% | 5.6% | 4.4% | 29.6% | 112.5s | $0.00991 | $0.0435 |

### 3.2 Quantization Cliff: 4-Bit NVFP4 vs 1.45 bpp (Neutrino-2) vs 1.0 bpp (LittleBit-2)

| Model Arm | Effective Precision | Footprint | Union % | GED=0 % | Code % | GPU-s / Task | Local TCO $/Task | Local TCO $/Solved |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B (NVFP4)** | 4.0 bpp NVFP4 | ~22 GB | **35.6%** | 32.4% | 85.6% | 86.4s | $0.00759 | $0.0213 |
| **Qwen4-35B-A3B NVFP4 (MTP-3 Spec)** | 4.0 bpp NVFP4 + MTP-3 | ~23 GB | **32.8%** | 29.2% | 89.2% | 87.7s | $0.00769 | $0.0234 |
| **Neutrino-2 26.4B (1.45 bpp)** | 1.45 bpp Fermion | 4.8 GB | **16.0%** | 15.2% | 54.4% | 159.8s | $0.01412 | $0.0883 |
| **Qwen4-35B-A3B LB2 (1.0 bpp QAT)** | 1.0 bpp LittleBit-2 QAT | ~8.5 GB | **1.2%** | 1.2% | 3.2% | 13.8s | $0.00122 | $0.1020 |

### 3.3 Dense 27B vs Sparse MoE (3B–7B Active) & Speculative Decoding on GB10

| Model Arm | Architecture | Speculative Decoding | Agg tok/s | Union % | Byte=1 % | GPU-s / Task | Local TCO $/Solved |
|---|---|---|---:|---:|---:|---:|---:|
| **Mistral 5 Nano 95B-A7B (MXFP4 + E32/MTP-3)** | 95.2B-A7B MoE (MXFP4) | E32 / MTP-3 | 117.6 | **38.0%** | 8.0% | 112.6s | $0.0261 |
| **Qwen4-35B-A3B (NVFP4)** | 35B-A3B MoE (NVFP4) | None (plain decode) | 83.9 | **35.6%** | 4.4% | 86.4s | $0.0213 |
| **Qwen4-35B-A3B NVFP4 (MTP-3 Spec)** | 35B-A3B MoE (NVFP4) | Bundled MTP-3 (EAGLE) | 83.3 | **32.8%** | 5.6% | 87.7s | $0.0234 |
| **Gemma-4-26B-A4B NVFP4 (MoE)** | 25.2B-A3.8B MoE (NVFP4) | None (Marlin MoE) | 65.6 | **26.4%** | 3.6% | 22.8s | $0.0076 |
| **Nemotron-3.5-Lightning 30B-A3B NVFP4 (DSpark-3)** | 30B-A3B Mamba-2 + MoE | DSpark-3 (mean ~3.0 accept) | 178.2 | **20.0%** | 1.6% | 41.0s | $0.0181 |
| **Qwen3.8-27B Dense NVFP4 (DSpark-7)** | 27B Dense (NVFP4) | RadixArk DSpark-7 (draft=8) | 80.5 | **27.2%** | 6.0% | 130.9s | $0.0424 |
| **Qwopus3.6-27B-Coder NVFP4 (MTP-3)** | 27B Dense Coder (NVFP4) | Bundled MTP-3 (~80% accept) | 49.1 | **22.0%** | 3.2% | 93.4s | $0.0374 |

### 3.4 Reasoning-Effort & Runtime Tuning Ablations (Archived Pilot Runs)

Multiple frontier reasoning models defaulted to excessive thinking budgets under multi-turn tool-use loops, causing 600s deadline timeouts until tuned to concise reasoning modes (all pilot runs are preserved in `runs/_archive_*`):

- **Mistral 5 Nano (`runs/_archive_mistral5_high`):** `reasoning_effort="high"` truncated mid-thought; tuning to `"low"` + `max_tokens=16384` delivered the overall #1 score (**38.0% Union**, 8.4% Type=1, 8.0% Byte=1).
- **Gemma-4-26B-A4B (`runs/_archive_gemma4_think_on`, `runs/_archive_gemma4_unpatched_nothink`):** `enable_thinking: true` averaged 540.6s & 10,476 tokens/task (50.0% Union on overlapping pilot tasks) vs `enable_thinking: false` (66.7% Union on the same tasks, 7×–15× faster), yielding **26.4% Union** at **`$0.00201/task` / `$0.00761/solved`** — the Pareto cost-per-solved champion. Also fixed an upstream SGLang infinite loop in `gemma4_detector.py` (`scripts/patches/gemma4_detector.py`).
- **Qwen3.8-27B Dense (`runs/_archive_qwen38_xhigh`):** Default `reasoning_effort="xhigh"` hit 600s deadlines on 12/12 pilot tasks (8.3% Union); switching to `reasoning_effort="low"` cut smoke-test latency 2.8× and restored full multi-turn submissions.
- **Inkling-2-Mini (`runs/_archive_inkling2_effort_high`, `runs/_archive_inkling2_effort_07`):** Default `reasoning_effort=0.9` yielded 6.2% Union (69% `no_code`); tuning to `0.4` + no-think recovery boosted it to **22.8% Union**.
- **Neutrino-2 (`runs/_archive_neutrino2_high_p8`):** `--effort high --parallel 8` caused 90% timeouts; Fermion's default `--effort medium --parallel 3` restored **16.0% Union**.

### 3.5 Overnight Dual-Spark Multi-Model Loops & Practical Decompilation Recommendations

Because binary decompilation has a free automatic verifier (recompile candidate C with `gcc`/`clang`, disassemble with `objdump`, and diff assembly/CFG against the target binary), running complementary models overnight on dual DGX Sparks substantially outperforms single-pass or same-model repeated sampling:

| Overnight Strategy (250 functions) | Union % | Exact Byte=1 % | Compiles Cleanly % | Total GPU Time | Notes |
|---|---:|---:|---:|---:|---|
| **Gemma-4 26B (Fast 1.5h Pass)** | **26.4%** (66/250) | 3.6% (9) | 57.6% (144) | 1h 35m | Fastest single pass; #1 clean recompile rate |
| **Qwen4-35B-A3B (Single Pass)** | **35.6%** (89/250) | 4.4% (11) | 51.2% (128) | 6h 00m | Best ARM32 & O2 single model |
| **Mistral 5 Nano (Best Single)** | **38.0%** (95/250) | 8.0% (20) | 43.6% (109) | 7h 49m | #1 single-pass Union, Type=1 & Byte=1 |
| **Qwen4 Pass@2 (Plain + MTP-3)** | **40.0%** (100/250) | 7.2% (18) | 65.2% (163) | 12h 05m | Same-family repeated sampling baseline |
| **Dual-Spark Pair (Mistral5 + Qwen4)** | **46.0%** (115/250) | 8.8% (22) | 62.8% (157) | 13h 49m | Best 2-model parallel overnight run (~7.8h wall) |
| **3-Model Fast+Heavy (Gemma4 + Qwen4 + Mistral5)** | **46.8%** (117/250) | 8.8% (22) | 78.0% (195) | 15h 24m | Recommended overnight pipeline: 78.0% compiles |
| **3-Model Max (Mistral5 + Qwen4 + Qwen3.8)** | **47.6%** (119/250) | 9.2% (23) | 64.4% (161) | 22h 55m | Highest 3-way Union & exact Byte=1 (9.2%) |
| **Top-5 Oracle Ensemble** | **48.8%** (122/250) | 9.6% (24) | 80.8% (202) | 32h 19m | Upper bound across 5 diverse families |

**Recommended Overnight Workflow on Dual DGX Sparks:**
1. **Fast First Pass (`Gemma-4-26B-A4B NVFP4`, ~1h 35m):** Lowest cost per solved function (`$0.0076`) and #1 compilable-C rate (`57.6%`); clears easy/medium functions immediately and produces a clean compiling scaffold.
2. **Parallel Heavy Hitters (~6–8h overnight):** Run **`Mistral 5 Nano 95B-A7B` (`reasoning_effort="low"`)** on `spark1` and **`Qwen4-35B-A3B NVFP4`** on `spark2`. Cross-family diversity jumps Union coverage from **38.0% → 46.0% (+8.0pp)** (beating same-family Qwen4 Pass@2 at 40.0%) and reaches **78.0% compilable C** combined with Gemma-4.
3. **Verifier-Guided Refinement Loop:** Feed compiler diagnostics and `objdump` assembly diffs of the best compiling candidate back into `Mistral 5 Nano` / `Qwen4` for iterative refinement until the disassembly diff converges, reserving **`Qwen3.8-27B Dense (DSpark-7)`** (#2 exact `Byte=1` at 6.0%) as a tie-breaker on stubborn functions.

## 4. Token, Throughput, Cache & Power Telemetry

| Model Arm | Host | Engine | Mean Prompt Tok | Cached Tok (Hit %) | Mean Output Tok | Est. Reasoning Tok | Mean Turns | Tool Calls | Agg Decode tok/s | Mean GPU W | Peak Mem (GiB) | Elec $/Task |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Mistral5 Nano** | spark1 | vllm-mistral5-sm121 | 109327 | 0 (0.0%) | 13250 | 12128 | 5.58 | 11.65 | 117.6 | 50.7 W | 100.6 | $0.000402 |
| **Qwen4-35B-A3B** | spark1 | sglang | 100185 | 0 (0.0%) | 7252 | 6153 | 5.56 | 8.80 | 83.9 | 42.3 W | 121.1 | $0.000279 |
| **Qwen4 MTP-3** | spark1 | sglang-mtp3 | 109298 | 0 (0.0%) | 7308 | 6043 | 5.71 | 8.92 | 83.3 | 39.9 W | 108.0 | $0.000274 |
| **Qwen3.8 27B** | spark1 | sglang-dspark | 36592 | 0 (0.0%) | 10539 | 9866 | 4.09 | 6.25 | 80.5 | 50.8 W | 106.5 | $0.000468 |
| **Gemma4 26B** | spark2 | sglang-gemma4 | 89138 | 0 (0.0%) | 1498 | 24 | 7.26 | 6.99 | 65.6 | 48.7 W | 102.5 | $0.000080 |
| **Inkling2 Mini** | spark2 | sglang-inkling2-dspark | 194418 | 0 (0.0%) | 10422 | 9332 | 10.92 | 12.49 | 92.6 | 49.0 W | 64.5 | $0.000394 |
| **Qwopus3.6 Coder** | spark2 | sglang-mtp3 | 284300 | 0 (0.0%) | 4590 | 3937 | 13.43 | 14.36 | 49.1 | 52.1 W | 103.2 | $0.000339 |
| **Nemotron 3.5** | spark2 | vllm-nemotron35-dspark | 143652 | 0 (0.0%) | 7300 | 4322 | 14.10 | 13.49 | 178.2 | 59.4 W | 113.7 | $0.000161 |
| **Dory2 3x** | spark2 | vllm-dory2 | 26070 | 0 (0.0%) | 9334 | 8610 | 3.61 | 2.20 | 107.2 | 53.2 W | 110.9 | $0.000320 |
| **Neutrino-2** | spark1 | fermion-serve | 273852 | 206551 (75.4%) | 6294 | 4669 | 13.96 | 15.56 | 39.4 | 56.4 W | 49.4 | $0.000609 |
| **Dory2 2x** | spark2 | vllm-dory2 | 26474 | 0 (0.0%) | 10085 | 9198 | 3.52 | 1.92 | 135.8 | 52.0 W | 111.2 | $0.000269 |
| **Dory2 4x** | spark2 | vllm-dory2 | 26167 | 0 (0.0%) | 9144 | 8519 | 3.64 | 2.32 | 102.7 | 53.9 W | 111.1 | $0.000330 |
| **Dory2 1x** | spark2 | vllm-dory2 | 33971 | 0 (0.0%) | 11648 | 10432 | 4.22 | 2.46 | 250.3 | 42.5 W | 111.2 | $0.000150 |
| **Qwen4 LB2 1-bit** | spark1 | lb2-rust-cuda-mtp3 | 1394 | 0 (0.0%) | 759 | 0 | 1.00 | 1.00 | 55.0 | 62.0 W | 107.9 | $0.000056 |

## 5. Stratified Accuracy: Optimization Level & Architecture

### By Optimization Level (Union %)

| Model Arm | O0 (n=100) | O2-noinline (n=100) | O2 (n=50) |
|---|---:|---:|---:|
| **Mistral5 Nano** | 61.0% | 19.0% | 30.0% |
| **Qwen4-35B-A3B** | 54.0% | 19.0% | 32.0% |
| **Qwen4 MTP-3** | 51.0% | 14.0% | 34.0% |
| **Qwen3.8 27B** | 44.0% | 15.0% | 18.0% |
| **Gemma4 26B** | 43.0% | 13.0% | 20.0% |
| **Inkling2 Mini** | 33.0% | 15.0% | 18.0% |
| **Qwopus3.6 Coder** | 32.0% | 13.0% | 20.0% |
| **Nemotron 3.5** | 29.0% | 10.0% | 22.0% |
| **Dory2 3x** | 29.0% | 6.0% | 14.0% |
| **Neutrino-2** | 25.0% | 8.0% | 14.0% |
| **Dory2 2x** | 20.0% | 9.0% | 20.0% |
| **Dory2 4x** | 21.0% | 8.0% | 16.0% |
| **Dory2 1x** | 16.0% | 7.0% | 10.0% |
| **Qwen4 LB2 1-bit** | 1.0% | 1.0% | 2.0% |

### By Binary Format / Architecture (Union %)

| Model Arm | ELF64-x86-64 (n=158) | ELF32-ARM (n=84) | PE32-i386 (n=8) |
|---|---:|---:|---:|
| **Mistral5 Nano** | 29.1% | 53.6% | 50.0% |
| **Qwen4-35B-A3B** | 25.3% | 54.8% | 37.5% |
| **Qwen4 MTP-3** | 23.4% | 48.8% | 50.0% |
| **Qwen3.8 27B** | 19.0% | 42.9% | 25.0% |
| **Gemma4 26B** | 18.4% | 42.9% | 12.5% |
| **Inkling2 Mini** | 15.2% | 35.7% | 37.5% |
| **Qwopus3.6 Coder** | 15.2% | 35.7% | 12.5% |
| **Nemotron 3.5** | 14.6% | 32.1% | 0.0% |
| **Dory2 3x** | 8.9% | 32.1% | 12.5% |
| **Neutrino-2** | 10.1% | 28.6% | 0.0% |
| **Dory2 2x** | 10.1% | 27.4% | 0.0% |
| **Dory2 4x** | 6.3% | 30.9% | 12.5% |
| **Dory2 1x** | 7.6% | 19.1% | 0.0% |
| **Qwen4 LB2 1-bit** | 0.6% | 2.4% | 0.0% |

## 6. Comparison Against Official DecBench Sample-Set Baselines

| Rank | Decompiler / Model | Version / Quant | Union % | GED=0 % | Type=1 % | Byte=1 % |
|---:|---|---|---:|---:|---:|---:|
| 1 | codex | gpt-6-astra (0.155.1) | 70.0% | 52.8% | 49.6% | 13.2% |
| 2 | psalms | refine6t | 67.6% | 52.4% | 24.8% | 22.4% |
| 3 | claude-code | claude-opus-4-8 (2.1.217) | 64.4% | 54.0% | 26.4% | 7.6% |
| 4 | kuna | 1.1023 | 52.4% | 47.2% | 14.8% | 1.6% |
| 5 | similarity | 5f5f7bfe7bf | 52.0% | 48.4% | 8.4% | 2.4% |
| 6 | angr | 10.0.9 | 38.4% | 28.8% | 12.0% | 3.6% |
| 7 | **Mistral 5 Nano 95B-A7B (MXFP4 + E32/MTP-3)** *(this study)* | Native | 38.0% | 34.0% | 8.4% | 8.0% |
| 8 | **Qwen4-35B-A3B (NVFP4)** *(this study)* | NVFP4 | 35.6% | 32.4% | 7.2% | 4.4% |
| 9 | ida | 950 | 35.6% | 29.2% | 9.2% | 1.6% |
| 10 | glaurung | git-fb4ee6ba | 34.8% | 28.4% | 10.0% | 1.6% |
| 11 | **Qwen4-35B-A3B NVFP4 (MTP-3 Spec)** *(this study)* | NVFP4 | 32.8% | 29.2% | 6.4% | 5.6% |
| 12 | binja | 5.3.9757 | 31.2% | 25.6% | 8.8% | 0.4% |
| 13 | fission | 0.2.3 | 31.2% | 27.6% | 5.6% | 0.8% |
| 14 | ghidra | 12.1 | 28.4% | 22.8% | 7.2% | 1.6% |
| 15 | **Qwen3.8-27B Dense NVFP4 (DSpark-7)** *(this study)* | NVFP4/FP8 | 27.2% | 23.6% | 5.2% | 6.0% |
| 16 | **Gemma-4-26B-A4B NVFP4 (MoE)** *(this study)* | NVFP4 | 26.4% | 22.8% | 3.6% | 3.6% |
| 17 | **Inkling-2-Mini 26B NVFP4 (3x Looped + DSpark)** *(this study)* | Native | 22.8% | 19.6% | 5.6% | 4.4% |
| 18 | **Qwopus3.6-27B-Coder NVFP4 (MTP-3)** *(this study)* | NVFP4 | 22.0% | 20.0% | 4.0% | 3.2% |
| 19 | r2dec | 6.2.0-r2_6.2.6 | 22.0% | 17.6% | 7.2% | 0.4% |
| 20 | **Nemotron-3.5-Lightning 30B-A3B NVFP4 (DSpark-3)** *(this study)* | NVFP4 | 20.0% | 16.4% | 4.8% | 1.6% |
| 21 | codex@gpt-6-astra | gpt-6-astra (0.155.1) | 19.2% | 12.4% | 14.0% | 3.2% |
| 22 | reko | latest | 17.2% | 17.2% | 0.0% | 0.8% |
| 23 | **Dory2.0-4B NVFP4 (3x Loop)** *(this study)* | NVFP4/MXFP8/BF16 | 16.8% | 15.6% | 3.2% | 1.2% |
| 24 | **Neutrino-2 26.4B (1.45 bpp)** *(this study)* | Fermion | 16.0% | 15.2% | 2.4% | 2.0% |
| 25 | revng | 20261210-79e6304 | 16.0% | 13.6% | 3.2% | 0.0% |
| 26 | **Dory2.0-4B NVFP4 (2x Loop)** *(this study)* | NVFP4/MXFP8/BF16 | 15.6% | 12.8% | 3.6% | 0.4% |
| 27 | **Dory2.0-4B NVFP4 (4x Loop)** *(this study)* | NVFP4/MXFP8/BF16 | 14.8% | 12.8% | 2.4% | 2.0% |
| 28 | dewolf | v2026.7.11 | 11.6% | 5.6% | 6.4% | 0.0% |
| 29 | **Dory2.0-4B NVFP4 (1x Loop)** *(this study)* | NVFP4/MXFP8/BF16 | 11.2% | 9.6% | 2.4% | 0.0% |
| 30 | manifold | v1 | 10.8% | 10.0% | 1.2% | 2.0% |
| 31 | **Qwen4-35B-A3B LB2 (1.0 bpp QAT)** *(this study)* | LittleBit-2 | 1.2% | 1.2% | 0.0% | 0.0% |

## 7. Head-to-Head Union Solves Overlap

Cells show `both (+row_only / -col_only)` across completed functions:

| Arm | Mistral5 Nano | Qwen4-35B-A3B | Qwen4 MTP-3 | Qwen3.8 27B | Gemma4 26B | Inkling2 Mini | Qwopus3.6 Coder | Nemotron 3.5 | Dory2 3x | Neutrino-2 | Dory2 2x | Dory2 4x | Dory2 1x | Qwen4 LB2 1-bit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Mistral5 Nano** | 95 | 69 (+26/-20) | 65 (+30/-17) | 55 (+40/-13) | 54 (+41/-12) | 49 (+46/-8) | 49 (+46/-6) | 41 (+54/-9) | 33 (+62/-9) | 34 (+61/-6) | 32 (+63/-7) | 34 (+61/-3) | 26 (+69/-2) | 3 (+92/-0) |
| **Qwen4-35B-A3B** | 69 (+20/-26) | 89 | 71 (+18/-11) | 58 (+31/-10) | 59 (+30/-7) | 49 (+40/-8) | 49 (+40/-6) | 45 (+44/-5) | 41 (+48/-1) | 36 (+53/-4) | 34 (+55/-5) | 34 (+55/-3) | 26 (+63/-2) | 3 (+86/-0) |
| **Qwen4 MTP-3** | 65 (+17/-30) | 71 (+11/-18) | 82 | 56 (+26/-12) | 57 (+25/-9) | 48 (+34/-9) | 48 (+34/-7) | 46 (+36/-4) | 41 (+41/-1) | 36 (+46/-4) | 37 (+45/-2) | 34 (+48/-3) | 27 (+55/-1) | 3 (+79/-0) |
| **Qwen3.8 27B** | 55 (+13/-40) | 58 (+10/-31) | 56 (+12/-26) | 68 | 49 (+19/-17) | 44 (+24/-13) | 44 (+24/-11) | 37 (+31/-13) | 34 (+34/-8) | 30 (+38/-10) | 29 (+39/-10) | 31 (+37/-6) | 22 (+46/-6) | 3 (+65/-0) |
| **Gemma4 26B** | 54 (+12/-41) | 59 (+7/-30) | 57 (+9/-25) | 49 (+17/-19) | 66 | 37 (+29/-20) | 43 (+23/-12) | 40 (+26/-10) | 32 (+34/-10) | 29 (+37/-11) | 29 (+37/-10) | 30 (+36/-7) | 23 (+43/-5) | 3 (+63/-0) |
| **Inkling2 Mini** | 49 (+8/-46) | 49 (+8/-40) | 48 (+9/-34) | 44 (+13/-24) | 37 (+20/-29) | 57 | 38 (+19/-17) | 37 (+20/-13) | 33 (+24/-9) | 27 (+30/-13) | 28 (+29/-11) | 28 (+29/-9) | 22 (+35/-6) | 2 (+55/-1) |
| **Qwopus3.6 Coder** | 49 (+6/-46) | 49 (+6/-40) | 48 (+7/-34) | 44 (+11/-24) | 43 (+12/-23) | 38 (+17/-19) | 55 | 31 (+24/-19) | 27 (+28/-15) | 29 (+26/-11) | 25 (+30/-14) | 29 (+26/-8) | 20 (+35/-8) | 3 (+52/-0) |
| **Nemotron 3.5** | 41 (+9/-54) | 45 (+5/-44) | 46 (+4/-36) | 37 (+13/-31) | 40 (+10/-26) | 37 (+13/-20) | 31 (+19/-24) | 50 | 32 (+18/-10) | 25 (+25/-15) | 29 (+21/-10) | 29 (+21/-8) | 24 (+26/-4) | 3 (+47/-0) |
| **Dory2 3x** | 33 (+9/-62) | 41 (+1/-48) | 41 (+1/-41) | 34 (+8/-34) | 32 (+10/-34) | 33 (+9/-24) | 27 (+15/-28) | 32 (+10/-18) | 42 | 24 (+18/-16) | 26 (+16/-13) | 22 (+20/-15) | 19 (+23/-9) | 2 (+40/-1) |
| **Neutrino-2** | 34 (+6/-61) | 36 (+4/-53) | 36 (+4/-46) | 30 (+10/-38) | 29 (+11/-37) | 27 (+13/-30) | 29 (+11/-26) | 25 (+15/-25) | 24 (+16/-18) | 40 | 21 (+19/-18) | 21 (+19/-16) | 13 (+27/-15) | 2 (+38/-1) |
| **Dory2 2x** | 32 (+7/-63) | 34 (+5/-55) | 37 (+2/-45) | 29 (+10/-39) | 29 (+10/-37) | 28 (+11/-29) | 25 (+14/-30) | 29 (+10/-21) | 26 (+13/-16) | 21 (+18/-19) | 39 | 23 (+16/-14) | 22 (+17/-6) | 2 (+37/-1) |
| **Dory2 4x** | 34 (+3/-61) | 34 (+3/-55) | 34 (+3/-48) | 31 (+6/-37) | 30 (+7/-36) | 28 (+9/-29) | 29 (+8/-26) | 29 (+8/-21) | 22 (+15/-20) | 21 (+16/-19) | 23 (+14/-16) | 37 | 19 (+18/-9) | 3 (+34/-0) |
| **Dory2 1x** | 26 (+2/-69) | 26 (+2/-63) | 27 (+1/-55) | 22 (+6/-46) | 23 (+5/-43) | 22 (+6/-35) | 20 (+8/-35) | 24 (+4/-26) | 19 (+9/-23) | 13 (+15/-27) | 22 (+6/-17) | 19 (+9/-18) | 28 | 1 (+27/-2) |
| **Qwen4 LB2 1-bit** | 3 (+0/-92) | 3 (+0/-86) | 3 (+0/-79) | 3 (+0/-65) | 3 (+0/-63) | 2 (+1/-55) | 3 (+0/-52) | 3 (+0/-47) | 2 (+1/-40) | 2 (+1/-38) | 2 (+1/-37) | 3 (+0/-34) | 1 (+2/-27) | 3 |
