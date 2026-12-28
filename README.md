# DecBench 14-Arm DGX Spark Benchmark

**[Interactive Visual Dashboard (GitHub Pages)](https://maci0.github.io/dgx-spark-decbench/)** · **[Full Publication Report](reports/RESULTS_REPORT.md)** · **[Methodology & SM121 Recipes](METHODOLOGY.md)**

A fully reproducible, end-to-end empirical benchmark comparing **14 quantized model configurations** on the official **DecBench 250-function binary decompilation sample-set** (`Noelo-Lab/decbench`, **3,500 total evaluations** across **80.42 active GPU-hours**), executed on dual **NVIDIA DGX Spark (GB10 Blackwell SM121, 128 GB unified memory)** systems (`spark1` and `spark2`).

## Headline 14-Arm Scoreboard (Sorted by DecBench Union %)

| Rank | Model Arm | Pareto | Max Ctx | Union % | GED=0 % | Type=1 % | Byte=1 % | Code % | Recomp % | Time Spent | Wall / Task | GPU-s / Task | Local TCO $/Task | Local TCO $/Solved |
|---:|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Mistral 5 Nano 95B-A7B (MXFP4 + E32/MTP-3)** | **YES** | 1M | **38.0%** | **34.0%** | **8.4%** | **8.0%** | 79.6% | 43.6% | 7h 49m | 447.4s | 112.6s | $0.00993 | $0.0261 |
| 2 | **Qwen4-35B-A3B (NVFP4)** | **YES** | 1M | **35.6%** | 32.4% | 7.2% | 4.4% | 85.6% | 51.2% | 6h 00m | 332.5s | 86.4s | $0.00759 | $0.0213 |
| 3 | **Qwen4-35B-A3B NVFP4 (MTP-3 Spec)** | | 1M | **32.8%** | 29.2% | 6.4% | 5.6% | **89.2%** | 50.0% | 6h 05m | 342.6s | 87.7s | $0.00769 | $0.0234 |
| 4 | **Qwen3.8-27B Dense NVFP4 (DSpark-7)** | | 256K | **27.2%** | 23.6% | 5.2% | 6.0% | 73.2% | 31.6% | 9h 05m | 510.7s | 130.9s | $0.01154 | $0.0424 |
| 5 | **Gemma-4-26B-A4B NVFP4 (MoE)** | **YES** | 256K | **26.4%** | 22.8% | 3.6% | 3.6% | 81.2% | **57.6%** | **1h 35m** | 134.0s | 22.8s | $0.00201 | **$0.0076** |
| 6 | **Inkling-2-Mini 26B NVFP4 (3x Looped + DSpark)** | | 1M | **22.8%** | 19.6% | 5.6% | 4.4% | 59.2% | 29.6% | 7h 48m | 447.9s | 112.5s | $0.00991 | $0.0435 |
| 7 | **Qwopus3.6-27B-Coder NVFP4 (MTP-3)** | | 256K | **22.0%** | 20.0% | 4.0% | 3.2% | 70.4% | 33.2% | 6h 29m | 369.7s | 93.4s | $0.00824 | $0.0374 |
| 8 | **Nemotron-3.5-Lightning 30B-A3B (DSpark-3)** | | 1M | **20.0%** | 16.4% | 4.8% | 1.6% | 79.2% | 34.4% | 2h 50m | 233.6s | 41.0s | $0.00363 | $0.0181 |
| 9 | **Dory2.0-4B NVFP4 (3x Loop)** | | 256K | **16.8%** | 15.6% | 3.2% | 1.2% | 66.4% | 20.8% | 6h 02m | 510.3s | 87.1s | $0.00769 | $0.0457 |
| 10 | **Neutrino-2 26.4B (1.45 bpp)** | | 128K | **16.0%** | 15.2% | 2.4% | 2.0% | 54.4% | 24.8% | 11h 05m | 474.0s | 159.8s | $0.01412 | $0.0883 |
| 11 | **Dory2.0-4B NVFP4 (2x Loop)** | | 256K | **15.6%** | 12.8% | 3.6% | 0.4% | 69.6% | 18.4% | 5h 09m | 441.2s | 74.3s | $0.00655 | $0.0420 |
| 12 | **Dory2.0-4B NVFP4 (4x Loop)** | | 256K | **14.8%** | 12.8% | 2.4% | 2.0% | 61.2% | 19.2% | 6h 11m | 527.5s | 89.0s | $0.00786 | $0.0531 |
| 13 | **Dory2.0-4B NVFP4 (1x Loop)** | | 256K | **11.2%** | 9.6% | 2.4% | 0.0% | 66.0% | 16.4% | 3h 13m | 273.5s | 46.5s | $0.00409 | $0.0365 |
| 14 | **Qwen4-35B-A3B LB2 (1.0 bpp QAT)** | **YES** | 32K | **1.2%** | 1.2% | 0.0% | 0.0% | 3.2% | 0.4% | **57m 34s** | 13.8s | 13.8s | **$0.00122** | $0.1020 |

## Best Models for Overnight Decompilation Loops

Empirical complementarity across all 250 functions shows that **cross-family diversity beats repeated sampling of a single model**:

| Overnight Strategy (250 functions) | Union % | Exact Byte=1 % | Compiles Cleanly % | Total GPU Time |
|---|---:|---:|---:|---:|
| Single pass: `Gemma-4-26B-A4B NVFP4` | 26.4% | 3.6% | **57.6%** | 1h 35m |
| Single pass: `Qwen4-35B-A3B NVFP4` | 35.6% | 4.4% | 51.2% | 6h 00m |
| Single pass: `Mistral 5 Nano MXFP4` | 38.0% | 8.0% | 43.6% | 7h 49m |
| Same-family Pass@2 (`Qwen4` + `Qwen4 MTP-3`) | 40.0% | 7.2% | 65.2% | 12h 05m |
| **Dual-Spark Parallel Pair (`Mistral 5 Nano` + `Qwen4`)** | **46.0%** (+8.0pp) | 8.8% | 62.8% | 13h 49m (~7.8h wall) |
| **Recommended 3-Model Pipeline (`Gemma-4` → `Qwen4` + `Mistral 5`)** | **46.8%** | 8.8% | **78.0%** | 15h 24m (~9.3h wall) |
| **Max-Accuracy 3-Model (`Mistral 5` + `Qwen4` + `Qwen3.8-27B`)** | **47.6%** | **9.2%** | 64.4% | 22h 54m |
| Top-5 Oracle Ensemble | **48.8%** | 9.6% | **80.8%** | 32h 18m |

**Recommended Dual-Spark Overnight Workflow:**
1. **Fast First Pass (~1h 35m):** Run `Gemma-4-26B-A4B NVFP4` (`enable_thinking=false`) for the highest clean-recompilation rate (**57.6%**) and lowest cost per solved function (**$0.0076**).
2. **Parallel Heavy Hitters (~6–8h):** Run `Mistral 5 Nano 95B-A7B` (`reasoning_effort="low"`) on `spark1` and `Qwen4-35B-A3B NVFP4` on `spark2` in parallel — jumping to **46.0% Union** (+8.0pp over single best; **46.8% Union / 78.0% compiling** with Gemma-4).
3. **Verifier-Guided Refinement Loop:** Recompile candidates with GCC, disassemble with `objdump`, and feed compiler errors + assembly diffs back into `Mistral 5 Nano` / `Qwen4` until the diff converges. Use `Qwen3.8-27B Dense (DSpark-7)` (#2 exact `Byte=1` at 6.0%) as a tie-breaker on stubborn functions.

The [Stage 3 pilot](reports/STAGE3_PILOT.md) tests compiler feedback on synthetic fixtures, including whether seeding the model with Kuna output saves model calls.

## Live & Offline Visual Dashboard

- **GitHub Pages (Live Static Scientific Dashboard):** [https://maci0.github.io/dgx-spark-decbench/](https://maci0.github.io/dgx-spark-decbench/) (built from [docs/index.html](docs/index.html))
- **Local Interactive Server:**
  ```bash
  .venv/bin/python scripts/dashboard_server.py --host 0.0.0.0 --port 8765
  # Open http://127.0.0.1:8765
  ```

## Full 14-Arm Serving Matrix

| Arm ID | Model Checkpoint | Quant / Speculation | Host | Engine | Max Context | Key Serving Settings |
|---|---|---|---|---|---:|---|
| `mistral-5-nano-mxfp4` | `mistralai/NemoChonk-Nano-95B-A7B-Preview` | MXFP4 SM121 Humming + E32/MTP-3 | `spark1` | `vllm-omni` (`tonyd2wild` SM121 recipe) | `1,048,576` (1M) | `reasoning_effort="low"`, `max_tokens=16384`, `VARIANT=E32` |
| `qwen4-35b-a3b-nvfp4` | `nvidia/Qwen4-35B-A3B-NVFP4` | NVFP4/FP8 ModelOpt (plain) | `spark1` | `lmsysorg/sglang:dev-cu13` | `1,048,576` (1M) | `temp=1.0`, `top_p=0.95`, `top_k=20`, `qwen4` parsers |
| `qwen4-35b-a3b-nvfp4-mtp3` | `nvidia/Qwen4-35B-A3B-NVFP4` | NVFP4/FP8 + bundled MTP-3 | `spark1` | `lmsysorg/sglang:dev-cu13` | `1,048,576` (1M) | `EAGLE`, `steps=3`, `draft=4` |
| `qwen3.8-27b-nvfp4-dspark` | `nvidia/Qwen3.8-27B-NVFP4` | NVFP4 Dense 27B + `RadixArk/Qwen3.8-27B-DSpark` | `spark1` | `lmsysorg/sglang:dev-cu13` | `262,144` (256K) | `DSPARK` (`num-draft-tokens=8`), `reasoning_effort="low"`, `qwen3_coder` tools |
| `gemma-4-26b-a4b-nvfp4` | `nvidia/Gemma-4-26B-A4B-NVFP4` | NVFP4 128-expert MoE (Marlin) | `spark2` | `lmsysorg/sglang:dev-cu13` + [gemma4_detector.py](scripts/patches/gemma4_detector.py) | `262,144` (256K) | `enable_thinking=false`, `top_k=64`, `--moe-runner-backend marlin` |
| `inkling-2-mini-nvfp4` | `thinkingmachines/Inkling-2-Mini` | 3× Looped NVFP4/MXFP8 + DSpark-8 | `spark2` | `lmsysorg/sglang:dev-cu13` | `1,048,576` (1M) | `reasoning_effort=0.4`, `max_tokens=16384`, no-think recovery |
| `qwopus-3.6-27b-coder-nvfp4` | `maci0/Qwopus3.6-27B-Coder-abliterated-NVFP4` | NVFP4 Dense 27B Coder + MTP-3 | `spark2` | `lmsysorg/sglang:dev-cu13` | `262,144` (256K) | `--tool-call-parser qwen`, `--reasoning-parser qwen3`, EAGLE MTP-3 |
| `nemotron-3.5-lightning-30b-a3b-nvfp4` | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` | NVFP4 Marlin MoE + Mamba-2 + DSpark-3 | `spark2` | `vllm/vllm-openai:v0.27.1` | `1,048,576` (1M) | Official NVIDIA DGX Spark recipe, FP8 KV cache, DSpark-3 |
| `dory2-4b-nvfp4-1x..4x` | `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4` | NVFP4 1×/2×/3×/4× loops (52L–124L) | `spark2` | `vLLM Dory2` (`fladhak/vllm@dory2-rebase-20261103`) | `262,144` (256K) | `per_loop` KV cache + lossless `loop_draft` for 2×–4× |
| `neutrino-2` | `FermionResearch/Neutrino-2` + Draft | 1.45 bpp (4.8 GB) + FP16 KV | `spark1` | `fermion serve` | `131,072` (128K) | `--effort medium --parallel 3 --api-key EMPTY` |
| `qwen4-35b-a3b-lb2-1bit` | `maci0` Qwen4 LittleBit-2 `v10-stage1` | 1.0 bpp QAT (~8.5 GB) + MTP-3 | `spark1` | Rust CUDA `lb2-worker-bin` | `32,768` (32K) | Compiled from `tools/lb2_worker/src/main.rs` |

## Repository Layout & Reproduction

```bash
# 1. Fetch official DecBench dataset & pinned scoring tools (not committed due to size & malware safety)
git clone https://github.com/Noelo-Lab/decbench vendor/decbench && git -C vendor/decbench checkout 5484a670c645265b449bbeb0c8fcaad7ead824b8
git clone https://github.com/Noelo-Lab/rust-joern vendor/rust-joern && git -C vendor/rust-joern checkout a8a22a970fc54931812b8b7d74239d3e4374f224

# 2. Run the full 14-arm suite (or pass WAVE=1 / WAVE=2)
./reproduce.sh

# 3. Re-aggregate saved checkpoints & regenerate reports + GitHub Pages dashboard
.venv/bin/python scripts/score_decbench.py --no-score
.venv/bin/python scripts/generate_report.py
```

All 14 arms' raw per-function records (`runs/*/records.jsonl`), official scores (`runs/*/scores.jsonl`), server probe snapshots (`runs/*/server_info.json`), and aggregated dataset (`runs/summary.json`) are committed for full auditability.

## Safety Notice

The official DecBench sample-set includes compiled-from-source malware binaries from theZoo corpus. Those binaries are excluded from this repository via `.gitignore`, and `scripts/agent_harness.py` strictly enforces read-only static inspection via an executable allowlist without ever executing or setting `+x` on any target binary.
