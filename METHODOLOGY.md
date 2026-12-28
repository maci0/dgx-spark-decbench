# Experimental Methodology & Reproducibility Specification

## 1. Benchmark Dataset: Official DecBench Sample-Set

We evaluate all **14 model arms** (3,500 total evaluations) on the frozen **DecBench `sample-set`** (`noelo-lab/decbench-dataset`), the exact 250-function slice used on the public DecBench leaderboard (`decbench.com`):

- **250 target functions across 223 stripped & anonymized binaries** (`bin_000.elf` .. `bin_222.pe`)
- **38 open-source & corpus C projects** (coreutils, openssh-portable, bash, gnutls, shadow, zlib, diffutils, libopencm3, nuttx, crazyflie, etc.)
- **3 optimization levels**: `O0` (100), `O2-noinline` (100), `O2` (50)
- **3 binary formats / ISAs**: `ELF64-x86-64` (158), `ELF32-ARM` (84), `PE32-i386` (8)

### Blinding & Contamination Prevention
Every model receives ONLY the stripped, anonymized binary copied to `./target.bin` (mode `0400`), its format/architecture, the target virtual entry address (`0x...`), a placeholder identifier (`sub_<addr>`), and a short Capstone linear disassembly hint from the entry point. Project names, original filenames, and DWARF debug information are withheld from the model and used solely during offline evaluation.

## 2. Fair Agent Harness Contract

All 13 OpenAI-compatible serving arms execute through the exact same streaming tool-calling harness (`scripts/agent_harness.py`) using DecBench's verbatim `LLM_DECOMPILE_PROMPT`:

- **Two native tools**:
  1. `inspect_binary(tool, args)`: strictly allowlisted read-only static binary tools (`objdump`, `llvm-objdump`, `arm-none-eabi-objdump`, `aarch64-linux-gnu-objdump`, `i686-w64-mingw32-objdump`, `readelf`, `nm`, `strings`, `xxd`, `od`, `file`, `size`, `c++filt`). No shell execution, no binary execution, no decompilers (`ghidra`, `ida`, `angr`, `binja`, `r2dec`, `retdec`, `reko`, `dewolf`).
  2. `submit_decompilation(decompiled_c, address_lines?)`: submits the final single-function C reconstruction (and optional 1-based line-to-address provenance JSON).
- **Turn & time budgets**: identical across all agentic arms (`max_agent_turns=20`, `function_timeout_seconds=600`, `180s` per-chunk SSE idle timeout).
- **No-think recovery**: if a reasoning turn reaches `max_tokens` (`finish_reason == "length"`) with ≥20s remaining before the 600s deadline, the harness performs a single family-aware no-think / low-effort wrap-up call (4,096-token budget) to collect the final `submit_decompilation` call cleanly.
- **1-bit non-tool baseline (`qwen4-35b-a3b-lb2-1bit`)**: evaluated via a dedicated Rust CUDA worker (`tools/lb2_worker/src/main.rs`, compiled to `lb2-worker-bin`) fed the exact same Capstone disassembly hint (`scripts/run_lb2_decbench.py`) because the `lb2` runtime does not expose an OpenAI tool-calling server.
- **Per-function checkpointing & traces**: every completed function appends a JSON record to `runs/<arm_id>/records.jsonl` and writes the full multi-turn transcript + reasoning previews + reconstructed C to `runs/<arm_id>/traces/<task_id>.json`.

## 3. Official DecBench Scoring & Parity Verification

Scoring (`scripts/score_decbench.py`) invokes `Noelo-Lab/decbench`'s exact `evaluate_decompilation` pipeline with pinned `rust-joern` (`a8a22a970fc54931812b8b7d74239d3e4374f224`) and `decbench` (`5484a670c645265b449bbeb0c8fcaad7ead824b8`):

1. **Structural Correctness (`ged`)**: Control-Flow Graph Edit Distance between official published `source_cfgs` (rebuilt via `rebuild_cfg`) and `rust-joern` CFG of reconstructed C. Perfect = `0.0`.
2. **Type Correctness (`type_match`)**: Variable/argument type recovery compared against unstripped DWARF ground truth (with `address_lines` provenance when supplied). Perfect = `1.0`.
3. **Recompilation Bytematch (`byte_match`)**: Runs DecBench's `fixup` pass, recompiles with host/cross GCC matching target architecture/format/opt level, disassembles with Capstone, normalizes relocation/branch operands, and computes assembly Jaccard similarity. Perfect = `1.0`.
   - *Compiler version note*: The upstream binaries were compiled with Ubuntu 22.04 GCC 11.4.0, whereas the local host runs Arch Linux GCC 16.2.0. All 14 arms in this study are compiled and scored with the identical local toolchain for strict apples-to-apples comparison; absolute `byte_match` values may differ slightly from upstream GCC 11.4.0 published numbers, while `ged` and `type_match` have 100% bit-for-bit parity.
4. **Union Score (`union`)**: `1` if `ged == 0.0` OR `type_match == 1.0` OR `byte_match == 1.0`, else `0`.

## 4. Hardware, Serving Recipes & Blackwell SM121 Engineering Notes

All 14 arms ran on two dedicated **NVIDIA DGX Spark** systems (`spark1` = `192.168.0.211`, `spark2` = `192.168.0.212`), each with a **GB10 Blackwell SM121 GPU and 128 GB unified LPDDR5X memory** (`121.7 GiB` addressable, ~273 GB/s bandwidth):

- **Qwen4-35B-A3B-NVFP4 (plain & MTP-3, `spark1`)**: `nvidia/Qwen4-35B-A3B-NVFP4` on `lmsysorg/sglang:dev-cu13` (`sha256:04b1f2ec...`) at full native **1,048,576 (1M) context**, `--reasoning-parser qwen4 --tool-call-parser qwen4`. The MTP-3 arm adds `--speculative-algorithm EAGLE --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4`.
- **Mistral 5 Nano 95B-A7B MXFP4 (`spark1`)**: `mistralai/NemoChonk-Nano-95B-A7B-Preview` at **1M context**. Stock `Mistral5-NemoChonk-Preview` fails on SM121 because GB10 lacks `tcgen05.mma` for CuTe MXFP4 experts; we deployed the verified `tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark` SM121 Humming `VARIANT=E32` recipe (`vllm/vllm-omni:nightly-f6e0087788a977e906200deb77e2605f5a9ca5d1`) with Triton activations, fused MTP-3 CUDA graph, and `reasoning_effort="low"`.
- **Gemma-4-26B-A4B-NVFP4 (`spark2`)**: `nvidia/Gemma-4-26B-A4B-NVFP4` at full native **262,144 (256K) context** on `lmsysorg/sglang:dev-cu13` with `--moe-runner-backend marlin` (bypassing an asymmetric w1/w3 expert scale check in default SGLang FP4 CUTLASS on SM121) and `top_k=64`, `enable_thinking=false`.
  - *Upstream SGLang parser fix*: `sglang/srt/function_call/gemma4_detector.py` contained an infinite loop in `_parse_gemma4_array` when encountering a stray `]` in array arguments (deadlocking the FastAPI event loop). We bind-mounted a unit-tested fix ([scripts/patches/gemma4_detector.py](scripts/patches/gemma4_detector.py)) read-only into the container.
- **Qwen3.8-27B-NVFP4 + DSpark-7 (`spark1`)**: `nvidia/Qwen3.8-27B-NVFP4` + `RadixArk/Qwen3.8-27B-DSpark` (`block_size=7` → `--speculative-num-draft-tokens 8` per SGLang's `gamma + 1` rule) at **256K context**, `--reasoning-parser qwen3 --tool-call-parser qwen3_coder`, tuned to `chat_template_kwargs.reasoning_effort="low"` (overriding the template's default `"xhigh"`).
- **Qwopus3.6-27B-Coder-NVFP4 (`spark2`)**: `maci0/Qwopus3.6-27B-Coder-abliterated-NVFP4` + bundled MTP-3 (`EAGLE`, `steps=3`, `draft=4`) at **256K context**, `--reasoning-parser qwen3 --tool-call-parser qwen` (JSON `<tool_call>` format matching its `chat_template.jinja`).
- **Nemotron-3.5-Lightning-30B-A3B-NVFP4 (`spark2`)**: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` + `DSpark-3` on `vllm/vllm-openai:v0.27.1` at **1M context** with FP8 KV cache per NVIDIA's official DGX Spark recipe.
- **Inkling-2-Mini 26B NVFP4 (`spark2`)**: `thinkingmachines/Inkling-2-Mini` (3× looped, 5.4B eff. active) + `DSpark-8` on `lmsysorg/sglang:dev-cu13` at **1M context**, tuned to `reasoning_effort=0.4`, `max_tokens=16384`.
- **NVIDIA Dory2.0-4B-NVFP4 1x–4x (`spark2`)**: `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4` via NVIDIA PR #69214 (`fladhak/vllm@dory2-rebase-20261103`) in `dory2-vllm-spark:cu130` at **256K context** with exact `recurrent_kv_cache_mode="per_loop"` and lossless `loop_draft` (`draft_loops=1`, 3 draft tokens) for 2x/3x/4x.
- **Neutrino-2 26.4B (`spark1`)**: `FermionResearch/Neutrino-2` + Draft (1.45 bpp, 4.8 GB) via `fermion serve --effort medium --parallel 3 --api-key EMPTY` at **131,072 (128K) context** (FP16 KV cache).
- **Qwen4-35B-A3B LittleBit-2 1.0 bpp (`spark1`)**: `v10-stage1` 1.0 bpp QAT + MTP-3 (~8.5 GB footprint) via `tools/lb2_worker/src/main.rs`.

## 5. Multi-Lens Cost per Task & Cost per Solved Task Model

Every raw physical resource quantity is persisted per task and evaluated across four transparent economic lenses (interactively adjustable in the dashboard):

1. **Measured Active GPU-Seconds (`effective_gpu_seconds_total / N`)**: computed from the merged union of active task wall intervals, so multi-worker concurrency amortizes GPU wall time without double-counting idle gaps.
2. **Local Electricity Cost (`$/task` & `Wh/task`)**: continuous 5-second `nvidia-smi` GPU wattage on `spark1`/`spark2` + 35 W system SoC/PSU overhead, integrated over active GPU-seconds at `$0.15/kWh`.
3. **Local All-In TCO (`$/task` & `$/solved task`)**: Electricity + amortized DGX Spark CapEx (`$4,000 MSRP / (3 yr × 8,760 h × 50% duty) = $0.3044/GPU-hr`).
4. **Cloud GPU Rental Equivalent & Relative Cost per Solved Task**: Dedicated cloud node reference (`$1.50/GPU-hr`) and NVIDIA's Dory 2.0 normalized metric (`Local_TCO_per_solved_task(arm) / Local_TCO_per_solved_task(Dory 1x)`).

## 6. Documented Caveats & Archived Pilots

- **Archived tuning pilots (`runs/_archive_*`)**: Before committing to final 250-task runs, pilot ablations were archived transparently for Mistral 5 Nano (`_archive_mistral5_high`), Inkling-2-Mini (`_archive_inkling2_effort_high`, `_archive_inkling2_effort_07`), Neutrino-2 (`_archive_neutrino2_high_p8`), Gemma-4-26B (`_archive_gemma4_unpatched_nothink`, `_archive_gemma4_think_on`), and Qwen3.8-27B (`_archive_qwen38_xhigh`).
- **Host CPU contention note**: During Wave 1, transient unrelated host CPU load on the orchestrator caused an ~18-minute stall affecting 5 tasks on `dory2-4b-nvfp4-3x` and 3 tasks on `neutrino-2` (`wall_seconds > 1100s`), adding a minor conservative latency penalty to those two arms' average wall time while leaving accuracy unaffected on completed tasks.
- **Models evaluated and excluded from single-Spark NVFP4**: `nvidia/Qwen3.8-Flash-Next-NVFP4` (132.7 GB weights), `nvidia/GLM-5.3-Flash-NVFP4` (321B / GB300), and `nvidia/Amazon-FMR-Ergo-NVFP4` (589 GiB / 2× GB300) exceed a single DGX Spark's 121.7 GiB unified memory budget.
