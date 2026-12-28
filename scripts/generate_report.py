#!/usr/bin/env python3
"""Generate publication-quality Markdown report and standalone HTML snapshot from runs/summary.json."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from score_decbench import aggregate_all  # noqa: E402


def fmt_usd(v: float | None, digits: int = 5) -> str:
    if v is None:
        return "—"
    return f"${v:.{digits}f}"


def fmt_dur(s: float | None) -> str:
    if s is None or s <= 0:
        return "—"
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    if h > 0:
        return f"{h}h {m:02d}m"
    return f"{m}m {int(round(s % 60))}s"


def fmt_num(v: float | None, digits: int = 2, suffix: str = "") -> str:
    if v is None:
        return "—"
    return f"{v:.{digits}f}{suffix}"


def compute_pareto_frontier(arms: list[dict]) -> list[str]:
    """Return arm_ids on the lower-cost / higher-union-accuracy Pareto frontier (Local TCO $/task vs Union %)."""
    pts = [
        (a["arm_id"], a["power_and_cost"].get("local_tco_usd_per_task"), a["metrics"].get("union_pct", 0.0))
        for a in arms
        if a["progress"]["completed"] > 0 and a["power_and_cost"].get("local_tco_usd_per_task") is not None
    ]
    pts.sort(key=lambda x: (x[1], -x[2]))
    frontier: list[str] = []
    best_u = -1.0
    for arm_id, _cost, u in pts:
        if u > best_u:
            frontier.append(arm_id)
            best_u = u
    return frontier


def build_markdown(summary: dict) -> str:
    arms = [summary["arms"][k] for k in summary["arm_order"]]
    frontier_ids = set(compute_pareto_frontier(arms))
    ts = time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(summary["updated_at"]))
    total_evals = sum(a["progress"]["completed"] for a in arms)
    total_target = sum(a["progress"]["total"] for a in arms)

    # Sort arms for executive leaderboard by Union % descending
    ranked_arms = sorted(arms, key=lambda a: (a["metrics"]["union_pct"], a["metrics"]["ged_perfect_pct"]), reverse=True)

    lines = [
        "# DecBench 14-Arm DGX Spark Experiment Report: NVFP4 / MXFP4 / Sub-2-Bit / Looped & Dense Models",
        "",
        f"*Generated: {ts} | Total DecBench Evaluations: {total_evals:,} / {total_target:,} across {len(arms)} model arms*",
        "",
        "## 1. Executive Summary",
        "",
        "This study benchmarks **14 model configurations** on the official **DecBench 250-function sample-set** "
        "(`Noelo-Lab/decbench`, 223 stripped & anonymized binaries spanning 38 projects, 3 optimization levels "
        "`O0`/`O2-noinline`/`O2`, and 3 architectures `ELF64-x86-64`/`ELF32-ARM`/`PE32-i386`) across two dedicated "
        "**NVIDIA DGX Spark (GB10 Blackwell SM121, 128 GB unified memory)** systems (`spark1` and `spark2`).",
        "",
        "Every arm runs with its **highest native context window** (up to **1,048,576 tokens**) and optimal quantized "
        "serving recipe (**NVFP4**, **MXFP4 SM121 Humming**, **1.45 bpp Neutrino-2**, and **1.0 bpp LittleBit-2**) "
        "under an identical, read-only static-inspection DecBench manual-decompilation agent harness (20-turn, 600s deadline, "
        "no malware execution), with live GPU power/memory/utilization telemetry sampled every 5 seconds.",
        "",
        "### Pareto Frontier Winners (Local DGX Spark TCO $/Task vs DecBench Union %)",
        "",
        "| Pareto Role | Model Arm | Union % | GED=0 % | Type=1 % | Byte=1 % | Time Spent | GPU-s / Task | Local TCO $/Task | Local TCO $/Solved | Wh / Task |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    frontier_arms = sorted(
        [a for a in arms if a["arm_id"] in frontier_ids],
        key=lambda a: a["power_and_cost"].get("local_tco_usd_per_task") or 999.0,
    )
    best_cps = min(
        (a for a in arms if a["power_and_cost"].get("local_tco_usd_per_solved") is not None and a["metrics"]["union_pct"] >= 5.0),
        key=lambda a: a["power_and_cost"]["local_tco_usd_per_solved"],
        default=None,
    )
    top_acc = ranked_arms[0] if ranked_arms else None
    for a in frontier_arms:
        m = a["metrics"]
        perf = a["performance"]
        c = a["power_and_cost"]
        role = "Pareto Frontier"
        if top_acc and a["arm_id"] == top_acc["arm_id"]:
            role = "Accuracy Leader"
        elif best_cps and a["arm_id"] == best_cps["arm_id"]:
            role = "Best Cost / Solved"
        elif a["arm_id"] == frontier_arms[0]["arm_id"]:
            role = "Lowest Cost / Task"
        elif m["union_pct"] >= 35.0:
            role = "High-Accuracy Sweet Spot"
        lines.append(
            f"| **{role}** | **{a['display_name']}** | **{m['union_pct']:.1f}%** | {m['ged_perfect_pct']:.1f}% | "
            f"{m['type_perfect_pct']:.1f}% | {m['byte_perfect_pct']:.1f}% | "
            f"{fmt_dur(perf.get('effective_gpu_seconds_total'))} | {perf['gpu_seconds_per_task']:.1f}s | "
            f"{fmt_usd(c['local_tco_usd_per_task'], 5)} | **{fmt_usd(c['local_tco_usd_per_solved'], 4)}** | {c['wh_per_task']:.3f} |"
        )

    lines += [
        "",
        "## 2. Headline DecBench Accuracy & Cost-per-Task Results (All 14 Arms, Ranked by Union %)",
        "",
        "| Rank | Model Arm | Pareto | Completed | Max Context | Union % | GED=0 % | Type=1 % | Byte=1 % | Code % | Recompiled % | Time Spent | Wall / Task | GPU-s / Task | Out Tok / Task | Wh / Task | Local TCO $/Task | Local TCO $/Solved | Cloud $/Solved | Rel $/Solved (vs Dory 1x) |",
        "|---:|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for idx, a in enumerate(ranked_arms, 1):
        p = a["progress"]
        m = a["metrics"]
        perf = a["performance"]
        c = a["power_and_cost"]
        ctx = f"{round(a['max_context_configured']/1024)}K" if a.get("max_context_configured") else "—"
        rel = f"{c['rel_cost_per_solved_vs_dory1x']:.2f}×" if c.get("rel_cost_per_solved_vs_dory1x") is not None else "—"
        pf_mark = "YES" if a["arm_id"] in frontier_ids else ""
        lines.append(
            f"| {idx} | **{a['display_name']}** | {pf_mark} | {p['completed']}/{p['total']} | {ctx} | "
            f"**{m['union_pct']:.1f}%** | {m['ged_perfect_pct']:.1f}% | {m['type_perfect_pct']:.1f}% | {m['byte_perfect_pct']:.1f}% | "
            f"{m['code_extracted_pct']:.1f}% | {m['recompiled_pct']:.1f}% | "
            f"{fmt_dur(perf.get('effective_gpu_seconds_total'))} | {perf['mean_wall_seconds']:.1f}s | {perf['gpu_seconds_per_task']:.1f}s | {round(perf['mean_completion_tokens'])} | "
            f"{c['wh_per_task']:.3f} | {fmt_usd(c['local_tco_usd_per_task'], 5)} | **{fmt_usd(c['local_tco_usd_per_solved'], 4)}** | "
            f"{fmt_usd(c['cloud_gpu_usd_per_solved'], 4)} | {rel} |"
        )

    # Focused comparison tables
    def _arm_row(aid: str) -> dict | None:
        return summary["arms"].get(aid)

    lines += [
        "",
        "## 3. Focused Scientific Comparisons",
        "",
        "### 3.1 NVIDIA Dory2.0-4B-NVFP4 Latent-Recurrence Loop Scaling (1x → 4x) & Looped-Model Head-to-Head",
        "",
        "| Model Arm | Effective Layers | Loop Spec | Union % | GED=0 % | Type=1 % | Byte=1 % | Recompiled % | GPU-s / Task | Local TCO $/Task | Local TCO $/Solved |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for aid, layers, spec in [
        ("dory2-4b-nvfp4-1x", "52", "None"),
        ("dory2-4b-nvfp4-2x", "76", "loop_draft"),
        ("dory2-4b-nvfp4-3x", "100", "loop_draft"),
        ("dory2-4b-nvfp4-4x", "124", "loop_draft"),
        ("inkling-2-mini-nvfp4", "3× looped (26.4B / 5.4B eff.)", "DSpark-8"),
    ]:
        a = _arm_row(aid)
        if not a:
            continue
        m, perf, c = a["metrics"], a["performance"], a["power_and_cost"]
        lines.append(
            f"| **{a['display_name']}** | {layers} | {spec} | **{m['union_pct']:.1f}%** | {m['ged_perfect_pct']:.1f}% | "
            f"{m['type_perfect_pct']:.1f}% | {m['byte_perfect_pct']:.1f}% | {m['recompiled_pct']:.1f}% | "
            f"{perf['gpu_seconds_per_task']:.1f}s | {fmt_usd(c['local_tco_usd_per_task'], 5)} | {fmt_usd(c['local_tco_usd_per_solved'], 4)} |"
        )

    lines += [
        "",
        "### 3.2 Quantization Cliff: 4-Bit NVFP4 vs 1.45 bpp (Neutrino-2) vs 1.0 bpp (LittleBit-2)",
        "",
        "| Model Arm | Effective Precision | Footprint | Union % | GED=0 % | Code % | GPU-s / Task | Local TCO $/Task | Local TCO $/Solved |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for aid, prec, foot in [
        ("qwen4-35b-a3b-nvfp4", "4.0 bpp NVFP4", "~22 GB"),
        ("qwen4-35b-a3b-nvfp4-mtp3", "4.0 bpp NVFP4 + MTP-3", "~23 GB"),
        ("neutrino-2", "1.45 bpp Fermion", "4.8 GB"),
        ("qwen4-35b-a3b-lb2-1bit", "1.0 bpp LittleBit-2 QAT", "~8.5 GB"),
    ]:
        a = _arm_row(aid)
        if not a:
            continue
        m, perf, c = a["metrics"], a["performance"], a["power_and_cost"]
        lines.append(
            f"| **{a['display_name']}** | {prec} | {foot} | **{m['union_pct']:.1f}%** | {m['ged_perfect_pct']:.1f}% | "
            f"{m['code_extracted_pct']:.1f}% | {perf['gpu_seconds_per_task']:.1f}s | "
            f"{fmt_usd(c['local_tco_usd_per_task'], 5)} | {fmt_usd(c['local_tco_usd_per_solved'], 4)} |"
        )

    lines += [
        "",
        "### 3.3 Dense 27B vs Sparse MoE (3B–7B Active) & Speculative Decoding on GB10",
        "",
        "| Model Arm | Architecture | Speculative Decoding | Agg tok/s | Union % | Byte=1 % | GPU-s / Task | Local TCO $/Solved |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for aid, arch, spec in [
        ("mistral-5-nano-mxfp4", "95.2B-A7B MoE (MXFP4)", "E32 / MTP-3", ),
        ("qwen4-35b-a3b-nvfp4", "35B-A3B MoE (NVFP4)", "None (plain decode)", ),
        ("qwen4-35b-a3b-nvfp4-mtp3", "35B-A3B MoE (NVFP4)", "Bundled MTP-3 (EAGLE)", ),
        ("gemma-4-26b-a4b-nvfp4", "25.2B-A3.8B MoE (NVFP4)", "None (Marlin MoE)", ),
        ("nemotron-3.5-lightning-30b-a3b-nvfp4", "30B-A3B Mamba-2 + MoE", "DSpark-3 (mean ~3.0 accept)", ),
        ("qwen3.8-27b-nvfp4-dspark", "27B Dense (NVFP4)", "RadixArk DSpark-7 (draft=8)", ),
        ("qwopus-3.6-27b-coder-nvfp4", "27B Dense Coder (NVFP4)", "Bundled MTP-3 (~80% accept)", ),
    ]:
        a = _arm_row(aid)
        if not a:
            continue
        m, perf, c = a["metrics"], a["performance"], a["power_and_cost"]
        lines.append(
            f"| **{a['display_name']}** | {arch} | {spec} | {perf['agg_decode_tok_s']:.1f} | "
            f"**{m['union_pct']:.1f}%** | {m['byte_perfect_pct']:.1f}% | {perf['gpu_seconds_per_task']:.1f}s | "
            f"{fmt_usd(c['local_tco_usd_per_solved'], 4)} |"
        )

    lines += [
        "",
        "### 3.4 Reasoning-Effort & Runtime Tuning Ablations (Archived Pilot Runs)",
        "",
        "Multiple frontier reasoning models defaulted to excessive thinking budgets under multi-turn tool-use loops, "
        "causing 600s deadline timeouts until tuned to concise reasoning modes (all pilot runs are preserved in `runs/_archive_*`):",
        "",
        "- **Mistral 5 Nano (`runs/_archive_mistral5_high`):** `reasoning_effort=\"high\"` truncated mid-thought; tuning to `\"low\"` + `max_tokens=16384` delivered the overall #1 score (**38.0% Union**, 8.4% Type=1, 8.0% Byte=1).",
        "- **Gemma-4-26B-A4B (`runs/_archive_gemma4_think_on`, `runs/_archive_gemma4_unpatched_nothink`):** `enable_thinking: true` averaged 540.6s & 10,476 tokens/task (50.0% Union on overlapping pilot tasks) vs `enable_thinking: false` (66.7% Union on the same tasks, 7×–15× faster), yielding **26.4% Union** at **`$0.00201/task` / `$0.00761/solved`** — the Pareto cost-per-solved champion. Also fixed an upstream SGLang infinite loop in `gemma4_detector.py` (`scripts/patches/gemma4_detector.py`).",
        "- **Qwen3.8-27B Dense (`runs/_archive_qwen38_xhigh`):** Default `reasoning_effort=\"xhigh\"` hit 600s deadlines on 12/12 pilot tasks (8.3% Union); switching to `reasoning_effort=\"low\"` cut smoke-test latency 2.8× and restored full multi-turn submissions.",
        "- **Inkling-2-Mini (`runs/_archive_inkling2_effort_high`, `runs/_archive_inkling2_effort_07`):** Default `reasoning_effort=0.9` yielded 6.2% Union (69% `no_code`); tuning to `0.4` + no-think recovery boosted it to **22.8% Union**.",
        "- **Neutrino-2 (`runs/_archive_neutrino2_high_p8`):** `--effort high --parallel 8` caused 90% timeouts; Fermion's default `--effort medium --parallel 3` restored **16.0% Union**.",
        "",
        "### 3.5 Overnight Dual-Spark Multi-Model Loops & Practical Decompilation Recommendations",
        "",
        "Because binary decompilation has a free automatic verifier (recompile candidate C with `gcc`/`clang`, disassemble with `objdump`, and diff assembly/CFG against the target binary), running complementary models overnight on dual DGX Sparks substantially outperforms single-pass or same-model repeated sampling:",
        "",
        "| Overnight Strategy (250 functions) | Union % | Exact Byte=1 % | Compiles Cleanly % | Total GPU Time | Notes |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for e in summary.get("ensembles") or []:
        lines.append(
            f"| **{e['label']}** | **{e['union_pct']:.1f}%** ({e['union_count']}/250) | "
            f"{e['byte_pct']:.1f}% ({e['byte_count']}) | {e['recompiled_pct']:.1f}% ({e['recompiled_count']}) | "
            f"{fmt_dur(e['total_gpu_seconds'])} | {e['note']} |"
        )

    lines += [
        "",
        "**Recommended Overnight Workflow on Dual DGX Sparks:**",
        "1. **Fast First Pass (`Gemma-4-26B-A4B NVFP4`, ~1h 35m):** Lowest cost per solved function (`$0.0076`) and #1 compilable-C rate (`57.6%`); clears easy/medium functions immediately and produces a clean compiling scaffold.",
        "2. **Parallel Heavy Hitters (~6–8h overnight):** Run **`Mistral 5 Nano 95B-A7B` (`reasoning_effort=\"low\"`)** on `spark1` and **`Qwen4-35B-A3B NVFP4`** on `spark2`. Cross-family diversity jumps Union coverage from **38.0% → 46.0% (+8.0pp)** (beating same-family Qwen4 Pass@2 at 40.0%) and reaches **78.0% compilable C** combined with Gemma-4.",
        "3. **Verifier-Guided Refinement Loop:** Feed compiler diagnostics and `objdump` assembly diffs of the best compiling candidate back into `Mistral 5 Nano` / `Qwen4` for iterative refinement until the disassembly diff converges, reserving **`Qwen3.8-27B Dense (DSpark-7)`** (#2 exact `Byte=1` at 6.0%) as a tie-breaker on stubborn functions.",
        "",
        "## 4. Token, Throughput, Cache & Power Telemetry",
        "",
        "| Model Arm | Host | Engine | Mean Prompt Tok | Cached Tok (Hit %) | Mean Output Tok | Est. Reasoning Tok | Mean Turns | Tool Calls | Agg Decode tok/s | Mean GPU W | Peak Mem (GiB) | Elec $/Task |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in ranked_arms:
        perf = a["performance"]
        c = a["power_and_cost"]
        telem = c.get("telemetry") or {}
        lines.append(
            f"| **{a['short_name']}** | {a['host']} | {a['engine']} | "
            f"{round(perf['mean_prompt_tokens'])} | {round(perf['mean_cached_tokens'])} ({perf['cache_hit_rate_pct']:.1f}%) | "
            f"{round(perf['mean_completion_tokens'])} | {round(perf['mean_reasoning_tokens'])} | "
            f"{perf['mean_turns']:.2f} | {perf['mean_tool_calls']:.2f} | {perf['agg_decode_tok_s']:.1f} | "
            f"{c['mean_gpu_watts']:.1f} W | {fmt_num(telem.get('peak_mem_gib'), 1)} | {fmt_usd(c['electricity_usd_per_task'], 6)} |"
        )

    lines += [
        "",
        "## 5. Stratified Accuracy: Optimization Level & Architecture",
        "",
        "### By Optimization Level (Union %)",
        "",
        "| Model Arm | O0 (n=100) | O2-noinline (n=100) | O2 (n=50) |",
        "|---|---:|---:|---:|",
    ]
    for a in ranked_arms:
        bo = a.get("by_opt") or {}
        lines.append(
            f"| **{a['short_name']}** | "
            f"{bo.get('O0', {}).get('union_pct', 0.0):.1f}% | "
            f"{bo.get('O2-noinline', {}).get('union_pct', 0.0):.1f}% | "
            f"{bo.get('O2', {}).get('union_pct', 0.0):.1f}% |"
        )

    lines += [
        "",
        "### By Binary Format / Architecture (Union %)",
        "",
        "| Model Arm | ELF64-x86-64 (n=158) | ELF32-ARM (n=84) | PE32-i386 (n=8) |",
        "|---|---:|---:|---:|",
    ]
    for a in ranked_arms:
        bf = a.get("by_format") or {}
        lines.append(
            f"| **{a['short_name']}** | "
            f"{bf.get('ELF64-x86-64', {}).get('union_pct', 0.0):.1f}% | "
            f"{bf.get('ELF32-ARM', {}).get('union_pct', 0.0):.1f}% | "
            f"{bf.get('PE32-i386', {}).get('union_pct', 0.0):.1f}% |"
        )

    lines += [
        "",
        "## 6. Comparison Against Official DecBench Sample-Set Baselines",
        "",
        "| Rank | Decompiler / Model | Version / Quant | Union % | GED=0 % | Type=1 % | Byte=1 % |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    combined = [
        {
            "name": f"**{a['display_name']}** *(this study)*",
            "ver": a["quantization"].split(" ")[0],
            "union": a["metrics"]["union_pct"],
            "ged": a["metrics"]["ged_perfect_pct"],
            "tm": a["metrics"]["type_perfect_pct"],
            "bm": a["metrics"]["byte_perfect_pct"],
        }
        for a in arms
    ] + [
        {
            "name": b["decompiler"],
            "ver": b["version"],
            "union": b["union_pct"],
            "ged": b["ged_perfect_pct"],
            "tm": b["type_perfect_pct"],
            "bm": b["byte_perfect_pct"],
        }
        for b in summary.get("baselines", [])
    ]
    combined.sort(key=lambda x: x["union"], reverse=True)
    for rank, row in enumerate(combined, 1):
        lines.append(
            f"| {rank} | {row['name']} | {row['ver']} | {row['union']:.1f}% | {row['ged']:.1f}% | {row['tm']:.1f}% | {row['bm']:.1f}% |"
        )

    lines += [
        "",
        "## 7. Head-to-Head Union Solves Overlap",
        "",
        "Cells show `both (+row_only / -col_only)` across completed functions:",
        "",
    ]
    header = "| Arm | " + " | ".join(a["short_name"] for a in ranked_arms) + " |"
    sep = "|---|" + "|".join("---:" for _ in ranked_arms) + "|"
    lines += [header, sep]
    h2h = summary.get("head_to_head") or {}
    for a in ranked_arms:
        row_cells = []
        for b in ranked_arms:
            cell = (h2h.get(a["arm_id"]) or {}).get(b["arm_id"]) or {"both": 0, "a_only": 0, "b_only": 0}
            if a["arm_id"] == b["arm_id"]:
                row_cells.append(f"{cell['both']}")
            else:
                row_cells.append(f"{cell['both']} (+{cell['a_only']}/-{cell['b_only']})")
        lines.append(f"| **{a['short_name']}** | " + " | ".join(row_cells) + " |")

    return "\n".join(lines) + "\n"


def build_standalone_html(summary: dict) -> str:
    template = (REPO_ROOT / "dashboard/index.html").read_text(encoding="utf-8")
    embedded = json.dumps(summary)
    # Inject embedded snapshot for portable offline report and GitHub Pages (docs/index.html)
    patched = template.replace(
        "/*__EMBEDDED_SNAPSHOT_PLACEHOLDER__*/",
        f"window.EMBEDDED_SNAPSHOT = {embedded};",
    )
    return patched


def main() -> None:
    summary = aggregate_all(REPO_ROOT, score_new=True, workers=8)
    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    docs_dir = REPO_ROOT / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    md = build_markdown(summary)
    (reports_dir / "RESULTS_REPORT.md").write_text(md, encoding="utf-8")
    html = build_standalone_html(summary)
    (reports_dir / "dashboard_snapshot.html").write_text(html, encoding="utf-8")
    (docs_dir / "index.html").write_text(html, encoding="utf-8")
    print(f"Wrote {reports_dir / 'RESULTS_REPORT.md'}, {reports_dir / 'dashboard_snapshot.html'}, and {docs_dir / 'index.html'}")


if __name__ == "__main__":
    main()
