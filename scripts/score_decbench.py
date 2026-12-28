#!/usr/bin/env python3
"""Official DecBench scorer + multi-lens Cost-per-Task aggregator.

Scores reconstructed C functions produced by agent_harness.py using the exact
upstream Noelo-Lab/decbench metrics:
  - ged         (Structural Correctness, CFG edit distance via rust-joern + cfgutils; perfect = 0.0)
  - type_match  (Type Correctness vs DWARF ground truth; perfect = 1.0)
  - byte_match  (Recompilation Bytematch via fixup + toolchain recompile + asm Jaccard; perfect = 1.0)
  - union       (1 if ged==0.0 or type_match==1.0 or byte_match==1.0 else 0)

Also integrates GPU telemetry (Watts -> Wh/Joules) and computes four transparent
cost-per-task & cost-per-solved-task lenses alongside the 17 official DecBench baselines.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import yaml

# Suppress noisy cfgutils / decbench warnings during batch scoring
logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
_l = logging.getLogger("score_decbench")

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def build_task_index(root: Path = REPO_ROOT, force_rebuild: bool = False) -> list[dict[str, Any]]:
    """Build deterministic ordered list of all 250 sample-set tasks linking
    evalkit anonymized (bin_name, addr_hex) to ground-truth DWARF function name,
    unstripped binary path, and source_cfg path. Cached to data/task_index.json."""
    cache_path = root / "data/task_index.json"
    if cache_path.is_file() and not force_rebuild:
        return json.loads(cache_path.read_text())

    evalkit_dir = root / "data/evalkit/decbench-evalkit-sample-set"
    gt_root = root / "data/dataset-sample-set"
    fj = json.loads((evalkit_dir / "functions.json").read_text())
    manifest = json.loads((root / "data/sample-set/manifest.json").read_text())

    # Index manifest by (opt, project, binary)
    man_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for b in manifest["binaries"]:
        man_by_key[(b["opt"], b["project"], b["binary"])] = b

    from decbench.evalkit.resolve import AddrLookup

    tasks: list[dict[str, Any]] = []
    idx = 0
    for anon_bin in sorted(fj["public"].keys()):
        addrs = fj["public"][anon_bin]
        priv = fj["private"][anon_bin]
        opt = priv["opt"]
        project = priv["project"]
        binary = priv["binary"]
        fmt = priv.get("format", "unknown")
        man = man_by_key.get((opt, project, binary))
        if not man:
            raise KeyError(f"Manifest entry missing for {(opt, project, binary)}")
        gt_binary_path = gt_root / man["binary_path"]
        source_cfg_path = gt_root / man["source_cfg_path"]
        stripped_binary_path = evalkit_dir / "binaries" / anon_bin

        lookup = AddrLookup.for_binary(gt_binary_path)
        man_funcs = list(man["functions"])

        for addr_hex in addrs:
            addr_int = int(addr_hex, 16)
            resolved_name = lookup.name_for(addr_int)

            # Fallback if binary has only 1 target function in manifest
            if (resolved_name is None or resolved_name not in man_funcs) and len(man_funcs) == 1:
                resolved_name = man_funcs[0]
            elif resolved_name not in man_funcs:
                for cand in man_funcs:
                    if resolved_name and cand in resolved_name:
                        resolved_name = cand
                        break
                if resolved_name not in man_funcs:
                    resolved_name = man_funcs[0]

            task_id = f"{idx:03d}__{anon_bin}__{addr_hex}"
            tasks.append(
                {
                    "index": idx,
                    "task_id": task_id,
                    "anon_bin": anon_bin,
                    "addr_hex": addr_hex,
                    "addr_int": addr_int,
                    "stripped_binary": str(stripped_binary_path),
                    "gt_binary": str(gt_binary_path),
                    "source_cfg_path": str(source_cfg_path),
                    "opt": opt,
                    "project": project,
                    "binary": binary,
                    "format": fmt,
                    "dwarf_name": resolved_name,
                    "placeholder_name": f"sub_{addr_int:x}",
                }
            )
            idx += 1

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(tasks, indent=2))
    return tasks


def rename_func_to_dwarf(code: str, placeholder: str, dwarf_name: str) -> str:
    """Rename the reconstructed function identifier to the DWARF ground-truth name."""
    if not code:
        return code
    if placeholder and placeholder in code:
        code = re.sub(r"\b" + re.escape(placeholder) + r"\b", dwarf_name, code)
        return code
    # Fallback: use DecBench's own _rename_func
    from decbench.decompilers.llm_dec import _rename_func

    return _rename_func(code, dwarf_name)


def score_single_record(record: dict[str, Any], task: dict[str, Any]) -> dict[str, Any]:
    """Run official DecBench GED, TypeMatch, and ByteMatch on one completed task record."""
    t0 = time.time()
    task_id = task["task_id"]
    dwarf_name = task["dwarf_name"]
    code = record.get("decompiled_code")

    out: dict[str, Any] = {
        "task_id": task_id,
        "index": task["index"],
        "opt": task["opt"],
        "project": task["project"],
        "binary": task["binary"],
        "format": task["format"],
        "dwarf_name": dwarf_name,
        "addr_hex": task["addr_hex"],
        "status": record.get("status", "unknown"),
        "has_code": bool(code and code.strip()),
        "ged": None,
        "type_match": None,
        "byte_match": None,
        "ged_perfect": False,
        "type_perfect": False,
        "byte_perfect": False,
        "union_perfect": False,
        "recompiled": False,
        "errors": [],
        "score_time_s": 0.0,
    }

    if not code or not code.strip():
        out["score_time_s"] = round(time.time() - t0, 3)
        return out

    from decbench.decompilers.llm_dec import _read_address_lines
    from decbench.models.decompilation import (
        DecompilationResult,
        DecompilerMetadata,
        FunctionDecompilation,
        LineMapping,
    )
    from decbench.pipeline.evaluate import evaluate_decompilation
    from decbench.publish.cfg_export import rebuild_cfg

    relabeled_code = rename_func_to_dwarf(code, task["placeholder_name"], dwarf_name)

    # Parse optional agent-reported address_lines
    line_mappings: list[LineMapping] = []
    raw_addr_lines = record.get("address_lines")
    if isinstance(raw_addr_lines, list) and raw_addr_lines:
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=True) as tf:
            json.dump(raw_addr_lines, tf)
            tf.flush()
            line_mappings = _read_address_lines(Path(tf.name), relabeled_code, Path(task["gt_binary"]))

    try:
        cfg_raw = json.loads(Path(task["source_cfg_path"]).read_text())
        source_cfgs = {k: rebuild_cfg(v) for k, v in cfg_raw["functions"].items()}
    except Exception as exc:
        out["errors"].append(f"source_cfg_load: {exc}")
        source_cfgs = {}

    decomp = DecompilationResult(
        binary_path=Path(task["gt_binary"]),
        binary_name=task["binary"],
        decompiler=DecompilerMetadata(decompiler_name=record.get("arm_id", "llm")),
        functions={
            dwarf_name: FunctionDecompilation(
                name=dwarf_name,
                address=task["addr_int"],
                decompiled_code=relabeled_code,
                line_count=relabeled_code.count("\n") + 1,
                line_mappings=line_mappings,
            )
        },
    )

    try:
        res = evaluate_decompilation(
            decomp,
            source_cfgs=source_cfgs,
            metrics=["ged", "type_match", "byte_match"],
            parallel=False,
        )
        for m in ("ged", "type_match", "byte_match"):
            mr = res.get(m)
            if mr is None:
                continue
            if mr.errors:
                out["errors"].extend([f"{m}: {e}" for e in mr.errors])
            fv = mr.function_results.get(dwarf_name)
            if fv is not None:
                val = fv.value
                if val is not None and not (isinstance(val, float) and math.isnan(val)):
                    out[m] = float(val)
                if m == "byte_match":
                    meta = getattr(fv, "metadata", {}) or {}
                    out["recompiled"] = bool(
                        (out["byte_match"] is not None and out["byte_match"] > 0.0)
                        or meta.get("compiled", False)
                        or meta.get("compile_success", False)
                    )
    except Exception as exc:
        out["errors"].append(f"evaluate_decompilation: {exc}")

    out["ged_perfect"] = out["ged"] == 0.0
    out["type_perfect"] = out["type_match"] == 1.0
    out["byte_perfect"] = out["byte_match"] == 1.0
    out["union_perfect"] = bool(out["ged_perfect"] or out["type_perfect"] or out["byte_perfect"])
    out["score_time_s"] = round(time.time() - t0, 3)
    return out


def _score_worker(args: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    record, task = args
    return score_single_record(record, task)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def compute_average_power_w(telemetry_path: Path, t_start: float | None, t_end: float | None) -> dict[str, Any]:
    """Compute average/peak GPU power (W), utilization (%), temp (C), and memory (GiB) during [t_start, t_end]."""
    rows = load_jsonl(telemetry_path)
    if not rows:
        return {"samples": 0, "mean_power_w": None, "peak_power_w": None, "mean_util_pct": None, "peak_mem_gib": None}
    filtered = [
        r
        for r in rows
        if r.get("ok")
        and (t_start is None or r["ts"] >= t_start - 10)
        and (t_end is None or r["ts"] <= t_end + 10)
    ]
    if not filtered:
        filtered = [r for r in rows if r.get("ok")][-30:]
    powers = [r["power_w"] for r in filtered if r.get("power_w") is not None]
    utils = [r["util_pct"] for r in filtered if r.get("util_pct") is not None]
    temps = [r["temp_c"] for r in filtered if r.get("temp_c") is not None]
    mems = [r["mem_used_gib"] for r in filtered if r.get("mem_used_gib") is not None]
    return {
        "samples": len(filtered),
        "mean_power_w": round(statistics.mean(powers), 2) if powers else None,
        "peak_power_w": round(max(powers), 2) if powers else None,
        "mean_util_pct": round(statistics.mean(utils), 1) if utils else None,
        "mean_temp_c": round(statistics.mean(temps), 1) if temps else None,
        "peak_mem_gib": round(max(mems), 2) if mems else None,
    }


def score_arm(arm_id: str, tasks_by_id: dict[str, dict[str, Any]], workers: int = 8) -> dict[str, Any]:
    """Incrementally score any unscored completed records for an arm and persist scores.jsonl."""
    arm_dir = REPO_ROOT / "runs" / arm_id
    rec_path = arm_dir / "records.jsonl"
    score_path = arm_dir / "scores.jsonl"

    records = load_jsonl(rec_path)
    # Latest record per task_id wins (supports retries)
    rec_by_id: dict[str, dict[str, Any]] = {}
    for r in records:
        rec_by_id[r["task_id"]] = r

    existing_scores = load_jsonl(score_path)
    score_by_id: dict[str, dict[str, Any]] = {s["task_id"]: s for s in existing_scores}

    # Find tasks that need scoring (or whose record timestamp is newer than score)
    todo: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for tid, rec in rec_by_id.items():
        if tid not in tasks_by_id:
            continue
        prev = score_by_id.get(tid)
        if prev is None or prev.get("record_finished_at") != rec.get("finished_at"):
            todo.append((rec, tasks_by_id[tid]))

    if todo:
        if workers <= 1 or len(todo) <= 2:
            new_scores = []
            for rec, task in todo:
                s = score_single_record(rec, task)
                s["record_finished_at"] = rec.get("finished_at")
                new_scores.append(s)
        else:
            new_scores = []
            with ProcessPoolExecutor(max_workers=min(workers, len(todo))) as ex:
                futs = {ex.submit(_score_worker, item): item[0] for item in todo}
                for fut in as_completed(futs):
                    rec = futs[fut]
                    s = fut.result()
                    s["record_finished_at"] = rec.get("finished_at")
                    new_scores.append(s)

        for s in new_scores:
            score_by_id[s["task_id"]] = s

        # Rewrite deduplicated scores.jsonl atomically
        arm_dir.mkdir(parents=True, exist_ok=True)
        tmp = score_path.with_suffix(".jsonl.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            for tid in sorted(score_by_id.keys()):
                fh.write(json.dumps(score_by_id[tid]) + "\n")
        tmp.replace(score_path)

    return {"records": rec_by_id, "scores": score_by_id}


def aggregate_all(root: Path = REPO_ROOT, score_new: bool = True, workers: int = 8) -> dict[str, Any]:
    """Aggregate all 5 arms + official baselines + GPU telemetry + multi-lens cost metrics."""
    models_cfg = load_yaml(root / "configs/models.yaml")
    cost_cfg = load_yaml(root / "configs/cost_model.yaml")

    tasks = build_task_index(root)
    tasks_by_id = {t["task_id"]: t for t in tasks}
    total_tasks = len(tasks)

    hw = cost_cfg["local_hardware"]
    capex_per_gpu_hr = hw["unit_msrp_usd"] / (
        hw["depreciation_years"] * 8760.0 * hw["utilization_duty_cycle"]
    )
    elec_per_kwh = hw["electricity_usd_per_kwh"]
    non_gpu_w = hw["system_non_gpu_overhead_watts"]
    cloud_per_gpu_hr = cost_cfg["cloud_gpu_equivalent"]["usd_per_gpu_hour"]
    api_prices = cost_cfg["reference_api_pricing_usd_per_mtok"]

    arms_summary: dict[str, Any] = {}

    for arm_id, mcfg in models_cfg["models"].items():
        arm_dir = root / "runs" / arm_id
        if score_new and (arm_dir / "records.jsonl").is_file():
            data = score_arm(arm_id, tasks_by_id, workers=workers)
            rec_by_id = data["records"]
            score_by_id = data["scores"]
        else:
            rec_by_id = {r["task_id"]: r for r in load_jsonl(arm_dir / "records.jsonl")}
            score_by_id = {s["task_id"]: s for s in load_jsonl(arm_dir / "scores.jsonl")}

        status_path = arm_dir / "status.json"
        live_status = json.loads(status_path.read_text()) if status_path.is_file() else {}
        server_info_path = arm_dir / "server_info.json"
        server_info = json.loads(server_info_path.read_text()) if server_info_path.is_file() else {}

        n_done = len(rec_by_id)
        n_scored = len(score_by_id)

        recs = list(rec_by_id.values())
        scores = list(score_by_id.values())

        t_starts = [r["started_at"] for r in recs if r.get("started_at")]
        t_ends = [r["finished_at"] for r in recs if r.get("finished_at")]
        t_min = min(t_starts) if t_starts else None
        t_max = max(t_ends) if t_ends else None
        sweep_wall_s = (t_max - t_min) if (t_min and t_max and t_max > t_min) else sum(r.get("wall_seconds", 0.0) for r in recs)

        host = mcfg["host"]
        telem = compute_average_power_w(root / "runs/telemetry" / f"{host}.jsonl", t_min, t_max)
        gpu_w = telem["mean_power_w"] if telem["mean_power_w"] is not None else 55.0
        total_sys_w = gpu_w + non_gpu_w

        # Sum GPU-seconds: since concurrency workers share one GPU, total GPU-seconds consumed
        # across the sweep is sweep_wall_s (or sum of task wall_seconds / effective concurrency).
        # We compute both exact amortized GPU-seconds per task (sweep_wall_s / n_done) and per-task wall latency!
        conc = max(1, live_status.get("concurrency") or mcfg.get("concurrency", 1))
        sum_task_wall_s = sum(r.get("wall_seconds", 0.0) for r in recs)
        # Use measured sweep wall time if active sweep spans tasks; cap by sum_task_wall_s for small/paused runs
        effective_gpu_s_total = min(sweep_wall_s, sum_task_wall_s) if (sweep_wall_s > 0 and n_done > 0) else sum_task_wall_s
        # If run was resumed across long idle gaps, sum actual contiguous active intervals!
        if recs:
            intervals = sorted(
                [(r["started_at"], r["finished_at"]) for r in recs if r.get("started_at") and r.get("finished_at")]
            )
            merged: list[list[float]] = []
            for s, e in intervals:
                if not merged or s > merged[-1][1]:
                    merged.append([s, e])
                else:
                    merged[-1][1] = max(merged[-1][1], e)
            effective_gpu_s_total = sum(e - s for s, e in merged)

        gpu_s_per_task = (effective_gpu_s_total / n_done) if n_done else 0.0
        mean_wall_s = (sum_task_wall_s / n_done) if n_done else 0.0
        median_wall_s = statistics.median([r.get("wall_seconds", 0.0) for r in recs]) if recs else 0.0

        # Energy & Cost calculations
        energy_wh_total = total_sys_w * (effective_gpu_s_total / 3600.0)
        energy_wh_per_task = (energy_wh_total / n_done) if n_done else 0.0
        elec_cost_per_task = (energy_wh_per_task / 1000.0) * elec_per_kwh
        capex_cost_per_task = (gpu_s_per_task / 3600.0) * capex_per_gpu_hr
        local_tco_per_task = elec_cost_per_task + capex_cost_per_task
        cloud_cost_per_task = (gpu_s_per_task / 3600.0) * cloud_per_gpu_hr

        # Token & throughput stats
        tot_prompt = sum(r.get("prompt_tokens", 0) for r in recs)
        tot_cached = sum(r.get("cached_prompt_tokens", 0) for r in recs)
        tot_comp = sum(r.get("completion_tokens", 0) for r in recs)
        tot_reason = sum(r.get("reasoning_tokens", 0) for r in recs)
        tot_turns = sum(r.get("turns", 0) for r in recs)
        tot_tool_calls = sum(r.get("tool_calls", 0) for r in recs)
        tot_api_s = sum(r.get("llm_api_seconds", 0.0) for r in recs)

        mean_prompt = tot_prompt / n_done if n_done else 0.0
        mean_cached = tot_cached / n_done if n_done else 0.0
        mean_comp = tot_comp / n_done if n_done else 0.0
        mean_reason = tot_reason / n_done if n_done else 0.0
        mean_turns = tot_turns / n_done if n_done else 0.0
        mean_tool_calls = tot_tool_calls / n_done if n_done else 0.0
        agg_decode_tok_s = (tot_comp / effective_gpu_s_total) if effective_gpu_s_total > 0 else 0.0
        per_req_tok_s = (tot_comp / tot_api_s) if tot_api_s > 0 else 0.0
        cache_hit_rate = (tot_cached / tot_prompt) if tot_prompt > 0 else 0.0

        # Reference hosted API cost equivalent (using hosted open-weight ref rate)
        fam = str(mcfg["family"])
        if fam.startswith("qwen4"):
            ref_key = "qwen4-35b-a3b-hosted-ref"
        elif fam == "mistral5":
            ref_key = "mistral-5-nano-hosted-ref"
        elif fam == "neutrino2":
            ref_key = "neutrino-2-hosted-ref"
        elif fam == "inkling2":
            ref_key = "inkling-2-mini-hosted-ref"
        elif fam in ("qwen38-dense", "qwopus36-coder"):
            ref_key = "qwen38-27b-hosted-ref"
        elif fam == "nemotron35":
            ref_key = "nemotron-35-lightning-hosted-ref"
        elif fam == "gemma4":
            ref_key = "gemma4-26b-hosted-ref"
        else:
            ref_key = "dory2-4b-hosted-ref"
        rp = api_prices[ref_key]
        uncached_prompt = max(0, tot_prompt - tot_cached)
        hosted_api_total_usd = (
            (uncached_prompt / 1e6) * rp["input"]
            + (tot_cached / 1e6) * rp["cached_input"]
            + (tot_comp / 1e6) * rp["output"]
        )
        hosted_api_per_task = (hosted_api_total_usd / n_done) if n_done else 0.0

        # Quality metrics
        denom = n_scored if n_scored > 0 else 1
        ged_vals = [s["ged"] for s in scores if s.get("ged") is not None]
        tm_vals = [s["type_match"] for s in scores if s.get("type_match") is not None]
        bm_vals = [s["byte_match"] for s in scores if s.get("byte_match") is not None]

        n_code = sum(1 for s in scores if s.get("has_code"))
        n_recomp = sum(1 for s in scores if s.get("recompiled"))
        n_ged_p = sum(1 for s in scores if s.get("ged_perfect"))
        n_tm_p = sum(1 for s in scores if s.get("type_perfect"))
        n_bm_p = sum(1 for s in scores if s.get("byte_perfect"))
        n_union_p = sum(1 for s in scores if s.get("union_perfect"))

        union_rate = n_union_p / denom if n_scored else 0.0
        ged_rate = n_ged_p / denom if n_scored else 0.0
        tm_rate = n_tm_p / denom if n_scored else 0.0
        bm_rate = n_bm_p / denom if n_scored else 0.0

        # Cost per SOLVED task (Union = 1)
        gpu_s_per_solved = (gpu_s_per_task / union_rate) if union_rate > 0 else None
        wh_per_solved = (energy_wh_per_task / union_rate) if union_rate > 0 else None
        local_tco_per_solved = (local_tco_per_task / union_rate) if union_rate > 0 else None
        cloud_cost_per_solved = (cloud_cost_per_task / union_rate) if union_rate > 0 else None
        elec_cost_per_solved = (elec_cost_per_task / union_rate) if union_rate > 0 else None
        hosted_api_per_solved = (hosted_api_per_task / union_rate) if union_rate > 0 else None

        # Stratified breakdowns (by opt level & format)
        def _stratify(key: str) -> dict[str, Any]:
            buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for s in scores:
                buckets[s.get(key, "unknown")].append(s)
            res_b = {}
            for k, items in sorted(buckets.items()):
                n = len(items)
                res_b[k] = {
                    "n": n,
                    "union_pct": round(100.0 * sum(1 for x in items if x.get("union_perfect")) / n, 2) if n else 0.0,
                    "ged_perfect_pct": round(100.0 * sum(1 for x in items if x.get("ged_perfect")) / n, 2) if n else 0.0,
                    "type_perfect_pct": round(100.0 * sum(1 for x in items if x.get("type_perfect")) / n, 2) if n else 0.0,
                    "byte_perfect_pct": round(100.0 * sum(1 for x in items if x.get("byte_perfect")) / n, 2) if n else 0.0,
                    "mean_type_match": round(statistics.mean([x["type_match"] for x in items if x.get("type_match") is not None]), 4) if any(x.get("type_match") is not None for x in items) else 0.0,
                    "mean_byte_match": round(statistics.mean([x["byte_match"] for x in items if x.get("byte_match") is not None]), 4) if any(x.get("byte_match") is not None for x in items) else 0.0,
                }
            return res_b

        # Recent completed tasks for live feed
        recent = sorted(recs, key=lambda r: r.get("finished_at", 0), reverse=True)[:12]
        recent_feed = []
        for r in recent:
            sc = score_by_id.get(r["task_id"], {})
            recent_feed.append(
                {
                    "task_id": r["task_id"],
                    "project": r.get("project"),
                    "opt": r.get("opt"),
                    "format": r.get("format"),
                    "status": r.get("status"),
                    "wall_s": round(r.get("wall_seconds", 0.0), 1),
                    "turns": r.get("turns", 0),
                    "completion_tokens": r.get("completion_tokens", 0),
                    "ged": sc.get("ged"),
                    "type_match": sc.get("type_match"),
                    "byte_match": sc.get("byte_match"),
                    "union_perfect": sc.get("union_perfect", False),
                    "finished_at": r.get("finished_at"),
                }
            )

        arms_summary[arm_id] = {
            "arm_id": arm_id,
            "display_name": mcfg["display_name"],
            "short_name": mcfg["short_name"],
            "family": mcfg["family"],
            "hf_repo": mcfg["hf_repo"],
            "quantization": mcfg["quantization"],
            "host": host,
            "engine": mcfg["engine"],
            "loop_count": mcfg.get("loop_count"),
            "effective_layers": mcfg.get("effective_layers"),
            "color": mcfg.get("color", "#60a5fa"),
            "max_context_configured": server_info.get("max_model_len") or mcfg.get("target_context_length"),
            "native_max_context": mcfg.get("native_max_context"),
            "server_info": server_info,
            "live_status": live_status,
            "progress": {
                "completed": n_done,
                "scored": n_scored,
                "total": total_tasks,
                "pct": round(100.0 * n_done / total_tasks, 2) if total_tasks else 0.0,
                "state": live_status.get("state", "completed" if n_done >= total_tasks else ("running" if n_done > 0 else "pending")),
                "eta_seconds": round(gpu_s_per_task * max(0, total_tasks - n_done), 1) if n_done > 0 else None,
            },
            "metrics": {
                "union_pct": round(100.0 * union_rate, 2),
                "ged_perfect_pct": round(100.0 * ged_rate, 2),
                "type_perfect_pct": round(100.0 * tm_rate, 2),
                "byte_perfect_pct": round(100.0 * bm_rate, 2),
                "code_extracted_pct": round(100.0 * n_code / denom, 2) if n_scored else 0.0,
                "recompiled_pct": round(100.0 * n_recomp / denom, 2) if n_scored else 0.0,
                "mean_ged": round(statistics.mean(ged_vals), 3) if ged_vals else None,
                "median_ged": round(statistics.median(ged_vals), 3) if ged_vals else None,
                "mean_type_match": round(statistics.mean(tm_vals), 4) if tm_vals else None,
                "mean_byte_match": round(statistics.mean(bm_vals), 4) if bm_vals else None,
                "counts": {
                    "union_perfect": n_union_p,
                    "ged_perfect": n_ged_p,
                    "type_perfect": n_tm_p,
                    "byte_perfect": n_bm_p,
                    "code_extracted": n_code,
                    "recompiled": n_recomp,
                },
            },
            "performance": {
                "effective_gpu_seconds_total": round(effective_gpu_s_total, 2),
                "gpu_seconds_per_task": round(gpu_s_per_task, 2),
                "mean_wall_seconds": round(mean_wall_s, 2),
                "median_wall_seconds": round(median_wall_s, 2),
                "agg_decode_tok_s": round(agg_decode_tok_s, 2),
                "per_req_tok_s": round(per_req_tok_s, 2),
                "mean_prompt_tokens": round(mean_prompt, 1),
                "mean_cached_tokens": round(mean_cached, 1),
                "cache_hit_rate_pct": round(100.0 * cache_hit_rate, 2),
                "mean_completion_tokens": round(mean_comp, 1),
                "mean_reasoning_tokens": round(mean_reason, 1),
                "total_prompt_tokens": tot_prompt,
                "total_completion_tokens": tot_comp,
                "mean_turns": round(mean_turns, 2),
                "mean_tool_calls": round(mean_tool_calls, 2),
            },
            "power_and_cost": {
                "telemetry": telem,
                "mean_gpu_watts": round(gpu_w, 2),
                "mean_system_watts": round(total_sys_w, 2),
                "wh_per_task": round(energy_wh_per_task, 4),
                "wh_per_solved_task": round(wh_per_solved, 4) if wh_per_solved is not None else None,
                "electricity_usd_per_task": round(elec_cost_per_task, 6),
                "electricity_usd_per_solved": round(elec_cost_per_solved, 6) if elec_cost_per_solved is not None else None,
                "local_tco_usd_per_task": round(local_tco_per_task, 5),
                "local_tco_usd_per_solved": round(local_tco_per_solved, 5) if local_tco_per_solved is not None else None,
                "cloud_gpu_usd_per_task": round(cloud_cost_per_task, 5),
                "cloud_gpu_usd_per_solved": round(cloud_cost_per_solved, 5) if cloud_cost_per_solved is not None else None,
                "hosted_api_usd_per_task": round(hosted_api_per_task, 5),
                "hosted_api_usd_per_solved": round(hosted_api_per_solved, 5) if hosted_api_per_solved is not None else None,
                "gpu_s_per_solved_task": round(gpu_s_per_solved, 2) if gpu_s_per_solved is not None else None,
                "rel_cost_per_solved_vs_dory1x": None,
            },
            "by_opt": _stratify("opt"),
            "by_format": _stratify("format"),
            "recent": recent_feed,
        }

    # Compute NVIDIA Dory-style relative cost per solved task (normalized to Dory 1x = 1.00x)
    dory1_base = arms_summary.get("dory2-4b-nvfp4-1x", {}).get("power_and_cost", {}).get("local_tco_usd_per_solved")
    if dory1_base and dory1_base > 0:
        for arm in arms_summary.values():
            val = arm["power_and_cost"]["local_tco_usd_per_solved"]
            if val is not None:
                arm["power_and_cost"]["rel_cost_per_solved_vs_dory1x"] = round(val / dory1_base, 3)

    # Load official DecBench 17-decompiler baselines
    baselines = []
    fr_path = root / "data/sample-set/function_results.json"
    if fr_path.is_file():
        fr = json.loads(fr_path.read_text())
        n_fn = sum(len(g["functions"]) for g in fr["groups"])
        for dec in fr["decompilers"]:
            gp = tp = bp = up = 0
            tm_l, bm_l = [], []
            for g in fr["groups"]:
                for fn in g["functions"]:
                    v = fn["values"].get(dec, {})
                    g_ok = v.get("ged") == 0.0
                    t_ok = v.get("type_match") == 1.0
                    b_ok = v.get("byte_match") == 1.0
                    gp += int(g_ok)
                    tp += int(t_ok)
                    bp += int(b_ok)
                    up += int(g_ok or t_ok or b_ok)
                    if v.get("type_match") is not None:
                        tm_l.append(v["type_match"])
                    if v.get("byte_match") is not None:
                        bm_l.append(v["byte_match"])
            baselines.append(
                {
                    "decompiler": dec,
                    "version": fr["decompiler_versions"].get(dec, ""),
                    "union_pct": round(100.0 * up / n_fn, 2),
                    "ged_perfect_pct": round(100.0 * gp / n_fn, 2),
                    "type_perfect_pct": round(100.0 * tp / n_fn, 2),
                    "byte_perfect_pct": round(100.0 * bp / n_fn, 2),
                    "mean_type_match": round(statistics.mean(tm_l), 4) if tm_l else 0.0,
                    "mean_byte_match": round(statistics.mean(bm_l), 4) if bm_l else 0.0,
                }
            )
        baselines.sort(key=lambda x: x["union_pct"], reverse=True)

    # Head-to-head overlap matrix & overnight ensemble complementarity across all arms
    arm_ids = list(models_cfg["models"].keys())
    per_arm_solved: dict[str, set[str]] = {}
    per_arm_byte: dict[str, set[str]] = {}
    per_arm_recomp: dict[str, set[str]] = {}
    for aid in arm_ids:
        sc = load_jsonl(root / "runs" / aid / "scores.jsonl")
        per_arm_solved[aid] = {s["task_id"] for s in sc if s.get("union_perfect")}
        per_arm_byte[aid] = {s["task_id"] for s in sc if s.get("byte_perfect")}
        per_arm_recomp[aid] = {s["task_id"] for s in sc if s.get("recompiled")}
    h2h = {}
    for a in arm_ids:
        h2h[a] = {}
        for b in arm_ids:
            h2h[a][b] = {
                "both": len(per_arm_solved[a] & per_arm_solved[b]),
                "a_only": len(per_arm_solved[a] - per_arm_solved[b]),
                "b_only": len(per_arm_solved[b] - per_arm_solved[a]),
            }

    def _ens(label: str, members: list[str], note: str) -> dict[str, Any]:
        present = [m for m in members if m in per_arm_solved]
        u_set = set().union(*(per_arm_solved[m] for m in present)) if present else set()
        b_set = set().union(*(per_arm_byte[m] for m in present)) if present else set()
        r_set = set().union(*(per_arm_recomp[m] for m in present)) if present else set()
        tot_gpu_s = sum(arms_summary[m]["performance"]["effective_gpu_seconds_total"] for m in present)
        return {
            "label": label,
            "arms": present,
            "note": note,
            "union_count": len(u_set),
            "union_pct": round(100.0 * len(u_set) / max(1, total_tasks), 2),
            "byte_count": len(b_set),
            "byte_pct": round(100.0 * len(b_set) / max(1, total_tasks), 2),
            "recompiled_count": len(r_set),
            "recompiled_pct": round(100.0 * len(r_set) / max(1, total_tasks), 2),
            "total_gpu_seconds": round(tot_gpu_s, 1),
        }

    ensembles = [
        _ens("Gemma-4 26B (Fast 1.5h Pass)", ["gemma-4-26b-a4b-nvfp4"], "Fastest single pass; #1 clean recompile rate"),
        _ens("Qwen4-35B-A3B (Single Pass)", ["qwen4-35b-a3b-nvfp4"], "Best ARM32 & O2 single model"),
        _ens("Mistral 5 Nano (Best Single)", ["mistral-5-nano-mxfp4"], "#1 single-pass Union, Type=1 & Byte=1"),
        _ens("Qwen4 Pass@2 (Plain + MTP-3)", ["qwen4-35b-a3b-nvfp4", "qwen4-35b-a3b-nvfp4-mtp3"], "Same-family repeated sampling baseline"),
        _ens("Dual-Spark Pair (Mistral5 + Qwen4)", ["mistral-5-nano-mxfp4", "qwen4-35b-a3b-nvfp4"], "Best 2-model parallel overnight run (~7.8h wall)"),
        _ens("3-Model Fast+Heavy (Gemma4 + Qwen4 + Mistral5)", ["gemma-4-26b-a4b-nvfp4", "qwen4-35b-a3b-nvfp4", "mistral-5-nano-mxfp4"], "Recommended overnight pipeline: 78.0% compiles"),
        _ens("3-Model Max (Mistral5 + Qwen4 + Qwen3.8)", ["mistral-5-nano-mxfp4", "qwen4-35b-a3b-nvfp4", "qwen3.8-27b-nvfp4-dspark"], "Highest 3-way Union & exact Byte=1 (9.2%)"),
        _ens("Top-5 Oracle Ensemble", ["mistral-5-nano-mxfp4", "qwen4-35b-a3b-nvfp4", "gemma-4-26b-a4b-nvfp4", "qwen3.8-27b-nvfp4-dspark", "inkling-2-mini-nvfp4"], "Upper bound across 5 diverse families"),
    ]

    # Latest GPU telemetry snapshot
    telem_latest_path = root / "runs/telemetry/latest.json"
    telem_latest = json.loads(telem_latest_path.read_text()) if telem_latest_path.is_file() else {}

    summary = {
        "updated_at": time.time(),
        "experiment": models_cfg["experiment"],
        "cost_model": cost_cfg,
        "arms": arms_summary,
        "arm_order": arm_ids,
        "baselines": baselines,
        "head_to_head": h2h,
        "ensembles": ensembles,
        "telemetry": telem_latest,
    }

    out_path = root / "runs/summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=2))
    tmp.replace(out_path)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-score", action="store_true", help="Aggregate existing scores.jsonl without scoring new tasks")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--watch", type=float, default=0.0, help="Continuously re-score & refresh summary every N seconds")
    args = ap.parse_args()

    while True:
        s = aggregate_all(score_new=not args.no_score, workers=args.workers)
        print(f"[{time.strftime('%H:%M:%S')}] Refreshed runs/summary.json:")
        for aid in s["arm_order"]:
            a = s["arms"][aid]
            p = a["progress"]
            m = a["metrics"]
            c = a["power_and_cost"]
            print(
                f"  {aid:22s} {p['completed']:3d}/{p['total']:3d} ({p['state']:9s}) | "
                f"Union={m['union_pct']:5.1f}% GED=0:{m['ged_perfect_pct']:5.1f}% "
                f"Type=1:{m['type_perfect_pct']:5.1f}% Byte=1:{m['byte_perfect_pct']:5.1f}% | "
                f"TCO/task=${c['local_tco_usd_per_task']:.5f}"
            )
        if args.watch <= 0:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
