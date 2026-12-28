#!/usr/bin/env python3
"""Reproducible DecBench 250-function runner for qwen4-lb2 (1.0 bpp LittleBit-2 QAT + MTP-3).

Extracts static disassembly (via objdump / arm-none-eabi-objdump / i686-w64-mingw32-objdump
only — strictly complying with DecBench's hard static-analysis policy) and sends each
function to a single resident `lb2-worker` process on spark1 over SSH stdio so the 1.0 bpp
student stays loaded in GPU VRAM across all 250 tasks.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from decbench.decompilers.llm_dec import (  # noqa: E402
    LLM_DECOMPILE_PROMPT,
    _extract_c,
    _rename_func,
    _sanitize,
)
from score_decbench import aggregate_all, build_task_index, load_jsonl, score_single_record  # noqa: E402

SSH_CONFIG = "/home/maci/.ssh/config"
ARM_ID = "qwen4-35b-a3b-lb2-1bit"


def extract_static_disasm(binary_path: Path, addr: int, fmt: str, window_bytes: int = 0x600) -> str:
    """Extract compact read-only static disassembly for the single function starting at `addr`."""
    import re

    u = fmt.upper()
    if "ARM" in u:
        tool = shutil.which("arm-none-eabi-objdump") or shutil.which("llvm-objdump") or "objdump"
        start_a = addr & ~1
        args = [
            tool, "-d", "--no-show-raw-insn", "-M", "force-thumb",
            f"--start-address=0x{start_a:x}", f"--stop-address=0x{start_a + window_bytes:x}",
            str(binary_path),
        ]
    elif "PE32" in u or "I386" in u:
        tool = shutil.which("i686-w64-mingw32-objdump") or shutil.which("llvm-objdump") or "objdump"
        args = [
            tool, "-d", "--no-show-raw-insn",
            f"--start-address=0x{addr:x}", f"--stop-address=0x{addr + window_bytes:x}",
            str(binary_path),
        ]
    else:
        tool = shutil.which("objdump") or shutil.which("llvm-objdump") or "objdump"
        args = [
            tool, "-d", "--no-show-raw-insn", "-M", "intel",
            f"--start-address=0x{addr:x}", f"--stop-address=0x{addr + window_bytes:x}",
            str(binary_path),
        ]

    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=15, stdin=subprocess.DEVNULL)
        lines = (proc.stdout or "").splitlines()
        out_lines: list[str] = []
        started = False
        start_a = addr & ~1
        max_branch_target = start_a
        re_insn = re.compile(r"^\s*([0-9a-f]+):\s+(.+)$", re.I)
        re_branch_target = re.compile(r"\b(?:j[a-z]{1,3}|b[a-z.]{0,4}|cbn?z)\s+(?:0x)?([0-9a-f]+)\b", re.I)

        for ln in lines:
            m = re_insn.match(ln)
            if not m:
                if started and ln.strip().endswith(">:"):
                    break
                continue
            cur_addr = int(m.group(1), 16)
            insn = m.group(2).strip()
            if not started:
                if cur_addr >= start_a:
                    started = True
                else:
                    continue

            # Stop before a subsequent function prologue/padding once past all forward jump targets
            if out_lines and cur_addr > max_branch_target:
                ilow = insn.lower()
                if ilow.startswith("endbr64") or ilow.startswith("endbr32") or ilow.startswith("int3") or ilow.startswith("ud2"):
                    break

            # Track intra-function forward branches (within +0x500 of start)
            bm = re_branch_target.search(insn)
            if bm:
                try:
                    tgt = int(bm.group(1), 16)
                    if start_a < tgt <= start_a + window_bytes:
                        if tgt > max_branch_target:
                            max_branch_target = tgt
                except ValueError:
                    pass

            out_lines.append(f"{cur_addr:x}: {insn}")
            if len(out_lines) >= 100:
                break

            # Check if this instruction returns from the function and we're past all forward branches
            ilow = insn.lower()
            is_ret = (
                ilow == "ret"
                or ilow.startswith("ret ")
                or ilow.startswith("ret\t")
                or ilow.startswith("bx\tlr")
                or ilow.startswith("bx lr")
                or ("pop" in ilow and "pc}" in ilow)
                or ("ldmia" in ilow and "pc}" in ilow)
            )
            if is_ret and cur_addr >= max_branch_target:
                break

        if not out_lines:
            out_lines = [ln.strip() for ln in lines if ln.strip()][:90]
        return "\n".join(out_lines)[:4200]
    except Exception as exc:
        return f"(objdump error: {exc})"


def build_lb2_prompt(task: dict[str, Any], local_bin: Path) -> str:
    addr = task["addr_int"]
    name = task["placeholder_name"]
    fmt = task["format"]
    disasm = extract_static_disasm(local_bin, addr, fmt)
    return (
        f"Decompile the following {fmt} assembly function at 0x{addr:x} into clean, compilable C.\n"
        f"Requirements:\n"
        f"- Define exactly one function named `{name}` (plus any needed local struct/typedef/extern declarations).\n"
        f"- Recover accurate arguments, return type, local variables, and structured control flow (`if`/`for`/`while`/`switch`).\n"
        f"- Output ONLY a single ```c ... ``` code block with no commentary or explanation.\n\n"
        f"Assembly:\n```asm\n{disasm}\n```\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="spark1")
    ap.add_argument("--model-dir", default="/home/maci/qwen4-lb2/runs/v10-stage1")
    ap.add_argument("--worker-bin", default="/home/maci/qwen4-lb2/lb2-worker-bin")
    ap.add_argument("--max-new", type=int, default=1536)
    ap.add_argument("--mtp", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    tasks = build_task_index(REPO_ROOT)
    if args.limit > 0:
        tasks = tasks[: args.limit]
    total_target = len(tasks)

    arm_dir = REPO_ROOT / "runs" / ARM_ID
    arm_dir.mkdir(parents=True, exist_ok=True)
    rec_path = arm_dir / "records.jsonl"
    score_path = arm_dir / "scores.jsonl"
    status_path = arm_dir / "status.json"
    trace_dir = arm_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)

    existing = {r["task_id"]: r for r in load_jsonl(rec_path)}
    todo = [t for t in tasks if t["task_id"] not in existing]
    completed = total_target - len(todo)
    run_started = time.time()

    def _update_status(state: str, active: str | None = None, last_tid: str | None = None) -> None:
        st = {
            "arm_id": ARM_ID,
            "state": state,
            "concurrency": 1,
            "completed": completed,
            "total": total_target,
            "active_tasks": [active] if active else [],
            "last_completed_task": last_tid,
            "run_started_at": run_started,
            "updated_at": time.time(),
            "pid": os.getpid(),
        }
        tmp = status_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(st, indent=2))
        tmp.replace(status_path)

    if not todo:
        _update_status("completed")
        print(f"[{ARM_ID}] All {total_target} tasks already completed.")
        return

    print(f"[{ARM_ID}] Starting resident lb2-worker on {args.host} ({len(todo)}/{total_target} todo, mtp={args.mtp})", flush=True)
    _update_status("running")

    remote_cmd = (
        f"{args.worker_bin} --model {args.model_dir} --mtp {args.mtp}"
    )
    proc = subprocess.Popen(
        ["ssh", "-F", SSH_CONFIG, args.host, remote_cmd],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None

    mtp_rates: list[float] = []
    decode_speeds: list[float] = []

    try:
        for task in todo:
            _update_status("running", active=task["task_id"])
            t_start = time.time()
            with tempfile.TemporaryDirectory(prefix="dec_lb2_") as tmp:
                local_bin = Path(tmp) / "target.bin"
                shutil.copy2(task["stripped_binary"], local_bin)
                local_bin.chmod(0o400)
                prompt = build_lb2_prompt(task, local_bin)

            req_obj = {
                "id": task["task_id"],
                "prompt": prompt,
                "max_new": args.max_new,
                "chat": True,
                "thinking": False,
            }
            proc.stdin.write(json.dumps(req_obj) + "\n")
            proc.stdin.flush()

            resp_line = proc.stdout.readline()
            if not resp_line:
                raise RuntimeError("lb2-worker exited unexpectedly on spark1")
            resp = json.loads(resp_line)
            t_end = time.time()

            raw_text = resp.get("text") or ""
            extracted = _extract_c(raw_text)
            final_code = _rename_func(_sanitize(extracted), task["placeholder_name"]) if extracted else None
            status = "ok" if final_code else ("error" if not resp.get("ok") else "no_code")

            if resp.get("mtp_accept_rate"):
                mtp_rates.append(float(resp["mtp_accept_rate"]))
            if resp.get("decode_tok_s"):
                decode_speeds.append(float(resp["decode_tok_s"]))

            rec = {
                "arm_id": ARM_ID,
                "task_id": task["task_id"],
                "index": task["index"],
                "anon_bin": task["anon_bin"],
                "addr_hex": task["addr_hex"],
                "opt": task["opt"],
                "project": task["project"],
                "binary": task["binary"],
                "format": task["format"],
                "dwarf_name": task["dwarf_name"],
                "status": status,
                "finish_reason": "stop" if resp.get("ok") else "error",
                "error": resp.get("error"),
                "started_at": t_start,
                "finished_at": t_end,
                "wall_seconds": round(t_end - t_start, 3),
                "llm_api_seconds": round(float(resp.get("wall_s") or (t_end - t_start)), 3),
                "tool_seconds": 0.0,
                "mean_ttft_seconds": round(float(resp.get("ttft_s") or 0.0), 3),
                "turns": 1,
                "tool_calls": 1,
                "tool_errors": 0,
                "prompt_tokens": int(resp.get("prompt_tokens") or 0),
                "cached_prompt_tokens": 0,
                "completion_tokens": int(resp.get("completion_tokens") or 0),
                "reasoning_tokens": 0,
                "decode_tok_s": round(float(resp.get("decode_tok_s") or 0.0), 2),
                "mtp_accept_rate": round(float(resp.get("mtp_accept_rate") or 0.0), 4),
                "tokens_per_step": round(float(resp.get("tokens_per_step") or 0.0), 3),
                "decompiled_code": final_code,
                "address_lines": None,
            }

            sc = score_single_record(rec, task)
            sc["record_finished_at"] = rec["finished_at"]

            with open(rec_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            with open(score_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(sc) + "\n")
            (trace_dir / f"{task['task_id']}.json").write_text(
                json.dumps({"record": rec, "raw_output": raw_text[:8000], "prompt_preview": prompt[:3000]}, indent=2)
            )

            completed += 1
            _update_status("running", active=None, last_tid=task["task_id"])
            print(
                f"[{ARM_ID}] {completed:3d}/{total_target:3d} {task['task_id']} "
                f"({task['opt']}/{task['format']}) status={status} {rec['wall_seconds']:.1f}s "
                f"tok={rec['completion_tokens']} ({rec['decode_tok_s']:.1f} tok/s, mtp={100*rec['mtp_accept_rate']:.0f}%) "
                f"GED={sc['ged']} TM={sc['type_match']} BM={sc['byte_match']} U={int(sc['union_perfect'])}",
                flush=True,
            )
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        proc.wait(timeout=30)

    # Record server_info.json with measured LB2 runtime telemetry
    info = {
        "arm_id": ARM_ID,
        "engine": "lb2-rust-cuda-mtp3",
        "model_dir": args.model_dir,
        "flags": f"--fp16 --mixer12 --fp16-state --mtp {args.mtp}",
        "max_model_len": 32768,
        "mean_decode_tok_s": round(sum(decode_speeds) / len(decode_speeds), 2) if decode_speeds else None,
        "mean_mtp_accept_rate": round(sum(mtp_rates) / len(mtp_rates), 4) if mtp_rates else None,
        "probed_at": time.time(),
    }
    (arm_dir / "server_info.json").write_text(json.dumps(info, indent=2))
    _update_status("completed")
    aggregate_all(REPO_ROOT, score_new=False, workers=4)
    print(f"[{ARM_ID}] Finished all {total_target} tasks in {time.time() - run_started:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
