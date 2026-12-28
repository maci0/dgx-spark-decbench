#!/usr/bin/env python3
"""Continuous GPU telemetry collector for spark1 and spark2 via SSH.

Polls nvidia-smi + /proc/meminfo every N seconds on spark1 and spark2,
appending raw samples to runs/telemetry/<host>.jsonl and updating
runs/telemetry/latest.json for the live dashboard and energy cost integration.
"""

from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

SSH_CONFIG = "/home/maci/.ssh/config"

REMOTE_CMD = (
    "python3 -c \""
    "import subprocess, json, time; "
    "out = subprocess.check_output(['nvidia-smi', '--query-gpu=name,power.draw,utilization.gpu,temperature.gpu,clocks.current.graphics', '--format=csv,noheader,nounits'], text=True).strip(); "
    "parts = [p.strip() for p in out.split(',')]; "
    "mem = {}; "
    "[mem.__setitem__(l.split(':')[0], int(l.split()[1])) for l in open('/proc/meminfo') if l.split(':')[0] in ('MemTotal','MemAvailable')]; "
    "print(json.dumps({'ts': time.time(), 'gpu_name': parts[0], 'power_w': None if parts[1] in ('[N/A]','N/A','') else float(parts[1]), 'util_pct': None if parts[2] in ('[N/A]','N/A','') else float(parts[2]), 'temp_c': None if parts[3] in ('[N/A]','N/A','') else float(parts[3]), 'sm_mhz': None if parts[4] in ('[N/A]','N/A','') else float(parts[4]), 'mem_total_gib': round(mem.get('MemTotal',0)/1048576, 2), 'mem_used_gib': round((mem.get('MemTotal',0)-mem.get('MemAvailable',0))/1048576, 2)}))"
    "\""
)


def sample_host(host: str) -> dict:
    t0 = time.time()
    try:
        proc = subprocess.run(
            ["ssh", "-F", SSH_CONFIG, "-o", "ConnectTimeout=5", "-o", "BatchMode=yes", host, REMOTE_CMD],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            d = json.loads(proc.stdout.strip().splitlines()[-1])
            d["host"] = host
            d["ok"] = True
            return d
        return {"ts": t0, "host": host, "ok": False, "error": proc.stderr.strip()[:200]}
    except Exception as exc:
        return {"ts": t0, "host": host, "ok": False, "error": str(exc)[:200]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/telemetry")
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--hosts", nargs="+", default=["spark1", "spark2"])
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()

    def _sig(*_):
        stop.set()

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    latest: dict[str, dict] = {}
    history: dict[str, list[dict]] = {h: [] for h in args.hosts}

    while not stop.is_set():
        results: dict[str, dict] = {}
        threads = []

        def _worker(h: str) -> None:
            results[h] = sample_host(h)

        for h in args.hosts:
            t = threading.Thread(target=_worker, args=(h,), daemon=True)
            t.start()
            threads.append(t)
        for t in threads:
            t.join()

        for h, row in results.items():
            latest[h] = row
            with open(out_dir / f"{h}.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            history[h].append(row)
            if len(history[h]) > 180:
                history[h] = history[h][-180:]

        tmp = out_dir / "latest.json.tmp"
        tmp.write_text(json.dumps({"updated_at": time.time(), "hosts": latest, "history": history}, indent=2))
        tmp.replace(out_dir / "latest.json")

        if args.once:
            print(json.dumps(latest, indent=2))
            break
        stop.wait(args.interval)


if __name__ == "__main__":
    main()
