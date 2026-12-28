#!/usr/bin/env python3
"""Live Progress & Visual Results Dashboard Server for Qwen4-35B-A3B vs Dory2.0-4B on DecBench.

Serves:
  GET /                 -> Interactive HTML/JS Progress + Visual Results Dashboard
  GET /api/summary      -> Live aggregated metrics, progress, telemetry, cost, baselines
  GET /api/health       -> Server health check
  GET /api/trace/{arm}/{task_id} -> Inspect individual function trace + reconstructed C
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
import uvicorn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from score_decbench import aggregate_all  # noqa: E402

app = FastAPI(title="DecBench Experiment Dashboard: Qwen4-35B-A3B vs Dory2.0-4B (NVFP4)")

_cache_lock = threading.Lock()
_cached_summary: dict = {}
_last_refresh: float = 0.0


def _refresh_loop(interval: float = 4.0) -> None:
    global _cached_summary, _last_refresh
    while True:
        try:
            # Fast aggregation using already-computed inline scores.jsonl (no blocking rescore on HTTP thread)
            summary = aggregate_all(REPO_ROOT, score_new=False, workers=1)
            with _cache_lock:
                _cached_summary = summary
                _last_refresh = time.time()
        except Exception as exc:
            print(f"[dashboard] refresh error: {exc}", flush=True)
        time.sleep(interval)


@app.on_event("startup")
def _startup() -> None:
    t = threading.Thread(target=_refresh_loop, args=(4.0,), daemon=True)
    t.start()


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    return FileResponse(REPO_ROOT / "dashboard" / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "last_refresh": _last_refresh}


@app.get("/api/summary")
def api_summary() -> JSONResponse:
    with _cache_lock:
        if _cached_summary:
            return JSONResponse(_cached_summary)
    summary = aggregate_all(REPO_ROOT, score_new=False, workers=1)
    with _cache_lock:
        _cached_summary.update(summary)
    return JSONResponse(summary)


@app.get("/api/trace/{arm_id}/{task_id}")
def api_trace(arm_id: str, task_id: str) -> JSONResponse:
    # Basic path traversal protection
    if "/" in arm_id or ".." in arm_id or "/" in task_id or ".." in task_id:
        raise HTTPException(status_code=400, detail="Invalid arm_id or task_id")
    p = REPO_ROOT / "runs" / arm_id / "traces" / f"{task_id}.json"
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Trace not found")
    return JSONResponse(json.loads(p.read_text()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
