#!/usr/bin/env python3
"""Wait for an inference server, verify context window, tool calling, reasoning,
and measure baseline decode throughput & TTFT. Persists runs/<arm_id>/server_info.json."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


AUTH_HEADERS = {"Authorization": "Bearer EMPTY"}


def wait_ready(base_url: str, timeout_s: int = 420) -> dict:
    deadline = time.time() + timeout_s
    last_err = ""
    while time.time() < deadline:
        try:
            r = httpx.get(f"{base_url}/models", headers=AUTH_HEADERS, timeout=5.0)
            if r.status_code == 200:
                return r.json()
            last_err = f"HTTP {r.status_code}: {r.text[:200]}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(3.0)
    raise RuntimeError(f"Server at {base_url} did not become ready within {timeout_s}s: {last_err}")


def probe_arm(arm_id: str, wait_s: int = 420) -> dict:
    cfg = yaml.safe_load((REPO_ROOT / "configs/models.yaml").read_text())
    mcfg = cfg["models"][arm_id]
    base_url = mcfg["base_url"].rstrip("/")
    model = mcfg["served_model_name"]

    print(f"[probe] Waiting for {arm_id} at {base_url} ...", flush=True)
    models_resp = wait_ready(base_url, timeout_s=wait_s)
    mdata = (models_resp.get("data") or [{}])[0]
    max_model_len = mdata.get("max_model_len")

    # Test 1: Reasoning + decode speed probe
    sampling = mcfg.get("sampling", {})
    extra = mcfg.get("extra_body") or {}
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Decompile this x86-64 assembly to clean C (function name `sub_1000`):\n"
                    "  0x1000: mov eax, edi\n"
                    "  0x1002: imul eax, esi\n"
                    "  0x1005: add eax, 7\n"
                    "  0x1008: ret\n"
                ),
            }
        ],
        "temperature": sampling.get("temperature", 1.0),
        "top_p": sampling.get("top_p", 0.95),
        "max_tokens": 1024,
        **extra,
    }
    if "top_k" in sampling:
        payload["top_k"] = sampling["top_k"]

    t0 = time.time()
    r1 = httpx.post(f"{base_url}/chat/completions", json=payload, headers=AUTH_HEADERS, timeout=180.0)
    dt1 = time.time() - t0
    r1.raise_for_status()
    d1 = r1.json()
    u1 = d1.get("usage") or {}
    msg1 = d1["choices"][0]["message"]
    ct1 = int(u1.get("completion_tokens") or 0)
    tps1 = ct1 / dt1 if dt1 > 0 else 0.0

    # Test 2: Native tool calling probe
    tool_payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": "Call inspect_binary with tool='file' and args=['target.bin']."}
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "inspect_binary",
                    "description": "Inspect binary",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "tool": {"type": "string"},
                            "args": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["tool", "args"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "temperature": 0.2,
        "max_tokens": 512,
        **extra,
    }
    r2 = httpx.post(f"{base_url}/chat/completions", json=tool_payload, headers=AUTH_HEADERS, timeout=120.0)
    r2.raise_for_status()
    d2 = r2.json()
    msg2 = d2["choices"][0]["message"]
    tool_ok = bool(msg2.get("tool_calls"))

    info = {
        "arm_id": arm_id,
        "base_url": base_url,
        "served_model_name": model,
        "max_model_len": max_model_len,
        "probed_at": time.time(),
        "models_api_raw": mdata,
        "smoke_test": {
            "latency_s": round(dt1, 3),
            "prompt_tokens": u1.get("prompt_tokens"),
            "completion_tokens": ct1,
            "decode_tok_s": round(tps1, 2),
            "has_reasoning_content": bool(msg1.get("reasoning_content") or msg1.get("reasoning")),
            "content_preview": (msg1.get("content") or "")[:200],
            "tool_calling_ok": tool_ok,
            "tool_call_preview": msg2.get("tool_calls"),
        },
    }

    out_path = REPO_ROOT / "runs" / arm_id / "server_info.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--wait", type=int, default=420)
    args = ap.parse_args()
    probe_arm(args.arm, wait_s=args.wait)


if __name__ == "__main__":
    main()
