#!/usr/bin/env python3
"""Reproducible DecBench Manual Decompilation Agent Harness.

Implements the exact DecBench LLM decompilation task contract (Noelo-Lab/decbench
`decbench/decompilers/llm_dec.py`) over any OpenAI-compatible inference server
(SGLang Qwen4-35B-A3B-NVFP4 on spark1, vLLM Dory2.0-4B-NVFP4 on spark2).

Features:
  - True SSE streaming (stream=True, include_usage=True) with real TTFT tracking
    and zero opaque mid-generation HTTP read-timeout aborts.
  - Hard Tool Policy Enforcement: read-only static inspection allowlist ONLY
    (objdump, llvm-objdump, arm-none-eabi-objdump, aarch64-linux-gnu-objdump,
    i686-w64-mingw32-objdump, readelf, nm, strings, xxd, od, file, size, c++filt).
  - NEVER executes target.bin (DecBench sample-set contains malware binaries).
  - Graceful finish_reason=='length' recovery nudge so reasoning budget exhaustion
    never discards completed analysis.
  - Resumable JSONL checkpointing + per-function traces + inline official DecBench scoring.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from decbench.decompilers.llm_dec import (  # noqa: E402
    LLM_DECOMPILE_PROMPT,
    _disasm_hint,
    _extract_c,
    _rename_func,
    _sanitize,
)
from score_decbench import build_task_index, load_jsonl, load_yaml, score_single_record  # noqa: E402

ALLOWED_STATIC_TOOLS = frozenset(
    {
        "objdump",
        "llvm-objdump",
        "arm-none-eabi-objdump",
        "aarch64-linux-gnu-objdump",
        "i686-w64-mingw32-objdump",
        "readelf",
        "nm",
        "strings",
        "xxd",
        "od",
        "file",
        "size",
        "c++filt",
    }
)

BANNED_SUBSTRINGS = (
    "ghidra",
    "ida",
    "hex-rays",
    "binja",
    "binaryninja",
    "angr",
    "retdec",
    "reko",
    "radare",
    "r2 ",
    "r2dec",
    "dewolf",
    "qemu",
    "wine",
    "chmod",
    "python",
    "bash",
    "sh ",
)

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "inspect_binary",
            "description": (
                "Run a single read-only static binary inspection tool on ./target.bin. "
                "Allowed executables: objdump, llvm-objdump, arm-none-eabi-objdump, "
                "aarch64-linux-gnu-objdump, i686-w64-mingw32-objdump, readelf, nm, "
                "strings, xxd, od, file, size, c++filt. "
                "Never use pipes, shell operators, or decompilers. "
                "Output is truncated to 16,000 characters; use --start-address / --stop-address "
                "with hex addresses covering the full function (e.g. 0x200-0x800 bytes per call)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "tool": {
                        "type": "string",
                        "enum": sorted(ALLOWED_STATIC_TOOLS),
                        "description": "Static inspection executable to invoke.",
                    },
                    "args": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Command-line arguments passed directly to the tool (e.g. ['-d', '--start-address=0x401200', '--stop-address=0x401600', 'target.bin']).",
                    },
                },
                "required": ["tool", "args"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_decompilation",
            "description": (
                "Submit the final reconstructed C source code for the single target function "
                "(written to decompiled.c) and optionally address_lines mappings. "
                "Call this once you have finished analyzing the assembly and reconstructing idiomatic, compilable C."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "decompiled_c": {
                        "type": "string",
                        "description": "Pure compilable C code containing EXACTLY ONE top-level definition of the target function (plus any needed local typedef/struct/enum declarations). No markdown fences or prose.",
                    },
                    "address_lines": {
                        "type": "array",
                        "description": "Optional list of {line_number: int, addresses: [hex_str]} mapping 1-based lines of decompiled_c to binary virtual addresses.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "line_number": {"type": "integer"},
                                "addresses": {"type": "array", "items": {"type": "string"}},
                            },
                            "required": ["line_number", "addresses"],
                        },
                    },
                },
                "required": ["decompiled_c"],
            },
        },
    },
]


def _pick_disassembler_hint(fmt: str) -> str:
    if "ARM" in fmt.upper():
        return (
            "arm-none-eabi-objdump (use ['-d', '-M', 'force-thumb', '--start-address=...', "
            "'--stop-address=...', 'target.bin'] for Cortex-M/Thumb binaries) or llvm-objdump"
        )
    if "PE32" in fmt.upper() or "I386" in fmt.upper():
        return "i686-w64-mingw32-objdump (or llvm-objdump -d)"
    return "objdump (or llvm-objdump -d)"


def _run_static_tool(tool: str, args: list[str], workdir: Path) -> str:
    if tool not in ALLOWED_STATIC_TOOLS:
        return f"POLICY_ERROR: Tool '{tool}' is not in the static inspection allowlist."
    exe = shutil.which(tool)
    if not exe:
        return f"TOOL_ERROR: '{tool}' not installed on host; try 'llvm-objdump' or 'objdump'."

    joined = " ".join([tool] + [str(a) for a in args]).lower()
    for bad in BANNED_SUBSTRINGS:
        if bad in joined:
            return f"POLICY_ERROR: Disallowed argument/tool token '{bad}'."

    safe_args: list[str] = []
    for a in args:
        s = str(a)
        if "\x00" in s or ".." in s:
            return "POLICY_ERROR: Path traversal not allowed."
        if s.startswith("/") and not s.startswith(str(workdir)):
            return f"POLICY_ERROR: Absolute path '{s}' outside workdir not allowed; use 'target.bin'."
        safe_args.append(s)

    try:
        proc = subprocess.run(
            [exe, *safe_args],
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=20,
            stdin=subprocess.DEVNULL,
        )
        out = proc.stdout or ""
        err = proc.stderr or ""
        combined = out + (("\n[stderr]\n" + err) if err.strip() else "")
        if not combined.strip():
            combined = f"(exit code {proc.returncode}, no output)"
        if len(combined) > 16000:
            combined = (
                combined[:14000]
                + f"\n... [truncated {len(combined) - 16000} chars; use --start-address/--stop-address] ...\n"
                + combined[-2000:]
            )
        return combined
    except subprocess.TimeoutExpired:
        return "TOOL_ERROR: Static inspection command timed out after 20s; narrow your address range."
    except Exception as exc:
        return f"TOOL_ERROR: {exc}"


def _build_initial_prompt(task: dict[str, Any], local_bin: Path) -> str:
    addr = task["addr_int"]
    name = task["placeholder_name"]
    fmt = task["format"]
    disasm_tool = _pick_disassembler_hint(fmt)
    hint = _disasm_hint(local_bin, addr, max_bytes=1024)
    hint_block = ""
    if hint:
        hint_block = (
            "\nDISASSEMBLY HINT (linear from entry; call `inspect_binary` with "
            f"`{disasm_tool}` for the full listing, rodata/strings, and symbol/reloc tables):\n"
            + hint
            + "\n"
        )
    return (
        f"{LLM_DECOMPILE_PROMPT}\n"
        f"TARGET\n"
        f"- Binary (in your working directory): ./target.bin\n"
        f"- Binary Format / Architecture: {fmt}\n"
        f"- Recommended disassembler tool via `inspect_binary`: {disasm_tool}\n"
        f"- The binary is STRIPPED, so the target function has no symbol name. "
        f"Identify it by its entry virtual address: 0x{addr:x}.\n"
        f"- Name the reconstructed function `{name}` in your C output.\n"
        f"{hint_block}\n"
        f"Use `inspect_binary` efficiently (fetch generous address windows like 0x200-0x800 bytes per call) "
        f"to examine the assembly, constants, strings, and callees. "
        f"When ready, call `submit_decompilation` with ONLY the compilable C code for `{name}` "
        f"(and optional `address_lines`)."
    )


def _stream_chat_completion(
    client: httpx.Client,
    url: str,
    payload: dict[str, Any],
    deadline: float,
) -> dict[str, Any]:
    """Stream an OpenAI-compatible chat completion, assembling content, reasoning, tool_calls, usage, and TTFT."""
    req_payload = dict(payload)
    req_payload["stream"] = True
    req_payload["stream_options"] = {"include_usage": True}

    t0 = time.time()
    ttft: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_map: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = None
    usage: dict[str, Any] = {}
    timed_out = False

    # Per-chunk read timeout of 180s (covers long prefills on 95B / 3x-4x loops); overall task deadline checked on every SSE event
    timeout_cfg = httpx.Timeout(connect=15.0, read=180.0, write=30.0, pool=30.0)
    with client.stream("POST", url, json=req_payload, timeout=timeout_cfg) as resp:
        if resp.status_code != 200:
            body = resp.read().decode("utf-8", errors="replace")[:500]
            return {"error": f"HTTP {resp.status_code}: {body}", "api_s": time.time() - t0}

        for line in resp.iter_lines():
            if time.time() > deadline:
                timed_out = True
                break
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            if chunk.get("usage"):
                usage = chunk["usage"]

            choices = chunk.get("choices") or []
            if not choices:
                continue
            ch0 = choices[0]
            if ch0.get("finish_reason"):
                finish_reason = ch0["finish_reason"]
            delta = ch0.get("delta") or {}

            rc = delta.get("reasoning_content") or delta.get("reasoning")
            if rc:
                if ttft is None:
                    ttft = time.time() - t0
                reasoning_parts.append(rc)
            c = delta.get("content")
            if c:
                if ttft is None:
                    ttft = time.time() - t0
                content_parts.append(c)

            for tc in delta.get("tool_calls") or []:
                if ttft is None:
                    ttft = time.time() - t0
                idx = int(tc.get("index", 0))
                slot = tool_calls_map.setdefault(
                    idx,
                    {"id": tc.get("id") or f"call_{idx}", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]

    api_s = time.time() - t0
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    tool_calls = [tool_calls_map[k] for k in sorted(tool_calls_map.keys())]

    # Estimate completion tokens if server didn't send usage (e.g. aborted at task deadline)
    pt = int(usage.get("prompt_tokens") or 0)
    ct = int(usage.get("completion_tokens") or 0)
    if ct == 0 and (content or reasoning or tool_calls):
        approx_chars = len(content) + len(reasoning) + sum(len(tc["function"]["arguments"]) for tc in tool_calls)
        ct = max(1, approx_chars // 4)
    ptd = usage.get("prompt_tokens_details") or {}
    cpt = int(ptd.get("cached_tokens") or 0) if isinstance(ptd, dict) else 0
    ctd = usage.get("completion_tokens_details") or {}
    rt = int(ctd.get("reasoning_tokens") or 0) if isinstance(ctd, dict) else 0
    if rt == 0 and reasoning:
        rt = max(1, len(reasoning) // 4)

    return {
        "error": "task_deadline_reached" if timed_out else None,
        "timed_out": timed_out,
        "api_s": api_s,
        "ttft_s": ttft,
        "prompt_tokens": pt,
        "cached_tokens": cpt,
        "completion_tokens": ct,
        "reasoning_tokens": rt,
        "finish_reason": finish_reason,
        "content": content,
        "reasoning": reasoning,
        "tool_calls": tool_calls,
    }


def run_one_task(
    task: dict[str, Any],
    arm_id: str,
    mcfg: dict[str, Any],
    exp_cfg: dict[str, Any],
    client: httpx.Client,
    trace_dir: Path,
) -> dict[str, Any]:
    """Run the manual-decompilation agent loop on a single DecBench task."""
    t_start = time.time()
    max_turns = int(exp_cfg.get("max_agent_turns", 20))
    timeout_s = float(exp_cfg.get("function_timeout_seconds", 600))
    deadline = t_start + timeout_s
    base_url = mcfg["base_url"].rstrip("/")
    model_name = mcfg["served_model_name"]
    sampling = mcfg.get("sampling", {})
    extra_body = mcfg.get("extra_body") or {}

    prompt_tokens = 0
    cached_prompt_tokens = 0
    completion_tokens = 0
    reasoning_tokens = 0
    llm_api_seconds = 0.0
    tool_seconds = 0.0
    ttft_samples: list[float] = []
    tool_calls_count = 0
    tool_errors_count = 0
    turns = 0
    status = "error"
    finish_reason = None
    submitted_code: str | None = None
    submitted_addr_lines: list[dict[str, Any]] | None = None
    error_msg: str | None = None
    transcript: list[dict[str, Any]] = []
    nudged_wrapup = False

    with tempfile.TemporaryDirectory(prefix=f"dec_{arm_id}_") as tmp:
        workdir = Path(tmp)
        local_bin = workdir / "target.bin"
        shutil.copy2(task["stripped_binary"], local_bin)
        local_bin.chmod(0o400)

        user_prompt = _build_initial_prompt(task, local_bin)
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are an expert reverse engineer performing manual binary decompilation "
                    "by reading assembly using static inspection tools. Follow the hard tool policy "
                    "and output contract strictly. Be concise in your internal reasoning and submit "
                    "via `submit_decompilation` as soon as you have reconstructed the function."
                ),
            },
            {"role": "user", "content": user_prompt},
        ]

        last_assistant_text = ""

        for turn in range(1, max_turns + 1):
            remaining = deadline - time.time()
            if remaining <= 8.0:
                status = "timeout"
                break

            turns = turn
            turn_max_tokens = int(sampling.get("max_tokens", 8192))
            force_no_think = False

            if submitted_code is None and not nudged_wrapup and (turn == max_turns - 1 or (turn >= 2 and remaining < 120.0)):
                nudged_wrapup = True
                force_no_think = True
                turn_max_tokens = 2048
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your turn or time budget is nearly reached. Immediately call `submit_decompilation` "
                            f"now with your best complete, compilable C reconstruction of `{task['placeholder_name']}`."
                        ),
                    }
                )

            payload: dict[str, Any] = {
                "model": model_name,
                "messages": messages,
                "tools": TOOLS_SCHEMA,
                "tool_choice": "auto",
                "temperature": sampling.get("temperature", 1.0),
                "top_p": sampling.get("top_p", 0.95),
                "max_tokens": turn_max_tokens,
            }
            if "top_k" in sampling:
                payload["top_k"] = sampling["top_k"]
            for ek, ev in extra_body.items():
                payload[ek] = dict(ev) if isinstance(ev, dict) else ev
            if force_no_think:
                fam = str(mcfg.get("family", ""))
                if fam == "mistral5":
                    payload["reasoning_effort"] = "low"
                elif fam == "neutrino2":
                    payload["reasoning_effort"] = "none"
                    payload["enable_thinking"] = False
                elif fam == "inkling2":
                    payload["reasoning_effort"] = "none"
                else:
                    ctk = dict(payload.get("chat_template_kwargs") or {})
                    ctk["enable_thinking"] = False
                    payload["chat_template_kwargs"] = ctk

            try:
                res = _stream_chat_completion(client, f"{base_url}/chat/completions", payload, deadline)
            except httpx.ConnectError as exc:
                raise RuntimeError(f"Server unreachable at {base_url}: {exc}") from exc
            except httpx.TimeoutException:
                error_msg = "Stream read timed out (>180s idle)"
                status = "timeout"
                transcript.append({"turn": turn, "error": error_msg})
                break
            except Exception as exc:
                error_msg = f"API exception: {exc}"
                status = "error"
                transcript.append({"turn": turn, "error": error_msg})
                break

            llm_api_seconds += res.get("api_s", 0.0)
            if res.get("ttft_s") is not None:
                ttft_samples.append(res["ttft_s"])

            pt = res.get("prompt_tokens", 0)
            cpt = res.get("cached_tokens", 0)
            ct = res.get("completion_tokens", 0)
            rt = res.get("reasoning_tokens", 0)
            prompt_tokens += pt
            cached_prompt_tokens += cpt
            completion_tokens += ct
            reasoning_tokens += rt

            content = res.get("content") or ""
            reasoning_text = res.get("reasoning") or ""
            tool_calls = res.get("tool_calls") or []
            finish_reason = res.get("finish_reason")
            if content:
                last_assistant_text = content

            transcript.append(
                {
                    "turn": turn,
                    "api_s": round(res.get("api_s", 0.0), 3),
                    "ttft_s": round(res["ttft_s"], 3) if res.get("ttft_s") is not None else None,
                    "prompt_tokens": pt,
                    "cached_tokens": cpt,
                    "completion_tokens": ct,
                    "reasoning_tokens": rt,
                    "finish_reason": finish_reason,
                    "error": res.get("error"),
                    "reasoning_preview": reasoning_text[:600],
                    "content": content[:2000],
                    "tool_calls": [
                        {"name": tc.get("function", {}).get("name"), "args": tc.get("function", {}).get("arguments", "")[:500]}
                        for tc in tool_calls
                    ],
                }
            )

            if res.get("error"):
                error_msg = res["error"]
                status = "timeout" if res.get("timed_out") else "error"
                # Check if partial content/reasoning already contained a complete C function
                ext = _extract_c(content) or _extract_c(reasoning_text)
                if ext:
                    submitted_code = ext
                    status = "ok"
                break

            # If model hit max_tokens during thinking with no tool call and no C output,
            # run one immediate no-thinking finalization turn carrying the tail of its analysis.
            if finish_reason == "length" and not tool_calls:
                ext = _extract_c(content) or _extract_c(reasoning_text)
                if ext:
                    submitted_code = ext
                    status = "ok"
                    break
                if turn < max_turns and (deadline - time.time()) > 20.0:
                    tail_analysis = (reasoning_text[-2500:] if reasoning_text else content[-2500:]).strip()
                    messages.append(
                        {
                            "role": "assistant",
                            "content": f"Analysis summary before token limit:\n{tail_analysis}" if tail_analysis else "(analysis truncated)",
                        }
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your reasoning reached the token budget. Do not think further; IMMEDIATELY call "
                                f"`submit_decompilation` with your complete, compilable C reconstruction of `{task['placeholder_name']}`."
                            ),
                        }
                    )
                    # Force next turn to disable thinking and emit the submission immediately
                    nudged_wrapup = False
                    # Trigger immediate no-think submission via a dedicated call right here
                    final_payload = dict(payload)
                    final_payload["messages"] = messages
                    final_payload["max_tokens"] = 4096
                    fam = str(mcfg.get("family", ""))
                    if fam == "mistral5":
                        final_payload["reasoning_effort"] = "low"
                    elif fam == "neutrino2":
                        final_payload["reasoning_effort"] = "none"
                        final_payload["enable_thinking"] = False
                    elif fam == "inkling2":
                        final_payload["reasoning_effort"] = "none"
                    else:
                        ctk = dict(final_payload.get("chat_template_kwargs") or {})
                        ctk["enable_thinking"] = False
                        final_payload["chat_template_kwargs"] = ctk
                    try:
                        fres = _stream_chat_completion(client, f"{base_url}/chat/completions", final_payload, deadline)
                        llm_api_seconds += fres.get("api_s", 0.0)
                        prompt_tokens += fres.get("prompt_tokens", 0)
                        cached_prompt_tokens += fres.get("cached_tokens", 0)
                        completion_tokens += fres.get("completion_tokens", 0)
                        reasoning_tokens += fres.get("reasoning_tokens", 0)
                        turns += 1
                        f_tcs = fres.get("tool_calls") or []
                        f_content = fres.get("content") or ""
                        transcript.append(
                            {
                                "turn": turns,
                                "api_s": round(fres.get("api_s", 0.0), 3),
                                "prompt_tokens": fres.get("prompt_tokens", 0),
                                "completion_tokens": fres.get("completion_tokens", 0),
                                "finish_reason": fres.get("finish_reason"),
                                "recovery_no_think": True,
                                "content": f_content[:2000],
                                "tool_calls": [
                                    {"name": tc.get("function", {}).get("name"), "args": tc.get("function", {}).get("arguments", "")[:500]}
                                    for tc in f_tcs
                                ],
                            }
                        )
                        for tc in f_tcs:
                            if (tc.get("function") or {}).get("name") == "submit_decompilation":
                                try:
                                    pa = json.loads(tc["function"].get("arguments", "{}"))
                                    if pa.get("decompiled_c"):
                                        submitted_code = str(pa["decompiled_c"]).strip()
                                        submitted_addr_lines = pa.get("address_lines") if isinstance(pa.get("address_lines"), list) else None
                                        status = "ok"
                                        break
                                except Exception:
                                    pass
                        if not submitted_code and (f_content or fres.get("reasoning_text")):
                            ext2 = _extract_c(f_content) or _extract_c(fres.get("reasoning_text") or "")
                            if ext2:
                                submitted_code = ext2
                                status = "ok"
                    except Exception as exc:
                        error_msg = f"recovery exception: {exc}"
                    if not submitted_code:
                        status = "no_code"
                    break
                status = "no_code"
                break

            assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            messages.append(assistant_msg)

            if not tool_calls:
                extracted = _extract_c(content)
                if extracted:
                    submitted_code = extracted
                    status = "ok"
                    break
                if turn < max_turns and (deadline - time.time()) > 25.0:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Please call `submit_decompilation` with ONLY the complete C function definition "
                                f"for `{task['placeholder_name']}`, or call `inspect_binary` if you need more assembly."
                            ),
                        }
                    )
                    continue
                status = "no_code"
                break

            # Execute tool calls
            done = False
            for tc in tool_calls:
                tc_id = tc.get("id") or f"call_{turn}_{tool_calls_count}"
                fn_obj = tc.get("function") or {}
                fn_name = fn_obj.get("name", "")
                raw_args = fn_obj.get("arguments", "{}")
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                except json.JSONDecodeError as exc:
                    tool_errors_count += 1
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "content": f"JSON_ARG_ERROR: {exc}. Please pass valid JSON arguments.",
                        }
                    )
                    continue
                if not isinstance(parsed_args, dict):
                    tool_errors_count += 1
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "content": "JSON_ARG_ERROR: Tool arguments must be a JSON object (dict), not a list or primitive.",
                        }
                    )
                    continue

                tool_calls_count += 1
                if fn_name == "inspect_binary":
                    t_tool0 = time.time()
                    t_name = str(parsed_args.get("tool", ""))
                    t_args = parsed_args.get("args") or []
                    if isinstance(t_args, str):
                        try:
                            t_args = shlex.split(t_args)
                        except ValueError:
                            t_args = t_args.split()
                    elif not isinstance(t_args, list):
                        t_args = [str(t_args)]
                    tool_out = _run_static_tool(t_name, t_args, workdir)
                    tool_seconds += time.time() - t_tool0
                    if tool_out.startswith(("POLICY_ERROR:", "TOOL_ERROR:")):
                        tool_errors_count += 1
                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": tool_out})

                elif fn_name == "submit_decompilation":
                    c_text = str(parsed_args.get("decompiled_c") or "").strip()
                    addr_lines = parsed_args.get("address_lines")
                    if c_text:
                        submitted_code = c_text
                        submitted_addr_lines = addr_lines if isinstance(addr_lines, list) else None
                        status = "ok"
                        messages.append({"role": "tool", "tool_call_id": tc_id, "content": "Submission accepted."})
                        done = True
                        break
                    else:
                        tool_errors_count += 1
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc_id,
                                "content": "ERROR: decompiled_c was empty. Provide the complete C function definition.",
                            }
                        )
                else:
                    tool_errors_count += 1
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "content": f"ERROR: Unknown tool '{fn_name}'. Use 'inspect_binary' or 'submit_decompilation'.",
                        }
                    )
            if done:
                break

        if not submitted_code and last_assistant_text:
            ext = _extract_c(last_assistant_text)
            if ext:
                submitted_code = ext
                status = "ok"

    final_code = _rename_func(_sanitize(submitted_code), task["placeholder_name"]) if submitted_code else None
    if final_code and status != "ok":
        status = "ok"
    elif not final_code and status == "ok":
        status = "no_code"

    t_end = time.time()
    wall_seconds = t_end - t_start

    record = {
        "arm_id": arm_id,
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
        "finish_reason": finish_reason,
        "error": error_msg,
        "started_at": t_start,
        "finished_at": t_end,
        "wall_seconds": round(wall_seconds, 3),
        "llm_api_seconds": round(llm_api_seconds, 3),
        "tool_seconds": round(tool_seconds, 3),
        "mean_ttft_seconds": round(sum(ttft_samples) / len(ttft_samples), 3) if ttft_samples else None,
        "turns": turns,
        "tool_calls": tool_calls_count,
        "tool_errors": tool_errors_count,
        "prompt_tokens": prompt_tokens,
        "cached_prompt_tokens": cached_prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "decompiled_code": final_code,
        "address_lines": submitted_addr_lines,
    }

    trace_dir.mkdir(parents=True, exist_ok=True)
    trace_file = trace_dir / f"{task['task_id']}.json"
    trace_file.write_text(json.dumps({"record": record, "transcript": transcript}, indent=2))
    return record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, help="Arm ID from configs/models.yaml")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on number of tasks (0 = all 250)")
    ap.add_argument("--concurrency", type=int, default=0, help="Override concurrency from models.yaml")
    ap.add_argument("--retry-errors", action="store_true", help="Re-run tasks whose previous status was error/timeout")
    ap.add_argument("--score-inline", action="store_true", default=True, help="Score each completed task inline")
    args = ap.parse_args()

    models_cfg = load_yaml(REPO_ROOT / "configs/models.yaml")
    exp_cfg = models_cfg["experiment"]
    if args.arm not in models_cfg["models"]:
        print(f"Unknown arm '{args.arm}'. Available: {list(models_cfg['models'].keys())}", file=sys.stderr)
        sys.exit(1)
    mcfg = models_cfg["models"][args.arm]
    concurrency = args.concurrency or int(mcfg.get("concurrency", 4))

    tasks = build_task_index(REPO_ROOT)
    if args.limit > 0:
        tasks = tasks[: args.limit]
    total_target = len(tasks)

    arm_dir = REPO_ROOT / "runs" / args.arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    rec_path = arm_dir / "records.jsonl"
    score_path = arm_dir / "scores.jsonl"
    status_path = arm_dir / "status.json"
    trace_dir = arm_dir / "traces"

    existing_recs = {r["task_id"]: r for r in load_jsonl(rec_path)}
    todo_tasks = []
    for t in tasks:
        prev = existing_recs.get(t["task_id"])
        if prev is None:
            todo_tasks.append(t)
        elif args.retry_errors and prev.get("status") not in ("ok",):
            todo_tasks.append(t)

    write_lock = threading.Lock()
    completed_count = total_target - len(todo_tasks)
    run_started = time.time()

    def _update_status(state: str, active_tasks: list[str] | None = None, last_tid: str | None = None) -> None:
        st = {
            "arm_id": args.arm,
            "state": state,
            "concurrency": concurrency,
            "completed": completed_count,
            "total": total_target,
            "active_tasks": active_tasks or [],
            "last_completed_task": last_tid,
            "run_started_at": run_started,
            "updated_at": time.time(),
            "pid": os.getpid(),
        }
        tmp = status_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(st, indent=2))
        tmp.replace(status_path)

    print(
        f"[{args.arm}] Starting streaming sweep: {len(todo_tasks)} todo / {total_target} total "
        f"(already done: {completed_count}, concurrency={concurrency}, url={mcfg['base_url']})",
        flush=True,
    )
    _update_status("running")

    if not todo_tasks:
        _update_status("completed")
        print(f"[{args.arm}] All {total_target} tasks already completed.", flush=True)
        return

    active_set: set[str] = set()
    client = httpx.Client(
        headers={"Authorization": "Bearer EMPTY"},
        limits=httpx.Limits(max_connections=concurrency * 2, max_keepalive_connections=concurrency),
    )

    def _worker(task: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
        with write_lock:
            active_set.add(task["task_id"])
            _update_status("running", sorted(active_set))
        rec = run_one_task(task, args.arm, mcfg, exp_cfg, client, trace_dir)
        sc = None
        if args.score_inline:
            sc = score_single_record(rec, task)
            sc["record_finished_at"] = rec.get("finished_at")
        return rec, sc

    try:
        pool = ThreadPoolExecutor(max_workers=concurrency)
        try:
            futs = {pool.submit(_worker, t): t for t in todo_tasks}
            for fut in as_completed(futs):
                t = futs[fut]
                try:
                    rec, sc = fut.result()
                except Exception as exc:
                    print(f"[{args.arm}] FATAL worker error on {t['task_id']}: {exc}", flush=True)
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
                with write_lock:
                    active_set.discard(t["task_id"])
                    with open(rec_path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    if sc is not None:
                        with open(score_path, "a", encoding="utf-8") as fh:
                            fh.write(json.dumps(sc) + "\n")
                    completed_count += 1
                    _update_status("running", sorted(active_set), t["task_id"])
                    sc_str = (
                        f"GED={sc['ged']} TM={sc['type_match']} BM={sc['byte_match']} U={int(sc['union_perfect'])}"
                        if sc
                        else ""
                    )
                    print(
                        f"[{args.arm}] {completed_count:3d}/{total_target:3d} {t['task_id']} "
                        f"({t['opt']}/{t['format']}) status={rec['status']} "
                        f"{rec['wall_seconds']:.1f}s turns={rec['turns']} tok={rec['completion_tokens']} {sc_str}",
                        flush=True,
                    )
        finally:
            pool.shutdown(wait=True)
    finally:
        client.close()

    _update_status("completed")
    print(f"[{args.arm}] Sweep finished in {time.time() - run_started:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
