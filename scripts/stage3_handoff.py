"""Run a verifier-guided cascade on the 250 built-in benign GCC cases."""

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter
from typing import TypedDict

from stage3_pilot import compile_c, disassembly, full_fixtures, run, verify

STAGES = (
    ("mistral5", "nemochonk-nano", 3),
    ("qwen4", "nvidia/Qwen4-35B-A3B-NVFP4", 2),
    ("gemma", "nvidia/Gemma-4-26B-A4B-NVFP4", 1),
)


class CaseState(TypedDict):
    case: str
    candidate: str
    feedback: str
    status: str
    baseline: str
    attempts: list[dict]


def codex_answer(response: subprocess.CompletedProcess[str]) -> tuple[str, dict, int]:
    if response.returncode:
        raise RuntimeError(response.stderr.strip() or response.stdout[-2000:])
    events = [json.loads(line) for line in response.stdout.splitlines() if line.strip()]
    items = [event["item"] for event in events if event["type"] == "item.completed"]
    answers = [item["text"] for item in items if item["type"] == "agent_message"]
    usage = next(event["usage"] for event in reversed(events) if event["type"] == "turn.completed")
    usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
    tool_calls = sum(item["type"] not in {"agent_message", "reasoning"} for item in items)
    return answers[-1] if answers else "", usage, tool_calls


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=int, choices=range(len(STAGES)))
    parser.add_argument("endpoint")
    parser.add_argument("output", type=Path)
    parser.add_argument("shard", type=int, choices=range(32))
    parser.add_argument("--codex", action="store_true", help="run a three-round Kuna-seeded Codex control")
    args = parser.parse_args()
    if args.codex and args.stage != 0:
        parser.error("--codex requires stage 0")
    label, model, limit = STAGES[args.stage]
    if args.codex:
        label, limit = "codex", 3
    stage_dir = args.output / label
    stage_dir.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, MICROAGENT_SKILLS="", MICROAGENT_SESSION_DIR="")
    cases = [(name, body, opt) for name, body in full_fixtures().items()
             for opt in ("-O0", "-O2")]

    with tempfile.TemporaryDirectory(prefix="stage3-handoff-") as tmp:
        cwd = Path(tmp)
        empty = cwd / "empty"
        empty.mkdir()
        config = cwd / "microagent.toml"
        tools = "bash read write edit multi_edit search ast git todo".split()
        config.write_text(
            'system_prompt_extra = "Return a single C function as plain text."\n'
            + "".join(f"\n[tools.{tool}]\nenabled = false\n" for tool in tools)
        )
        for name, body, opt in cases[args.shard::32]:
            key = f"{name}{opt}.json"
            path = stage_dir / key
            if path.exists():
                continue
            compile_c(cwd, f"unsigned fixture(unsigned x, unsigned y) {{{body}}}",
                      "target.o", opt).check_returncode()
            target = disassembly(cwd, "target.o")
            addressed = "\n".join(disassembly(cwd, "target.o", addresses=True))
            state: CaseState
            if args.stage:
                previous = args.output / STAGES[args.stage - 1][0] / key
                state = json.loads(previous.read_text())
            else:
                kuna = run(["kuna", "decompile", "target.o", "fixture"], cwd)
                kuna.check_returncode()
                status, feedback = verify(cwd, kuna.stdout, opt, target)
                state = dict(case=key, candidate=kuna.stdout, feedback=feedback,
                             status=status, baseline=status, attempts=[])
            command = [
                "microagent", "--config", str(config), "--model", model,
                "--base-url", args.endpoint, "--prompt-file", "-", "--max-turns", "1",
                "--max-tokens", "1536", "--reasoning-effort", "none", "--stall-timeout", "120",
            ]
            if args.codex:
                command = [
                    "codex", "exec", "--json", "--ephemeral", "--ignore-user-config",
                    "--skip-git-repo-check", "--no-subagents", "--no-read-memories",
                    "--web-search", "disabled", "--sandbox", "read-only", "-",
                ]
            for iteration in range(1, limit + 1):
                if state["status"] == "assembly_match":
                    break
                prompt = (
                    f"Recover equivalent C from this synthetic GCC {opt} fixture. "
                    "Use signature unsigned fixture(unsigned x, unsigned y). "
                    "Aim for matching GCC assembly. Return only the function.\n"
                    f"{addressed}\nPrevious candidate:\n{state['candidate']}\n"
                    f"Verifier:\n{state['feedback']}"
                )
                started = perf_counter()
                usage = None
                tool_calls = 0
                if args.codex:
                    prompt = "Use only the supplied text. Do not call tools or read files.\n" + prompt
                try:
                    response = run(command, empty if args.codex else cwd, prompt, timeout=180, env=environment)
                except subprocess.TimeoutExpired:
                    outcome = "timeout"
                else:
                    if args.codex:
                        answer, usage, tool_calls = codex_answer(response)
                        lines = answer.splitlines()
                    else:
                        lines = response.stdout.splitlines()
                    if not args.codex and lines and lines[-1].startswith('{"type":"usage"'):
                        usage = json.loads(lines.pop())["usage"]
                    if response.returncode == 3:
                        outcome = "incomplete_generation"
                    elif response.returncode:
                        raise RuntimeError(response.stderr.strip())
                    else:
                        candidate = re.sub(r"\A```(?:c)?\s*|\s*```\Z", "", "\n".join(lines).strip())
                        outcome, feedback = verify(cwd, candidate, opt, target)
                        if outcome != "compile_error":
                            state.update(candidate=candidate, feedback=feedback, status=outcome)
                        else:
                            state["feedback"] += "\nThe latest attempted revision failed compilation.\n" + feedback
                            state["feedback"] = state["feedback"][-6000:]
                state["attempts"].append(dict(model=label, round=iteration, status=outcome,
                                              usage=usage, tool_calls=tool_calls, seconds=perf_counter() - started))
            pending = path.with_suffix(".partial")
            pending.write_text(json.dumps(state))
            pending.replace(path)


if __name__ == "__main__":
    main()
