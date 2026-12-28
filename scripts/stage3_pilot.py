"""Run a compiler-feedback smoke benchmark on built-in arithmetic fixtures."""

import argparse
import difflib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

FIXTURES = {
    "bounded_sum": """
    unsigned total = 0;
    for (unsigned i = 0; i < (y & 15); ++i)
        total += (x ^ i) & 31;
    return total;
""",
    "piecewise": """
    if (x < y)
        return (y - x) / 3;
    return (x - y) ^ (y >> 2);
""",
    "bit_count": """
    unsigned count = y & 7;
    while (x) {
        x &= x - 1;
        ++count;
    }
    return count;
""",
}


def run(
    args: list[str], cwd: Path, source: str | None = None, timeout: int = 15,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args, cwd=cwd, input=source, text=True, capture_output=True, timeout=timeout, env=env
    )


def compile_c(
    cwd: Path, source: str, output: str, opt: str
) -> subprocess.CompletedProcess[str]:
    return run(
        ["gcc", opt, "-x", "c", "-c", "-o", output, "-"], cwd, source
    )


def instructions(cwd: Path, name: str) -> list[str]:
    result = run(["objdump", "-d", "--no-show-raw-insn", name], cwd)
    result.check_returncode()
    return re.findall(r"^\s*[0-9a-f]+:\s+(.+)$", result.stdout, re.MULTILINE)


def verify(cwd: Path, source: str, opt: str, target: list[str]) -> tuple[str, str]:
    compiled = compile_c(cwd, source, "candidate.o", opt)
    if compiled.returncode:
        return "compile_error", compiled.stderr[:4000]
    actual = instructions(cwd, "candidate.o")
    if target == actual:
        return "assembly_match", ""
    diff = "\n".join(difflib.unified_diff(actual, target, "candidate", "target"))
    return "assembly_mismatch", diff[:4000]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("--base-url")
    parser.add_argument("--rounds", type=int, choices=range(1, 6), default=3)
    args = parser.parse_args()
    if bool(args.model) != bool(args.base_url):
        parser.error("--model and --base-url must be supplied together")

    with tempfile.TemporaryDirectory(prefix="stage3-") as directory:
        cwd = Path(directory)
        config = cwd / "microagent.toml"
        tools = "bash read write edit multi_edit search ast git todo".split()
        config.write_text(
            'system_prompt_extra = "Return a single C function as plain text."\n'
            + "".join(f"\n[tools.{tool}]\nenabled = false\n" for tool in tools)
        )
        model_env = dict(os.environ, MICROAGENT_SKILLS="", MICROAGENT_SESSION_DIR="")
        for name, body in FIXTURES.items():
            for opt in ("-O0", "-O2"):
                original = f"unsigned fixture(unsigned x, unsigned y) {{{body}}}"
                compile_c(cwd, original, "target.o", opt).check_returncode()
                target = instructions(cwd, "target.o")
                started = perf_counter()
                decompiled = run(["kuna", "decompile", "target.o", "fixture"], cwd)
                decompiled.check_returncode()
                kuna_time = perf_counter() - started
                status, feedback = verify(cwd, decompiled.stdout, opt, target)
                print(json.dumps(dict(
                    fixture=name, optimization=opt, arm="kuna", round=0,
                    status=status, wall_seconds=perf_counter() - started,
                )), flush=True)
                if not args.model:
                    continue
                for arm in ("assembly+llm", "kuna+llm"):
                    candidate = decompiled.stdout if arm == "kuna+llm" else ""
                    diagnostic = feedback if candidate else ""
                    if arm == "kuna+llm" and status == "assembly_match":
                        print(json.dumps(dict(
                            fixture=name, optimization=opt, arm=arm, round=0,
                            status=status, wall_seconds=kuna_time,
                        )), flush=True)
                        continue
                    for iteration in range(1, args.rounds + 1):
                        prompt = (
                            f"Recover equivalent C from this synthetic GCC {opt} fixture. "
                            "Use signature unsigned fixture(unsigned x, unsigned y). "
                            "Aim for matching GCC assembly. Return only the function.\n"
                            + "\n".join(target)
                            + f"\nPrevious candidate:\n{candidate}\nVerifier:\n{diagnostic}"
                        )
                        started = perf_counter()
                        result = run([
                            "microagent", "--config", str(config), "--model", args.model,
                            "--base-url", args.base_url, "--prompt-file", "-",
                            "--max-turns", "1", "--max-tokens", "768",
                            "--reasoning-effort", "none",
                            "--stall-timeout", "60",
                        ], cwd, prompt, timeout=90, env=model_env)
                        lines = result.stdout.splitlines()
                        usage = None
                        if lines and lines[-1].startswith('{"type":"usage"'):
                            usage = json.loads(lines.pop())["usage"]
                        candidate = re.sub(
                            r"\A```(?:c)?\s*|\s*```\Z", "", "\n".join(lines).strip()
                        )
                        if result.returncode == 3:
                            outcome = "incomplete_generation"
                            diagnostic = "The previous answer was incomplete. Return only compact C."
                            candidate = ""
                        else:
                            if result.returncode:
                                raise RuntimeError(result.stderr.strip())
                            outcome, diagnostic = verify(cwd, candidate, opt, target)
                        print(json.dumps(dict(
                            fixture=name, optimization=opt, arm=arm, round=iteration,
                            status=outcome, usage=usage, wall_seconds=perf_counter() - started,
                        )), flush=True)
                        if outcome == "assembly_match":
                            break


if __name__ == "__main__":
    main()
