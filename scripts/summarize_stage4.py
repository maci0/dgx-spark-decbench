"""Summarize the paired Codex and Mistral refinement runs."""

import json
import sys
from pathlib import Path


def load(directory: Path) -> dict:
    records = {file.stem: json.loads(file.read_text()) for file in directory.glob("*.json")}
    if len(records) != 250:
        raise ValueError(f"{directory}: expected 250 completed cases")
    return records


def main(codex_path: Path, mistral_path: Path) -> None:
    codex, mistral = load(codex_path), load(mistral_path)
    if codex.keys() != mistral.keys() or any(
        row["baseline"] != mistral[key]["baseline"] for key, row in codex.items()
    ):
        raise ValueError("Cases or Kuna baseline differ")
    print("# Stage 4 · Paired Codex and Mistral refinement")
    print("\nSame 250 benign GCC cases, Kuna seed, and exact-disassembly verifier. "
          "The runners and generation limits differ.")
    print("\n| Runner | Round cap | Exact matches | Calls | Reported tokens | Calls with usage | Summed request time | Tool actions |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, records in (("Codex", codex), ("Mistral 5 Nano", mistral)):
        for cap in range(1, 4):
            matches = calls = tokens = coverage = actions = 0
            seconds = 0.0
            for row in records.values():
                attempts = [attempt for attempt in row["attempts"] if attempt["round"] <= cap]
                matches += row["baseline"] == "assembly_match" or any(
                    attempt["status"] == "assembly_match" for attempt in attempts
                )
                calls += len(attempts)
                tokens += sum((attempt["usage"] or {}).get("total_tokens", 0) for attempt in attempts)
                coverage += sum(attempt["usage"] is not None for attempt in attempts)
                actions += sum(attempt.get("tool_calls", 0) for attempt in attempts)
                seconds += sum(attempt["seconds"] for attempt in attempts)
            print(f"| {name} | {cap} | {matches}/250 | {calls:,} | {tokens:,} | {coverage:,} | {seconds:,.1f} s | {actions:,} |")
    codex_only = sum(row["status"] == "assembly_match" and mistral[key]["status"] != "assembly_match"
                     for key, row in codex.items())
    mistral_only = sum(row["status"] != "assembly_match" and mistral[key]["status"] == "assembly_match"
                       for key, row in codex.items())
    print(f"\nAt three rounds, Codex uniquely matched {codex_only} cases and Mistral uniquely matched {mistral_only}.")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
