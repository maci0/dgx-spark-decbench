"""Report the match and cost of each live handoff stopping point."""

import json
import sys
from pathlib import Path

from stage3_handoff import STAGES


def main(directory: Path) -> None:
    cases = {}
    for model, _, _ in STAGES:
        rows = {path.stem: json.loads(path.read_text()) for path in (directory / model).glob("*.json")}
        if len(rows) != 250 or (cases and rows.keys() != cases.keys()):
            raise ValueError(f"{model}: expected the same 250 completed cases")
        cases = rows

    print("# Stage 3 live model handoff")
    print("\n250 benign GCC cases. The verifier compares objdump instruction text.")
    print("\n| Stopping point | Matches | Calls | Reported tokens | Calls with usage | Summed request time |")
    print("|---|---:|---:|---:|---:|---:|")
    budgets: dict[str, int] = {}
    for model, _, cap in STAGES:
        for limit in range(1, cap + 1):
            budgets[model] = limit
            matches = calls = tokens = with_usage = 0
            seconds = 0.0
            for case in cases.values():
                attempts = [row for row in case["attempts"] if row["round"] <= budgets.get(row["model"], 0)]
                matches += case["baseline"] == "assembly_match" or any(
                    row["status"] == "assembly_match" for row in attempts
                )
                calls += len(attempts)
                tokens += sum((row["usage"] or {}).get("total_tokens", 0) for row in attempts)
                with_usage += sum(row["usage"] is not None for row in attempts)
                seconds += sum(row["seconds"] for row in attempts)
            label = " → ".join(["Kuna", *(f"{name} ({rounds})" for name, rounds in budgets.items())])
            print(f"| {label} | {matches}/250 | {calls:,} | {tokens:,} | {with_usage:,} | {seconds:,.1f} s |")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
