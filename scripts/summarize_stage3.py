"""Summarize finished full-scale Stage 3 records."""

import json
import sys
from collections import Counter, defaultdict
from itertools import permutations, product
from pathlib import Path
from typing import TypedDict


def summarize(directory: Path, label: str) -> dict:
    shards = list(directory.glob(f"{label}-*.jsonl"))
    rows = [json.loads(line) for shard in shards for line in shard.read_text().splitlines()]
    metrics = {}
    baseline = sum(row["wall_seconds"] for row in rows if row["arm"] == "kuna")
    for arm in ("kuna", "assembly+llm", "kuna+llm"):
        selected = [row for row in rows if row["arm"] == arm]
        cases = {(row["fixture"], row["optimization"]) for row in selected}
        if len(cases) != 250 or len(shards) != 32:
            raise ValueError(f"{label} {arm}: expected 250 cases and 32 completed shards")
        calls = [row for row in selected if row["round"]]
        matches = Counter(row["round"] for row in selected if row["status"] == "assembly_match")
        metrics[arm] = {
            "cases": len(cases),
            "assembly_matches": sum(matches.values()),
            "first_match_by_round": dict(sorted(matches.items())),
            "model_calls": len(calls),
            "incomplete_calls": sum(row["status"] == "incomplete_generation" for row in calls),
            "timed_out_calls": sum(row["status"] == "timeout" for row in calls),
            "calls_with_usage": sum(row["usage"] is not None for row in calls),
            "total_tokens": sum((row["usage"] or {}).get("total_tokens", 0) for row in calls),
            "summed_case_seconds": baseline if arm == "kuna" else (
                sum(row["wall_seconds"] for row in calls)
                + (baseline if arm == "kuna+llm" else 0)
            ),
        }
    return metrics


class CascadeResult(TypedDict):
    models: tuple[str, ...]
    round_limits: tuple[int, ...]
    matches: int
    added_by_second: int
    model_calls: int
    total_tokens: int
    summed_request_seconds: float
    token_pareto: bool
    call_pareto: bool
    time_pareto: bool
    added_by_stage: tuple[int, ...]


def replay_cascades(directory: Path, labels: list[str]) -> list[CascadeResult]:
    """Replay exact-match early stopping using independent Kuna-first attempts."""
    per_model = {}
    for label in labels:
        cases = defaultdict(list)
        for shard in directory.glob(f"{label}-*.jsonl"):
            for line in shard.read_text().splitlines():
                row = json.loads(line)
                if row["arm"] == "kuna+llm":
                    cases[row["fixture"], row["optimization"]].append(row)
        if len(cases) != 250:
            raise ValueError(f"{label}: expected 250 cases for cascade replay")
        per_model[label] = cases

    results: list[CascadeResult] = []
    orders = [order for length in range(min(3, len(labels)) + 1)
              for order in permutations(labels, length)]
    case_keys = per_model[labels[0]].keys()
    if any(cases.keys() != case_keys for cases in per_model.values()):
        raise ValueError("Models have different case sets")
    for order in orders:
        for budgets in product(range(1, 4), repeat=len(order)):
            matches = calls = tokens = 0
            added = [0] * len(order)
            seconds = 0.0
            for case in case_keys:
                solved = any(row["round"] == 0 and row["status"] == "assembly_match"
                             for row in per_model[labels[0]][case])
                for index, (label, budget) in enumerate(zip(order, budgets, strict=True)):
                    if solved:
                        break
                    attempts = [row for row in per_model[label][case] if 0 < row["round"] <= budget]
                    solved = any(row["status"] == "assembly_match" for row in attempts)
                    added[index] += solved
                    calls += len(attempts)
                    tokens += sum((row["usage"] or {}).get("total_tokens", 0) for row in attempts)
                    seconds += sum(row["wall_seconds"] for row in attempts)
                matches += solved
            results.append(dict(
                models=order, round_limits=budgets, matches=matches,
                added_by_second=added[1] if len(added) > 1 else 0, added_by_stage=tuple(added),
                model_calls=calls, total_tokens=tokens, summed_request_seconds=seconds,
                token_pareto=False, call_pareto=False, time_pareto=False,
            ))
    for result in results:
        for metric, flag in (
            ("total_tokens", "token_pareto"),
            ("model_calls", "call_pareto"),
            ("summed_request_seconds", "time_pareto"),
        ):
            result[flag] = not any(
                other["matches"] >= result["matches"]
                and other[metric] <= result[metric]
                and (other["matches"], other[metric]) != (result["matches"], result[metric])
                for other in results
            )
    return sorted(results, key=lambda result: (result["total_tokens"], -result["matches"]))


def report(results: dict[str, dict]) -> str:
    lines = [
        "# Full-scale Stage 3 results",
        "",
        "250 benign GCC cases per arm. A match means objdump instruction-text equality.",
        "",
        "| Model | Setup | Matches | Round 0 / 1 / 2 / 3 | Calls | Tokens reported | Summed case time |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for label, arms in results.items():
        for arm, metrics in arms.items():
            rounds = " / ".join(str(metrics["first_match_by_round"].get(i, 0)) for i in range(4))
            lines.append(
                f'| {label} | {arm} | {metrics["assembly_matches"]}/250 | {rounds} | '
                f'{metrics["model_calls"]:,} | {metrics["total_tokens"]:,} | '
                f'{metrics["summed_case_seconds"]:,.1f} s |'
            )
    lines.extend([
        "",
        "Counts by round show the first match per case. Round 0 is the Kuna baseline. "
        "Summed case time includes concurrent requests. See the JSON summary for timeout "
        "and token-coverage counts.",
    ])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    labels = sys.argv[2:] or ["qwen4", "gemma"]
    results = {label: summarize(directory, label) for label in labels}
    cascades = replay_cascades(directory, labels)
    (directory / "cascades.json").write_text(json.dumps(cascades, indent=2) + "\n")
    (directory / "RESULTS.md").write_text(report(results))
    print(json.dumps(results, indent=2))
