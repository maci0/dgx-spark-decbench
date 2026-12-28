"""Update dashboard and report from the completed three-model Stage 3 sweep."""

import json
import re
import sys
from html import escape
from pathlib import Path

LABELS = {"qwen4": "Qwen4", "gemma": "Gemma", "mistral5": "Mistral 5 Nano"}
DASHBOARDS = ("dashboard/index.html", "docs/index.html", "reports/dashboard_snapshot.html")


def schedule(row: dict) -> str:
    steps = (f"{LABELS[model]} ({rounds})"
             for model, rounds in zip(row["models"], row["round_limits"], strict=True))
    return " → ".join(("Kuna", *steps))


def bar(label: str, matches: int, best: bool = False) -> str:
    percent = matches / 2.5
    class_name = "stage3-bar best" if best else "stage3-bar"
    return (
        f'<div><dt>{escape(label)}</dt><dd class="stage3-track" aria-hidden="true">'
        f'<span class="{class_name}" style="width:{percent:.1f}%"></span></dd>'
        f'<dd class="stage3-value">{percent:.1f}%</dd></div>'
    )


def update(source: Path, repo: Path) -> None:
    summary_text = (source / "summary.json").read_text()
    cascade_text = (source / "cascades.json").read_text()
    summary = json.loads(summary_text)
    cascades = json.loads(cascade_text)
    if set(summary) != set(LABELS) or len(cascades) != 226:
        raise ValueError("Expected complete three-model summary and cascade grid")
    if any(arm["cases"] != 250 for model in summary.values() for arm in model.values()):
        raise ValueError("Expected 250 cases per arm")

    pairs = [row for row in cascades if len(row["models"]) >= 2]
    best = min(pairs, key=lambda row: (-row["matches"], row["total_tokens"]))
    around_million = max((row for row in cascades if row["total_tokens"] <= 1_100_000),
                         key=lambda row: (row["matches"], -row["total_tokens"]))
    best_pair = min((row for row in pairs if len(row["models"]) == 2),
                    key=lambda row: (-row["matches"], row["total_tokens"]))
    options = [(schedule(best), best["matches"])]
    if best_pair != best:
        options.append((schedule(best_pair), best_pair["matches"]))
    for label, model in summary.items():
        options.extend([
            (f"Kuna → {LABELS[label]}", model["kuna+llm"]["assembly_matches"]),
            (f"{LABELS[label]} from assembly", model["assembly+llm"]["assembly_matches"]),
        ])
    options.append(("Kuna alone", summary["qwen4"]["kuna"]["assembly_matches"]))
    options.sort(key=lambda item: -item[1])
    bars = "\n".join("          " + bar(label, matches, label == schedule(best))
                     for label, matches in options)
    caption = (
        f'<strong>At most 1.1M tokens:</strong> {schedule(around_million)} reached '
        f'{around_million["matches"]}/250 with {around_million["total_tokens"]:,} tokens. '
        f'<strong>Highest measured cascade:</strong> {schedule(best)} reached '
        f'{best["matches"]}/250 ({best["matches"] / 2.5:.1f}%) with '
        f'{best["model_calls"]:,} calls and {best["total_tokens"]:,} tokens.'
    )
    graph_data = json.dumps(cascades, separators=(",", ":"))
    for filename in DASHBOARDS:
        path = repo / filename
        html = path.read_text()
        html, bars_count = re.subn(
            r'(id="stage3-figure-title"[^\n]*\n      <dl>\n).*?(\n      </dl>)',
            lambda m: m[1] + bars + m[2], html, count=1, flags=re.S,
        )
        html, data_count = re.subn(
            r'(id="stage3-cascade-data">)[^<]+', lambda m: m[1] + graph_data, html, count=1,
        )
        html, caption_count = re.subn(
            r'(<p class="figure-caption"><strong>)About 1M tokens:.*?</p>',
            '<p class="figure-caption">' + caption + '</p>', html, count=1,
        )
        if (bars_count, data_count, caption_count) != (1, 1, 1):
            raise ValueError(f"Missing Stage 3 dashboard sections in {filename}")
        path.write_text(html)

    report = (source / "RESULTS.md").read_text()
    report += (
        "\n## Cascade replay\n\n"
        "Each later model starts from Kuna's output and runs only on cases without "
        "an exact match. Token counts measure inference budget.\n\n"
        f"{schedule(best)} achieved {best['matches']}/250 exact matches with "
        f"{best['model_calls']:,} model calls and {best['total_tokens']:,} tokens. "
        f"{schedule(around_million)} achieved {around_million['matches']}/250 at a "
        "budget of at most 1.1 million tokens.\n\n"
        "[Method and reproduction commands](STAGE3_PILOT.md#full-scale-benign-follow-up) · "
        "[Summary](stage3/full-summary.json) · [All cascade budgets](stage3/cascades.json)\n"
    )
    report += (
        "\n### Most matches for each model order\n\n"
        "| Setup after Kuna | Matches | Model calls | Tokens |\n"
        "|---|---:|---:|---:|\n"
    )
    orders = sorted({tuple(row["models"]) for row in cascades}, key=lambda order: (len(order), order))
    for order in orders:
        row = min((row for row in cascades if tuple(row["models"]) == order),
                  key=lambda row: (-row["matches"], row["total_tokens"]))
        report += (
            f'| {schedule(row)} | {row["matches"]}/250 | '
            f'{row["model_calls"]:,} | {row["total_tokens"]:,} |\n'
        )
    (repo / "reports/STAGE3_FULL.md").write_text(report)
    (repo / "reports/stage3/full-summary.json").write_text(summary_text)
    (repo / "reports/stage3/cascades.json").write_text(cascade_text)


if __name__ == "__main__":
    update(Path(sys.argv[1]), Path(sys.argv[2]))
