#!/usr/bin/env python3
"""Summarize n-sample code-evaluation outputs with avg@n and pass@n."""

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any


PASS = "pass"


def _avg(values: list[float]) -> float:
    return mean(values) if values else 0.0


def summarize_evalplus(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text())
    base_counts: list[int] = []
    plus_counts: list[int] = []
    totals: list[int] = []

    for samples in data["eval"].values():
        total = len(samples)
        totals.append(total)
        base_counts.append(sum(row.get("base_status") == PASS for row in samples))
        plus_counts.append(
            sum(
                row.get("base_status") == PASS and row.get("plus_status") == PASS
                for row in samples
            )
        )

    return {
        "path": str(path),
        "num_tasks": len(totals),
        "min_samples_per_task": min(totals) if totals else 0,
        "max_samples_per_task": max(totals) if totals else 0,
        "base": {
            "avg": _avg([c / t for c, t in zip(base_counts, totals) if t]),
            "pass": _avg([float(c > 0) for c in base_counts]),
        },
        "plus": {
            "avg": _avg([c / t for c, t in zip(plus_counts, totals) if t]),
            "pass": _avg([float(c > 0) for c in plus_counts]),
        },
    }


def summarize_lcb(path: Path) -> dict[str, Any]:
    rows = json.loads(path.read_text())
    totals = [len(row.get("graded_list", [])) for row in rows]
    counts = [sum(bool(x) for x in row.get("graded_list", [])) for row in rows]

    return {
        "path": str(path),
        "num_tasks": len(rows),
        "min_samples_per_task": min(totals) if totals else 0,
        "max_samples_per_task": max(totals) if totals else 0,
        "avg": _avg([c / t for c, t in zip(counts, totals) if t]),
        "pass": _avg([float(c > 0) for c in counts]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--humaneval", type=Path)
    parser.add_argument("--mbpp", type=Path)
    parser.add_argument("--lcb", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    summary: dict[str, Any] = {"n": args.n}
    if args.humaneval:
        summary["humaneval"] = summarize_evalplus(args.humaneval)
    if args.mbpp:
        summary["mbpp"] = summarize_evalplus(args.mbpp)
    if args.lcb:
        summary["lcb"] = summarize_lcb(args.lcb)

    label = f"@{args.n}"
    for dataset in ("humaneval", "mbpp"):
        if dataset in summary:
            for suite in ("base", "plus"):
                values = summary[dataset][suite]
                values[f"avg{label}"] = values.pop("avg")
                values[f"pass{label}"] = values.pop("pass")
    if "lcb" in summary:
        summary["lcb"][f"avg{label}"] = summary["lcb"].pop("avg")
        summary["lcb"][f"pass{label}"] = summary["lcb"].pop("pass")

    text = json.dumps(summary, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
