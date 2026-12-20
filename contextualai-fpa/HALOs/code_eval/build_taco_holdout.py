#!/usr/bin/env python3
"""Recover unique held-out TACO tasks from pairwise data and scored samples."""

import argparse
import json
from pathlib import Path

from code_eval.common import iter_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairwise", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    records = json.loads(args.pairwise.read_text(encoding="utf-8"))
    test_ids = {row["task_id"] for row in records if row.get("split") == "test"}
    if not test_ids:
        raise ValueError("pairwise data contains no held-out task ids")

    tasks = {}
    for row in iter_jsonl(args.results):
        task_id = row.get("task_id")
        if task_id in test_ids:
            tasks[task_id] = row["task"]

    missing = test_ids.difference(tasks)
    if missing:
        raise ValueError(f"missing {len(missing)} held-out tasks in results")

    ordered = [tasks[task_id] for task_id in sorted(tasks)]
    write_jsonl(args.output, ordered)
    print(f"Wrote {len(ordered)} held-out tasks to {args.output}")


if __name__ == "__main__":
    main()
