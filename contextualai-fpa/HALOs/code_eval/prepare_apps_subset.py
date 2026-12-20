#!/usr/bin/env python3
"""Prepare a deterministic random APPS subset for coding experiments."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from datasets import load_dataset

from code_eval.common import load_json_maybe, write_jsonl


def _normalize_row(row: Dict[str, Any], idx: int, include_solutions: bool) -> Dict[str, Any] | None:
    input_output = load_json_maybe(row.get("input_output"), default=None)
    if not isinstance(input_output, dict):
        return None
    if not input_output.get("inputs") or not input_output.get("outputs"):
        return None

    problem_id = row.get("problem_id", row.get("id", idx))
    record: Dict[str, Any] = {
        "task_id": f"apps_{problem_id}",
        "problem_id": problem_id,
        "question": row.get("question", ""),
        "starter_code": row.get("starter_code", "") or "",
        "input_output": input_output,
        "difficulty": row.get("difficulty", ""),
        "url": row.get("url", ""),
    }

    if include_solutions:
        record["solutions"] = load_json_maybe(row.get("solutions"), default=[])

    return record


def build_subset(args: argparse.Namespace) -> List[Dict[str, Any]]:
    kwargs: Dict[str, Any] = {"split": args.split, "trust_remote_code": True}
    if args.cache_dir:
        kwargs["cache_dir"] = args.cache_dir

    ds = load_dataset("codeparrot/apps", **kwargs)

    difficulties = {d.lower() for d in args.difficulties}
    use_all = not difficulties or "all" in difficulties

    rows = []
    seen_questions = set()
    for idx, row in enumerate(ds):
        if not use_all and str(row.get("difficulty", "")).lower() not in difficulties:
            continue
        record = _normalize_row(row, idx, include_solutions=args.include_solutions)
        if record is None:
            continue
        question_key = record["question"].strip()
        if args.dedupe and question_key in seen_questions:
            continue
        seen_questions.add(question_key)
        rows.append(record)

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    return rows[: args.count]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/apps_train_500.jsonl"))
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--split", default="train")
    parser.add_argument(
        "--difficulties",
        nargs="+",
        default=["all"],
        choices=["all", "introductory", "interview", "competition"],
        help="APPS difficulty filters.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--include-solutions", action="store_true")
    parser.add_argument("--no-dedupe", dest="dedupe", action="store_false")
    parser.set_defaults(dedupe=True)
    args = parser.parse_args()

    subset = build_subset(args)
    n = write_jsonl(args.output, subset)

    counts = Counter(row.get("difficulty", "") for row in subset)
    meta_path = args.output.with_suffix(args.output.suffix + ".meta.json")
    meta_path.write_text(
        json.dumps(
            {
                "dataset": "codeparrot/apps",
                "split": args.split,
                "requested_count": args.count,
                "written_count": n,
                "difficulties": args.difficulties,
                "difficulty_counts": dict(counts),
                "seed": args.seed,
                "include_solutions": args.include_solutions,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"Wrote {n} APPS records to {args.output}")
    print(f"Wrote metadata to {meta_path}")
    if n < args.count:
        print(f"WARNING: only found {n} usable records for the selected filters.")


if __name__ == "__main__":
    main()
