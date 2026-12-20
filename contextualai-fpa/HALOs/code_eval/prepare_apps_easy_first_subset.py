#!/usr/bin/env python3
"""Prepare an APPS train subset by sampling easier difficulties first."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from datasets import load_dataset

from code_eval.common import write_jsonl
from code_eval.prepare_apps_subset import _normalize_row


DEFAULT_DIFFICULTY_ORDER = ["introductory", "interview", "competition"]


def build_subset(args: argparse.Namespace) -> List[Dict[str, Any]]:
    kwargs: Dict[str, Any] = {"split": args.split, "trust_remote_code": True}
    if args.cache_dir:
        kwargs["cache_dir"] = args.cache_dir

    ds = load_dataset("codeparrot/apps", **kwargs)

    buckets: Dict[str, List[Dict[str, Any]]] = {diff: [] for diff in args.difficulty_order}
    seen_questions = set()
    for idx, row in enumerate(ds):
        record = _normalize_row(row, idx, include_solutions=args.include_solutions)
        if record is None:
            continue
        if args.dedupe:
            question_key = record["question"].strip()
            if question_key in seen_questions:
                continue
            seen_questions.add(question_key)

        diff = str(record.get("difficulty", "")).lower()
        if diff in buckets:
            buckets[diff].append(record)

    rng = random.Random(args.seed)
    selected: List[Dict[str, Any]] = []
    for diff in args.difficulty_order:
        rows = buckets[diff]
        rng.shuffle(rows)
        remaining = args.count - len(selected)
        if remaining <= 0:
            break
        selected.extend(rows[:remaining])

    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/apps_train_easy_first_10000.jsonl"))
    parser.add_argument("--count", type=int, default=10000)
    parser.add_argument("--split", default="train")
    parser.add_argument("--difficulty-order", nargs="+", default=DEFAULT_DIFFICULTY_ORDER)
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
                "difficulty_order": args.difficulty_order,
                "difficulty_counts": dict(counts),
                "seed": args.seed,
                "include_solutions": args.include_solutions,
                "dedupe": args.dedupe,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"Wrote {n} APPS records to {args.output}")
    print(f"Wrote metadata to {meta_path}")
    if n < args.count:
        print(f"WARNING: only found {n} usable records for the selected split/order.")


if __name__ == "__main__":
    main()
