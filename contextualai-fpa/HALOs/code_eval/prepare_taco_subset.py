#!/usr/bin/env python3
"""Prepare a deterministic medium-difficulty TACO subset for coding experiments."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List

from datasets import concatenate_datasets, load_dataset

from code_eval.common import load_json_maybe, write_jsonl


def _load_taco(split: str, difficulties: List[str], cache_dir: str | None):
    def _load_one(config_name: str):
        kwargs: Dict[str, Any] = {"split": split}
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
        try:
            return load_dataset("BAAI/TACO", config_name, trust_remote_code=True, **kwargs)
        except TypeError:
            return load_dataset("BAAI/TACO", config_name, **kwargs)

    if not difficulties or difficulties == ["ALL"]:
        return _load_one("ALL")

    datasets = [_load_one(difficulty) for difficulty in difficulties]
    if len(datasets) == 1:
        return datasets[0]
    return concatenate_datasets(datasets)


def _parse_list_field(value: Any) -> Any:
    parsed = load_json_maybe(value, default=value)
    return parsed


def _normalize_row(row: Dict[str, Any], idx: int, include_solutions: bool) -> Dict[str, Any] | None:
    input_output = load_json_maybe(row.get("input_output"), default=None)
    if not isinstance(input_output, dict):
        return None
    if not input_output.get("inputs") or not input_output.get("outputs"):
        return None

    record: Dict[str, Any] = {
        "task_id": f"taco_{idx}",
        "question": row.get("question", ""),
        "starter_code": row.get("starter_code", "") or "",
        "input_output": input_output,
        "difficulty": row.get("difficulty", ""),
        "name": row.get("name", ""),
        "source": row.get("source", ""),
        "url": row.get("url", ""),
        "tags": _parse_list_field(row.get("tags", "")),
        "raw_tags": _parse_list_field(row.get("raw_tags", "")),
        "skill_types": _parse_list_field(row.get("skill_types", "")),
        "time_limit": row.get("time_limit", ""),
        "memory_limit": row.get("memory_limit", ""),
    }

    if include_solutions:
        record["solutions"] = load_json_maybe(row.get("solutions"), default=[])

    return record


def build_subset(args: argparse.Namespace) -> List[Dict[str, Any]]:
    ds = _load_taco(args.split, args.difficulties, args.cache_dir)

    rows = []
    seen_questions = set()
    for idx, row in enumerate(ds):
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
    parser.add_argument("--output", type=Path, default=Path("data/taco_medium_10000.jsonl"))
    parser.add_argument("--count", type=int, default=10_000)
    parser.add_argument(
        "--difficulties",
        nargs="+",
        default=["MEDIUM", "MEDIUM_HARD"],
        help="TACO difficulty filters. Default uses the two middle buckets to reach about 10k examples.",
    )
    parser.add_argument("--split", default="train")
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
                "dataset": "BAAI/TACO",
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

    print(f"Wrote {n} TACO records to {args.output}")
    print(f"Wrote metadata to {meta_path}")
    if n < args.count:
        print(f"WARNING: only found {n} usable records for the selected filters.")


if __name__ == "__main__":
    main()
