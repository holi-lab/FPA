#!/usr/bin/env python3
"""Convert a scored TACO results.jsonl into a pairwise_feedback dataset for DPO/FPA.

For each problem we form the *full cartesian product* of (passing x failing)
completions -- i.e. every correct solution is paired against every incorrect one.
Per-prompt pair count can later be capped at train time via ``max_prompt_count``;
this script intentionally keeps all possible pairs.

Output schema matches train/dataloader.py:get_feedback (pairwise_feedback):
    {prompt, output_A, output_B, label, reward_A, reward_B,
     reward_difference, type, split}
"""

import argparse
import json
import random
from collections import defaultdict
from itertools import product
from pathlib import Path
from typing import Any, Dict, List

from code_eval.common import build_code_prompt, iter_jsonl, write_jsonl


def _unique_keep_order(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for it in items:
        if it not in seen:
            seen.add(it)
            out.append(it)
    return out


def build_pairwise(
    results_path: Path,
    test_frac: float,
    seed: int,
    dedupe: bool,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)

    # group completions by task, splitting into passing / failing
    by_task: Dict[str, Dict[str, Any]] = {}
    for row in iter_jsonl(results_path):
        tid = row["task_id"]
        slot = by_task.setdefault(tid, {"task": row["task"], "pass": [], "fail": []})
        (slot["pass"] if row.get("passed") else slot["fail"]).append(row.get("completion", ""))

    records: List[Dict[str, Any]] = []
    prompt_keys: List[str] = []  # one entry per task that yields >=1 pair

    for tid, slot in by_task.items():
        correct = slot["pass"]
        incorrect = slot["fail"]
        if dedupe:
            correct = _unique_keep_order(correct)
            incorrect = _unique_keep_order(incorrect)
        # drop empty completions, which carry no learning signal
        correct = [c for c in correct if c.strip()]
        incorrect = [c for c in incorrect if c.strip()]
        if not correct or not incorrect:
            continue

        task = slot["task"]
        prompt_str = build_code_prompt(
            task["question"],
            starter_code=task.get("starter_code", ""),
            use_chat_template=False,
        )
        prompt_msgs = [{"role": "user", "content": prompt_str}]
        prompt_keys.append(tid)

        for good, bad in product(correct, incorrect):
            good_msg = [{"role": "assistant", "content": good}]
            bad_msg = [{"role": "assistant", "content": bad}]
            if rng.random() < 0.5:
                output_a, output_b, label, ra, rb = good_msg, bad_msg, 1, 1, 0
            else:
                output_a, output_b, label, ra, rb = bad_msg, good_msg, 0, 0, 1
            records.append(
                {
                    # Keep the source task id so held-out executable-code
                    # evaluation can be reconstructed without prompt matching.
                    "task_id": tid,
                    "prompt": prompt_msgs,
                    "output_A": output_a,
                    "output_B": output_b,
                    "label": label,
                    "reward_A": ra,
                    "reward_B": rb,
                    "reward_difference": 1,
                    "type": "pairwise_feedback",
                }
            )

    # split at the prompt(task) level so no problem leaks across train/test
    rng2 = random.Random(seed)
    rng2.shuffle(prompt_keys)
    n_test = int(test_frac * len(prompt_keys))
    test_ids = set(prompt_keys[:n_test])
    for rec in records:
        rec["split"] = "test" if rec["task_id"] in test_ids else "train"

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="Scored results.jsonl from taco_vllm_eval")
    parser.add_argument("--output", type=Path, required=True, help="Output pairwise_feedback .json path")
    parser.add_argument("--test-frac", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-dedupe", dest="dedupe", action="store_false",
                        help="Keep duplicate completions (default: dedupe identical completions per side)")
    parser.set_defaults(dedupe=True)
    args = parser.parse_args()

    records = build_pairwise(args.results, args.test_frac, args.seed, args.dedupe)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False)

    n_train = sum(1 for r in records if r["split"] == "train")
    n_test = len(records) - n_train
    n_prompts = len({" ".join(m["content"] for m in r["prompt"]) for r in records})
    print(f"Wrote {len(records)} pairs to {args.output}")
    print(f"  unique prompts: {n_prompts} | train pairs: {n_train} | test pairs: {n_test}")


if __name__ == "__main__":
    main()
