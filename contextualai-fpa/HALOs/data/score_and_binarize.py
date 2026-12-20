#!/usr/bin/env python3
"""
Score and binarize a raw train samples JSON file.

Steps:
1. Load the raw samples (prompt, output, answer, prompt_id, ...)
2. Score each sample using score.py's answer extraction + math equivalence
3. Group by prompt_id (expects 8 samples per prompt)
4. Filter groups where all correct or all incorrect
5. Assign V value based on number correct out of 8:
   0->0.0, 1->0.195, 2->0.357, 3->0.497, 4->0.620,
   5->0.729, 6->0.828, 7->0.918, 8->1.0
6. Create binarized format (label, reward, type, split, value)
7. Save with indent=2

Usage:
    python score_and_binarize.py <input.json> --output <output.json>
"""

import sys
import json
import random
import argparse
from collections import defaultdict
from pathlib import Path

# Make sure score.py utilities are importable
sys.path.insert(0, str(Path(__file__).parent.parent))
from score import process_samples

# V lookup: number of correct answers out of 8 -> value baseline
V_LOOKUP = {
    0: 0.0,
    1: 0.195,
    2: 0.357,
    3: 0.497,
    4: 0.620,
    5: 0.729,
    6: 0.828,
    7: 0.918,
    8: 1.0,
}


def main():
    parser = argparse.ArgumentParser(description="Score and binarize train samples")
    parser.add_argument("input", help="Input JSON file (raw samples)")
    parser.add_argument("--output", help="Output JSON file (binarized). Default: <input>_binarized.json")
    parser.add_argument("--val_frac", type=float, default=0.05, help="Fraction of problems for val split (default 0.05)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--expected_per_group", type=int, default=8,
                        help="Expected samples per prompt_id (used for V lookup, default 8)")
    args = parser.parse_args()

    input_path = Path(args.input)
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = input_path.parent / (input_path.stem + "_binarized.json")

    random.seed(args.seed)

    print(f"Loading {input_path}...")
    with open(input_path) as f:
        data = json.load(f)
    print(f"  Loaded {len(data)} samples")

    # ── Score using HALOs score.py utilities ──────────────────────────────────
    print("Scoring samples (this may take a few minutes for math equivalence checks)...")
    # process_samples adds 'reward' (1 or 0) and 'extracted_answer' to each sample
    grouped_by_prompt_key = process_samples(data, is_mcq=False, skip_equiv=False, show_progress=True)
    print(f"  Grouped into {len(grouped_by_prompt_key)} unique prompts by hash")

    # ── Also group by prompt_id for stable grouping ───────────────────────────
    # The prompt_key hash should equal prompt_id grouping; use prompt_id as canonical
    groups_by_pid = defaultdict(list)
    for sample in data:
        groups_by_pid[sample["prompt_id"]].append(sample)

    print(f"  {len(groups_by_pid)} unique prompt_ids")

    # Check group sizes
    sizes = defaultdict(int)
    for pid, samps in groups_by_pid.items():
        sizes[len(samps)] += 1
    print(f"  Group size distribution: {dict(sorted(sizes.items()))}")

    # ── Filter: remove all-correct or all-incorrect groups ────────────────────
    valid_pids = []
    stats = {"all_correct": 0, "all_incorrect": 0, "mixed": 0}

    for pid, samps in groups_by_pid.items():
        n_correct = sum(s["reward"] for s in samps)
        n = len(samps)
        if n_correct == 0:
            stats["all_incorrect"] += 1
        elif n_correct == n:
            stats["all_correct"] += 1
        else:
            valid_pids.append(pid)
            stats["mixed"] += 1

    print(f"\nFiltering stats:")
    print(f"  All correct (filtered out): {stats['all_correct']}")
    print(f"  All incorrect (filtered out): {stats['all_incorrect']}")
    print(f"  Mixed (kept): {stats['mixed']}")

    # ── Train/val split by prompt_id (no leaks) ───────────────────────────────
    random.shuffle(valid_pids)
    n_val = int(len(valid_pids) * args.val_frac)
    val_pids = set(valid_pids[:n_val])
    train_pids = set(valid_pids[n_val:])
    print(f"\nSplit: {len(train_pids)} train problems, {len(val_pids)} val problems")

    # ── Build binarized output ─────────────────────────────────────────────────
    binary_samples = []
    for pid in valid_pids:
        samps = groups_by_pid[pid]
        n = len(samps)
        n_correct = sum(s["reward"] for s in samps)

        # V lookup — clamp to [0, 8] for the table; warn if group != 8
        key = min(n_correct, 8)  # safety clamp
        v = V_LOOKUP.get(key, V_LOOKUP[min(key, max(V_LOOKUP.keys()))])

        split = "test" if pid in val_pids else "train"

        for s in samps:
            label = int(s["reward"])
            binary_samples.append({
                "prompt": s["prompt"],
                "output": [{"role": "assistant", "content": s["output"]}],
                "label": label,
                "reward": float(label),
                "type": "binary_feedback",
                "split": split,
                "value": v,
            })

    print(f"\nTotal binary samples: {len(binary_samples)}")

    from collections import Counter
    val_dist = Counter(item["value"] for item in binary_samples)
    print("Value distribution:")
    for v, cnt in sorted(val_dist.items()):
        print(f"  V={v}: {cnt}")

    print(f"\nSaving to {output_path}...")
    with open(output_path, "w") as f:
        json.dump(binary_samples, f, indent=2)
    print("Done!")


if __name__ == "__main__":
    main()
