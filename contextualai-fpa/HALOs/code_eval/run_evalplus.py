#!/usr/bin/env python3
"""Wrapper for HumanEval+ and MBPP+ evaluation with EvalPlus.

Beyond the thin EvalPlus CLI wrapper, this also computes avg@k / pass@k per dataset
from EvalPlus's per-sample ``eval_results.json`` (EvalPlus itself only reports
pass@{1,10,100}). Use ``--no-greedy --n-samples 8 --temperature 0.7`` to sample 8
completions/problem and get avg@8 / pass@8.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

try:
    from code_eval.common import summarize_avg_pass_at_k
except Exception:  # when run as a plain script rather than `-m code_eval.run_evalplus`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from code_eval.common import summarize_avg_pass_at_k


def evalplus_entrypoint() -> list[str]:
    exe = shutil.which("evalplus.evaluate")
    if exe:
        return [exe]
    return [sys.executable, "-m", "evalplus.evaluate"]


def summarize_dataset(dataset_root: Path, dataset: str, k: int, out_dir: Path, seed: int | None = None) -> None:
    """Parse EvalPlus eval_results.json under dataset_root -> avg@k / pass@k (base & plus)."""
    candidates = list(dataset_root.glob("**/eval_results.json")) + list(
        dataset_root.glob("**/*_eval_results.json")
    )
    if not candidates:
        print(f"[avg@{k}/pass@{k}] WARNING: no eval_results.json under {dataset_root} for {dataset}")
        return
    path = max(candidates, key=lambda p: p.stat().st_mtime)
    data = json.loads(path.read_text())
    eval_map = data.get("eval", {})

    base_correct: list[list[bool]] = []
    plus_correct: list[list[bool]] = []
    for _task_id, samples in eval_map.items():
        base = [s.get("base_status") == "pass" for s in samples]
        has_plus = all(s.get("plus_status") is not None for s in samples)
        plus = (
            [s.get("base_status") == "pass" and s.get("plus_status") == "pass" for s in samples]
            if has_plus else base
        )
        base_correct.append(base)
        plus_correct.append(plus)

    summary = {
        "dataset": dataset,
        "source": str(path),
        "base": summarize_avg_pass_at_k(base_correct, k),
        "plus": summarize_avg_pass_at_k(plus_correct, k),
    }
    if seed is not None:
        summary["seed"] = seed
    out = out_dir / f"{dataset}_avg{k}_pass{k}.json"
    out.write_text(json.dumps(summary, indent=2))

    b, p = summary["base"], summary["plus"]
    print(f"[{dataset}] base  avg@{k}={b[f'avg@{k}']:.4f}  pass@{k}={b[f'pass@{k}']:.4f}")
    print(
        f"[{dataset}] plus  avg@{k}={p[f'avg@{k}']:.4f}  pass@{k}={p[f'pass@{k}']:.4f}"
        f"  ({p['num_problems']} problems x {p['min_samples_per_problem']} samples)"
    )
    print(f"[{dataset}] wrote {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Base")
    parser.add_argument("--datasets", nargs="+", default=["humaneval", "mbpp"])
    parser.add_argument("--backend", default="vllm", choices=["vllm", "hf"])
    parser.add_argument("--gpu-count", type=int, default=1)
    parser.add_argument("--root", type=Path, default=Path("../outputs/code_eval/qwen3_4b_base/evalplus"))
    parser.add_argument("--force-base-prompt", action="store_true", default=True)
    parser.add_argument("--no-force-base-prompt", dest="force_base_prompt", action="store_false")
    parser.add_argument("--attn-implementation", default=None)
    parser.add_argument("--greedy", action="store_true", default=True)
    parser.add_argument("--no-greedy", dest="greedy", action="store_false")
    parser.add_argument("--n-samples", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--parallel", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--k", type=int, default=None,
                        help="k for avg@k / pass@k (default: --n-samples, else 1).")
    args = parser.parse_args()

    # k for avg@k/pass@k: default to the number of samples drawn (1 when greedy).
    k = args.k if args.k is not None else (args.n_samples if args.n_samples else 1)

    args.root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("TOKENIZERS_PARALLELISM", "false")

    for dataset in args.datasets:
        # Isolate each dataset's samples/eval_results so avg@k/pass@k parsing is unambiguous.
        dataset_root = args.root / dataset
        dataset_root.mkdir(parents=True, exist_ok=True)

        cmd = evalplus_entrypoint() + [
            dataset,
            "--model",
            args.model,
            "--backend",
            args.backend,
            "--root",
            str(dataset_root),
        ]
        if args.backend == "vllm":
            cmd += ["--tp", str(args.gpu_count)]
        if args.force_base_prompt:
            cmd += ["--force_base_prompt", "True"]
        # Pass greedy explicitly: greedy=True forces n_samples=1/temperature=0 in EvalPlus,
        # so multi-sample avg@k/pass@k requires greedy=False.
        cmd += ["--greedy", "True" if args.greedy else "False"]
        if args.n_samples is not None:
            cmd += ["--n_samples", str(args.n_samples)]
        if args.temperature is not None:
            cmd += ["--temperature", str(args.temperature)]
        if args.seed is not None:
            cmd += ["--seed", str(args.seed)]
        # EvalPlus 0.3.1 forwards CLI kwargs into run_codegen(), which does not
        # accept max_new_tokens. Keep the local flag for config compatibility,
        # but do not pass it to EvalPlus unless the installed API supports it.
        if args.attn_implementation:
            cmd += ["--attn_implementation", args.attn_implementation]
        if args.parallel is not None:
            cmd += ["--parallel", str(args.parallel)]

        print("Running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, env=env)

        # Compute avg@k / pass@k from the per-sample results EvalPlus just wrote.
        summarize_dataset(dataset_root, dataset, k, args.root, args.seed)


if __name__ == "__main__":
    main()
