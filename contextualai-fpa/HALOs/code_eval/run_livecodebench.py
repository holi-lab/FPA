#!/usr/bin/env python3
"""Wrapper for LiveCodeBench codegeneration release_v6 evaluation.

Also computes avg@k / pass@k from LiveCodeBench's per-sample ``*_eval_all.json``
(``graded_list``). Use ``--n 8 --temperature 0.7`` to sample 8 completions/problem.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

try:
    from code_eval.common import summarize_avg_pass_at_k
except Exception:  # when run as a plain script rather than `-m code_eval.run_livecodebench`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from code_eval.common import summarize_avg_pass_at_k


def summarize_livecodebench(lcb_dir: Path, k: int, model_repr: str | None, seed: int | None = None) -> None:
    """Parse LiveCodeBench *_eval_all.json (graded_list) -> avg@k / pass@k."""
    search_root = lcb_dir / "output" / model_repr if model_repr else lcb_dir / "output"
    candidates = list(search_root.glob("**/*_eval_all.json"))
    if not candidates:
        print(f"[avg@{k}/pass@{k}] WARNING: no *_eval_all.json under {search_root}")
        return
    path = max(candidates, key=lambda p: p.stat().st_mtime)
    data = json.loads(path.read_text())

    per_problem_correct = [
        [bool(x) for x in inst["graded_list"]]
        for inst in data
        if isinstance(inst, dict) and inst.get("graded_list")
    ]
    summary = {
        "dataset": "livecodebench",
        "source": str(path),
        **summarize_avg_pass_at_k(per_problem_correct, k),
    }
    if seed is not None:
        summary["seed"] = seed
    out = path.with_name(f"avg{k}_pass{k}.json")
    out.write_text(json.dumps(summary, indent=2))
    print(
        f"[livecodebench] avg@{k}={summary[f'avg@{k}']:.4f}  pass@{k}={summary[f'pass@{k}']:.4f}"
        f"  ({summary['num_problems']} problems x {summary['min_samples_per_problem']} samples)"
    )
    print(f"[livecodebench] wrote {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Base", help="Model id used by LiveCodeBench registry.")
    parser.add_argument("--local-model-path", default="Qwen/Qwen3-4B-Base")
    parser.add_argument("--lcb-dir", type=Path, default=Path("../external/LiveCodeBench"))
    parser.add_argument("--release-version", default="release_v6")
    parser.add_argument("--gpu-count", type=int, default=1)
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--evaluate", action="store_true", default=True)
    parser.add_argument("--not-fast", action="store_true", help="Use the original full tests instead of code_generation_lite.")
    parser.add_argument("--continue-existing", action="store_true")
    parser.add_argument("--continue-existing-with-eval", action="store_true")
    parser.add_argument("--model-repr", default=None,
                        help="LCB registry model_repr (output/<repr>/); narrows avg@k/pass@k parsing.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--k", type=int, default=None,
                        help="k for avg@k / pass@k (default: --n).")
    args = parser.parse_args()

    if not args.lcb_dir.exists():
        raise SystemExit(
            f"LiveCodeBench repo not found at {args.lcb_dir}. "
            "Run scripts/setup_code_eval_tools.sh first, or clone "
            "https://github.com/LiveCodeBench/LiveCodeBench there."
        )

    k = args.k if args.k is not None else args.n

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{args.lcb_dir}:{env.get('PYTHONPATH', '')}"
    env.setdefault("TOKENIZERS_PARALLELISM", "false")

    cmd = [
        sys.executable,
        "-m",
        "lcb_runner.runner.main",
        "--model",
        args.model,
        "--local_model_path",
        args.local_model_path,
        "--scenario",
        "codegeneration",
        "--release_version",
        args.release_version,
        "--tensor_parallel_size",
        str(args.gpu_count),
        "--n",
        str(args.n),
        "--temperature",
        str(args.temperature),
        "--max_tokens",
        str(args.max_tokens),
    ]
    if args.evaluate:
        cmd.append("--evaluate")
    if args.not_fast:
        cmd.append("--not_fast")
    if args.continue_existing:
        cmd.append("--continue_existing")
    if args.continue_existing_with_eval:
        cmd.append("--continue_existing_with_eval")
    if args.seed is not None:
        cmd += ["--seed", str(args.seed)]

    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env, cwd=args.lcb_dir)

    # Compute avg@k / pass@k from the per-sample grading LiveCodeBench just wrote.
    summarize_livecodebench(args.lcb_dir, k, args.model_repr, args.seed)


if __name__ == "__main__":
    main()
