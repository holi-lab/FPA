#!/usr/bin/env python3
"""Sample, generate, and evaluate BigCodeBench-Complete with a local/vLLM model.

This intentionally uses the dataset's ``complete_prompt`` column for direct
completion with base models. It reports both raw avg@k/pass@k and calibrated
avg@k/pass@k over tasks whose canonical solution passes in the current Python
environment.
"""

import argparse
import json
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from code_eval.common import read_records, summarize_avg_pass_at_k, write_jsonl


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> int:
    tmp = path.with_name(path.name + ".tmp")
    n = write_jsonl(tmp, rows)
    os.replace(tmp, path)
    return n


STOP_STRINGS = [
    "\nclass TestCases",
    "\nimport unittest",
    "\nfrom unittest",
    "\nif __name__",
    "\ndef test_",
]


def load_tasks(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.tasks_file is not None and args.tasks_file.exists():
        return read_records(args.tasks_file)

    from datasets import load_dataset

    ds = load_dataset(args.dataset, split=args.split)
    if args.sample_size <= 0:
        indices = list(range(len(ds)))
    else:
        if args.sample_size > len(ds):
            raise ValueError(f"sample_size={args.sample_size} exceeds dataset size={len(ds)}")
        rng = random.Random(args.seed)
        indices = sorted(rng.sample(range(len(ds)), args.sample_size))

    tasks = []
    for idx in indices:
        row = dict(ds[int(idx)])
        row["sample_index"] = int(idx)
        tasks.append(row)
    return tasks


def strip_completion(text: str) -> str:
    if not text:
        return ""
    fenced = re.findall(r"```(?:python|py)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced[0]
    for stop in STOP_STRINGS:
        pos = text.find(stop)
        if pos >= 0:
            text = text[:pos]
    return text.rstrip() + "\n"


def build_program(task: dict[str, Any], completion: str, canonical: bool) -> str:
    if canonical:
        solution = str(task.get("canonical_solution") or "").rstrip() + "\n"
        return str(task["complete_prompt"]) + solution
    return str(task["complete_prompt"]) + strip_completion(completion)


def run_unittest_program(program: str, test: str, timeout: float) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "test_bigcodebench_task.py"
        runner_path = Path(tmpdir) / "isolated_runner.py"
        result_path = Path(tmpdir) / "runner_result.json"
        child_pid_path = Path(tmpdir) / "child.pid"
        path.write_text(
            program.rstrip()
            + "\n\n"
            + test.rstrip()
            + "\n\nif __name__ == '__main__':\n    import unittest\n    unittest.main(verbosity=0)\n",
            encoding="utf-8",
        )
        runner_path.write_text(
            """
import json
import os
import signal
import subprocess
import sys

script_path, result_path, child_pid_path, timeout_s = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
env = os.environ.copy()
env.setdefault("MPLBACKEND", "Agg")
env.setdefault("TOKENIZERS_PARALLELISM", "false")

proc = subprocess.Popen(
    [sys.executable, script_path],
    cwd=os.path.dirname(script_path),
    env=env,
    text=True,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    start_new_session=True,
)
with open(child_pid_path, "w", encoding="utf-8") as f:
    f.write(str(proc.pid))

try:
    stdout, stderr = proc.communicate(timeout=timeout_s)
    payload = {"returncode": proc.returncode, "stdout": stdout, "stderr": stderr, "timed_out": False}
except subprocess.TimeoutExpired:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    stdout, stderr = proc.communicate()
    payload = {"returncode": proc.returncode, "stdout": stdout, "stderr": stderr, "timed_out": True}

with open(result_path, "w", encoding="utf-8") as f:
    json.dump(payload, f)
""".lstrip(),
            encoding="utf-8",
        )
        env = os.environ.copy()
        env.setdefault("MPLBACKEND", "Agg")
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
        try:
            runner = subprocess.run(
                [sys.executable, str(runner_path), str(path), str(result_path), str(child_pid_path), str(timeout)],
                cwd=tmpdir,
                env=env,
                text=True,
                capture_output=True,
                timeout=timeout + 5,
                start_new_session=True,
            )
        except subprocess.TimeoutExpired:
            if child_pid_path.exists():
                try:
                    os.killpg(int(child_pid_path.read_text().strip()), signal.SIGKILL)
                except (OSError, ProcessLookupError, ValueError):
                    pass
            return {"passed": False, "error_type": "timeout", "stderr": "timeout"}
        except Exception as exc:
            return {"passed": False, "error_type": type(exc).__name__, "stderr": str(exc)}

        if child_pid_path.exists():
            try:
                os.killpg(int(child_pid_path.read_text().strip()), signal.SIGKILL)
            except (OSError, ProcessLookupError, ValueError):
                pass

        if not result_path.exists():
            stderr = (runner.stderr or "")[-4000:]
            stdout = (runner.stdout or "")[-1000:]
            return {
                "passed": False,
                "error_type": "runner_terminated",
                "stderr": stderr or f"isolated runner exited with code {runner.returncode}",
                "stdout": stdout,
            }

        payload = json.loads(result_path.read_text(encoding="utf-8"))
        if payload.get("timed_out"):
            return {"passed": False, "error_type": "timeout", "stderr": "timeout"}

    stderr = str(payload.get("stderr") or "")[-4000:]
    stdout = str(payload.get("stdout") or "")[-1000:]
    returncode = int(payload.get("returncode") or 0)
    if returncode == 0:
        return {"passed": True, "error_type": "", "stderr": stderr, "stdout": stdout}

    error_type = "failed"
    if "ModuleNotFoundError" in stderr:
        error_type = "missing_module"
    elif "ImportError" in stderr:
        error_type = "import_error"
    elif "SyntaxError" in stderr or "IndentationError" in stderr:
        error_type = "syntax_error"
    elif "AssertionError" in stderr:
        error_type = "assertion"
    elif "ERROR:" in stderr:
        error_type = "runtime_error"
    return {"passed": False, "error_type": error_type, "stderr": stderr, "stdout": stdout}


def evaluate_one(row: dict[str, Any], timeout: float) -> dict[str, Any]:
    program = row.get("program", "")
    dangerous_patterns = [
        "os.kill",
        "killpg",
        "getppid",
        "pkill",
        "killall",
        "SIGKILL",
        "sudo apt",
        "apt install",
        "pip install",
        "exit_event.wait()",
    ]
    if any(pattern in program for pattern in dangerous_patterns):
        return {"passed": False, "error_type": "dangerous_code", "stderr": "skipped dangerous process-control/hanging pattern"}
    try:
        return run_unittest_program(program, row["test"], timeout)
    except Exception:
        return {"passed": False, "error_type": "worker_error", "stderr": traceback.format_exc()}


def row_key(row: dict[str, Any]) -> tuple[Any, ...]:
    if "sample_id" in row:
        return (row.get("task_id"), row.get("sample_id"))
    return (row.get("task_id"),)


def evaluate_rows(
    rows: list[dict[str, Any]],
    timeout: float,
    workers: int,
    label: str,
    output_path: Path | None = None,
    flush_every: int = 100,
    max_items: int | None = None,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    if output_path and output_path.exists():
        with output_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                results.append(row)
                seen.add(row_key(row))
        if results:
            print(f"[{label}] reusing {len(results)} rows from {output_path}", flush=True)

    pending = [row for row in rows if row_key(row) not in seen]
    if max_items is not None and max_items > 0:
        pending = pending[:max_items]

    if not pending:
        return results

    if workers <= 1:
        for done, row in enumerate(pending, 1):
            result = evaluate_one(row, timeout)
            results.append({**row, **result})
            if output_path and (done % flush_every == 0 or done == len(pending)):
                write_jsonl_atomic(output_path, results)
            if done % flush_every == 0 or done == len(pending):
                print(f"[{label}] evaluated {done}/{len(pending)} pending ({len(results)}/{len(rows)} total)", flush=True)
        return results

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_to_row = {pool.submit(evaluate_one, row, timeout): row for row in pending}
        for future in as_completed(future_to_row):
            row = future_to_row[future]
            result = future.result()
            results.append({**row, **result})
            done += 1
            if output_path and (done % flush_every == 0 or done == len(pending)):
                write_jsonl_atomic(output_path, results)
            if done % flush_every == 0 or done == len(pending):
                print(f"[{label}] evaluated {done}/{len(pending)} pending ({len(results)}/{len(rows)} total)", flush=True)
    return results


def generate(args: argparse.Namespace, tasks: list[dict[str, Any]], samples_path: Path) -> list[dict[str, Any]]:
    from vllm import LLM, SamplingParams

    prompts = [str(task["complete_prompt"]) for task in tasks]
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
    )
    params = SamplingParams(
        n=args.n,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        stop=STOP_STRINGS,
        seed=args.seed,
    )

    rows: list[dict[str, Any]] = []
    expected = len(tasks) * args.n
    if samples_path.exists():
        with samples_path.open("r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        if len(rows) == expected:
            print(f"[generate] reusing complete {samples_path}", flush=True)
            return rows
        if len(rows) % args.n != 0 or len(rows) > expected:
            print(f"[generate] cannot resume {samples_path}: {len(rows)} rows for n={args.n}; restarting", flush=True)
            rows = []
        else:
            print(f"[generate] resuming {samples_path}: {len(rows)}/{expected} samples", flush=True)

    start_task = len(rows) // args.n
    generated_batches = 0
    for start in range(start_task, len(prompts), args.batch_prompts):
        end = min(start + args.batch_prompts, len(prompts))
        outputs = llm.generate(prompts[start:end], params)
        for task, output in zip(tasks[start:end], outputs):
            for sample_id, sample_output in enumerate(output.outputs):
                completion = sample_output.text
                rows.append(
                    {
                        "task_id": task["task_id"],
                        "sample_index": task["sample_index"],
                        "sample_id": sample_id,
                        "completion": completion,
                        "program": build_program(task, completion, canonical=False),
                        "test": task["test"],
                        "libs": task.get("libs"),
                    }
                )
        write_jsonl_atomic(samples_path, rows)
        generated_batches += 1
        print(f"[generate] generated {len(rows)} samples -> {samples_path}", flush=True)
        if args.max_generation_batches is not None and generated_batches >= args.max_generation_batches:
            print(f"[generate] partial {len(rows)}/{expected}; rerun to continue", flush=True)
            return rows
    print(f"[generate] wrote {samples_path}", flush=True)
    return rows


def load_generated_samples(samples_path: Path, tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    task_by_id = {task["task_id"]: task for task in tasks}
    with samples_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            task = task_by_id[row["task_id"]]
            row["program"] = build_program(task, row.get("completion", ""), canonical=False)
            row["test"] = task["test"]
            samples.append(row)
    return samples


def summarize(results: list[dict[str, Any]], canonical: list[dict[str, Any]], k: int) -> dict[str, Any]:
    canonical_by_task = {row["task_id"]: row for row in canonical}
    raw_by_task: dict[str, list[bool]] = {}
    calibrated_by_task: dict[str, list[bool]] = {}
    for row in results:
        task_id = row["task_id"]
        raw_by_task.setdefault(task_id, []).append(bool(row.get("passed")))
        if canonical_by_task.get(task_id, {}).get("passed"):
            calibrated_by_task.setdefault(task_id, []).append(bool(row.get("passed")))

    def error_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for row in rows:
            if row.get("passed"):
                continue
            key = str(row.get("error_type") or "failed")
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    return {
        "dataset": "bigcode/bigcodebench",
        "split": "v0.1.4",
        "prompt_column": "complete_prompt",
        "num_tasks": len(raw_by_task),
        "num_samples": len(results),
        "raw": summarize_avg_pass_at_k(list(raw_by_task.values()), k),
        "canonical_passed": sum(bool(row.get("passed")) for row in canonical),
        "calibrated": summarize_avg_pass_at_k(list(calibrated_by_task.values()), k),
        "model_error_counts": error_counts(results),
        "canonical_error_counts": error_counts(canonical),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="bigcode/bigcodebench")
    parser.add_argument("--split", default="v0.1.4")
    parser.add_argument("--sample-size", type=int, default=200, help="Use <=0 for the full split.")
    parser.add_argument("--tasks-file", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Base")
    parser.add_argument("--output-dir", type=Path, default=Path("../outputs/code_eval/qwen3_4b_base/bigcodebench_complete_200_seed42"))
    parser.add_argument("--samples", type=Path, default=None, help="Existing generated samples JSONL.")
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=1280)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--batch-prompts", type=int, default=128)
    parser.add_argument("--max-generation-batches", type=int, default=None)
    parser.add_argument("--eval-workers", type=int, default=max(1, min(16, os.cpu_count() or 1)))
    parser.add_argument("--flush-every", type=int, default=100)
    parser.add_argument("--max-eval-items", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=20.0)
    args = parser.parse_args()
    k = args.k if args.k is not None else args.n

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(args)
    tasks_path = args.output_dir / "tasks.jsonl"
    write_jsonl(tasks_path, tasks)
    print(f"[tasks] wrote {tasks_path}", flush=True)

    canonical_rows = [
        {
            "task_id": task["task_id"],
            "sample_index": task["sample_index"],
            "program": build_program(task, "", canonical=True),
            "test": task["test"],
            "libs": task.get("libs"),
        }
        for task in tasks
    ]
    canonical_path = args.output_dir / "canonical_results.jsonl"
    canonical_results = evaluate_rows(canonical_rows, args.timeout, args.eval_workers, "canonical", canonical_path, args.flush_every, args.max_eval_items)
    if len(canonical_results) < len(canonical_rows):
        print(f"[canonical] partial {len(canonical_results)}/{len(canonical_rows)}; rerun to continue", flush=True)
        return

    samples_path = args.samples or (args.output_dir / "samples.jsonl")
    if args.samples:
        samples = load_generated_samples(args.samples, tasks)
    elif samples_path.exists():
        samples = load_generated_samples(samples_path, tasks)
        expected = len(tasks) * args.n
        if len(samples) == expected:
            print(f"[generate] reusing {samples_path}", flush=True)
        else:
            print(f"[generate] ignoring incomplete {samples_path}: {len(samples)} != {expected}", flush=True)
            samples = generate(args, tasks, samples_path)
    else:
        samples = generate(args, tasks, samples_path)

    expected_samples = len(tasks) * args.n
    if len(samples) < expected_samples:
        print(f"[generate] partial {len(samples)}/{expected_samples}; rerun to continue", flush=True)
        return

    results_path = args.output_dir / "results.jsonl"
    results = evaluate_rows(samples, args.timeout, args.eval_workers, "model", results_path, args.flush_every, args.max_eval_items)
    if len(results) < len(samples):
        print(f"[model] partial {len(results)}/{len(samples)}; rerun to continue", flush=True)
        return

    summary = summarize(results, canonical_results, k)
    summary.update(
        {
            "model": args.model,
            "seed": args.seed,
            "sample_size": args.sample_size,
            "n": args.n,
            "k": k,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "tasks_path": str(tasks_path),
            "samples_path": str(samples_path),
            "results_path": str(results_path),
            "canonical_results_path": str(canonical_path),
        }
    )
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
