#!/usr/bin/env python3
"""Generate and evaluate Qwen/base-model solutions on a prepared TACO subset."""

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

from code_eval.common import (
    build_code_prompt,
    extract_code,
    iter_jsonl,
    read_records,
    values_equal,
    write_jsonl,
)


def _stdin_text(value: Any) -> str:
    if isinstance(value, list):
        return "\n".join(str(x) for x in value) + "\n"
    return str(value)


def _expected_stdout(value: Any) -> str:
    if isinstance(value, list):
        return "\n".join(str(x) for x in value)
    return str(value)


def _run_stdin_program(code: str, inp: Any, expected: Any, timeout: float) -> Tuple[bool, str]:
    with tempfile.TemporaryDirectory() as tmpdir:
        program = Path(tmpdir) / "solution.py"
        program.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(program)],
                input=_stdin_text(inp),
                text=True,
                capture_output=True,
                timeout=timeout,
                cwd=tmpdir,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
        except Exception as exc:
            return False, f"runtime_error: {exc}"

    if proc.returncode != 0:
        return False, f"nonzero_exit: {proc.stderr[-500:]}"
    ok = values_equal(proc.stdout, _expected_stdout(expected))
    return ok, "" if ok else f"wrong_answer: got={proc.stdout[:200]!r} expected={expected!r}"


def _run_function_program(code: str, fn_name: str, inp: Any, expected: Any) -> Tuple[bool, str]:
    namespace: Dict[str, Any] = {}
    try:
        exec(code, namespace)
    except Exception as exc:
        return False, f"exec_error: {exc}"

    fn = namespace.get(fn_name)
    if not callable(fn):
        return False, f"missing_function: {fn_name}"

    args = inp if isinstance(inp, list) else [inp]
    try:
        actual = fn(*args)
    except Exception as exc:
        return False, f"runtime_error: {exc}"

    ok = values_equal(actual, expected)
    return ok, "" if ok else f"wrong_answer: got={actual!r} expected={expected!r}"


def _evaluate_inner(sample: Dict[str, Any], per_test_timeout: float) -> Dict[str, Any]:
    code = extract_code(sample.get("completion", ""))
    task = sample["task"]
    io = task["input_output"]
    inputs = io.get("inputs", [])
    outputs = io.get("outputs", [])
    fn_name = io.get("fn_name")

    if not code:
        return {**sample, "passed": False, "num_tests": len(outputs), "error": "empty_code", "code": code}

    first_error = ""
    passed = 0
    for inp, expected in zip(inputs, outputs):
        if fn_name:
            ok, error = _run_function_program(code, fn_name, inp, expected)
        else:
            ok, error = _run_stdin_program(code, inp, expected, timeout=per_test_timeout)
        if not ok:
            first_error = error
            break
        passed += 1

    return {
        **sample,
        "passed": passed == min(len(inputs), len(outputs)) and passed > 0,
        "passed_tests": passed,
        "num_tests": min(len(inputs), len(outputs)),
        "error": first_error,
        "code": code,
    }


def _worker(sample: Dict[str, Any], per_test_timeout: float, queue: mp.Queue) -> None:
    try:
        queue.put(_evaluate_inner(sample, per_test_timeout))
    except Exception:
        queue.put({**sample, "passed": False, "error": traceback.format_exc(), "code": ""})


def evaluate_with_timeout(sample: Dict[str, Any], task_timeout: float, per_test_timeout: float) -> Dict[str, Any]:
    ctx = mp.get_context("spawn")
    queue: mp.Queue = ctx.Queue()
    proc = ctx.Process(target=_worker, args=(sample, per_test_timeout, queue))
    proc.start()
    proc.join(task_timeout)
    if proc.is_alive():
        proc.terminate()
        proc.join(2)
        return {**sample, "passed": False, "passed_tests": 0, "num_tests": 0, "error": "task_timeout", "code": ""}
    if queue.empty():
        return {**sample, "passed": False, "passed_tests": 0, "num_tests": 0, "error": "worker_no_result", "code": ""}
    return queue.get()


def generate_samples(args: argparse.Namespace, tasks: List[Dict[str, Any]], samples_path: Path) -> List[Dict[str, Any]]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompts = [
        build_code_prompt(
            task["question"],
            starter_code=task.get("starter_code", ""),
            tokenizer=tokenizer,
            use_chat_template=args.use_chat_template,
        )
        for task in tasks
    ]

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
    )
    sampling_params = SamplingParams(
        n=args.n,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        stop=["```"] if not args.use_chat_template else None,
        seed=args.seed,
    )

    rows: List[Dict[str, Any]] = []
    for start in range(0, len(prompts), args.batch_prompts):
        end = min(start + args.batch_prompts, len(prompts))
        responses = llm.generate(prompts[start:end], sampling_params)
        for local_idx, response in enumerate(responses):
            task = tasks[start + local_idx]
            for sample_idx, out in enumerate(response.outputs):
                rows.append(
                    {
                        "task_id": task["task_id"],
                        "sample_id": sample_idx,
                        "completion": out.text,
                        "task": task,
                    }
                )
        write_jsonl(samples_path, rows)
        print(f"generated {len(rows)} samples -> {samples_path}", flush=True)

    return rows


def evaluate_samples(args: argparse.Namespace, samples: List[Dict[str, Any]], output_path: Path) -> Dict[str, Any]:
    results: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.eval_workers) as pool:
        futures = [
            pool.submit(evaluate_with_timeout, sample, args.task_timeout, args.per_test_timeout)
            for sample in samples
        ]
        for i, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if i % args.flush_every == 0:
                write_jsonl(output_path, results)
                print(f"evaluated {i}/{len(samples)}", flush=True)

    write_jsonl(output_path, results)

    by_task: Dict[str, List[Dict[str, Any]]] = {}
    for row in results:
        by_task.setdefault(row["task_id"], []).append(row)

    first_correct = []
    any_correct = []
    avg_correct = []
    for rows in by_task.values():
        rows = sorted(rows, key=lambda x: x.get("sample_id", 0))
        first_correct.append(bool(rows[0].get("passed")))
        any_correct.append(any(bool(r.get("passed")) for r in rows))
        avg_correct.append(sum(bool(r.get("passed")) for r in rows) / max(len(rows), 1))

    summary = {
        "num_tasks": len(by_task),
        "num_samples": len(results),
        "n": args.n,
        "pass_at_1_first_sample": sum(first_correct) / max(len(first_correct), 1),
        f"avg_at_{args.n}": sum(avg_correct) / max(len(avg_correct), 1),
        f"pass_at_{args.n}_any_sample": sum(any_correct) / max(len(any_correct), 1),
        "results_path": str(output_path),
    }
    summary_path = output_path.with_suffix(output_path.suffix + ".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Base")
    parser.add_argument("--output-dir", type=Path, default=Path("../outputs/code_eval/qwen3_4b_base/taco"))
    parser.add_argument("--samples", type=Path, default=None, help="Existing samples JSONL to evaluate instead of generating.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--batch-prompts", type=int, default=128)
    parser.add_argument("--use-chat-template", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-workers", type=int, default=max(1, min(32, os.cpu_count() or 1)))
    parser.add_argument("--task-timeout", type=float, default=20.0)
    parser.add_argument("--per-test-timeout", type=float, default=5.0)
    parser.add_argument("--flush-every", type=int, default=100)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tasks = read_records(args.tasks)
    if args.limit is not None:
        tasks = tasks[: args.limit]

    samples_path = args.samples or (args.output_dir / "samples.jsonl")
    if args.samples:
        samples = list(iter_jsonl(args.samples))
    else:
        samples = generate_samples(args, tasks, samples_path)

    results_path = args.output_dir / "results.jsonl"
    summary = evaluate_samples(args, samples, results_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
