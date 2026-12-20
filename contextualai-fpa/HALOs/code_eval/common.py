import ast
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


DEFAULT_CODE_SYSTEM_PROMPT = (
    "You are an expert Python programmer. Solve the programming problem. "
    "Return only the final Python code."
)


def load_json_maybe(value: Any, default: Any = None) -> Any:
    if value is None:
        return default
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return default
    try:
        return json.loads(text)
    except Exception:
        try:
            return ast.literal_eval(text)
        except Exception:
            return default


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_records(path: Path) -> List[Dict[str, Any]]:
    if path.suffix == ".jsonl":
        return list(iter_jsonl(path))
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "data" in data:
        data = data["data"]
    if not isinstance(data, list):
        raise ValueError(f"Expected a list of records in {path}")
    return data


def extract_code(text: str) -> str:
    """Extract the most likely Python program from a model response."""
    if not text:
        return ""

    fenced = re.findall(r"```(?:python|py)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced[-1].strip()

    # Common base-model continuations after a code preamble.
    markers = [
        "### Python solution",
        "### Solution",
        "Solution:",
        "Answer:",
    ]
    for marker in markers:
        if marker in text:
            text = text.split(marker, 1)[1]

    return text.strip()


def build_code_prompt(
    question: str,
    starter_code: str = "",
    tokenizer: Optional[Any] = None,
    use_chat_template: bool = False,
) -> str:
    starter = starter_code.strip()
    if starter:
        user = (
            "Solve the following programming problem in Python.\n\n"
            f"{question.strip()}\n\n"
            "Starter code:\n"
            f"```python\n{starter}\n```\n\n"
            "Return only a complete Python solution."
        )
    else:
        user = (
            "Solve the following programming problem in Python.\n\n"
            f"{question.strip()}\n\n"
            "Return only a complete Python solution."
        )

    if use_chat_template:
        if tokenizer is None:
            raise ValueError("tokenizer is required when use_chat_template=True")
        return tokenizer.apply_chat_template(
            [
                {"role": "system", "content": DEFAULT_CODE_SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )

    # Base-model prompt. Keep it plain and completion-oriented.
    prompt = (
        "### Problem\n"
        f"{question.strip()}\n\n"
    )
    if starter:
        prompt += "### Starter Code\n```python\n" + starter + "\n```\n\n"
    prompt += "### Python solution\n```python\n"
    return prompt


def normalize_text(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        value = "\n".join(str(x) for x in value)
    return " ".join(str(value).strip().split())


def values_equal(actual: Any, expected: Any) -> bool:
    if actual == expected:
        return True

    # Compare numeric strings with tolerance when possible.
    try:
        return abs(float(actual) - float(expected)) <= 1e-6
    except Exception:
        pass

    # Compare parseable Python/JSON values.
    if isinstance(actual, str):
        parsed = load_json_maybe(actual, default=None)
        if parsed is not None and parsed == expected:
            return True
    if isinstance(expected, str):
        parsed = load_json_maybe(expected, default=None)
        if parsed is not None and parsed == actual:
            return True

    return normalize_text(actual) == normalize_text(expected)


# --------------------------------------------------------------------------- #
# avg@k / pass@k from per-problem, per-sample correctness                      #
# --------------------------------------------------------------------------- #
def _estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator: 1 - C(n-c, k) / C(n, k).

    n = #samples for the problem, c = #correct samples, k = target.
    For n == k this reduces to 1.0 iff c >= 1 (i.e. "any sample passes").
    """
    import numpy as np

    if k > n:
        raise ValueError(f"pass@{k} needs >= {k} samples, but problem has only {n}")
    if n - c < k:
        return 1.0
    return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def summarize_avg_pass_at_k(
    per_problem_correct: List[List[bool]], k: int
) -> Dict[str, Any]:
    """Aggregate per-problem, per-sample correctness into avg@k and pass@k.

    Args:
        per_problem_correct: one inner list per problem, holding the boolean
            correctness of each generated sample for that problem.
        k: the k in avg@k / pass@k (typically the #samples per problem).

    Returns:
        {"k", "num_problems", "min_samples_per_problem", "avg@k", "pass@k"} where
          - avg@k  = mean over problems of (#correct / #samples)   (mean success rate)
          - pass@k = mean over problems of the unbiased pass@k estimator
                     (== fraction of problems with >=1 correct sample when #samples==k)
    """
    per_problem_correct = [list(c) for c in per_problem_correct if len(c) > 0]
    n_problems = len(per_problem_correct)
    if n_problems == 0:
        return {
            "k": k, "num_problems": 0, "min_samples_per_problem": 0,
            f"avg@{k}": 0.0, f"pass@{k}": 0.0,
        }

    totals = [len(c) for c in per_problem_correct]
    corrects = [int(sum(bool(x) for x in c)) for c in per_problem_correct]

    avg = sum(c / t for c, t in zip(corrects, totals)) / n_problems
    passk = sum(_estimate_pass_at_k(t, c, k) for t, c in zip(totals, corrects)) / n_problems

    return {
        "k": k,
        "num_problems": n_problems,
        "min_samples_per_problem": min(totals),
        f"avg@{k}": avg,
        f"pass@{k}": passk,
    }

