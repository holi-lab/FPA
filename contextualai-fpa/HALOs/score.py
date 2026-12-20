import argparse
import json
import random
import re
import sys
import math
import hashlib
from functools import lru_cache
from collections import defaultdict, Counter
from math import sqrt
from typing import List, Dict, Sequence, Iterable

# Optional tqdm; fall back to a no-op if unavailable
try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    def tqdm(x, *args, **kwargs):
        return x

# ======================================================================================
# Pass@k utilities (powers of two up to max_k), efficient single-pass recursion
# ======================================================================================

def _powers_of_two_up_to(max_k: int, include_one: bool = True) -> List[int]:
    """Return [1, 2, 4, 8, ...] up to max_k (inclusive)."""
    if max_k < 1:
        return []
    ks = []
    k = 1
    if include_one:
        ks.append(1)
    while k <= max_k:
        if k not in ks:
            ks.append(k)
        k *= 2
    return ks

def _pass_at_k_ratio_recursive(n: int, c: int, ks_needed: Iterable[int]) -> Dict[int, float]:
    """
    Compute pass@k for requested ks with the recursion:
        R_0 = 1
        R_k = R_{k-1} * (n - c - (k - 1)) / (n - (k - 1))
    where R_k = C(n-c, k) / C(n, k), and pass@k = 1 - R_k.
    """
    ks_needed = sorted(set(int(k) for k in ks_needed if k > 0))
    if not ks_needed:
        return {}
    k_max_req = ks_needed[-1]
    k_max = min(k_max_req, n)

    # Trivial edges
    if n <= 0:
        return {k: 0.0 for k in ks_needed}
    if c <= 0:
        return {k: 0.0 for k in ks_needed}
    if c >= n:
        return {k: 1.0 for k in ks_needed}

    results = {}
    R = 1.0  # R_0
    need = set(ks_needed)
    for k in range(1, k_max + 1):
        R *= (n - c - (k - 1)) / (n - (k - 1))
        if k in need:
            results[k] = 1.0 - R

    # For any requested k > n, clamp to value at n
    if any(k > n for k in ks_needed):
        val_n = results.get(n, 1.0 - R)  # If not recorded at n, R currently equals R_n
        for k in ks_needed:
            if k > n:
                results[k] = val_n

    # Ensure all requested ks present
    for k in ks_needed:
        results.setdefault(k, 0.0)
    return results

def pass_at_k_powers_of_two(
    correctness: List[Sequence[bool]],
    max_k: int = 64,
    reduce: bool = True
) -> Dict[int, float]:
    """
    Compute pass@k for k in {1,2,4,8,...} up to max_k (default 64).
    Per problem with n samples and c correct:
        pass@k = 1 - C(n-c, k)/C(n, k), clamped at k<=n.
    Uses the recursion above to compute all ks in one sweep per problem.
    """
    ks = _powers_of_two_up_to(max_k, include_one=True)
    per_k_values: Dict[int, List[float]] = {int(k): [] for k in ks}

    for samples in correctness:
        n = len(samples)
        c = int(sum(1 for s in samples if s))
        if n == 0:
            for k in ks:
                per_k_values[k].append(0.0)
            continue
        if c == 0:
            for k in ks:
                per_k_values[k].append(0.0)
            continue
        if c == n:
            for k in ks:
                per_k_values[k].append(1.0)
            continue

        k_vals = _pass_at_k_ratio_recursive(n, c, ks)
        for k in ks:
            per_k_values[k].append(k_vals[k])

    if reduce:
        return {k: (sum(vals) / len(vals) if vals else 0.0)
                for k, vals in per_k_values.items()}
    return per_k_values

# ======================================================================================
# Formatting / extraction utilities
# ======================================================================================

def format_output(output_str: str):
    """Format output string into the expected message format for training."""
    return [{"role": "assistant", "content": output_str}]

def extract_answer_choice(output_str: str):
    """
    Extract the answer choice (A, B, C, or D) from the model output.
    Looks for patterns like "Answer: A" or just "A" at the end.
    """
    output_str = (output_str or "").strip()

    # Look for "Answer: X" pattern (case insensitive)
    match = re.search(r"Answer:\s*([ABCD])", output_str, re.IGNORECASE)
    if match:
        return match.group(1).upper()

    # Standalone letter at the end
    match = re.search(r"([ABCD])\s*$", output_str, re.IGNORECASE)
    if match:
        return match.group(1).upper()

    # Any occurrence; take the last
    letters = re.findall(r"([ABCD])", output_str, re.IGNORECASE)
    if letters:
        return letters[-1].upper()

    return None

# Lazy imports for math parsing utils (so the script works for MCQ without the module)
_check_equivalence = None
_check_equivalence_2answers = None

def _ensure_math_utils():
    global _check_equivalence, _check_equivalence_2answers
    if _check_equivalence is None or _check_equivalence_2answers is None:
        from train.math_parsingutil import check_equivalence, check_equivalence_2answers
        _check_equivalence = check_equivalence
        _check_equivalence_2answers = check_equivalence_2answers

def _norm_ans(s: str) -> str:
    return (s or "").strip()

@lru_cache(maxsize=100_000)
def _cached_equiv(a: str, b: str) -> bool:
    _ensure_math_utils()
    return _check_equivalence_2answers(_norm_ans(a), _norm_ans(b))

@lru_cache(maxsize=100_000)
def _cached_equiv_gt(a: str, gt: str) -> bool:
    _ensure_math_utils()
    return _check_equivalence(_norm_ans(a), _norm_ans(gt))

def check_answer_correctness(extracted_answer, ground_truth, is_mcq: bool, skip_equiv: bool) -> bool:
    """
    Check if the extracted answer matches the ground truth.
    """
    if extracted_answer is None or ground_truth is None:
        return False

    if is_mcq:
        return extracted_answer.upper() == ground_truth.upper()

    # math free-form
    if skip_equiv:
        return _norm_ans(extracted_answer) == _norm_ans(ground_truth)
    return _cached_equiv_gt(extracted_answer, ground_truth)

def extract_answer(output_str: str, is_mcq: bool):
    """
    Extract answer from model output based on problem type.
    """
    if is_mcq:
        return extract_answer_choice(output_str)
    else:
        # defer import so MCQ-only runs don't require the module
        from train.math_parsingutil import extract_answer as _extract_math
        return _extract_math(output_str)

# ======================================================================================
# Grouping / voting with speed safeguards
# ======================================================================================

def _stable_prompt_key(prompt_msgs) -> str:
    """Hash the joined prompt contents to avoid huge string keys."""
    joined = "\n".join(m.get("content", "") for m in prompt_msgs)
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()

def process_samples(
    samples: List[Dict],
    is_mcq: bool,
    skip_equiv: bool,
    show_progress: bool = True
):
    """
    Process samples: extract answers, compute reward, group by prompt_key (hashed).
    """
    grouped_by_prompt = defaultdict(list)
    iterator = tqdm(samples, desc="Processing samples") if show_progress else samples

    for sample in iterator:
        prompt_key = _stable_prompt_key(sample.get('prompt', []))
        extracted_ans = extract_answer(sample.get('output', ""), is_mcq)
        is_correct = check_answer_correctness(extracted_ans, sample.get("answer"), is_mcq, skip_equiv)

        sample['prompt_key'] = prompt_key
        sample['extracted_answer'] = extracted_ans
        sample['reward'] = 1 if is_correct else 0
        grouped_by_prompt[prompt_key].append(sample)

    return grouped_by_prompt

def calculate_majority_vote(
    samples_for_prompt: List[Dict],
    is_mcq: bool,
    skip_equiv: bool,
    max_distinct_answers: int
) -> bool:
    """
    Majority vote correctness. For math, we cluster answers with equivalence checks,
    but keep it bounded to avoid quadratic blow-ups.
    """
    if not samples_for_prompt:
        return False

    gt = samples_for_prompt[0].get('answer')
    if gt is None:
        return False

    if is_mcq:
        cnt = Counter()
        for s in samples_for_prompt:
            a = s.get('extracted_answer')
            if a:
                cnt[a.upper()] += 1
        if not cnt:
            return False
        maj = cnt.most_common(1)[0][0]
        return maj.upper() == gt.upper()

    # math free-form
    if skip_equiv:
        cnt = Counter(_norm_ans(s.get('extracted_answer')) for s in samples_for_prompt if s.get('extracted_answer'))
        if not cnt:
            return False
        maj = cnt.most_common(1)[0][0]
        return _norm_ans(maj) == _norm_ans(gt)

    # bounded clustering with cached equivalence checks
    clusters = []  # list of (rep_answer, count)
    for s in samples_for_prompt:
        a = s.get('extracted_answer')
        if not a:
            continue
        placed = False
        for i, (rep, count) in enumerate(clusters):
            if _cached_equiv(a, rep):
                clusters[i] = (rep, count + 1)
                placed = True
                break
        if not placed:
            clusters.append((a, 1))
            if len(clusters) > max_distinct_answers:
                # Keep top-k by frequency; avoids further explosion
                clusters.sort(key=lambda x: -x[1])
                clusters = clusters[:max_distinct_answers]

    if not clusters:
        return False
    rep, _ = max(clusters, key=lambda x: x[1])
    return _cached_equiv_gt(rep, gt)

# ======================================================================================
# Pairwise feedback
# ======================================================================================

def convert_to_pairwise_feedback(
    samples: List[Dict],
    seed: int = 42,
    fraction_test: float = 0.2,
    is_mcq: bool = False,
    skip_equiv: bool = False,
    show_progress: bool = True
) -> List[Dict]:
    """
    Convert samples to pairwise feedback format for preference learning.
    Creates pairs of correct vs incorrect answers for the same prompt.
    """
    random.seed(seed)
    grouped_by_prompt = process_samples(samples, is_mcq, skip_equiv, show_progress)
    pairwise_feedback = []

    iterator = grouped_by_prompt.items()
    if show_progress:
        iterator = tqdm(iterator, total=len(grouped_by_prompt), desc="Building pairwise")

    for prompt_key, group in iterator:
        correct_samples = [s for s in group if s['reward'] == 1]
        incorrect_samples = [s for s in group if s['reward'] == 0]
        if not correct_samples or not incorrect_samples:
            continue

        max_pairs = max(len(correct_samples), len(incorrect_samples))
        for i in range(max_pairs):
            correct_sample = correct_samples[i % len(correct_samples)]
            incorrect_sample = incorrect_samples[i % len(incorrect_samples)]

            if random.random() < 0.5:
                sample_A, sample_B = correct_sample, incorrect_sample
                label = 1
            else:
                sample_A, sample_B = incorrect_sample, correct_sample
                label = 0

            pairwise_feedback.append({
                'prompt_key': prompt_key,
                'prompt': sample_A['prompt'],
                'output_A': format_output(sample_A['output']),
                'output_B': format_output(sample_B['output']),
                'label': label,
                'reward_A': sample_A['reward'],
                'reward_B': sample_B['reward'],
                'reward_difference': abs(sample_A['reward'] - sample_B['reward']),
                'type': 'pairwise_feedback'
            })

    # Split by prompt keys
    unique_prompt_keys = list({item['prompt_key'] for item in pairwise_feedback})
    rnd = random.Random(seed)
    rnd.shuffle(unique_prompt_keys)
    n_test = int(fraction_test * len(unique_prompt_keys))
    test_prompt_keys = set(unique_prompt_keys[:n_test])

    for item in pairwise_feedback:
        item['split'] = 'test' if item['prompt_key'] in test_prompt_keys else 'train'
        item.pop('prompt_key', None)

    return pairwise_feedback

# ======================================================================================
# Accuracy report (includes pass@{1,2,4,8,16,32,64} by default)
# ======================================================================================

def generate_accuracy_report(
    samples: List[Dict],
    is_mcq: bool,
    max_k: int = 64,
    skip_equiv: bool = False,
    max_distinct_answers: int = 20,
    show_progress: bool = True
) -> Dict:
    """
    Generate comprehensive accuracy report for samples, including pass@powers-of-two up to max_k.
    """
    grouped_by_prompt = process_samples(samples, is_mcq, skip_equiv, show_progress)

    total_problems = len(grouped_by_prompt)
    problems_with_correct_answer = 0
    problems_with_first_correct = 0
    problems_with_majority_correct = 0
    total_answers = 0
    total_correct_answers = 0

    correctness_lists = []
    max_attempts = 0
    attempt_correctness = defaultdict(list) if not is_mcq else None
    first_attempt_results = []  # Track first attempt for each problem

    iterator = grouped_by_prompt.items()
    if show_progress:
        iterator = tqdm(iterator, total=len(grouped_by_prompt), desc="Aggregating metrics")

    for _, samples_for_prompt in iterator:
        samples_for_prompt = list(samples_for_prompt)

        if not is_mcq:
            max_attempts = max(max_attempts, len(samples_for_prompt))

        any_correct = any(s['reward'] == 1 for s in samples_for_prompt)
        first_correct = samples_for_prompt[0]['reward'] == 1
        majority_correct = calculate_majority_vote(
            samples_for_prompt, is_mcq, skip_equiv, max_distinct_answers
        )

        if any_correct:
            problems_with_correct_answer += 1
        if first_correct:
            problems_with_first_correct += 1
        if majority_correct:
            problems_with_majority_correct += 1

        total_answers += len(samples_for_prompt)
        total_correct_answers += sum(s['reward'] for s in samples_for_prompt)

        correctness_lists.append([bool(s['reward']) for s in samples_for_prompt])
        
        # Track first attempt result
        first_attempt_results.append(first_correct)

        if not is_mcq:
            for attempt_idx, sample in enumerate(samples_for_prompt):
                attempt_correctness[attempt_idx + 1].append(sample['reward'])

    # Smart pass@k via recursion
    passk = pass_at_k_powers_of_two(
        correctness_lists, max_k=max_k, reduce=True
    )
    passk_pct = {int(k): round(v * 100.0, 2) for k, v in passk.items()}

    # Base metrics
    pass_at_n_pct = (problems_with_correct_answer / total_problems * 100) if total_problems else 0.0
    pass_at_1_pct = (passk.get(1, 0.0) * 100.0) if total_problems else 0.0
    majority_pct = (problems_with_majority_correct / total_problems * 100) if total_problems else 0.0
    overall_pct = (total_correct_answers / total_answers * 100) if total_answers else 0.0

    p1 = pass_at_1_pct / 100.0
    # Standard error from binomial distribution
    std_pass1 = sqrt(p1 * (1 - p1) / total_problems) * 100 if total_problems else 0.0
    
    # Standard error across k attempts (for experiments with k samples per problem)
    # This computes std/sqrt(k) where k is the number of attempts per problem
    se_pass1_across_attempts = 0.0
    if not is_mcq and attempt_correctness and len(attempt_correctness[1]) > 0:
        # Get the number of attempts (k) from the first problem
        k_attempts = max_attempts
        if k_attempts > 1:
            # Collect pass@1 result for each individual attempt position
            attempt_pass1_rates = []
            for attempt_num in range(1, k_attempts + 1):
                if attempt_correctness[attempt_num]:
                    # This is the success rate if we only used this attempt number
                    rate = sum(attempt_correctness[attempt_num]) / len(attempt_correctness[attempt_num])
                    attempt_pass1_rates.append(rate)
            
            if len(attempt_pass1_rates) > 1:
                # Calculate standard deviation across the k attempts
                mean_rate = sum(attempt_pass1_rates) / len(attempt_pass1_rates)
                variance = sum((r - mean_rate) ** 2 for r in attempt_pass1_rates) / len(attempt_pass1_rates)
                std_across_attempts = sqrt(variance)
                # Standard error = std / sqrt(k)
                se_pass1_across_attempts = (std_across_attempts / sqrt(k_attempts)) * 100.0

    report = {
        "total_problems": total_problems,
        "total_answers": total_answers,
        "total_correct_answers": total_correct_answers,
        "pass_at_k": passk_pct,  # percentages for k in {1,2,4,8,...,<=max_k}
        "pass_at_n": {
            "count": problems_with_correct_answer,
            "percentage": round(pass_at_n_pct, 2)
        },
        "pass_at_1": {
            "count": problems_with_first_correct,
            "percentage": round(pass_at_1_pct, 2),
            "std": round(std_pass1, 2),
            "se_across_k": round(se_pass1_across_attempts, 2) if se_pass1_across_attempts > 0 else None
        },
        "majority_vote": {
            "count": problems_with_majority_correct,
            "percentage": round(majority_pct, 2)
        },
        "overall_accuracy": {
            "percentage": round(overall_pct, 2)
        },
        "answers_per_problem_mean": round(total_answers / total_problems, 2) if total_problems else 0.0
    }

    # Std handling
    if not is_mcq and attempt_correctness:
        attempt_means = []
        for attempt_num in range(1, max_attempts + 1):
            if attempt_correctness[attempt_num]:
                m = sum(attempt_correctness[attempt_num]) / len(attempt_correctness[attempt_num])
                attempt_means.append(m)
        if len(attempt_means) > 1:
            overall_mean = sum(attempt_means) / len(attempt_means)
            var = sum((m - overall_mean) ** 2 for m in attempt_means) / len(attempt_means)
            std_of_attempt_means = sqrt(var) * 100.0
        else:
            std_of_attempt_means = 0.0
        report["overall_accuracy"]["std_across_attempts"] = round(std_of_attempt_means / sqrt(8), 2)
        report["overall_accuracy"]["note"] = f"std calculated across {len(attempt_means)} attempt numbers"
        report["max_attempts_per_problem"] = max_attempts
    else:
        po = overall_pct / 100.0
        std_overall = sqrt(po * (1 - po) / total_answers) * 100 if total_answers else 0.0
        report["overall_accuracy"]["std"] = round(std_overall, 2)

    
    report["overall_accuracy"]["note"] = (
            f"overall_accuracy = mean of all answer correctness "
            f"(~{report['answers_per_problem_mean']:.1f} per problem)"
        )

    # Token length stats
    all_token_lens = []
    correct_token_lens = []
    incorrect_token_lens = []

    for _, samples_for_prompt in grouped_by_prompt.items():
        for s in samples_for_prompt:
            # use 'token_len' if present, else 0
            t_len = s.get('token_len', 0)
            all_token_lens.append(t_len)
            if s['reward'] == 1:
                correct_token_lens.append(t_len)
            else:
                incorrect_token_lens.append(t_len)

    def _mean(seq):
        return sum(seq) / len(seq) if seq else 0.0

    report["token_stats"] = {
        "avg_all": round(_mean(all_token_lens), 2),
        "avg_correct": round(_mean(correct_token_lens), 2),
        "avg_incorrect": round(_mean(incorrect_token_lens), 2),
        "count_all": len(all_token_lens),
        "count_correct": len(correct_token_lens),
        "count_incorrect": len(incorrect_token_lens)
    }

    return report

# ======================================================================================
# CLI
# ======================================================================================

def main():
    """
    Usage examples:
      python3 score.py input.json                        # Score report (math) with pass@{1..64}
      python3 score.py input.json --mcq                  # Score report (MCQ)
      python3 score.py input.json --pairwise             # Pairwise feedback (math)
      python3 score.py input.json --pairwise --mcq       # Pairwise feedback (MCQ)
      python3 score.py input.json --max_k 128            # Extend powers-of-two up to 128
      python3 score.py input.json --skip_equiv           # Fast run: skip math equivalence checks
      python3 score.py input.json --output_dir outputs/  # Save all outputs to a directory
    """
    parser = argparse.ArgumentParser(description='Generate accuracy reports and pairwise feedback for model samples')
    parser.add_argument('input_file', help='Input JSON file containing samples')
    parser.add_argument('--pairwise', action='store_true', help='Generate pairwise feedback (default: score report only)')
    parser.add_argument('--mcq', action='store_true', help='Treat as multiple-choice questions (default: math)')
    parser.add_argument('--max_k', type=int, default=64, help='Largest k (powers of two up to this). Default: 64')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for pairwise splitting')
    parser.add_argument('--test_frac', type=float, default=0.2, help='Fraction of prompts for test split (pairwise)')
    parser.add_argument('--skip_equiv', action='store_true', help='Skip math equivalence checks (fast path)')
    parser.add_argument('--max_distinct_answers', type=int, default=20, help='Cap for distinct math answers per prompt during clustering')
    parser.add_argument('--no_progress', action='store_true', help='Disable progress bars')
    parser.add_argument('--output_dir', type=str, default=None, help='Output directory for score files. If not provided, saves alongside input file.')
    parser.add_argument('--dataset_name', type=str, default=None, help='Name of the dataset (for summary tracking)')
    args = parser.parse_args()

    # Load input
    try:
        with open(args.input_file, "r", encoding="utf-8") as f:
            samples = json.load(f)
    except (json.JSONDecodeError, FileNotFoundError) as e:
        print(f"Error loading {args.input_file}: {e}")
        sys.exit(1)

    if not samples:
        print("Error: No samples found in the input file")
        sys.exit(1)

    # Score report (always)
    results = generate_accuracy_report(
        samples=samples,
        is_mcq=args.mcq,
        max_k=args.max_k,
        skip_equiv=args.skip_equiv,
        max_distinct_answers=args.max_distinct_answers,
        show_progress=not args.no_progress
    )

    # Add dataset name to results if provided
    if args.dataset_name:
        results['dataset'] = args.dataset_name

    # Determine output path
    import os
    input_basename = os.path.basename(args.input_file)
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        output_score = os.path.join(args.output_dir, input_basename.replace(".json", "_score.json"))
    else:
        output_score = args.input_file.replace(".json", "_score.json")

    # Save score report
    with open(output_score, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Scores saved to {output_score}")

    # Print summary pass@k lines
    passk = results.get("pass_at_k", {})
    ks_to_print = _powers_of_two_up_to(args.max_k, include_one=True)
    for k in ks_to_print:
        key = str(k)
        if key in passk:
            print(f"pass@{k}: {passk[key]:.2f}%")

    # Compatibility prints
    se_k = results['pass_at_1'].get('se_across_k')
    if se_k is not None:
        print(f"Pass@1: {results['pass_at_1']['percentage']}% ± {results['pass_at_1']['std']}% (binomial) / ± {se_k}% (SE across k)")
    else:
        print(f"Pass@1: {results['pass_at_1']['percentage']}% ± {results['pass_at_1']['std']}%")
    if 'std' in results['overall_accuracy']:
        print(f"Overall: {results['overall_accuracy']['percentage']}% ± {results['overall_accuracy']['std']}%")
    elif 'std_across_attempts' in results['overall_accuracy']:
        print(f"Overall: {results['overall_accuracy']['percentage']}% ± {results['overall_accuracy']['std_across_attempts']}%")

    # Token Stats
    tstats = results.get("token_stats", {})
    if tstats:
        print(f"Avg tokens: {tstats.get('avg_all')} "
              f"(Correct: {tstats.get('avg_correct')}, Incorrect: {tstats.get('avg_incorrect')})")

    # Pairwise feedback if requested
    if args.pairwise:
        feedback = convert_to_pairwise_feedback(
            samples=samples,
            seed=args.seed,
            fraction_test=args.test_frac,
            is_mcq=args.mcq,
            skip_equiv=args.skip_equiv,
            show_progress=not args.no_progress
        )
        if args.output_dir:
            output_file = os.path.join(args.output_dir, input_basename.replace(".json", "_pairwise_feedback.json"))
        else:
            output_file = args.input_file.replace(".json", "_pairwise_feedback.json")
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(feedback, f, ensure_ascii=False, indent=2)
        print(f"Pairwise feedback saved to {output_file}")
        print(f"Generated {len(feedback)} pairwise comparisons")

if __name__ == "__main__":
    main()

