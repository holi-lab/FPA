#!/usr/bin/env python3
"""
Binarize the MATH dataset for binary feedback training.

This script:
1. Reads MATH train samples (8 samples per problem)
2. Determines correctness by comparing model answer to ground truth
3. Filters out problems where all samples are correct or all are incorrect
4. Creates 5% validation split (split="test") with no question leaks
5. Creates binary feedback pairs in the same format as Qwen2.5-Math-7B_binarized.json
"""

import json
import re
import random
from collections import defaultdict
from pathlib import Path


def extract_boxed_answer(text):
    """Extract answer from \\boxed{...} format in model output."""
    # Look for \boxed{...} pattern
    matches = re.findall(r'\\boxed\{([^}]+)\}', text)
    if matches:
        # Return the last boxed answer (usually the final answer)
        return matches[-1].strip()
    return None


def normalize_answer(answer):
    """Normalize answer for comparison."""
    if answer is None:
        return None
    # Remove whitespace and convert to lowercase
    answer = str(answer).strip().lower()
    # Remove common formatting
    answer = answer.replace(' ', '').replace(',', '')
    return answer


def is_correct(sample):
    """Check if a sample's output matches the ground truth answer."""
    ground_truth = sample.get('answer', '')
    model_output = sample.get('output', '')
    
    # Extract answer from model output
    model_answer = extract_boxed_answer(model_output)
    
    # Normalize both answers
    ground_truth_norm = normalize_answer(ground_truth)
    model_answer_norm = normalize_answer(model_answer)
    
    # Check if they match
    if model_answer_norm is None:
        return False
    
    return ground_truth_norm == model_answer_norm


def create_binary_sample(sample, label, split):
    """Create a binary feedback sample in the required format."""
    return {
        "prompt": sample['prompt'],
        "output": [
            {
                "role": "assistant",
                "content": sample['output']
            }
        ],
        "label": label,
        "reward": 1.0 if label == 1 else 0.0,
        "type": "binary_feedback",
        "split": split
    }


def main():
    # Set random seed for reproducibility
    random.seed(42)
    
    # Paths
    input_path = Path('Qwen2.5-Math-7B/train_samples/hendrycks_MATH_train_samples.json')
    output_path = Path('Qwen2.5-Math-7B/hendrycks_MATH_train_binarized.json')
    
    print(f"Loading data from {input_path}...")
    with open(input_path) as f:
        data = json.load(f)
    
    print(f"Loaded {len(data)} samples")
    
    # Group samples by prompt_id
    problems = defaultdict(list)
    for sample in data:
        prompt_id = sample['prompt_id']
        problems[prompt_id].append(sample)
    
    print(f"Found {len(problems)} unique problems")
    
    # Process each problem and determine which to keep
    valid_problems = {}  # prompt_id -> list of (sample, correctness)
    
    for prompt_id, samples in problems.items():
        # Check correctness for each sample
        correctness = [is_correct(sample) for sample in samples]
        
        num_correct = sum(correctness)
        num_incorrect = len(correctness) - num_correct
        
        # Filter: skip if all correct or all incorrect
        if num_correct == len(samples) or num_correct == 0:
            continue
        
        valid_problems[prompt_id] = list(zip(samples, correctness))
    
    # Split problems into train (95%) and validation (5%)
    problem_ids = list(valid_problems.keys())
    random.shuffle(problem_ids)
    
    val_size = int(len(problem_ids) * 0.05)
    val_problem_ids = set(problem_ids[:val_size])
    train_problem_ids = set(problem_ids[val_size:])
    
    print(f"\nSplit: {len(train_problem_ids)} train problems, {len(val_problem_ids)} validation problems")
    
    # Create binary samples
    binary_samples = []
    stats = {
        'total_problems': len(problems),
        'all_correct': 0,
        'all_incorrect': 0,
        'train_problems': len(train_problem_ids),
        'val_problems': len(val_problem_ids),
        'train_correct': 0,
        'train_incorrect': 0,
        'val_correct': 0,
        'val_incorrect': 0,
    }
    
    # Count filtered problems
    for prompt_id, samples in problems.items():
        if prompt_id not in valid_problems:
            correctness = [is_correct(sample) for sample in samples]
            if all(correctness):
                stats['all_correct'] += 1
            else:
                stats['all_incorrect'] += 1
    
    # Create binary samples for valid problems
    for prompt_id, sample_correctness_pairs in valid_problems.items():
        split = "test" if prompt_id in val_problem_ids else "train"
        
        for sample, is_corr in sample_correctness_pairs:
            label = 1 if is_corr else 0
            binary_sample = create_binary_sample(sample, label, split)
            binary_samples.append(binary_sample)
            
            if split == "train":
                if label == 1:
                    stats['train_correct'] += 1
                else:
                    stats['train_incorrect'] += 1
            else:
                if label == 1:
                    stats['val_correct'] += 1
                else:
                    stats['val_incorrect'] += 1
    
    # Save output
    print(f"\nSaving {len(binary_samples)} binary samples to {output_path}...")
    with open(output_path, 'w') as f:
        json.dump(binary_samples, f, indent=2)
    
    # Print statistics
    print("\n" + "="*60)
    print("BINARIZATION STATISTICS")
    print("="*60)
    print(f"Total problems: {stats['total_problems']}")
    print(f"  - All correct (filtered): {stats['all_correct']}")
    print(f"  - All incorrect (filtered): {stats['all_incorrect']}")
    print(f"  - Mixed (kept): {stats['train_problems'] + stats['val_problems']}")
    print(f"\nTrain/Val split (no question leaks):")
    print(f"  - Train problems: {stats['train_problems']}")
    print(f"  - Validation problems: {stats['val_problems']}")
    print(f"\nSample counts:")
    print(f"  Train:")
    print(f"    - Correct: {stats['train_correct']}")
    print(f"    - Incorrect: {stats['train_incorrect']}")
    print(f"    - Total: {stats['train_correct'] + stats['train_incorrect']}")
    print(f"  Validation:")
    print(f"    - Correct: {stats['val_correct']}")
    print(f"    - Incorrect: {stats['val_incorrect']}")
    print(f"    - Total: {stats['val_correct'] + stats['val_incorrect']}")
    print(f"\nTotal binary samples: {len(binary_samples)}")
    print(f"Output saved to: {output_path}")
    print("="*60)


if __name__ == '__main__':
    main()
