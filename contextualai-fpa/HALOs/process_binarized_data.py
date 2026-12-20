#!/usr/bin/env python3
"""
Process training samples to create binarized datasets.
Splits by unique prompts (problems) to ensure no data leakage.
"""
import json
import random
import hashlib
from pathlib import Path
from collections import defaultdict

# Import scoring logic from score.py
from score import process_samples


def stable_prompt_key(prompt_msgs):
    """Hash the joined prompt contents to create a stable key."""
    joined = "\n".join(m.get("content", "") for m in prompt_msgs)
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()


def process_model_data(model_name, test_fraction=0.05, seed=42):
    """
    Process data for a single model.
    
    Args:
        model_name: Name of the model (e.g., "Qwen2.5-Math-1.5B")
        test_fraction: Fraction of unique prompts to assign to test split
        seed: Random seed for reproducibility
    """
    print(f"\n{'='*60}")
    print(f"Processing {model_name}")
    print(f"{'='*60}")
    
    random.seed(seed)
    
    # Define paths
    data_dir = Path("data") / model_name / "train_samples"
    gsm8k_path = data_dir / "GSM8K_train_samples.json"
    math_path = data_dir / "hendrycks_MATH_train_samples.json"
    
    # Load datasets
    print(f"Loading {gsm8k_path}...")
    with open(gsm8k_path, 'r') as f:
        gsm8k_samples = json.load(f)
    print(f"  Loaded {len(gsm8k_samples)} GSM8K samples")
    
    print(f"Loading {math_path}...")
    with open(math_path, 'r') as f:
        math_samples = json.load(f)
    print(f"  Loaded {len(math_samples)} MATH samples")
    
    # Combine all samples
    all_samples = gsm8k_samples + math_samples
    print(f"Total samples: {len(all_samples)}")
    
    # Process samples to calculate correctness
    # is_mcq=False for both GSM8K and MATH (free-form math problems)
    # skip_equiv=False to use proper math equivalence checking
    print("Processing samples to determine correctness...")
    grouped_by_prompt = process_samples(
        samples=all_samples,
        is_mcq=False,
        skip_equiv=False,
        show_progress=True
    )
    
    # Filter for medium accuracy problems (3-5 correct out of ~8 samples)
    print("\nFiltering for medium accuracy problems...")
    filtered_prompts = []
    accuracy_distribution = defaultdict(int)
    
    for prompt_key, samples in grouped_by_prompt.items():
        n_correct = sum(1 for s in samples if s['reward'] == 1)
        n_total = len(samples)
        accuracy_distribution[n_correct] += 1
        
        # Keep problems with 3-5 correct samples
        if 3 <= n_correct <= 5:
            filtered_prompts.append(prompt_key)
    
    print(f"Accuracy distribution (correct samples per problem):")
    for n_correct in sorted(accuracy_distribution.keys()):
        count = accuracy_distribution[n_correct]
        marker = " ← SELECTED" if 3 <= n_correct <= 5 else ""
        print(f"  {n_correct} correct: {count} problems{marker}")
    
    print(f"\nTotal problems: {len(grouped_by_prompt)}")
    print(f"Filtered problems (3-5 correct): {len(filtered_prompts)}")
    
    # Get unique prompt keys from filtered set
    unique_prompts = filtered_prompts
    print(f"Using {len(unique_prompts)} medium-accuracy problems")
    
    # Shuffle and split
    random.shuffle(unique_prompts)
    n_test = int(len(unique_prompts) * test_fraction)
    test_prompt_keys = set(unique_prompts[:n_test])
    
    print(f"Test problems: {n_test} ({test_fraction*100:.1f}%)")
    print(f"Train problems: {len(unique_prompts) - n_test} ({(1-test_fraction)*100:.1f}%)")
    
    # Create binarized dataset
    binarized_data = []
    train_count = 0
    test_count = 0
    train_correct = 0
    train_incorrect = 0
    test_correct = 0
    test_incorrect = 0
    
    # Create filtered set for quick lookup
    filtered_prompt_set = set(unique_prompts)
    
    for prompt_key, samples in grouped_by_prompt.items():
        # Skip prompts not in filtered set
        if prompt_key not in filtered_prompt_set:
            continue
        # Determine split for this prompt
        split = "test" if prompt_key in test_prompt_keys else "train"
        
        for sample in samples:
            # Create binarized sample
            binarized_sample = {
                "prompt": sample['prompt'],
                "output": [{"role": "assistant", "content": sample['output']}],
                "label": sample['reward'],  # Already 1 or 0 from process_samples
                "reward": float(sample['reward']),
                "type": "binary_feedback",
                "split": split
            }
            binarized_data.append(binarized_sample)
            
            # Update statistics
            if split == "train":
                train_count += 1
                if sample['reward'] == 1:
                    train_correct += 1
                else:
                    train_incorrect += 1
            else:
                test_count += 1
                if sample['reward'] == 1:
                    test_correct += 1
                else:
                    test_incorrect += 1
    
    # Print statistics
    print(f"\nSample Distribution:")
    print(f"  Train: {train_count} samples ({train_correct} correct, {train_incorrect} incorrect)")
    print(f"  Test:  {test_count} samples ({test_correct} correct, {test_incorrect} incorrect)")
    print(f"  Total: {len(binarized_data)} samples")
    
    # Save output
    output_path = Path("data") / f"{model_name}_binarized.json"
    print(f"\nSaving to {output_path}...")
    with open(output_path, 'w') as f:
        json.dump(binarized_data, f, indent=2, ensure_ascii=False)
    print(f"✓ Saved {len(binarized_data)} binarized samples")
    
    return {
        "model": model_name,
        "total_samples": len(binarized_data),
        "train_samples": train_count,
        "test_samples": test_count,
        "train_correct": train_correct,
        "train_incorrect": train_incorrect,
        "test_correct": test_correct,
        "test_incorrect": test_incorrect,
        "unique_problems": len(unique_prompts),
        "test_problems": n_test
    }


def main():
    """Process both models."""
    models = ["Qwen2.5-Math-1.5B", "Qwen2.5-Math-7B"]
    
    print("Binarized Data Generation")
    print("="*60)
    print("Configuration:")
    print("  - Test split: 5% of unique problems")
    print("  - All samples from same problem go to same split")
    print("  - No data leakage between train/test")
    
    results = []
    for model in models:
        result = process_model_data(model, test_fraction=0.05, seed=42)
        results.append(result)
    
    # Print summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for result in results:
        print(f"\n{result['model']}:")
        print(f"  Problems: {result['unique_problems']} total, {result['test_problems']} in test")
        print(f"  Samples:  {result['total_samples']} total")
        print(f"    Train:  {result['train_samples']} ({result['train_correct']} correct, {result['train_incorrect']} incorrect)")
        print(f"    Test:   {result['test_samples']} ({result['test_correct']} correct, {result['test_incorrect']} incorrect)")
    
    print(f"\n{'='*60}")
    print("✓ Binarization complete!")


if __name__ == "__main__":
    main()
