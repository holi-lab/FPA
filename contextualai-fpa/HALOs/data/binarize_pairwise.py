#!/usr/bin/env python3
"""
Binarize the pairwise feedback dataset to binary feedback format.

This script converts pairwise comparisons (output_A vs output_B) into binary
samples with a 5% validation split (split="test") and no question leaks.
"""

import json
import random
from pathlib import Path
from collections import defaultdict


def create_binary_sample(prompt, output_dict, label, reward, split):
    """Create a binary feedback sample."""
    return {
        "prompt": prompt,
        "output": [output_dict],
        "label": label,
        "reward": reward,
        "type": "binary_feedback",
        "split": split
    }


def get_prompt_key(prompt):
    """Extract a key from prompt for grouping (use the question content)."""
    if isinstance(prompt, list) and len(prompt) > 0:
        return prompt[0].get('content', '')
    return str(prompt)


def main():
    # Set random seed for reproducibility
    random.seed(42)
    
    # Paths
    import sys
    if len(sys.argv) != 3:
        sys.exit('usage: binarize_pairwise.py <pairwise_feedback.json> <output.json>')
    input_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2])
    
    print(f"Loading data from {input_path}...")
    with open(input_path) as f:
        data = json.load(f)
    
    print(f"Loaded {len(data)} pairwise samples")
    
    # Group by unique questions
    question_groups = defaultdict(list)
    for i, sample in enumerate(data):
        prompt_key = get_prompt_key(sample['prompt'])
        question_groups[prompt_key].append(i)
    
    print(f"Found {len(question_groups)} unique questions")
    
    # Split questions into train (95%) and validation (5%)
    question_keys = list(question_groups.keys())
    random.shuffle(question_keys)
    
    val_size = int(len(question_keys) * 0.05)
    val_questions = set(question_keys[:val_size])
    train_questions = set(question_keys[val_size:])
    
    print(f"Split: {len(train_questions)} train questions, {len(val_questions)} validation questions")
    
    # Convert pairwise to binary
    binary_samples = []
    stats = {
        'train_correct': 0,
        'train_incorrect': 0,
        'val_correct': 0,
        'val_incorrect': 0,
    }
    
    for sample in data:
        prompt = sample['prompt']
        prompt_key = get_prompt_key(prompt)
        output_A = sample['output_A']
        output_B = sample['output_B']
        label = sample['label']  # This tells us which output is correct (0=A, 1=B)
        reward_A = sample['reward_A']
        reward_B = sample['reward_B']
        
        # Determine split
        split = "test" if prompt_key in val_questions else "train"
        
        # Create binary sample for output_A
        label_A = 1 if label == 0 else 0  # If label=0, A is chosen
        binary_samples.append(create_binary_sample(
            prompt,
            output_A[0],  # output_A is a list with one dict
            label=label_A,
            reward=float(reward_A),
            split=split
        ))
        
        # Create binary sample for output_B  
        label_B = 1 if label == 1 else 0  # If label=1, B is chosen
        binary_samples.append(create_binary_sample(
            prompt,
            output_B[0],  # output_B is a list with one dict
            label=label_B,
            reward=float(reward_B),
            split=split
        ))
        
        # Update stats
        if split == "train":
            if label_A == 1:
                stats['train_correct'] += 1
            else:
                stats['train_incorrect'] += 1
            if label_B == 1:
                stats['train_correct'] += 1
            else:
                stats['train_incorrect'] += 1
        else:
            if label_A == 1:
                stats['val_correct'] += 1
            else:
                stats['val_incorrect'] += 1
            if label_B == 1:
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
    print(f"Input pairwise samples: {len(data)}")
    print(f"Unique questions: {len(question_groups)}")
    print(f"\nTrain/Val split (no question leaks):")
    print(f"  - Train questions: {len(train_questions)}")
    print(f"  - Validation questions: {len(val_questions)}")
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
