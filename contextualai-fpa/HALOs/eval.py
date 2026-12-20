#!/usr/bin/env python3
"""
Unified evaluation pipeline for HALOs.

Runs sample.py + score.py for multiple datasets with a single command.
All outputs are saved to outputs/<ckpt_name>/ with a summary.json containing all scores.

Example:
    python eval.py /path/to/checkpoint --datasets gsm8k math500 aime2024 --gpu_count 4
    python eval.py /path/to/checkpoint --datasets all --num_samples 8
    
    # For LoRA checkpoints:
    python eval.py --base_model Qwen/Qwen2.5-Math-7B --lora_path outputs/my-exp/step_1000 --datasets gsm8k
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

# Available datasets (mapped to eval_data filenames)
DATASET_REGISTRY = {
    "gsm8k": {"file": "GSM8K_test.json", "mcq": False},
    "math": {"file": "MATH_test.json", "mcq": False},
    "math500": {"file": "math500_test.json", "mcq": False},
    "aime2024": {"file": "aime2024_test.json", "mcq": False},
    "aime2025": {"file": "aime2025_test.json", "mcq": False},
    "aime2026": {"file": "aime2026_test.json", "mcq": False},
    "amc23": {"file": "amc23_test.json", "mcq": False},
    "amc24": {"file": "amc24_test.json", "mcq": False},
    "collegemath": {"file": "collegemath_test.json", "mcq": False},
    "gaokao2023en": {"file": "gaokao2023en_test.json", "mcq": False},
    "mathphard": {"file": "MATH-P_hard_test.json", "mcq": False},
    "mathpeasy": {"file": "MATH-P_easy_test.json", "mcq": False},
    "olympiadbench": {"file": "olympiadbench_test.json", "mcq": False},
    "omni": {"file": "omni_test.json", "mcq": False},
    "val": {"file": "val_test.json", "mcq": False},
    "val_llama": {"file": "val_llama_test.json", "mcq": False},
    "val_qwen7b": {"file": "val_qwen7b_test.json", "mcq": False},
}


def get_available_datasets() -> List[str]:
    """Return list of available dataset names."""
    return list(DATASET_REGISTRY.keys())


def get_checkpoint_name(ckpt_path: str, lora_path: str = None) -> tuple:
    """Extract checkpoint name parts for hierarchical output directory.
    
    Returns:
        tuple: (parent_name, subfolder_name) for results/<parent>/<subfolder>/ structure
    """
    # If using LoRA, use lora path for naming
    if lora_path:
        path = Path(lora_path.rstrip("/"))
    else:
        path = Path(ckpt_path.rstrip("/"))
    
    # Return (parent_dir_name, checkpoint_name) for hierarchical structure
    # e.g., outputs/my-exp/step-1000 -> ("my-exp", "step-1000")
    # e.g., outputs/my-exp/FINAL -> ("my-exp", "FINAL")
    return (path.parent.name, path.name)


def run_sample(
    model_path: str,
    dataset_name: str,
    output_file: str,
    gpu_count: int = 1,
    num_samples: int = 8,
    temperature: float = 0.7,
    max_tokens: int = 2048,
    max_model_len: int = 4096,
    max_num_seqs: int = 512,
    use_chat_template: bool = True,
    force_project_chat_template: bool = False,
    seed: int = 42,
    lora_path: str = None,
) -> bool:
    """Run train.sample for a single dataset."""
    # Map dataset name to dataloader function name
    # The dataloader expects names like 'eval_gsm8k' for eval_data files
    dataloader_name = f"eval_{dataset_name}"
    
    cmd = [
        sys.executable, "-m", "train.sample",
        model_path,
        "--datasets", dataloader_name,
        "--output_file", output_file,
        "--gpu_count", str(gpu_count),
        "--num_samples_per_prompt", str(num_samples),
        "--temperature", str(temperature),
        "--max_tokens", str(max_tokens),
        "--max_model_len", str(max_model_len),
        "--engine_max_seqs", str(max_num_seqs),
        "--seed", str(seed),
        "--split", "test",
        "--mode", "math",
    ]
    
    if use_chat_template:
        cmd.append("--use_chat_template")
    if force_project_chat_template:
        cmd.append("--force_project_chat_template")
    
    if lora_path:
        cmd.extend(["--lora_path", lora_path])
    
    print(f"\n{'='*60}")
    print(f"Running sampling for: {dataset_name}")
    print(f"Model: {model_path}")
    if lora_path:
        print(f"LoRA: {lora_path}")
    print(f"Output: {output_file}")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'='*60}\n")
    
    try:
        result = subprocess.run(cmd, check=True)
        return result.returncode == 0
    except subprocess.CalledProcessError as e:
        print(f"Error running sample for {dataset_name}: {e}")
        return False


def run_score(
    input_file: str,
    is_mcq: bool = False,
    max_k: int = 64,
) -> Optional[Dict[str, Any]]:
    """Run scoring on a sample output file and return the results."""
    from score import generate_accuracy_report
    
    try:
        with open(input_file, "r", encoding="utf-8") as f:
            samples = json.load(f)
    except (json.JSONDecodeError, FileNotFoundError) as e:
        print(f"Error loading {input_file}: {e}")
        return None
    
    if not samples:
        print(f"No samples found in {input_file}")
        return None
    
    results = generate_accuracy_report(
        samples=samples,
        is_mcq=is_mcq,
        max_k=max_k,
        skip_equiv=False,
        max_distinct_answers=20,
        show_progress=True
    )
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Unified evaluation pipeline for HALOs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python eval.py /path/to/ckpt --datasets gsm8k math500
    python eval.py /path/to/ckpt --datasets all --gpu_count 4 --num_samples 16
    python eval.py /path/to/ckpt --datasets aime2024 amc23 --skip_sample  # score-only mode
    
    # For LoRA adapters:
    python eval.py --base_model Qwen/Qwen2.5-Math-7B --lora_path outputs/exp/step_1000 --datasets gsm8k

Available datasets: {datasets}
        """.format(datasets=", ".join(get_available_datasets()))
    )
    
    # Model specification (either checkpoint OR base_model + lora_path)
    parser.add_argument("checkpoint", type=str, nargs="?", default=None,
                        help="Path to model checkpoint (use this for merged models)")
    parser.add_argument("--base_model", type=str, default=None,
                        help="Base model path (required when using --lora_path)")
    parser.add_argument("--lora_path", type=str, default=None,
                        help="Path to LoRA adapter (requires --base_model)")
    
    parser.add_argument(
        "--datasets", type=str, nargs="+", required=True,
        help="Datasets to evaluate (use 'all' for all datasets)"
    )
    parser.add_argument("--gpu_count", type=int, default=1, help="Number of GPUs")
    parser.add_argument("--num_samples", type=int, default=8, help="Samples per prompt")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--max_tokens", type=int, default=2048, help="Max tokens to generate")
    parser.add_argument("--max_model_len", type=int, default=4096, help="Max model context length")
    parser.add_argument("--max_num_seqs", type=int, default=None, help="Max concurrent sequences (engine_max_seqs); defaults to 256 * gpu_count")
    parser.add_argument("--max_k", type=int, default=64, help="Max k for pass@k")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed")
    parser.add_argument("--skip_sample", action="store_true", help="Skip sampling, only run scoring")
    parser.add_argument("--use_chat_template", action="store_true", default=False,
                        help="Use chat template (default: False)")
    parser.add_argument("--force_project_chat_template", action="store_true", default=False,
                        help="Force HALOs/config/template.jinja instead of tokenizer-native chat template")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Custom output directory (default: outputs/<ckpt_name>)")
    
    args = parser.parse_args()

    # Default max_num_seqs to 256 * gpu_count if not explicitly set
    if args.max_num_seqs is None:
        args.max_num_seqs = 256 * args.gpu_count
    
    # Validate model specification
    if args.lora_path:
        if not args.base_model:
            print("Error: --base_model is required when using --lora_path")
            sys.exit(1)
        model_path = args.base_model
        lora_path = args.lora_path
    elif args.checkpoint:
        model_path = args.checkpoint
        lora_path = None
    elif args.base_model:
        model_path = args.base_model
        lora_path = None
    else:
        print("Error: Must specify either 'checkpoint' or '--base_model'")
        sys.exit(1)
    
    # Handle chat template flag
    use_chat_template = args.use_chat_template
    
    # Parse datasets
    if "all" in args.datasets:
        datasets = get_available_datasets()
    else:
        datasets = []
        for d in args.datasets:
            d_lower = d.lower()
            if d_lower not in DATASET_REGISTRY:
                print(f"Warning: Unknown dataset '{d}', skipping.")
                print(f"Available: {', '.join(get_available_datasets())}")
                continue
            datasets.append(d_lower)
    
    if not datasets:
        print("Error: No valid datasets specified.")
        sys.exit(1)
    
    # Create output directory with hierarchical structure: results/<exp_name>/<ckpt_name>/
    parent_name, subfolder_name = get_checkpoint_name(model_path, lora_path)
    ckpt_name = f"{parent_name}/{subfolder_name}"  # For display purposes
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        # Default to ../outputs/solved
        output_dir = Path("../outputs/solved") / parent_name / subfolder_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"Evaluation Pipeline")
    print(f"{'='*60}")
    print(f"Model: {model_path}")
    if lora_path:
        print(f"LoRA Adapter: {lora_path}")
    print(f"Output dir: {output_dir}")
    print(f"Datasets: {', '.join(datasets)}")
    print(f"Samples per prompt: {args.num_samples}")
    print(f"GPUs: {args.gpu_count}")
    print(f"{'='*60}\n")
    
    # Store all scores
    all_scores: Dict[str, Dict[str, Any]] = {}
    
    for dataset_name in datasets:
        dataset_info = DATASET_REGISTRY[dataset_name]
        output_file = output_dir / f"{dataset_name}_samples.json"
        score_file = output_dir / f"{dataset_name}_score.json"
        
        # Run sampling
        if not args.skip_sample:
            success = run_sample(
                model_path=model_path,
                dataset_name=dataset_name,
                output_file=str(output_file),
                gpu_count=args.gpu_count,
                num_samples=args.num_samples,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                max_model_len=args.max_model_len,
                max_num_seqs=args.max_num_seqs,
                use_chat_template=use_chat_template,
                force_project_chat_template=args.force_project_chat_template,
                seed=args.seed,
                lora_path=lora_path,
            )
            if not success:
                print(f"Sampling failed for {dataset_name}, skipping scoring.")
                all_scores[dataset_name] = {"error": "Sampling failed"}
                continue
        
        # Run scoring
        if output_file.exists():
            print(f"\nScoring {dataset_name}...")
            results = run_score(
                input_file=str(output_file),
                is_mcq=dataset_info["mcq"],
                max_k=args.max_k,
            )
            
            if results:
                # Save individual score file
                with open(score_file, "w", encoding="utf-8") as f:
                    json.dump(results, f, ensure_ascii=False, indent=2)
                print(f"Score saved to: {score_file}")
                
                # Store in summary
                all_scores[dataset_name] = results
                
                # Print summary
                passk = results.get("pass_at_k", {})
                se_k = results.get("pass_at_1", {}).get("se_across_k", None)
                se_str = f"± {se_k}% (SE)" if se_k is not None else ""
                print(f"\n{dataset_name} Results:")
                print(f"  Pass@1: {passk.get(1, passk.get('1', 'N/A'))}% {se_str}")
                print(f"  Pass@{args.num_samples}: {passk.get(args.num_samples, passk.get(str(args.num_samples), 'N/A'))}%")
                print(f"  Majority Vote: {results.get('majority_vote', {}).get('percentage', 'N/A')}%")
            else:
                all_scores[dataset_name] = {"error": "Scoring failed"}
        else:
            print(f"Sample file not found: {output_file}")
            all_scores[dataset_name] = {"error": "Sample file not found"}
    
    # Save summary with all scores (merge with existing if present)
    summary_file = output_dir / "summary.json"
    
    # Load existing summary if it exists (for incremental evaluation)
    existing_summary = {}
    existing_scores = {}
    existing_quick_summary = {}
    existing_datasets = []
    if summary_file.exists():
        try:
            with open(summary_file, "r", encoding="utf-8") as f:
                existing_summary = json.load(f)
                existing_scores = existing_summary.get("scores", {})
                existing_quick_summary = existing_summary.get("quick_summary", {})
                existing_datasets = existing_summary.get("datasets", [])
            print(f"\nMerging with existing summary ({len(existing_scores)} previous datasets)")
        except (json.JSONDecodeError, IOError) as e:
            print(f"Warning: Could not read existing summary, creating new: {e}")
    
    # Merge scores: new results overwrite existing for same dataset
    merged_scores = {**existing_scores, **all_scores}
    
    # Build quick summary table (same as printed output)
    quick_summary = {**existing_quick_summary}  # Start with existing
    for dataset_name in datasets:
        score = all_scores.get(dataset_name, {})
        if "error" in score:
            quick_summary[dataset_name] = {"error": score["error"]}
        else:
            passk = score.get("pass_at_k", {})
            p1 = passk.get(1, passk.get("1", None))
            pn = passk.get(args.num_samples, passk.get(str(args.num_samples), None))
            maj = score.get("majority_vote", {}).get("percentage", None)
            quick_summary[dataset_name] = {
                "pass@1": p1,
                f"pass@{args.num_samples}": pn,
                "majority": maj
            }
    
    # Merge datasets list (preserve order, add new ones)
    all_datasets = existing_datasets.copy()
    for d in datasets:
        if d not in all_datasets:
            all_datasets.append(d)
    
    summary = {
        "quick_summary": quick_summary,
        "model": model_path,
        "lora_path": lora_path,
        "checkpoint_name": ckpt_name,
        "num_samples": args.num_samples,
        "temperature": args.temperature,
        "seed": args.seed,
        "datasets": all_datasets,
        "scores": merged_scores,
    }
    
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    # Print final summary (show all datasets including previously evaluated)
    print(f"\n{'='*60}")
    print(f"EVALUATION SUMMARY")
    print(f"{'='*60}")
    print(f"Results saved to: {output_dir}")
    print(f"Summary file: {summary_file}")
    if existing_scores:
        print(f"(Merged with {len(existing_scores)} previously evaluated dataset(s))")
    print(f"\n{'Dataset':<20} {'Pass@1':<10} {'SE':<10} {'Majority':<10}")
    print("-" * 52)
    
    for dataset_name in all_datasets:
        score = merged_scores.get(dataset_name, {})
        if "error" in score:
            print(f"{dataset_name:<20} {'ERROR':<10} {'ERROR':<10} {'ERROR':<10}")
        else:
            p1 = score.get("pass_at_k", {}).get(1, score.get("pass_at_k", {}).get("1", "N/A"))
            se_k = score.get("pass_at_1", {}).get("se_across_k", "N/A")
            if se_k is None: se_k = "N/A"
            maj = score.get("majority_vote", {}).get("percentage", "N/A")
            # Mark previously evaluated datasets
            marker = "" if dataset_name in datasets else " (prev)"
            print(f"{dataset_name:<20} {p1:<10} {se_k:<10} {maj:<10}{marker}")
    
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
