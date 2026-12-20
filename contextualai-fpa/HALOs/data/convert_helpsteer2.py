"""
Convert juyoungml/HelpSteer2-binarized dataset to qwen_train style JSON format.

HelpSteer2-binarized has:
- prompt: string
- chosen: string (better response)
- rejected: string (worse response)
- chosen_score, rejected_score, score_diff
"""

import json
from datasets import load_dataset
from tqdm import tqdm


def convert_helpsteer2_to_qwen_style(output_path: str = "helpsteer2_train.json"):
    """Convert HelpSteer2-binarized dataset to qwen_train style JSON."""
    
    print("Loading HelpSteer2-binarized dataset...")
    ds = load_dataset("juyoungml/HelpSteer2-binarized")
    
    all_data = []
    
    # Check available splits
    splits = list(ds.keys())
    print(f"Available splits: {splits}")
    
    for split_name in splits:
        print(f"Processing {split_name} split...")
        split_data = ds[split_name]
        
        for item in tqdm(split_data, desc=f"Converting {split_name}"):
            # Extract prompt
            prompt_text = item.get("prompt", "")
            
            # Create prompt list (single user message)
            prompt = [
                {
                    "role": "user",
                    "content": prompt_text.strip()
                }
            ]
            
            # Extract responses
            chosen = item.get("chosen", "")
            rejected = item.get("rejected", "")
            
            # In binarized format, "chosen" is better, so:
            # output_A = chosen (the winner), label = 0 means A is better
            # If we want to follow the convention where label indicates the better one:
            # Let's put chosen as output_A and rejected as output_B
            # label = 0 means output_A is better (which is chosen)
            
            chosen_score = item.get("chosen_score", 1.0)
            rejected_score = item.get("rejected_score", 0.0)
            score_diff = item.get("score_diff", 1.0)
            
            converted_item = {
                "prompt": prompt,
                "output_A": [
                    {
                        "role": "assistant",
                        "content": chosen
                    }
                ],
                "output_B": [
                    {
                        "role": "assistant",
                        "content": rejected
                    }
                ],
                "label": 0,  # output_A (chosen) is always better in this dataset
                "reward_A": 0,
                "reward_B": 1,
                "reward_difference": score_diff,
                "type": "pairwise_feedback",
                "split": split_name,
                # Additional metadata from HelpSteer2
                "chosen_score": chosen_score,
                "rejected_score": rejected_score,
                "difficulty": item.get("difficulty", "")
            }
            
            all_data.append(converted_item)
    
    print(f"Total samples converted: {len(all_data)}")
    
    # Save to JSON
    print(f"Saving to {output_path}...")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_data, f, indent=2, ensure_ascii=False)
    
    print(f"Done! Saved {len(all_data)} samples to {output_path}")
    
    # Print statistics
    for split in splits:
        count = sum(1 for item in all_data if item["split"] == split)
        print(f"  - {split} samples: {count}")
    
    return all_data


if __name__ == "__main__":
    import os
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(script_dir, "helpsteer2_train.json")
    
    convert_helpsteer2_to_qwen_style(output_path)
