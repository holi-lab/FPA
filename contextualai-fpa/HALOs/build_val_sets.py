import ast
import json
from collections import Counter, defaultdict
from pathlib import Path

from train.math_parsingutil import extract_answer

def build_val_set(src_path: str, dst_path: str):
    src = Path(src_path)
    dst = Path(dst_path)

    print(f"Reading {src}...")
    with src.open("r", encoding="utf-8") as f:
        rows = json.load(f)

    def parse_question(prompt_content: str) -> str:
        marker = " Q:"
        idx = prompt_content.find(marker)
        if idx < 0:
            return prompt_content.strip()

        tail = prompt_content[idx + len(marker):].strip()

        try:
            obj = ast.literal_eval(tail)
            if isinstance(obj, list) and obj and isinstance(obj[0], dict):
                inner = obj[0].get("content", "")
                inner_idx = inner.find(marker)
                if inner_idx >= 0:
                    return inner[inner_idx + len(marker):].strip()
                return inner.strip()
        except Exception:
            pass

        return tail

    question_to_answers = defaultdict(Counter)
    num_test_rows = 0

    for row in rows:
        if row.get("split") != "test":
            continue

        num_test_rows += 1

        prompt = row.get("prompt", [])
        if not prompt or not isinstance(prompt, list):
            continue

        prompt_content = str(prompt[0].get("content", ""))
        question = parse_question(prompt_content)
        if not question:
            continue

        out_a = row.get("output_A", [{}])
        out_b = row.get("output_B", [{}])
        text_a = str(out_a[0].get("content", "")) if out_a else ""
        text_b = str(out_b[0].get("content", "")) if out_b else ""

        preferred_text = text_a if row.get("reward_A", 0) >= row.get("reward_B", 0) else text_b
        answer = extract_answer(preferred_text)
        if answer is None:
            continue

        answer_str = str(answer).strip()
        if not answer_str:
            continue

        question_to_answers[question][answer_str] += 1

    records = []
    for idx, (question, answers) in enumerate(question_to_answers.items()):
        best_answer = answers.most_common(1)[0][0]
        records.append({
            "index": idx,
            "question": question,
            "answer": best_answer,
        })

    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"[val-builder] test rows: {num_test_rows}")
    print(f"[val-builder] unique questions: {len(records)}")
    print(f"[val-builder] wrote: {dst}")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build a validation eval set from the test split of a feedback file")
    parser.add_argument("feedback_file", help="pairwise or binary feedback JSON")
    parser.add_argument("output_file", help="e.g. eval_data/val_test.json")
    args = parser.parse_args()
    build_val_set(args.feedback_file, args.output_file)
