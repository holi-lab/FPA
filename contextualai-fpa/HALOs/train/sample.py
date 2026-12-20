# train/sample.py
"""
A script for sampling from LLMs with vLLM on multi-GPU, with controlled engine concurrency.

Example:
python -m train.sample /models/llama3-8B-sft/FINAL \
  --output_file outputs.json \
  --gpu_count 4 \
  --datasets alpacaeval ARC_Challenge \
  --num_samples_per_prompt 4
"""
import argparse
import json
import re
import os
import math
import inspect
from typing import Iterable, List, Dict, Any, Optional
from pathlib import Path

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from transformers import AutoTokenizer
from vllm.distributed.parallel_state import (
    destroy_model_parallel,
    destroy_distributed_environment,
)

import train.dataloader as dataloader_module
from train.dataloader import SFTDataLoader
from train.utils import set_offline_if_needed
from .utils import StreamingJSONWriter


# -------------------------
# Prompt creation utilities
# -------------------------

# Math CoT prompts (split for chat template compatibility)
# System prompt: solving instructions up to boxed format
MATH_SYSTEM_PROMPT = (
    "Solve this math problem step by step. At the end, make sure to finish the calculation "
    "and state the answer exactly once in the following format:\n"
    "The final answer is \\boxed{X}\n"
    ", where X is your final answer."
)
# User prefix for math problems
MATH_USER_PREFIX = "Q: "


class PromptCreator:
    def __init__(self, tokenizer, use_chat_template=False, mode="alpacaeval"):
        self.tokenizer = tokenizer
        self.use_chat_template = use_chat_template
        self.mode = mode  # "math" or "alpacaeval"

    def _extract_user_content(self, question: Any) -> str:
        """Extract the actual question text from various input formats."""
        if isinstance(question, list) and len(question) > 0 and isinstance(question[0], dict):
            # Message list format - check for system and user roles
            user_content = next((it.get("content", "") for it in question if it.get("role") == "user"), "")
            return user_content
        elif isinstance(question, list):
            return " ".join(str(x) for x in question)
        return str(question)

    def create_prompt(self, question: Any) -> str:
        user_content = self._extract_user_content(question)
        
        if self.use_chat_template:
            messages = []

            # For math mode, add system prompt with CoT instructions
            if self.mode == "math":
                messages.append({"role": "system", "content": MATH_SYSTEM_PROMPT})
                # Add "Q: " prefix to user message
                user_content = MATH_USER_PREFIX + user_content

            messages.append({"role": "user", "content": user_content})

            extra = getattr(self.tokenizer, "chat_template_extra_kwargs", {})
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, **extra
            )
        else:
            # Non-chat-template mode: use original cot_prompt format for math
            if self.mode == "math":
                # Use the original concatenated format
                from train.dataloader import cot_prompt
                return cot_prompt + user_content
            else:
                return user_content


# -------------------------
# Dataset discovery / checks
# -------------------------
def get_available_datasets() -> List[str]:
    return [name[4:] for name, _ in inspect.getmembers(dataloader_module, inspect.isfunction)
            if name.startswith('get_')]

def validate_datasets(datasets: List[str]) -> None:
    available = get_available_datasets()
    invalid = [d for d in datasets if d not in available]
    if invalid:
        available_str = "\n- ".join(available)
        raise ValueError(
            f"The following datasets are not available: {invalid}\n"
            f"Available datasets must have a corresponding get_* function in dataloader.py.\n"
            f"Currently available datasets are:\n- {available_str}"
        )


# -------------------------
# Parallel-friendly helpers
# -------------------------
def chunked(xs: List[Any], n: int) -> Iterable[List[Any]]:
    if n <= 0:
        n = 1
    for i in range(0, len(xs), n):
        yield xs[i:i+n]


def clean_generated_text(text: str, use_chat_template: bool) -> str:
    t = text.strip()
    if use_chat_template:
        # Remove <|im_start|> ... and <|im_end|> markers if any leak out
        t = re.sub(r"<\|im_start\|>.*?\n", "", t, flags=re.DOTALL)
        t = re.sub(r"<\|im_end\|>", "", t)
    return t.strip()


def build_stop_tokens(tokenizer, mode: str, user_stop: str):
    if user_stop != "auto":
        # Respect user-provided single stop token
        stops = [user_stop] if user_stop else []
        stop_ids = []
        return stops, stop_ids

    # AUTO mode: include tokenizer eos + common chat terminators (if present)
    candidates = [tokenizer.eos_token, "<|eot_id|>", "<|im_end|>", "<end_of_turn>", "</end_of_turn>"]
    stops = [s for s in candidates if isinstance(s, str) and len(s) > 0]

    # Some of these "tokens" might not exist in the vocab; safe-convert only those that resolve
    stop_ids = []
    for s in stops:
        try:
            tid = tokenizer.convert_tokens_to_ids(s)
            if isinstance(tid, int) and tid >= 0:
                stop_ids.append(tid)
        except Exception:
            pass
    return stops, stop_ids


def maybe_sanitize_local_phi3_config(model_path: str) -> None:
    """
    For local Phi-3 checkpoints, remove remote-code auto_map entries if present.
    This prevents AutoConfig/vLLM from trying to load missing configuration_phi3.py
    from the local checkpoint directory.
    """
    cfg_path = Path(model_path) / "config.json"
    if not cfg_path.exists():
        return

    try:
        with cfg_path.open("r", encoding="utf-8") as f:
            cfg = json.load(f)
    except Exception:
        return

    if cfg.get("model_type") != "phi3":
        return
    if "auto_map" not in cfg:
        return

    backup_path = cfg_path.with_name("config.json.backup_with_auto_map")
    if not backup_path.exists():
        backup_path.write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")

    cfg.pop("auto_map", None)
    with cfg_path.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    print(f"[info] Removed auto_map from local Phi-3 config: {cfg_path}")


def main(args):
    validate_datasets(args.datasets)
    set_offline_if_needed()
    maybe_sanitize_local_phi3_config(args.model_path)

    # -------------------------
    # Load tokenizer & template
    # -------------------------
    print(f"Loading model & tokenizer from: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=False)
    if args.use_chat_template:
        if args.force_project_chat_template and "olmo" not in args.model_path.lower():
            template_path = 'config/template.jinja'
            if os.path.exists(template_path):
                with open(template_path, encoding='utf-8') as f:
                    tokenizer.chat_template = f.read()
                print(f"[info] Forced project chat template from {template_path}.")
            else:
                print(f"[warn] Chat template file not found at {template_path}. Using tokenizer default.")
        elif tokenizer.chat_template:
            print("[info] Using tokenizer-native chat template.")
        else:
            template_path = 'config/template.jinja'
            if os.path.exists(template_path):
                with open(template_path, encoding='utf-8') as f:
                    tokenizer.chat_template = f.read()
                print(f"[info] Loaded fallback chat template from {template_path}.")
            else:
                print(f"[warn] Chat template file not found at {template_path}. Using tokenizer default.")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # -------------------------
    # Build stop rules
    # -------------------------
    stop_strings, stop_token_ids = build_stop_tokens(tokenizer, args.mode, args.stop_token)

    # -------------------------
    # vLLM engine (multi-GPU)
    # -------------------------
    # If user asked for N GPUs but fewer are visible, fail fast with a clear message.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", None)
    if visible is not None:
        vis_count = len([v for v in visible.split(",") if v.strip() != ""])
        if args.gpu_count > vis_count:
            raise RuntimeError(
                f"Requested --gpu_count={args.gpu_count} but only {vis_count} devices are visible "
                f"(CUDA_VISIBLE_DEVICES={visible})."
            )

    # Derive engine concurrency: total in-flight sequences
    engine_max_seqs = args.engine_max_seqs
    if engine_max_seqs is None:
        engine_max_seqs = 32  # safe default if not provided

    # Check if using LoRA
    use_lora = args.lora_path is not None and args.lora_path.strip() != ""
    
    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=args.gpu_count,
        max_model_len=args.max_model_len,
        max_num_seqs=engine_max_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        disable_custom_all_reduce=True,
        enable_lora=use_lora,
        max_lora_rank=64 if use_lora else None,
    )
    
    # Create LoRA request if using LoRA
    lora_request = None
    if use_lora:
        print(f"Loading LoRA adapter from: {args.lora_path}")
        lora_request = LoRARequest(
            lora_name="eval_lora",
            lora_int_id=1,
            lora_path=args.lora_path,
        )

    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        stop=stop_strings,
        stop_token_ids=stop_token_ids,
        n=args.num_samples_per_prompt,
        seed=args.seed,
    )

    prompt_creator = PromptCreator(
        tokenizer=tokenizer,
        use_chat_template=args.use_chat_template,
        mode=args.mode,
    )

    # Compute prompt window size so that (prompts_in_window * n) <= max_num_seqs
    auto_window = max(1, engine_max_seqs // max(1, args.num_samples_per_prompt))
    window_prompts = args.window_prompts or auto_window
    if window_prompts * max(1, args.num_samples_per_prompt) > engine_max_seqs:
        # Clamp if user overrode badly
        window_prompts = auto_window
        print(f"[info] Adjusted --window_prompts to {window_prompts} so that "
              f"window_prompts*n <= engine_max_seqs ({engine_max_seqs}).")

    prompt_id = 0
    with open(args.output_file, "w") as f:
        writer = StreamingJSONWriter(f)

        for dataset in args.datasets:
            print(f"\nProcessing dataset: {dataset}")
            dataloader = SFTDataLoader(
                dataset_names=[dataset],
                tokenizer=tokenizer,
                split=args.split,
                max_prompt_length=args.max_prompt_length,
                n_epochs=1,
                seed=args.seed,
                microbatch_size=args.batch_size,
            )

            for batch in dataloader:
                # Build formatted prompts (chat-template or plain) from source prompts
                raw_prompts: List[Any] = batch["prompt"]
                answers: Optional[List[Any]] = batch.get("answer", None)

                formatted_prompts: List[str] = [prompt_creator.create_prompt(q) for q in raw_prompts]

                # Feed the engine in windows to keep total in-flight sequences bounded.
                for start in range(0, len(formatted_prompts), window_prompts):
                    end = min(start + window_prompts, len(formatted_prompts))
                    fp_slice = formatted_prompts[start:end]
                    raw_slice = raw_prompts[start:end]
                    ans_slice = answers[start:end] if answers is not None else [None] * (end - start)

                    # Blocking generation for this window (vLLM will use all GPUs internally)
                    responses = llm.generate(fp_slice, sampling_params, lora_request=lora_request)

                    # vLLM returns results in the same order as inputs
                    for prompt_src, ref_answer, resp in zip(raw_slice, ans_slice, responses):
                        for sample_idx, out in enumerate(resp.outputs):
                            cleaned = clean_generated_text(out.text, args.use_chat_template)
                            item = {
                                "output": cleaned,
                                "generator": args.model_path,
                                "dataset": f"{dataset}_{args.split}",
                                "prompt_id": prompt_id,
                                "sample_id": sample_idx,
                                "type": "sample",
                                "token_len": len(out.token_ids) if hasattr(out, 'token_ids') else 0,
                            }

                            # For external evals (AlpacaEval expects "instruction")
                            if args.mode == "alpacaeval":
                                # First user turn content
                                if isinstance(prompt_src, list) and len(prompt_src) > 0 and isinstance(prompt_src[0], dict):
                                    instr = next((m.get("content", "") for m in prompt_src if m.get("role") == "user"), "")
                                else:
                                    instr = str(prompt_src)
                                item["instruction"] = instr
                            else:
                                item["prompt"] = prompt_src

                            # Keep answer if available (some loaders provide gold)
                            if ref_answer is not None:
                                item["answer"] = ref_answer

                            writer.write_item(item)
                        prompt_id += 1

        writer.close()

    destroy_model_parallel()
    destroy_distributed_environment()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sample from a local model using vLLM (multi-GPU friendly)")
    parser.add_argument("model_path", type=str, help="Local model dir or HF repo id")
    parser.add_argument("--datasets", type=str, nargs="+", default=["alpacaeval"],
                        help="Datasets to sample from (names must match get_* in dataloader.py)")
    parser.add_argument("--output_file", type=str, default="outputs.json", help="Path to save JSONL outputs")
    parser.add_argument("--gpu_count", type=int, default=1, help="Number of GPUs to use for tensor parallel")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9,
                        help="Fraction of VRAM vLLM can use per GPU (0<val<=1)")
    parser.add_argument("--max_model_len", type=int, default=2048, help="Max model length fed to vLLM engine")
    parser.add_argument("--engine_max_seqs", type=int, default=1000,
                        help="vLLM engine max in-flight sequences (maps to max_num_seqs). Defaults to 32.")
    parser.add_argument("--window_prompts", type=int, default=None,
                        help="Prompts per generate() call. Default = floor(engine_max_seqs / n).")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--top_p", type=float, default=0.95, help="Top-p sampling")
    parser.add_argument("--max_tokens", type=int, default=2048, help="Max tokens to generate per sample")
    parser.add_argument("--max_prompt_length", type=int, default=512, help="Prompt token cap in the loader")
    parser.add_argument("--batch_size", type=int, default=1000, help="Loader microbatch size (logical batch)")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for SamplingParams")
    parser.add_argument("--split", type=str, default="test", help="Dataset split (train/test)")
    parser.add_argument("--num_samples_per_prompt", type=int, default=1, help="n: samples per prompt")
    parser.add_argument("--mode", type=str, default="alpacaeval", help="Eval mode (affects output fields)")
    parser.add_argument("--use_chat_template", action="store_true", default=False,
                        help="Apply tokenizer chat template to prompts")
    parser.add_argument("--force_project_chat_template", action="store_true", default=False,
                        help="When using chat templates, force HALOs/config/template.jinja instead of tokenizer-native template")
    parser.add_argument("--stop_token", type=str, default="auto",
                        help="'auto' uses eos + common chat stops; any other string uses that single stop.")
    parser.add_argument("--lora_path", type=str, default=None,
                        help="Path to LoRA adapter. If provided, loads base model from model_path and applies this LoRA.")
    args = parser.parse_args()
    main(args)
