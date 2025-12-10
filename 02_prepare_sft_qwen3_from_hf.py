#!/usr/bin/env python3
# -*- coding: utf-8 -*-


"""
prepare_sft_qwen3_from_hf.py

- Input: Chat-style SFT dataset from Hugging Face Hub
        (e.g., eulerwa/sft_mix_662k, each record in {"json_record": {"messages": [...]}} or {"messages": [...]} format)
- Processing: Same preprocessing as build_sft_example in the existing train_sft_qwen_local.py
- Output: Save preprocessed examples as JSONL (one example per line)
"""

import os
import sys
import json
import logging
import argparse
from typing import List, Dict, Any

from datasets import load_dataset
from transformers import AutoTokenizer
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    stream=sys.stdout,
)


# ========== SFT Preprocessing Logic ==========

def serialize_messages_with_chat_template(
    tokenizer,
    messages: List[Dict[str, Any]],
    add_generation_prompt: bool = False,
) -> str:
    """
    Use tokenizer.chat_template if available, otherwise use fallback format.
    """
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    else:
        parts = []
        for m in messages:
            role = m.get("role")
            content = m.get("content", "")
            if not content:
                continue
            if role == "system":
                parts.append(f"<|system|>\n{content}\n")
            elif role == "user":
                parts.append(f"<|user|>\n{content}\n")
            elif role == "assistant":
                parts.append(f"<|assistant|>\n{content}\n")
            else:
                parts.append(f"<|user|>\n{content}\n")
        if add_generation_prompt:
            parts.append("<|assistant|>\n")
        return "".join(parts).strip()


def build_sft_example(
    rec: Dict[str, Any],
    tokenizer,
    max_length: int,
) -> Dict[str, Any] | None:
    """
    Convert raw record to:
    - input_ids
    - attention_mask
    - loss_mask
    (and raw_messages/prompt_str/answer_str for debugging).
    """
    obj = rec.get("json_record") or rec
    messages = obj.get("messages") or []
    if not messages:
        return None

    # Find the last assistant message
    last_ass_idx = None
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "assistant":
            last_ass_idx = i
            break
    if last_ass_idx is None:
        return None

    prompt_messages = messages[:last_ass_idx]
    target_message = messages[last_ass_idx]

    # 1) Prompt string (Start with an empty assistant content to fix the starting position)
    prompt_with_empty_assistant = prompt_messages + [{"role": "assistant", "content": ""}]
    prompt_str = serialize_messages_with_chat_template(
        tokenizer,
        prompt_with_empty_assistant,
        add_generation_prompt=False,
    )

    prompt_tokens = tokenizer(
        prompt_str,
        truncation=False,
        padding=False,
        return_tensors=None,
    )
    prompt_ids = prompt_tokens["input_ids"]

    # 2) Answer string
    answer_str = target_message.get("content", "")
    if not answer_str:
        return None
    answer_tokens = tokenizer(
        answer_str,
        truncation=False,
        padding=False,
        return_tensors=None,
    )
    answer_ids = answer_tokens["input_ids"]

    # 3) Length adjustment logic
    if len(answer_ids) > max_length:
        answer_ids = answer_ids[:max_length]

    max_prompt_len = max_length - len(answer_ids)
    if max_prompt_len <= 0:
        # Case where answer alone fills max_length
        input_ids = answer_ids[:max_length]
        attention_mask = [1] * len(input_ids)
        loss_mask = [1] * len(input_ids)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "loss_mask": loss_mask,
            "raw_messages": messages,
            "prompt_str": prompt_str,
            "answer_str": answer_str,
        }

    if len(prompt_ids) > max_prompt_len:
        prompt_ids = prompt_ids[-max_prompt_len:]

    # 4) Concat
    input_ids = prompt_ids + answer_ids
    attention_mask = [1] * len(input_ids)
    loss_mask = [0] * len(prompt_ids) + [1] * len(answer_ids)

    if len(input_ids) > max_length:
        input_ids = input_ids[:max_length]
        attention_mask = attention_mask[:max_length]
        loss_mask = loss_mask[:max_length]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "loss_mask": loss_mask,
        "raw_messages": messages,     # for debug
        "prompt_str": prompt_str,     # for debug
        "answer_str": answer_str,     # for debug
    }


# ========== Main: HF Hub -> Preprocessing -> Save JSONL ==========

def main():
    parser = argparse.ArgumentParser(
        description="Preprocess SFT dataset from Hugging Face Hub for Qwen3-0.6B and save as pre-tokenized JSONL."
    )
    parser.add_argument(
        "--student-model-name",
        type=str,
        default="Qwen/Qwen3-0.6B",
        help="Model name (HF ID) to load tokenizer.",
    )
    parser.add_argument(
        "--hf-dataset",
        type=str,
        default="eulerwa/sft_mix_662k",
        help="Dataset name on Hugging Face Hub (e.g., eulerwa/sft_mix_662k).",
    )
    parser.add_argument(
        "--hf-split",
        type=str,
        default="train",
        help="Split name to load (default: train).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Maximum sequence length during preprocessing.",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        required=True,
        help="Path to save preprocessed jsonl (e.g., ./sft_mix_662k.proc.max512.jsonl).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of processes for preprocessing (datasets.map num_proc).",
    )

    args = parser.parse_args()

    # 1) Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.student_model_name,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        logging.info("Tokenizer pad_token set to eos_token.")

    # 2) Load dataset from HF Hub
    logging.info(f"Loading dataset from Hub: {args.hf_dataset} (split={args.hf_split})")
    raw_dataset = load_dataset(
        args.hf_dataset,
        split=args.hf_split,
        streaming=False,
    )
    total = len(raw_dataset)
    logging.info(f"Original sample count: {total:,}")

    os.makedirs(os.path.dirname(os.path.abspath(args.save_path)), exist_ok=True)

    # 3) Preprocessing function
    def _map_fn(example):
        ex = build_sft_example(example, tokenizer, args.max_length)
        return ex if ex is not None else {}

    logging.info(f"Starting parallel preprocessing with num_proc={args.num_workers}...")
    processed = raw_dataset.map(
        _map_fn,
        num_proc=args.num_workers if args.num_workers > 0 else None,
        desc="Preprocessing SFT examples (map)",
    )

    # Remove items without input_ids
    def _filter_fn(example):
        return bool(example.get("input_ids"))

    processed = processed.filter(
        _filter_fn,
        num_proc=args.num_workers if args.num_workers > 0 else None,
    )

    kept = len(processed)
    logging.info(f"Valid samples after preprocessing: {kept:,}")

    # 4) Save as JSONL
    logging.info(f"Starting to save JSONL: {args.save_path}")
    with open(args.save_path, "w", encoding="utf-8") as f_out:
        for ex in tqdm(processed, desc="Writing JSONL"):
            json_line = json.dumps(ex, ensure_ascii=False)
            f_out.write(json_line + "\n")

    logging.info(f"Save complete: {args.save_path}")


if __name__ == "__main__":
    main()