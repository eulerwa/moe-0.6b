#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
06_eval_qwen3_moe_vs_dense.py

- Load the Qwen3-0.6B MoE checkpoint trained in v2_step1.
- Reconstruct the MoEFFN structure and perform simple generation/Perplexity tests.
"""

import os
import sys
import math
import argparse
import logging
from typing import List, Dict, Any, Optional
import copy

import torch
import torch.nn as nn
from safetensors.torch import load_file as safe_load

from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    stream=sys.stdout,
)


# ========== MoE FFN (Same structure as training) ==========

class MoEFFN(nn.Module):
    """
    Fine-grained MoE wrapper around an existing FFN module.

    - experts: N copies of the original FFN
    - router: token-wise gating over experts
    - Routing statistics + load-balancing aux loss (aux is not strictly needed during inference)
    """

    def __init__(
        self,
        base_ffn: nn.Module,
        hidden_size: int,
        num_experts: int = 4,
        top_k: int = 2,
    ):
        super().__init__()
        assert 1 <= top_k <= num_experts, \
            f"top_k({top_k}) must be in [1, num_experts({num_experts})]"
        self.num_experts = num_experts
        self.top_k = top_k

        # Replicate FFN
        self.experts = nn.ModuleList(
            [copy.deepcopy(base_ffn) for _ in range(num_experts)]
        )
        # Simple linear router: h -> logits over experts
        self.router = nn.Linear(hidden_size, num_experts, bias=False)

        # Buffers for routing statistics (for state_dict compatibility)
        self.register_buffer(
            "router_token_count",
            torch.zeros(num_experts, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "router_prob_sum",
            torch.zeros(num_experts, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "router_token_total",
            torch.tensor(0.0, dtype=torch.float32),
            persistent=False,
        )
        self.last_entropy: Optional[torch.Tensor] = None
        self.last_aux_loss: Optional[torch.Tensor] = None

        self.layer_index: Optional[int] = None

    def reset_router_stats(self):
        self.router_token_count.zero_()
        self.router_prob_sum.zero_()
        self.router_token_total.zero_()

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        """
        x: (batch, seq, hidden)
        """
        bsz, seqlen, h = x.shape

        logits = self.router(x)  # (b, s, E)
        gate_scores = torch.softmax(logits, dim=-1)  # (b, s, E)

        # top-k masking
        if self.top_k < self.num_experts:
            topk_scores, topk_indices = torch.topk(
                gate_scores, k=self.top_k, dim=-1
            )
            mask = torch.zeros_like(gate_scores)
            mask.scatter_(-1, topk_indices, topk_scores)
            gate_scores = mask

        # Calculate stats/aux (optional for inference, but kept for state_dict consistency)
        with torch.no_grad():
            nonzero_mask = (gate_scores > 0).float()
            token_per_expert = nonzero_mask.sum(dim=(0, 1))
            prob_per_expert = gate_scores.sum(dim=(0, 1))
            num_tokens = float(bsz * seqlen)

            self.router_token_count += token_per_expert
            self.router_prob_sum += prob_per_expert
            self.router_token_total += num_tokens

            eps = 1e-9
            ent = -(gate_scores * (gate_scores + eps).log()).sum(dim=-1).mean()
            self.last_entropy = ent.detach()

        num_tokens_t = gate_scores.new_tensor(float(bsz * seqlen))
        density = (gate_scores > 0).float().sum(dim=(0, 1)) / num_tokens_t
        importance = gate_scores.sum(dim=(0, 1)) / num_tokens_t
        aux_loss = self.num_experts * (density * importance).sum()
        self.last_aux_loss = aux_loss

        # Pass through each expert + Weighted sum
        expert_outputs = []
        for i, expert in enumerate(self.experts):
            y_i = expert(x, *args, **kwargs)
            gate_i = gate_scores[..., i].unsqueeze(-1)
            expert_outputs.append(y_i * gate_i)

        y = torch.stack(expert_outputs, dim=-1).sum(dim=-1)
        return y


# ========== Qwen3 Transformer Utils (Find layers/Replace FFN) ==========

def find_transformer_layers(model: nn.Module):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "layers"):
        return model.transformer.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise RuntimeError("Could not find transformer block list.")


def find_ffn_attr_name(block: nn.Module) -> str:
    candidate_names = ["mlp", "ffn", "feed_forward", "feedforward"]
    for name in candidate_names:
        if hasattr(block, name):
            return name
    raise RuntimeError(f"Could not find FFN module. Candidates: {candidate_names}")


def parse_layer_indices(
    num_layers: int,
    explicit_indices: Optional[str],
    start_layer: int,
    num_moe_layers: int,
    stride: int,
) -> List[int]:
    if explicit_indices is not None:
        indices = [int(x.strip()) for x in explicit_indices.split(",") if x.strip()]
    else:
        indices = list(
            range(start_layer, start_layer + num_moe_layers * stride, stride)
        )
    indices = [i for i in indices if 0 <= i < num_layers]
    if not indices:
        raise ValueError("No MoE layer indices selected.")
    return sorted(set(indices))


def convert_qwen3_to_moe_inplace(
    model: nn.Module,
    hidden_size: int,
    num_experts: int,
    top_k: int,
    moe_layer_indices: Optional[str],
    moe_start_layer: int,
    moe_num_layers: int,
    moe_layer_stride: int,
):
    layers = find_transformer_layers(model)
    num_layers = len(layers)

    target_indices = parse_layer_indices(
        num_layers=num_layers,
        explicit_indices=moe_layer_indices,
        start_layer=moe_start_layer,
        num_moe_layers=moe_num_layers,
        stride=moe_layer_stride,
    )

    logging.info(
        f"[MoE] num_layers={num_layers}, hidden_size={hidden_size}, "
        f"targets={target_indices}, num_experts={num_experts}, top_k={top_k}"
    )

    for idx in target_indices:
        block = layers[idx]
        ffn_attr = find_ffn_attr_name(block)
        base_ffn = getattr(block, ffn_attr)
        moe_ffn = MoEFFN(
            base_ffn=base_ffn,
            hidden_size=hidden_size,
            num_experts=num_experts,
            top_k=top_k,
        )
        moe_ffn.layer_index = idx
        setattr(block, ffn_attr, moe_ffn)
        logging.info(
            f"[MoE] Replaced layer {idx} FFN('{ffn_attr}') "
            f"with MoEFFN(num_experts={num_experts}, top_k={top_k})"
        )


# ========== Load MoE Model ==========
def load_moe_model_and_tokenizer(
    ckpt_dir: str,
    device: str = "cuda:0",
    moe_num_experts: int = 4,
    moe_top_k: int = 2,
    moe_layer_indices: Optional[str] = None,
    moe_start_layer: int = 8,
    moe_num_layers: int = 8,
    moe_layer_stride: int = 1,
):
    device_obj = torch.device(device if torch.cuda.is_available() else "cpu")

    # 1) Load config/tokenizer
    config = AutoConfig.from_pretrained(ckpt_dir, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, trust_remote_code=True)

    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
        logging.info("Tokenizer pad_token set to eos_token.")

    # 2) Create base Qwen3 model (not yet moved to device/dtype)
    base_model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)

    # 3) Replace base FFN -> MoEFFN (same settings as training)
    convert_qwen3_to_moe_inplace(
        model=base_model,
        hidden_size=config.hidden_size,
        num_experts=moe_num_experts,
        top_k=moe_top_k,
        moe_layer_indices=moe_layer_indices,
        moe_start_layer=moe_start_layer,
        moe_num_layers=moe_num_layers,
        moe_layer_stride=moe_layer_stride,
    )

    # 4) Load safetensors state_dict
    model_path = os.path.join(ckpt_dir, "model.safetensors")
    logging.info(f"Loading weights from {model_path}")
    state_dict = safe_load(model_path)

    missing, unexpected = base_model.load_state_dict(state_dict, strict=False)
    if missing:
        logging.warning(f"Missing keys ({len(missing)}): {list(missing)[:10]} ...")
    if unexpected:
        logging.warning(f"Unexpected keys ({len(unexpected)}): {list(unexpected)[:10]} ...")
    else:
        logging.info("All keys loaded without unexpected keys.")

    # 5) Align entire model to device + dtype (use BF16)
    target_dtype = torch.bfloat16 if device_obj.type == "cuda" else torch.float32
    base_model.to(device_obj, dtype=target_dtype)

    base_model.eval()
    return base_model, tokenizer, device_obj

# ========== Simple Generation/Perplexity Test ==========

@torch.no_grad()
def generate_text(model, tokenizer, device, prompt: str,
                  max_new_tokens: int = 128,
                  temperature: float = 0.7,
                  top_p: float = 0.9,
                  num_return_sequences: int = 1):
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024,
    ).to(device)

    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        num_return_sequences=num_return_sequences,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    texts = tokenizer.batch_decode(
        output_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    )
    return texts


@torch.no_grad()
def compute_perplexity(model, tokenizer, device, text: str, max_length: int = 1024):
    """
    Simple PPL calculation: Tokenize a sentence, calculate loss, and use exp(loss) as PPL.
    """
    enc = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=input_ids,
    )
    loss = outputs.loss
    ppl = math.exp(loss.item())
    return loss.item(), ppl
@torch.no_grad()
def compare_with_base_model(device: torch.device, tokenizer, moe_model, base_model):
    """
    Compare PPL of the already loaded dense base model and MoE model on the same text.
    """
    eval_texts = [
        "Mixture-of-Experts (MoE) models split the hidden dimension into multiple experts and use a router to select which experts process each token.",
        "Large language models are typically trained with dense feed-forward networks, but MoE variants can trade off quality and compute by activating only a subset of experts per token.",
    ]

    for i, text in enumerate(eval_texts, start=1):
        moe_loss, moe_ppl = compute_perplexity(moe_model, tokenizer, device, text)
        base_loss, base_ppl = compute_perplexity(base_model, tokenizer, device, text)
        logging.info(
            f"[PPL-Compare {i}]"
            f" base_loss={base_loss:.4f}, base_ppl={base_ppl:.2f} |"
            f" moe_loss={moe_loss:.4f}, moe_ppl={moe_ppl:.2f}"
        )

def main():
    parser = argparse.ArgumentParser(
        description="Qwen3-0.6B MoE (v2_step1) test script"
    )
    parser.add_argument(
        "--ckpt-dir",
        type=str,
        required=True,
        help="Trained MoE checkpoint directory (e.g., ./training_output_qwen3_0.6B_moe_v2_step1/checkpoint-final-30000)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
    )

    # MoE Settings (Must match training settings for state_dict consistency)
    parser.add_argument(
        "--moe-num-experts",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--moe-top-k",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--moe-layer-indices",
        type=str,
        default=None,
        help="e.g., '8,9,10,11,12,13,14,15' (if not set, use start/num_layers/stride)",
    )
    parser.add_argument(
        "--moe-start-layer",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--moe-num-layers",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--moe-layer-stride",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Interactive mode (input prompt from stdin).",
    )

    args = parser.parse_args()

    # 1) Load MoE model/tokenizer
    model, tokenizer, device = load_moe_model_and_tokenizer(
        ckpt_dir=args.ckpt_dir,
        device=args.device,
        moe_num_experts=args.moe_num_experts,
        moe_top_k=args.moe_top_k,
        moe_layer_indices=args.moe_layer_indices,
        moe_start_layer=args.moe_start_layer,
        moe_num_layers=args.moe_num_layers,
        moe_layer_stride=args.moe_layer_stride,
    )

    # 2) Load dense 0.6B base model (use same tokenizer)
    base_name = "Qwen/Qwen3-0.6B-Base"
    logging.info(f"Loading base model {base_name} for generation/PPL comparison...")
    from transformers import AutoModelForCausalLM

    base_model = AutoModelForCausalLM.from_pretrained(
        base_name,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        trust_remote_code=True,
    ).to(device)
    base_model.eval()

    # 3) Test prompts (Side-by-side comparison of MoE vs dense)
    test_prompts = [
        "You are a helpful AI assistant. Answer the user's question in detail.\n\nUser: What are the pros and cons of tuning language models with the MoE structure these days?\nAI:",
        "You are a helpful AI assistant. Explain in detail:\n\nUser: What is the intuition behind mixture-of-experts in transformer language models?\nAssistant:",
        "You are an AI good at coding. Explain the bug in the python code below and show the corrected code.\n\nCode:\n\nfor i in range(10):\n    print(i)\n    if i = 5:\n        break\n\nAI:",
        "You are a math tutor. Explain step by step and then give the final answer.\n\nUser: A mixture-of-experts layer has 4 experts and uses top-2 routing. For a given token, how many experts are active, and what does that mean for compute?\nAssistant:",
    ]

    logging.info("=== Basic Test Generation (MoE vs Dense) ===")
    for i, prompt in enumerate(test_prompts, start=1):
        logging.info(f"[Test {i}] Prompt:\n{prompt}")

        moe_outputs = generate_text(
            model,
            tokenizer,
            device,
            prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            num_return_sequences=1,
        )
        dense_outputs = generate_text(
            base_model,
            tokenizer,
            device,
            prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            num_return_sequences=1,
        )

        for j, (moe_txt, dense_txt) in enumerate(zip(moe_outputs, dense_outputs), start=1):
            print("=" * 80)
            print(f"[MoE Test {i} - Sample {j}]")
            print(moe_txt)
            print("=" * 80)
            print(f"[Dense Test {i} - Sample {j}]")
            print(dense_txt)
            print("=" * 80)

    # 4) PPL for single eval_text (MoE only)
    eval_text = (
        "Mixture-of-Experts (MoE) models split the hidden dimension into multiple experts "
        "and use a router to select which experts process each token."
    )
    loss, ppl = compute_perplexity(model, tokenizer, device, eval_text)
    logging.info(f"[PPL] eval_text loss={loss:.4f}, ppl={ppl:.2f}")

    # 5) Compare base vs MoE PPL
    compare_with_base_model(
        device=device,
        tokenizer=tokenizer,
        moe_model=model,
        base_model=base_model,
    )

    # 6) Interactive mode
    if args.interactive:
        logging.info("=== Entering interactive mode (type exit to quit) ===")
        while True:
            try:
                user_in = input("\n[User] ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_in or user_in.lower() in {"exit", "quit"}:
                break
            prompt = f"User: {user_in}\nAI:"
            outputs = generate_text(
                model,
                tokenizer,
                device,
                prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=0.7,
                top_p=0.9,
                num_return_sequences=1,
            )
            print("\n[MoE Model]")
            print(outputs[0])

            dense_out = generate_text(
                base_model,
                tokenizer,
                device,
                prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=0.7,
                top_p=0.9,
                num_return_sequences=1,
            )[0]
            print("\n[Dense Base Model]")
            print(dense_out)


if __name__ == "__main__":
    main()