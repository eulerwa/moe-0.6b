#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
train_qwen3_moe_step0_sanity.py

- Convert Qwen3-0.6B to fine-grained FFN-MoE
- Load preprocessed SFT JSONL (input_ids, attention_mask, loss_mask ...)
- Response-only SFT training (masking based on loss_mask with labels=-100)
- moe_step0: Includes MoE routing statistics log + load-balancing auxiliary loss
- Save the trained MoE model to output-dir
"""

import os
import sys
import json
import math
import argparse
import logging
from typing import List, Dict, Any, Optional
import copy
import time

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    get_scheduler,
)


# ========== Logging ==========

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    stream=sys.stdout,
)


# ========== MoE FFN (v2-step0: Routing stats + aux loss) ==========

class MoEFFN(nn.Module):
    """
    Fine-grained MoE wrapper around an existing FFN module.

    - experts: N copies of the original FFN
    - router: token-wise gating over experts
    - v2-step0: Includes routing statistics + load-balancing aux loss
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

        # v2-step0: Buffers for routing statistics / aux loss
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
        self.last_aux_loss: Optional[torch.Tensor] = None  # load-balancing loss (batch level)

        # For logging which layer this is (filled in build function)
        self.layer_index: Optional[int] = None

    def reset_router_stats(self):
        """Reset statistics after logging."""
        self.router_token_count.zero_()
        self.router_prob_sum.zero_()
        self.router_token_total.zero_()

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        """
        x: (batch, seq, hidden)
        """
        bsz, seqlen, h = x.shape

        # router logits & softmax
        logits = self.router(x)  # (b, s, E)
        gate_scores = torch.softmax(logits, dim=-1)  # (b, s, E)

        # top-k masking (Calculation for all experts, but use weights only for top-k)
        if self.top_k < self.num_experts:
            topk_scores, topk_indices = torch.topk(
                gate_scores, k=self.top_k, dim=-1
            )  # (b, s, k)

            mask = torch.zeros_like(gate_scores)
            mask.scatter_(-1, topk_indices, topk_scores)
            gate_scores = mask  # (b, s, E)

        # v2-step0: Calculate routing stats/aux loss
        #  - density f_i: fraction of tokens where expert is selected
        #  - importance p_i: average of gate prob
        #  - aux_loss ∝ E * sum_i f_i * p_i  (GShard-style)
        with torch.no_grad():
            nonzero_mask = (gate_scores > 0).float()          # (b, s, E)
            token_per_expert = nonzero_mask.sum(dim=(0, 1))   # (E,)
            prob_per_expert = gate_scores.sum(dim=(0, 1))     # (E,)
            num_tokens = float(bsz * seqlen)

            self.router_token_count += token_per_expert
            self.router_prob_sum += prob_per_expert
            self.router_token_total += num_tokens

            # Entropy (per-token average)
            eps = 1e-9
            ent = -(gate_scores * (gate_scores + eps).log()).sum(dim=-1).mean()
            self.last_entropy = ent.detach()

        # density / importance (Calculate aux loss within graph)
        num_tokens_t = gate_scores.new_tensor(float(bsz * seqlen))
        density = (gate_scores > 0).float().sum(dim=(0, 1)) / num_tokens_t  # f_i
        importance = gate_scores.sum(dim=(0, 1)) / num_tokens_t             # p_i
        aux_loss = self.num_experts * (density * importance).sum()          # scalar
        self.last_aux_loss = aux_loss  # Used by aggregation in train()

        # Pass through each expert + Weighted sum
        expert_outputs = []
        for i, expert in enumerate(self.experts):
            y_i = expert(x, *args, **kwargs)  # Assumes (b, s, h)
            gate_i = gate_scores[..., i].unsqueeze(-1)  # (b, s, 1)
            expert_outputs.append(y_i * gate_i)

        y = torch.stack(expert_outputs, dim=-1).sum(dim=-1)  # (b, s, h)
        return y


# ========== Transformer Utils ==========

def find_transformer_layers(model: nn.Module):
    """
    Finds and returns the list of transformer blocks from a Qwen3 HF model.
    """
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "layers"):
        return model.transformer.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise RuntimeError("Could not find transformer block list. Please check the model structure.")


def find_ffn_attr_name(block: nn.Module) -> str:
    """
    Infers the FFN module name within a transformer block (Qwen style).
    """
    candidate_names = ["mlp", "ffn", "feed_forward", "feedforward"]
    for name in candidate_names:
        if hasattr(block, name):
            return name
    raise RuntimeError(
        f"Could not find FFN module. Candidate names: {candidate_names}"
    )


def parse_layer_indices(
    num_layers: int,
    explicit_indices: Optional[str],
    start_layer: int,
    num_moe_layers: int,
    stride: int,
) -> List[int]:
    """
    - If explicit_indices is provided, use it (e.g., '4,5,6,7,8')
    - Otherwise, select num_moe_layers starting from start_layer with stride intervals.
    """
    if explicit_indices is not None:
        indices = [int(x.strip()) for x in explicit_indices.split(",") if x.strip()]
    else:
        indices = list(
            range(start_layer, start_layer + num_moe_layers * stride, stride)
        )
    indices = [i for i in indices if 0 <= i < num_layers]
    if not indices:
        raise ValueError("No MoE layer indices selected. Please check the arguments.")
    return sorted(set(indices))


def build_qwen3_finegrained_moe(
    model_name: str,
    device: str,
    num_experts: int,
    top_k: int,
    moe_layer_indices: Optional[str],
    moe_start_layer: int,
    moe_num_layers: int,
    moe_layer_stride: int,
):
    # Load config/model
    config = AutoConfig.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )

    # Get transformer blocks
    layers = find_transformer_layers(model)
    num_layers = len(layers)

    # Calculate layer indices to convert to MoE
    target_indices = parse_layer_indices(
        num_layers=num_layers,
        explicit_indices=moe_layer_indices,
        start_layer=moe_start_layer,
        num_moe_layers=moe_num_layers,
        stride=moe_layer_stride,
    )

    print(f"[INFO] Qwen3 model: {model_name}")
    print(f"[INFO] num_layers = {num_layers}, hidden_size = {config.hidden_size}")
    print(f"[INFO] MoE num_experts = {num_experts}, top_k = {top_k}")
    print(f"[INFO] MoE target layers = {target_indices}")

    # Replace FFN of each target layer with MoE
    for idx in target_indices:
        block = layers[idx]
        ffn_attr = find_ffn_attr_name(block)
        base_ffn = getattr(block, ffn_attr)
        moe_ffn = MoEFFN(
            base_ffn=base_ffn,
            hidden_size=config.hidden_size,
            num_experts=num_experts,
            top_k=top_k,
        )
        moe_ffn.layer_index = idx  # For routing logs
        setattr(block, ffn_attr, moe_ffn)
        print(
            f"[INFO] Replaced layer {idx} FFN ('{ffn_attr}') "
            f"with MoE(num_experts={num_experts}, top_k={top_k})"
        )

    # Move to device
    device_obj = torch.device(device)
    model.to(device_obj)

    return model


# ========== Preprocessed SFT JSONL Dataset ==========

class ProcessedSFTDataset(Dataset):
    """
    pre-tokenized SFT JSONL:
    {
      "input_ids": [...],
      "attention_mask": [...],
      "loss_mask": [...],
      "raw_messages": [...],
      "prompt_str": "...",
      "answer_str": "..."
    }
    """

    def __init__(self, jsonl_path: str):
        self.samples: List[Dict[str, Any]] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if (
                    "input_ids" not in obj
                    or "attention_mask" not in obj
                    or "loss_mask" not in obj
                ):
                    continue
                self.samples.append(obj)
        logging.info(f"Loaded processed SFT dataset: {len(self.samples):,} samples from {jsonl_path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]


def make_collate_fn():
    """
    Takes pre-tokenized input_ids/attention_mask/loss_mask and performs:
    - padding
    - labels = input_ids with loss_mask==0 or pad -> -100
    Returns a collate_fn
    """

    def collate_fn(examples: List[Dict[str, Any]]):
        # Filter zero length
        valid_examples = [
            e for e in examples
            if e.get("input_ids") and e.get("attention_mask") and e.get("loss_mask")
        ]
        if not valid_examples:
            return {}

        # Pad to match length
        max_len = max(len(e["input_ids"]) for e in valid_examples)
        input_ids_list = []
        attention_mask_list = []
        loss_mask_list = []

        for e in valid_examples:
            inp = e["input_ids"]
            att = e["attention_mask"]
            lm = e["loss_mask"]

            # Truncate if longer than max_len (though usually handled by preprocessing)
            inp = inp[:max_len]
            att = att[:max_len]
            lm = lm[:max_len]

            # pad
            pad_len = max_len - len(inp)
            inp = inp + [0] * pad_len
            att = att + [0] * pad_len
            lm = lm + [0] * pad_len

            input_ids_list.append(inp)
            attention_mask_list.append(att)
            loss_mask_list.append(lm)

        input_ids = torch.tensor(input_ids_list, dtype=torch.long)
        attention_mask = torch.tensor(attention_mask_list, dtype=torch.long)
        loss_mask = torch.tensor(loss_mask_list, dtype=torch.long)

        # labels: positions where pad or loss_mask==0 become -100
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        labels[loss_mask == 0] = -100

        batch = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "loss_mask": loss_mask,
        }
        return batch

    return collate_fn


# ========== MoE Routing Stats Logging ==========

def log_moe_routing_stats(model: nn.Module):
    """
    Logs routing statistics for all MoEFFN layers in the model and resets the stats.
    """
    for name, module in model.named_modules():
        if not isinstance(module, MoEFFN):
            continue

        total_tokens = float(module.router_token_total.item())
        if total_tokens <= 0:
            continue

        token_frac = (module.router_token_count / total_tokens).cpu().tolist()
        prob_frac = (module.router_prob_sum / total_tokens).cpu().tolist()
        entropy = module.last_entropy.item() if module.last_entropy is not None else float("nan")

        layer_idx = getattr(module, "layer_index", None)
        layer_str = f"{layer_idx}" if layer_idx is not None else name

        token_frac_str = "[" + ", ".join(f"{x:.3f}" for x in token_frac) + "]"
        prob_frac_str = "[" + ", ".join(f"{x:.3f}" for x in prob_frac) + "]"

        logging.info(
            f"[MoE] layer={layer_str} | "
            f"token_frac={token_frac_str} | "
            f"gate_prob={prob_frac_str} | "
            f"entropy={entropy:.3f}"
        )

        # Reset for next interval measurement
        module.reset_router_stats()


# ========== Training Loop ==========

def format_time(seconds: float) -> str:
    if seconds < 0:
        return "N/A"
    days, rem = divmod(seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    parts = []
    if days > 0:
        parts.append(f"{int(days)}d")
    if hours > 0:
        parts.append(f"{int(hours)}h")
    if minutes > 0:
        parts.append(f"{int(minutes)}m")
    if secs > 0 or not parts:
        parts.append(f"{int(secs)}s")
    return " ".join(parts)


def train(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    # 1) Create MoE Model
    model = build_qwen3_finegrained_moe(
        model_name=args.model_name,
        device=args.device,
        num_experts=args.moe_num_experts,
        top_k=args.moe_top_k,
        moe_layer_indices=args.moe_layer_indices,
        moe_start_layer=args.moe_start_layer,
        moe_num_layers=args.moe_num_layers,
        moe_layer_stride=args.moe_layer_stride,
    )
    model.gradient_checkpointing_enable()

    # 2) Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        logging.info("Tokenizer pad_token set to eos_token.")

    # 3) Load Preprocessed Data
    dataset = ProcessedSFTDataset(args.processed_data_path)

    collate_fn = make_collate_fn()
    train_dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )

    # 4) Optimizer / Scheduler
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    total_micro_steps = args.max_train_steps
    accumulation_steps = args.accumulation_steps
    total_updates = max(1, total_micro_steps // accumulation_steps)

    warmup_updates = (
        max(1, args.warmup_steps // accumulation_steps)
        if args.warmup_steps > 0
        else max(1, int(0.03 * total_updates))
    )

    logging.info(
        f"Total micro-steps: {total_micro_steps:,}, "
        f"Accumulation: {accumulation_steps}, "
        f"Optimizer updates: {total_updates:,}, "
        f"Warmup updates: {warmup_updates}"
    )

    lr_scheduler = get_scheduler(
        "cosine",
        optimizer=optimizer,
        num_warmup_steps=warmup_updates,
        num_training_steps=total_updates,
    )

    # 5) Training Loop
    model.train()
    global_step = 0
    update_step = 0
    total_loss_acc = 0.0

    moe_aux_weight = args.moe_aux_loss_weight

    os.makedirs(args.output_dir, exist_ok=True)

    dataloader_iter = iter(train_dataloader)
    loop_start_time = time.time()  # Start time for ETA calculation

    while global_step < args.max_train_steps:
        try:
            batch = next(dataloader_iter)
        except StopIteration:
            dataloader_iter = iter(train_dataloader)
            batch = next(dataloader_iter)

        if not batch or "input_ids" not in batch:
            logging.warning(f"Step {global_step+1}: Empty batch, skipping.")
            continue

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            main_loss = outputs.loss

            # v2-step0: Sum MoE aux loss
            aux_loss_total = None
            for m in model.modules():
                if isinstance(m, MoEFFN) and m.last_aux_loss is not None:
                    aux_loss_total = m.last_aux_loss if aux_loss_total is None else aux_loss_total + m.last_aux_loss

            if aux_loss_total is None or moe_aux_weight == 0.0:
                loss = main_loss
            else:
                loss = main_loss + moe_aux_weight * aux_loss_total

            (loss / accumulation_steps).backward()

        total_loss_acc += main_loss.item()  # Logging main loss might be more intuitive
        global_step += 1

        if global_step % accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in trainable_params if p.grad is not None], 1.0
            )
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()
            update_step += 1

        if global_step % args.log_steps == 0:
            avg_loss = total_loss_acc / args.log_steps
            elapsed = time.time() - loop_start_time
            steps_done = global_step
            if steps_done > 0:
                remaining_steps = args.max_train_steps - global_step
                eta_seconds = elapsed / steps_done * remaining_steps
            else:
                eta_seconds = -1
            eta_str = format_time(eta_seconds)

            logging.info(
                f"Step {global_step}/{args.max_train_steps} | "
                f"Loss: {avg_loss:.4f} | "
                f"LR: {optimizer.param_groups[0]['lr']:.2e} | "
                f"ETA: {eta_str}"
            )
            total_loss_acc = 0.0

            # v2-step0: Log MoE routing stats
            log_moe_routing_stats(model)

        if global_step % args.save_steps == 0:
            ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{global_step}")
            os.makedirs(ckpt_dir, exist_ok=True)
            model.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)
            torch.save(
                {
                    "step": global_step,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": lr_scheduler.state_dict(),
                },
                os.path.join(ckpt_dir, "training_state.pt"),
            )
            logging.info(f"Checkpoint saved at step {global_step} -> {ckpt_dir}")

    # Final Save
    final_dir = os.path.join(args.output_dir, f"checkpoint-final-{global_step}")
    os.makedirs(final_dir, exist_ok=True)
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    logging.info(f"Training done. Final checkpoint saved to {final_dir}")


# ========== main ==========

def main():
    parser = argparse.ArgumentParser(
        description="Fine-grained MoE Qwen3-0.6B SFT Training from preprocessed JSONL (v2-step0)."
    )

    # Model/Device
    parser.add_argument(
        "--model-name",
        type=str,
        default="Qwen/Qwen3-0.6B-Base",
        help="HF model ID for Qwen3 0.6B (Base or SFT).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Device string like 'cuda:0', 'cuda:1', or 'cpu'.",
    )

    # MoE Settings
    parser.add_argument(
        "--moe-num-experts",
        type=int,
        default=4,
        help="Number of FFN experts per selected layer.",
    )
    parser.add_argument(
        "--moe-top-k",
        type=int,
        default=2,
        help="Top-k experts per token.",
    )
    parser.add_argument(
        "--moe-layer-indices",
        type=str,
        default=None,
        help="Comma-separated layer indices for MoE (e.g. '8,9,10,11').",
    )
    parser.add_argument(
        "--moe-start-layer",
        type=int,
        default=8,
        help="First layer index to convert to MoE (0-based).",
    )
    parser.add_argument(
        "--moe-num-layers",
        type=int,
        default=8,
        help="Number of layers to convert to MoE (used if --moe-layer-indices is not set).",
    )
    parser.add_argument(
        "--moe-layer-stride",
        type=int,
        default=1,
        help="Stride between MoE layers.",
    )
    parser.add_argument(
        "--moe-aux-loss-weight",
        type=float,
        default=1e-2,
        help="Weight for MoE load-balancing auxiliary loss.",
    )

    # Data (Preprocessed JSONL)
    parser.add_argument(
        "--processed-data-path",
        type=str,
        required=True,
        help="Preprocessed SFT JSONL (e.g. sft_mix_662k.proc.max1024.jsonl).",
    )

    # Training Hyperparameters
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--accumulation-steps",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-5,
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.01,
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=200,
    )
    parser.add_argument(
        "--max-train-steps",
        type=int,
        default=20_000,
    )
    parser.add_argument(
        "--log-steps",
        type=int,
        default=200,
    )
    parser.add_argument(
        "--save-steps",
        type=int,
        default=5_000,
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./training_output_qwen3_moe_sft_v2_step0",
    )

    args = parser.parse_args()
    effective_batch = args.batch_size * args.accumulation_steps
    logging.info(
        f"Effective batch size: {args.batch_size} * {args.accumulation_steps} = {effective_batch}"
    )

    train(args)


if __name__ == "__main__":
    main()