#!/usr/bin/env python
# build_qwen3_finegrained_moe.py

import argparse
import copy
from typing import List, Optional

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoConfig


class MoEFFN(nn.Module):
    """
    Fine-grained MoE wrapper around an existing FFN module.

    - experts: N copies of the original FFN
    - router: token-wise gating over experts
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

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        """
        x: (batch, seq, hidden)
        """
        bsz, seqlen, h = x.shape

        # router logits & softmax
        logits = self.router(x)  # (b, s, E)
        gate_scores = torch.softmax(logits, dim=-1)  # (b, s, E)

        # top-k masking (Calculates for all experts, but uses weights only for top-k)
        if self.top_k < self.num_experts:
            topk_scores, topk_indices = torch.topk(
                gate_scores, k=self.top_k, dim=-1
            )  # (b, s, k)

            mask = torch.zeros_like(gate_scores)
            mask.scatter_(-1, topk_indices, topk_scores)
            gate_scores = mask  # (b, s, E)

        # Pass through each expert + Weighted sum
        expert_outputs = []
        for i, expert in enumerate(self.experts):
            y_i = expert(x, *args, **kwargs)  # Assumes (b, s, h)
            gate_i = gate_scores[..., i].unsqueeze(-1)  # (b, s, 1)
            expert_outputs.append(y_i * gate_i)

        y = torch.stack(expert_outputs, dim=-1).sum(dim=-1)  # (b, s, h)
        return y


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
    - If explicit_indices is provided, use it (e.g., '4,5,6,7,8').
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
        setattr(block, ffn_attr, moe_ffn)
        print(
            f"[INFO] Replaced layer {idx} FFN ('{ffn_attr}') "
            f"with MoE(num_experts={num_experts}, top_k={top_k})"
        )

    # Move to device
    device_obj = torch.device(device)
    model.to(device_obj)

    return model


def main():
    parser = argparse.ArgumentParser(
        description="Build a fine-grained MoE version of Qwen3-0.6B (FFN-only MoE)."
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

    # MoE related settings (Expert count/routing adjustable)
    parser.add_argument(
        "--moe-num-experts",
        type=int,
        default=4,
        help="Number of FFN experts per selected layer (e.g., 2,3,4,5,6...).",
    )
    parser.add_argument(
        "--moe-top-k",
        type=int,
        default=2,
        help="Top-k experts per token (1 <= top_k <= moe-num-experts).",
    )
    parser.add_argument(
        "--moe-layer-indices",
        type=str,
        default=None,
        help="Comma-separated layer indices to convert to MoE, e.g. '8,9,10,11'. "
             "If set, overrides start/num/stride.",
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
        help="Stride between MoE layers (used if --moe-layer-indices is not set).",
    )

    # Arguments for future training (Not used currently)
    parser.add_argument("--data-files", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--accumulation-steps", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--max-train-steps", type=int, default=7_500_000)
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--initial-alpha", type=float, default=0.2)
    parser.add_argument("--max-alpha", type=float, default=0.3)
    parser.add_argument("--log-steps", type=int, default=2000)
    parser.add_argument("--save-steps", type=int, default=20000)
    parser.add_argument("--output-dir", type=str, default="./training_output")

    args = parser.parse_args()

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

    # Print model structure summary
    print("\n===== MODEL SUMMARY (TOP 3 LAYERS) =====")
    layers = find_transformer_layers(model)
    for i in range(min(3, len(layers))):
        print(f"\n--- Layer {i} ---")
        print(layers[i])

    print("\n===== MoE LAYERS CHECK =====")
    for i, blk in enumerate(layers):
        try:
            ffn_attr = find_ffn_attr_name(blk)
        except RuntimeError:
            continue
        ffn_mod = getattr(blk, ffn_attr)
        if isinstance(ffn_mod, MoEFFN):
            print(
                f"Layer {i}: FFN is MoEFFN(num_experts={ffn_mod.num_experts}, "
                f"top_k={ffn_mod.top_k})"
            )

    # Added here
    model.save_pretrained(args.output_dir)
    print(f"\n[INFO] Saved MoE model to: {args.output_dir}")
    print("Done.")


if __name__ == "__main__":
    main()