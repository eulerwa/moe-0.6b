# MoE is Not a Star War: From 0.6B to Practical Experts

This repository contains the full training pipeline used in the blog post **“MoE is Not a Star War”**.  
The goal is simple: show that Mixture-of-Experts is not a magic trick reserved for big tech, but a practical tool you can train on a single GPU with a 0.6B model.

> Full write-up: https://www.linkedin.com/pulse/moe-star-wars-battle-complete-handson-guide-sean-seon-yong-park-zwj5c/https://example.com/blog/moe-is-not-a-star-war

## What this repo provides

- Scripts to turn a dense LLM into an FFN-based MoE model (fine‑grained experts)
- Phase 1 / Phase 2 training to avoid expert collapse and stabilize routing
- Small‑scale grid search for key MoE hyperparameters (top‑k, aux loss, layer positions)
- Evaluation utilities to compare **dense vs MoE** (PPL + sample generations)
- Notes on how to scale the same recipe from **0.6B → 4B/8B → enterprise scale**

All experiments are designed to run on a single consumer GPU (e.g. RTX 5090 / 4090),  
so you can reproduce the pipeline end‑to‑end before thinking about larger models.

For motivation, design choices, and scaling strategy,  
please refer to the blog post linked above.
