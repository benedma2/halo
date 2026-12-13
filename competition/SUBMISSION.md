# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal
- Team lead: @benedma2
- Branch of the public fork that holds the final code: work

## What changed and why

We post-trained Gemma 4 26B-A4B, with thinking on, to decide between three moves when it has tools: call one, ask the user for a missing detail, or decline when no listed tool fits. The base model calls a tool in 31.6% of the cases where it should ask or decline. The adapter is an attention-only LoRA trained on one H200 in two Halo stages:

- **SFT.** Training cases are call, ask and decline variants of ToolACE and When2Call train items, so each label is right by construction. Gemma 4 itself wrote the reasoning and the answer of every row; a trace is kept only when it makes the right move with the right arguments.
- **Offline GRPO.** The SFT model answers unseen training cases 16 times each, a rule reward scores every answer, and only the cases whose answers disagree on the decision are trained on, rebalanced across call, ask and decline.

Without any system prompt, the result beats the base model with a hand-written policy prompt.

## Result

**Headline:** structural accuracy on our frozen, judge-free 517-item test set goes from 0.697 (base) to 0.922 (ours), with the reproduce command below. Structural accuracy is the mean over the call, ask and the two decline variants.

**Conditions:** the reproduce command in the Halo 1.3.0 image on one H200 (plain transformers, bf16); thinking on, no system prompt; temperature 1.0, top_p 0.95, top_k 64, at most 2,048 new tokens, batch size 128; seeds 0–2. Points marked vLLM come from a second pipeline (vLLM 0.32.0, at most 4,096 new tokens, 3 seeds unless stated).

**Per point (base → ours):**

- Own set, reproduce command: structural accuracy 0.697 → 0.922; unwanted tool calls 0.316 → 0.066; strict accuracy 0.622 → 0.916; call items right 0.967 → 0.959
- Own set, vLLM: structural accuracy 0.693 → 0.932 (base with the policy prompt: 0.881); unwanted tool calls 0.322 → 0.062
- When2Call 300 (gpt-oss-120b judge), vLLM: accuracy 0.623 → 0.741; right asks of 100: 73.3 → 81.7; right declines of 100: 18.0 → 57.0
- When2Call held-out 3,352 items (1 seed), vLLM: accuracy 0.595 → 0.734
- **Regression.** When2Call 300, right tool calls of 100, vLLM: 95.7 → 83.7
- SFT only → ours, vLLM: own set 0.906 → 0.932; When2Call held-out 0.723 → 0.734

## How to reproduce

```bash
python scripts/benchmarks/tool_decision/evaluate.py --adapter tastylobstah/gemma-4-26b-a4b-tool-decision-lora-v4 --seed 0
```

Without `--adapter` it scores the base model. It needs one GPU, no token and no judge model, and writes outside the checkout. It takes 39 minutes on one H200, model download included. Our score files are in `competition/results/eval_command/`; the training steps are in `competition/train/V4.md`.

- Model: https://huggingface.co/tastylobstah/gemma-4-26b-a4b-tool-decision-lora-v4
- Training data: https://huggingface.co/datasets/tastylobstah/gemma-4-tool-decision-training-data
- Writeup: https://huggingface.co/spaces/tastylobstah/gemma-4-tool-decision
- Post: https://x.com/OndrejBastar/status/2132223851329356051

## What it builds on

- Team-ACE/ToolACE: training items.
- nvidia/When2Call: `train_pref` items for training; test items for evaluation only.
- NousResearch/hermes-function-calling-v1: the source of our test set only, never trained on.

## Limits

- Fewer right tool calls on When2Call (83.7 of 100 against 95.7 for the base model): the model sometimes asks for a detail it could infer. The base model with the policy prompt loses the same calls.
- Declining on When2Call is still the weakest label (57 of 100).
- The GRPO group mix and the checkpoint were chosen on the two test sets. The 3,352 held-out When2Call items were not used for any choice.
- Not run: BFCL. Not tested: multi-turn requests, other model sizes, thinking off.
- When2Call scores depend on an LLM judge.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @benedma2, 2026-12-02
- Rules read and accepted by: @basta, 2026-12-13
