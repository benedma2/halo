# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->
<!-- DRAFT (barmes, 2026-12-11): v3 numbers. Base numbers still come from the earlier samplers and must be redone
through the vLLM eval; the reproduce command is a TODO until the no-API-key eval exists. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal
- Team lead: <!-- TODO: @benedma2 or Ondřej's handle, agree first -->
- Branch of the public fork that holds the final code: work

## What changed and why

We fine-tuned Gemma 4 26B-A4B with thinking on, using an attention-only LoRA trained with Halo SFT on one H200. It learns to decide between three moves: call a tool, ask the user for a missing detail, or decline when no listed tool fits.

**Training data.** The rows are built from ToolACE and When2Call train items:

- **Variants.** Each item gets a call, an ask and a decline variant, so every label is right by construction. For an ask variant we remove a required value; for a decline variant we remove the right tool or swap in unrelated tools.
- **Traces.** Gemma 4 itself answers each variant with thinking on, under a policy prompt that the training rows leave out. A trace is kept only when it makes the right move with the right arguments.
- **Selection.** We keep the cases the base model gets wrong when unprompted, and cap call rows at 33%.

**Result.** Without any system prompt, the fine-tune beats the base model with a hand-written policy prompt. Unwanted tool calls fall from 31.5% to 7.7%.

## Result

**Headline:** structural accuracy on our frozen, judge-free 517-item test set goes from 0.707 (base) to 0.912 (fine-tuned). Structural accuracy is the mean over the call, ask and the two decline variants.

**Conditions:**

- thinking on, no system prompt
- temperature 1.0, top_p 0.95, top_k 64, at most 4,096 new tokens
- vLLM 0.32.0 on one H200
- 3 seeds (0–2)

**Per point (base → fine-tuned):**

- Own set, structural accuracy, base without prompt: 0.707 → 0.912
- Own set, structural accuracy, base with the policy prompt: 0.872 → 0.912
- Own set, unwanted tool calls (lower is better): 0.315 → 0.077
- When2Call 300, accuracy (gpt-oss-120b judge): 0.613 → 0.732
- **Regression.** When2Call 300, right tool calls out of 100: 95 → 83. The model sometimes asks for a detail it could infer.

## How to reproduce

```bash
# TODO: the one command from run.command in submission.yaml (local, no API key)
```

The fine-tune needs one H200 (other GPUs untested). TODO: the eval's runtime in minutes.

## What it builds on

- Team-ACE/ToolACE (https://huggingface.co/datasets/Team-ACE/ToolACE): training items.
- nvidia/When2Call (https://huggingface.co/datasets/nvidia/When2Call):
  - `train_pref` items, used for training
  - a 300-item test subset, used for evaluation
- NousResearch/hermes-function-calling-v1: the source of our test set only. Nothing from it is used in training.

## Limits

- **Fewer right tool calls on When2Call:** 83/100 against 95 for the base model, because it sometimes asks for an optional or inferable detail.
- **Declining on When2Call is still weak:** about 54/100.
- **Not tested:** multi-turn requests, other model sizes, and thinking off.
- **Judge-dependent scores:** When2Call is scored by an LLM judge.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @benedma2, 2026-12-02
- <!-- TODO: Ondřej's acknowledgment line, once he has read the Terms and the README -->
