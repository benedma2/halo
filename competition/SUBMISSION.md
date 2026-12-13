# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal
- Team lead: <!-- TODO: @benedma2 or Ondřej's handle, agree first -->
- Branch of the public fork that holds the final code: work

## What changed and why

We post-trained Gemma 4 26B-A4B with thinking on, using an attention-only LoRA on one H200, in two Halo stages: SFT, then offline GRPO on the SFT model's own answers. It learns to decide between three moves: call a tool, ask the user for a missing detail, or decline when no listed tool fits.

**Training data.** The rows are built from ToolACE and When2Call train items:

- **Variants.** Each item gets a call, an ask and a decline variant, so every label is right by construction. For an ask variant we remove a required value; for a decline variant we remove the right tool or swap in unrelated tools.
- **Traces.** Gemma 4 itself answers each variant with thinking on, under a policy prompt that the training rows leave out. A trace is kept only when it makes the right move with the right arguments.
- **Selection.** We keep the cases the base model gets wrong when unprompted, and cap call rows at 33%.

**GRPO stage.** The SFT model answers 4,249 training cases it never trained on, 16 times each. A rule reward scores every answer (right decision and arguments 1, right tool with wrong arguments 0.5, asking when it should have called -0.5, other wrong decisions -1). Only the 607 cases whose answers disagree on the decision train anything. Call cases were half of them and pulled the model toward calling, so we cut them to 160 and repeated the 62 ask cases three times. One epoch of offline GRPO, step 189 of 548.

**Result.** Without any system prompt, the model beats the base model with a hand-written policy prompt. Unwanted tool calls fall from 31.6% to 6.6%.

## Result

**Headline:** structural accuracy on our frozen, judge-free 517-item test set goes from 0.697 (base) to 0.922 (ours), measured with the reproduce command below. Structural accuracy is the mean over the call, ask and the two decline variants.

**Conditions:**

- the reproduce command in the Halo 1.3.0 image on one H200: plain transformers, bf16
- thinking on, no system prompt
- temperature 1.0, top_p 0.95, top_k 64, at most 2,048 new tokens, batch size 128
- 3 seeds (0–2)
- points marked vLLM come from a second pipeline: vLLM 0.32.0, at most 4,096 new tokens, 3 seeds unless stated

**Per point (base → ours):**

- Own set, structural accuracy, reproduce command: 0.697 → 0.922
- Own set, unwanted tool calls, reproduce command (lower is better): 0.316 → 0.066
- Own set, strict accuracy, reproduce command: 0.622 → 0.916
- Own set, call items right, reproduce command: 0.967 → 0.959
- Own set, structural accuracy, vLLM, base without prompt: 0.693 → 0.932
- Own set, structural accuracy, vLLM, base with the policy prompt: 0.881 → 0.932
- Own set, unwanted tool calls, vLLM (lower is better): 0.322 → 0.062
- When2Call 300, accuracy (gpt-oss-120b judge), vLLM: 0.623 → 0.741
- When2Call 300, right asks out of 100, vLLM: 73.3 → 81.7
- When2Call 300, right declines out of 100, vLLM: 18.0 → 57.0
- When2Call held-out 3,352 items, accuracy (1 seed), vLLM: 0.595 → 0.734
- **Regression.** When2Call 300, right tool calls out of 100, vLLM: 95.7 → 83.7. The model sometimes asks for a detail it could infer.

**What the GRPO stage adds (SFT only → ours, vLLM):** own set 0.906 → 0.932; When2Call held-out 0.723 → 0.734.

## How to reproduce

```bash
python scripts/benchmarks/tool_decision/evaluate.py --adapter tastylobstah/gemma-4-26b-a4b-tool-decision-lora-v4 --seed 0
```

The same command without `--adapter` scores the base model. It needs one GPU and no token, uses no judge model, and writes its answers and score outside the checkout. On one H200 it takes 33–38 minutes with the adapter and 44–46 minutes for the base model. Other GPUs are untested. The six score files of our runs are in `competition/results/eval_command/`.

## What it builds on

- Team-ACE/ToolACE (https://huggingface.co/datasets/Team-ACE/ToolACE): training items.
- nvidia/When2Call (https://huggingface.co/datasets/nvidia/When2Call):
  - `train_pref` items, used for training
  - a 300-item test subset, used for evaluation
- NousResearch/hermes-function-calling-v1: the source of our test set only. Nothing from it is used in training.

## Limits

- **Fewer right tool calls on When2Call:** 83.7/100 against 95.7 for the base model, because it sometimes asks for an optional or inferable detail. The base model with the policy prompt alone drops to the same 83.7.
- **Declining on When2Call is still the weakest label:** 57/100.
- **Selection on the test sets:** the GRPO group mix and checkpoint were chosen on the two test sets. The 3,352 held-out When2Call items were not used for any choice.
- **Not run:** BFCL.
- **Not tested:** multi-turn requests, other model sizes, and thinking off.
- **Judge-dependent scores:** When2Call is scored by an LLM judge.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @benedma2, 2026-12-02
- <!-- TODO: Ondřej's acknowledgment line, once he has read the Terms and the README -->
