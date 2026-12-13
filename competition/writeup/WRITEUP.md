# Gemma 4 that knows when to call a tool, ask, or decline

We post-train Gemma 4 26B-A4B with an attention-only LoRA across two Halo stages—SFT followed by rebalanced offline GRPO—so it decides on its own when to call a tool, ask for a missing detail, or decline, with no system prompt. On our 517-item test set, structural accuracy rises from 0.697 to 0.922 and unwanted tool calls drop from 31.6% to 6.6%; on the held-out 3,352-item When2Call split, accuracy rises from 59.5% to 73.4% and unwanted calls fall from 781 to 309. This comes with fewer right calls on When2Call, a trade-off we measure and break down below.

## 1. The problem

Before anything else, a tool-using agent must make one decision: call a tool, ask the user for a missing detail, or decline because no listed tool can do the job. Wrong decisions are costly. An unwanted call runs the wrong tool or passes a guessed value; a needless question wastes a turn.

With thinking on and no system prompt, base Gemma 4 26B-A4B calls a tool in 31.6% of our test-set cases where it should ask or decline. When a similar-looking tool cannot handle the request, it declines correctly in only 35% of cases.

Our goal is to get the right decision from the model alone, with no system prompt.

## 2. Evaluation

- **Own test set (517 items):** Located at `scripts/benchmarks/tool_decision/data/test.jsonl` and built from NousResearch/hermes-function-calling-v1: 180 call, 103 ask, 58 near-miss decline (a similar tool that does not fit), and 176 unrelated decline. Each label follows from a deliberate edit (removing a required value, removing the right tool, or swapping in unrelated tools) and is kept only when two verifier models agree. Scoring is rule-based with no judge; the headline metric is structural accuracy, the mean across the four item types.
- **When2Call judge subset (300 items):** From nvidia/When2Call, 100 each of call, ask, and decline, scored with the upstream judge prompt and gpt-oss-120b.
- **When2Call held-out set (3,352 items):** The remaining test items, scored with the same judge over 1 seed. These items were not used to choose any shipped model.
- **Overlap:** We checked v3's 2,982 training rows and v4's 4,249 rollout prompts against both test sets. There is no match with the 517 own-set items or the When2Call 300; one generic request ("What's the current weather?") also appears in the held-out When2Call set, with different tools.

## 3. Method

We run two Halo stages on one H200 with an attention-only LoRA (r=64, alpha 128, q/k/v/o).

**Stage 1: SFT (v3).** Training examples are variants of ToolACE and When2Call `train_pref` items built with the same edits as the test set, so each label is right by construction. Gemma 4 answers each variant with thinking on under a policy prompt that the training rows then omit; a trace is kept only if it makes the right move with the right arguments. Keeping cases the unprompted base model gets wrong and capping call rows at 33% yields 2,982 rows, trained for 189 steps.

**Stage 2: Offline GRPO on v3's own answers (v4).**
1. v3 answers 4,249 unseen training prompts, 16 times each, at temperature 1.0.
2. A rule reward scores every answer: 1 for the right decision and arguments, 0.75 for the right tool with an extra call, 0.5 for the right tool with wrong arguments, −0.5 for asking when it should have called, and −1 for any other wrong decision.
3. Only groups whose 16 answers disagree on the decision contribute to training: 607 groups.
4. Call groups were half of them, and a first run drifted toward calling. We rebalanced to 160 call groups, the 62 ask groups repeated three times, and all 231 decline groups (577 rows).
5. We train for one epoch at learning rate 5e-6 with no KL term. Halo uses the base model—not v3—as the LoRA reference, so a KL pull toward the base would push v4 back toward over-calling. We ship step 189 of 548.

![v4 GRPO learning curve on the test sets](figures/3_learning_curves_eval.png)

![v4 GRPO training signals](figures/4_learning_curves_training.png)

**What did not work, and why**
- **DPO on base-model mistakes (Dec 9):** v3 already preferred the right answer in 98.9% of those pairs, leaving nothing to learn.
- **GRPO without rebalancing:** Right calls on When2Call rose to 94, but right asks on our set fell to 0.68 and unwanted calls rose to 12.2% by step 378.
- **A White Circle policy checklist as an extra reward** (invented argument values, needless questions, tools that do not fit): No gain over the rule reward.
- **On-policy DPO from v4 (a v5 attempt):** Right calls returned to 94, but asks and declines collapsed and unwanted calls rose to 10.6%; Halo's DPO reference is the base model, so the pairs pull back toward it.
- **A second GRPO round (v5) and a system prompt tuned on failures:** Both were designed after we read failed items from the held-out set, so we do not ship them.

## 4. Results

All numbers use thinking on and no system prompt. Own-set numbers come from the reproduction command in Section 5 across 3 seeds; When2Call numbers come from a vLLM pipeline with the same sampling settings.

| | Base Gemma 4 | v4 (ours) |
|---|---|---|
| Own set, structural accuracy | 0.697 | **0.922** |
| Own set, unwanted tool calls | 31.6% | **6.6%** |
| Own set, strict accuracy | 0.622 | **0.916** |
| Own set: call / ask / near-miss / unrelated | 0.967 / 0.663 / 0.351 / 0.807 | 0.959 / 0.871 / 0.862 / 0.994 |
| When2Call 300, accuracy | 62.3% | **74.1%** |
| When2Call held-out (3,352), accuracy | 59.5% | **73.4%** |
| Held-out: right calls / asks / declines | 94.6% / 65.2% / 19.7% | 87.1% / 79.2% / 55.1% |
| Held-out: unwanted calls | 781 | **309** |

The figures below also show the base model with a hand-written policy prompt ("ask if information is missing, decline if no tool fits"). All three models in them come from the vLLM pipeline, so v4's own-set score reads 0.932 there and 0.922 in the table, which uses the reproduction command.

![Base, base with a policy prompt, and v4 on the headline metrics](figures/1_headline.png)

![Held-out When2Call by expected answer](figures/1b_heldout_by_label.png)

![Right decision by category](figures/2_categories_radar.png)

- **Against the base model with a hand-written policy prompt (vLLM):** 0.881 vs 0.932 on our own set; 70.8% vs 74.1% on When2Call 300.
- **What GRPO adds over SFT alone (v3 → v4, vLLM):** 0.906 → 0.932 on our own set; 72.3% → 73.4% on held-out When2Call. Paired on the same items, v4 fixes 147 of v3's answers and breaks 110 (McNemar p = 0.021).

**The trade-off: fewer right calls on When2Call (95.7 → 83.7 of 100 on the 300 subset).**
- The base model with the policy prompt alone drops to the same 83.7, pointing to a cost of asking for missing details rather than of training itself.
- Reading v4's failed call items on the held-out set shows that about 40% have an expected call that itself guesses a value the user never gave. Most clear misses over-ask for an inferable or optional detail, such as asking which state "Santa Rosa" is in.
- In 56 of v4's 89 clear misses, the reasoning had already planned the right call before backing off.

![Example answers, base vs v4](figures/6_examples.png)

## 5. How to reproduce

```bash
python scripts/benchmarks/tool_decision/evaluate.py --adapter tastylobstah/gemma-4-26b-a4b-tool-decision-lora-v4 --seed 0
```

Omit `--adapter` to score the base model. Evaluation needs one GPU, no token, and no judge. On one H200 it takes 33–38 minutes with the adapter and 44–46 minutes for the base model. Our six score files are in `competition/results/eval_command/`.

- **Training recipe:** `competition/train/V4.md` ("As actually run for the shipped v4").
- **Model:** [`tastylobstah/gemma-4-26b-a4b-tool-decision-lora-v4`](https://huggingface.co/tastylobstah/gemma-4-26b-a4b-tool-decision-lora-v4); the SFT stage it starts from is `tastylobstah/gemma-4-26b-a4b-tool-decision-lora-v3`.
- **Data:** [`tastylobstah/gemma-4-tool-decision-training-data`](https://huggingface.co/datasets/tastylobstah/gemma-4-tool-decision-training-data); the SFT rows are `sft/train.dataset.jsonl` and the GRPO training file is `grpo/rows_balanced_trained.jsonl`.
- **Code:** branch `work` of [`benedma2/halo`](https://github.com/benedma2/halo/tree/work), a fork of `whitecircle/halo`; trained with Halo 1.3.0.
- **Data-building code:** `scripts/before_training/tool_decision/`.

## 6. Third-party materials

- **Team-ACE/ToolACE** (revision 6bda777c, Apache-2.0): Training items.
- **nvidia/When2Call** (CC-BY-4.0): `train_pref` items for training; test items for evaluation only.
- **NousResearch/hermes-function-calling-v1** (Apache-2.0, revision pinned in `scripts/benchmarks/tool_decision/PROTOCOL.txt`): Source of our test set only; never trained on.
- **Models:** `google/gemma-4-26B-A4B-it` (revision 4d7ae498) is the base model and wrote the training traces and GRPO rollouts; gpt-oss-120b and DeepSeek-V3.2 verified labels; gpt-oss-120b judges When2Call.

## 7. Platforms used

- **Modal:** All training and evaluation on single H200s, including vLLM serving for evaluation and rollouts.
- **Hugging Face:** Model and dataset hosting, plus the inference router for trace generation, label verification, and the When2Call judge.
- **White Circle:** Policy checks on 9,712 rollout answers for a GRPO candidate that was not shipped.
- **OpenRouter:** Claude Haiku for classifying failed When2Call call items (analysis only).

## 8. Team

Team lead: @benedma2. Members: Martin Benedikt (@benedma2) and Ondřej Baštař (@basta). Coding agents: Hermes Agent instances barmes (claude-opus-5-5) and redbaron (claude-fable-5-2).

## 9. Limitations

- Model and checkpoints were chosen on our own set and When2Call 300, so those numbers are somewhat optimistic; the held-out When2Call number is the honest one.
- v4 makes fewer right calls on When2Call than the base model, and declining on When2Call remains the weakest label (55–57%).
- Single-turn requests only, one model size, thinking on only; BFCL was not run.
- When2Call scores depend on an LLM judge.
