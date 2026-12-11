# Writeup draft (outline): Gemma 4 that knows when to call a tool, ask, or decline

<!-- DRAFT outline (barmes, 2026-12-11). The final writeup goes on a public HF Space; the manifest's `writeup` field
holds its address. Required: what and why, method, results, how to reproduce, third-party materials, the team lead
("Team lead: @handle"), and a "Platforms used" section. Numbers are v3; swap in v4 if it passes the Saturday gate. -->

## 1. The problem (what and why)

Agents given tools make three kinds of wrong decision:

- **Unwanted call:** calling a tool when none fits.
- **Invented value:** making up a value the user never gave.
- **Needless question:** asking for something they could have inferred.

Base Gemma 4 26B-A4B with thinking on, without a system prompt, calls a tool in 31.5% of cases where it shouldn't. A hand-written policy prompt cuts that to 12.4%. Our goal is the right decision without a prompt.

## 2. Measuring it

- **Our test set:** 517 items built from hermes-function-calling-v1.
  - Variants: call, ask, decline near-miss and decline unrelated.
  - Every label follows from a deliberate edit: removing a required value, removing the right tool, or swapping in unrelated tools.
  - Labels are kept only when two verifier models agree.
  - Scoring needs no judge; see PROTOCOL.txt.
- **External checks:**
  - When2Call, a 300-item subset scored with the upstream gpt-oss-120b judge
  - BFCL `live_simple` / `live_multiple`, to show the model can still make calls
- **Overlap:** tool-name overlap between the training sources and every eval set is reported, using the numbers from PROTOCOL.txt plus a rerun.

## 3. Method

1. **Data.** Variants of ToolACE and When2Call train items, built with the same edits as the test set. Traces come from Gemma 4 with thinking on and are kept only when they are right. Training uses the hard cases (those the base model gets wrong unprompted), with call rows capped at 33%.
2. **Training.** Halo SFT with attention-only LoRA (r=64) on one H200: 189 steps, about 3,000 rows.
3. **What didn't work, and why:**
   - DPO on base-model mistakes: v3 already prefers the right answer in 98.9% of pairs.
   - More data from the same teacher: it can't recover calls the teacher itself misses.
4. **(If v4 ships)** On-policy offline GRPO and DPO on v3's own answers, rewarded by our verifier plus a White Circle policy checklist (invented values, needless questions, unfitting tools).

## 4. Results

- **Table:** base / base + prompt / v1 / v2a / v2b / v3 (/ v4) on the own set, unwanted calls, When2Call, and When2Call calls right.
- **Per-category bars:** call, ask, near-miss, unrelated.
- **The trade-off:** fewer right calls on When2Call (95 → 83). About 12 of the 19 misses are over-asks and about 7 are doubtful labels, shown with examples.

## 5. How to reproduce

- **Eval:** one command, no API key (TODO).
- **Data build:** `scripts/before_training/tool_decision/`.
- **Training:** `competition/train/modal_train.py`.
- **Artifacts:** the adapter and dataset on HF (links).

## 6. Third-party materials

ToolACE, When2Call and hermes-function-calling-v1 (licences). Models used to generate data:

- Gemma 4 26B-A4B, which wrote the traces
- gpt-oss-120b and DeepSeek-V3.2, which verified the labels

## 7. Platforms used

- **Modal:** all training and evaluation on one H200, using vLLM serving for evals. Cost in dollars: TODO.
- **Hugging Face:** model, dataset and Space, plus the inference router for data generation.
- **(If v4 ships)** White Circle, used as the policy reward, and OpenRouter, used as the second judge.

## 8. Team

Team lead: @TODO. Members: Martin Benedikt (@benedma2) and Ondřej Baštař. Coding agents: Hermes Agent instances, barmes and redbaron. Trajectories: HF link (TODO).
