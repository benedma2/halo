"""Runs the one-GPU Gemma 4 LoRA smoke tests on Modal, on the Halo 1.3.0 image's own Halo.

    modal run competition/smoke/modal_smoke.py::main                 # the 10-step smoke config on one H200
    modal run competition/smoke/modal_smoke.py::main --config gemma4-26b-a4b-lora-1gpu-smoke-long.yaml
    modal run competition/smoke/modal_smoke.py::diagnose             # first-step loss under several layouts

Needs the Modal secrets `huggingface-secret` (HF_TOKEN of an account that accepted the Gemma license) and
`wandb-secret` (WANDB_API_KEY; add WANDB_ENTITY to log into a team): a run logs to W&B project halo-ft-gemma.
`main` prints the run log's tail, the peak GPU memory nvidia-smi saw and the files the run saved; it exits 1 if the
run failed or saved no adapter. Outputs stay on the Modal Volume `halo-runs` under /checkpoints.

`diagnose` asks why the first training step's loss is high. In parallel containers it takes two optimizer steps
of the smoke config as written and with one setting changed at a time, and scores the same model on the same
dataset with plain transformers (no Halo loader, no packing) in bf16 and in fp32.
"""

import ast
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

import modal

SMOKE_DIR = Path(__file__).parent
DEFAULT_CONFIG = "gemma4-26b-a4b-lora-1gpu-smoke.yaml"
REMOTE_DIR = "/smoke"
MOUNT = Path("/mnt/halo")
GPU = "H200"
MODEL = "google/gemma-4-26B-A4B-it"
DATASET = "HuggingFaceH4/ultrachat_200k"
ASSISTANT_MARKER = "<|turn>model\n"
TURN_END = "<turn|>"

# name -> (config overrides, environment). Each changes one thing in the smoke config.
VARIANTS: dict[str, tuple[list[str], dict[str, str]]] = {
    "as-written": ([], {}),
    "no-packing": (["--packing=false"], {}),
    "plain-sdpa": ([], {"HALO_FLEX_SLIDING": "0"}),
    "no-gradient-checkpointing": (["--gradient_checkpointing=false"], {}),
    "length-1024": (["--max_length=1024"], {}),
}

app = modal.App("halo-gemma4-lora-smoke")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": str(MOUNT / "hf"),
            "HF_DATASETS_CACHE": str(MOUNT / "hf" / "datasets"),
            "TMPDIR": str(MOUNT / "tmp"),
            "HALO_DATA_ROOT": str(MOUNT),
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir(SMOKE_DIR, REMOTE_DIR, ignore=["*.py", "__pycache__"])
)

with image.imports():  # present in the Halo image, not on the machine that launches
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")
wandb_secret = modal.Secret.from_name("wandb-secret")

_LOGGED_STEP = re.compile(r"\{'(?:loss|eval_loss)': .*?\}")


def _watch_gpu_memory(stop: threading.Event, peak_mib: list[int]) -> None:
    """Polls nvidia-smi every 2 s and keeps the largest used-memory reading in peak_mib[0]."""
    while not stop.wait(2.0):
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        readings = [int(line) for line in out.split() if line.isdigit()]
        if readings:
            peak_mib[0] = max(peak_mib[0], max(readings))


def _launch(config: str, run_name: str, overrides: list[str], env: dict[str, str]) -> dict:
    """Runs `halo launch sft` on one GPU and returns its exit code, logged steps, peak memory and saved files."""
    for subdir in ("hf/datasets", "tmp", "checkpoints"):
        (MOUNT / subdir).mkdir(parents=True, exist_ok=True)
    output_dir = MOUNT / "checkpoints" / run_name

    stop, peak_mib = threading.Event(), [0]
    watcher = threading.Thread(target=_watch_gpu_memory, args=(stop, peak_mib), daemon=True)
    watcher.start()
    run = subprocess.run(
        ["halo", "launch", "sft", f"{REMOTE_DIR}/{config}", "-n", "1", f"--output_dir={output_dir}", *overrides],
        cwd="/workspace",
        env={**os.environ, **env},
        check=False,
    )
    stop.set()
    watcher.join()

    log = output_dir / "log" / "run.log"
    log_text = log.read_text(errors="replace") if log.is_file() else ""
    saved = sorted(str(p.relative_to(output_dir)) for p in output_dir.rglob("*") if p.is_file())
    volume.commit()
    return {
        "run_name": run_name,
        "returncode": run.returncode,
        "peak_gpu_memory_mib": peak_mib[0],
        "adapter_saved": any(name.endswith("adapter_model.safetensors") for name in saved),
        "saved_files": saved,
        "logged": [ast.literal_eval(match) for match in _LOGGED_STEP.findall(log_text)],
        "log_tail": log_text[-6000:],
    }


@app.function(image=image, gpu=GPU, volumes={str(MOUNT): volume}, secrets=[hf_secret, wandb_secret], timeout=7200)
def smoke(config: str = DEFAULT_CONFIG, max_steps: int = 0) -> dict:
    """One smoke run of a config in this folder; max_steps > 0 shortens it and saves at its last step."""
    overrides = [f"--max_steps={max_steps}", f"--save_steps={max_steps}"] if max_steps else []
    run_name = config.removesuffix(".yaml").replace("gemma4-26b-a4b-lora-1gpu-", "") + "-gemma4-26b-a4b-lora-1gpu"
    return _launch(config, run_name, overrides, {})


@app.function(image=image, gpu=GPU, volumes={str(MOUNT): volume}, secrets=[hf_secret], timeout=3600)
def first_steps(variant: str) -> dict:
    """Two optimizer steps of the smoke config with one variant's change, logging nowhere but run.log."""
    overrides, env = VARIANTS[variant]
    fixed = ["--max_steps=2", "--save_strategy=no", "--report_to=none"]
    return _launch(DEFAULT_CONFIG, f"diagnose-{variant}", [*fixed, *overrides], env)


@app.function(image=image, gpu=GPU, volumes={str(MOUNT): volume}, secrets=[hf_secret], timeout=3600)
def reference_loss(dtype_name: str, first_row: int = 100, rows: int = 16, max_length: int = 4096) -> dict:
    """Scores the base model with plain transformers, one unpacked conversation per forward.

    Reports the mean cross-entropy, entropy and top-1 accuracy over assistant tokens (the text after each
    model-turn marker, through the turn's end token), which is what the SFT loss covers, and over all tokens.
    """
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=getattr(torch, dtype_name), device_map="cuda")
    model.eval()
    marker = tokenizer.encode(ASSISTANT_MARKER, add_special_tokens=False)
    turn_end = tokenizer.convert_tokens_to_ids(TURN_END)
    data = load_dataset(DATASET, split=f"train_sft[{first_row}:{first_row + rows}]")

    totals = {scope: {"nll": 0.0, "entropy": 0.0, "correct": 0, "tokens": 0} for scope in ("assistant", "all")}
    per_row = []
    for row in data:
        text = tokenizer.apply_chat_template(row["messages"], tokenize=False)
        ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[:, :max_length].to("cuda")
        tokens = ids[0].tolist()
        in_assistant = [False] * len(tokens)
        position = 0
        while position < len(tokens):
            if tokens[position : position + len(marker)] == marker:
                position += len(marker)
                while position < len(tokens):
                    in_assistant[position] = True
                    position += 1
                    if tokens[position - 1] == turn_end:
                        break
            else:
                position += 1
        with torch.no_grad():
            logits = model(input_ids=ids).logits[0, :-1].float()
        log_probs = torch.log_softmax(logits, dim=-1)
        targets = ids[0, 1:]
        nll = -log_probs.gather(1, targets[:, None])[:, 0]
        entropy = -(log_probs.exp() * log_probs).sum(-1)
        correct = log_probs.argmax(-1) == targets
        masks = {
            "assistant": torch.tensor(in_assistant[1:], device="cuda"),
            "all": torch.ones_like(targets, dtype=torch.bool),
        }
        for scope, mask in masks.items():
            totals[scope]["nll"] += nll[mask].sum().item()
            totals[scope]["entropy"] += entropy[mask].sum().item()
            totals[scope]["correct"] += int(correct[mask].sum().item())
            totals[scope]["tokens"] += int(mask.sum().item())
        assistant = masks["assistant"]
        per_row.append({"tokens": len(tokens), "assistant_loss": round(nll[assistant].mean().item(), 4)})

    summary = {
        scope: {
            "loss": round(t["nll"] / t["tokens"], 4),
            "entropy": round(t["entropy"] / t["tokens"], 4),
            "accuracy": round(t["correct"] / t["tokens"], 4),
            "tokens": t["tokens"],
        }
        for scope, t in totals.items()
    }
    return {"dtype": dtype_name, "rows": [first_row, first_row + rows], **summary, "per_row": per_row}


@app.function(image=image, gpu=GPU, volumes={str(MOUNT): volume}, secrets=[hf_secret], timeout=3600)
def token_probe(row: int = 100, shown_tokens: int = 80, new_tokens: int = 120) -> dict:
    """Shows what the base model (plain transformers, bf16) predicts against one conversation's first answer.

    Returns the rendered conversation's head, each of the first answer tokens with the model's top-1 token and
    the target's loss, and a greedy continuation of the first user turn.
    """
    import transformers  # noqa: PLC0415 — only for its version, on the image

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    messages = load_dataset(DATASET, split=f"train_sft[{row}:{row + 1}]")[0]["messages"]
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[:, :4096].to("cuda")
    tokens = ids[0].tolist()
    marker = tokenizer.encode(ASSISTANT_MARKER, add_special_tokens=False)
    start = next(i for i in range(len(tokens)) if tokens[i : i + len(marker)] == marker) + len(marker)
    with torch.no_grad():
        log_probs = torch.log_softmax(model(input_ids=ids).logits[0].float(), dim=-1)
    table = []
    for position in range(start, min(start + shown_tokens, len(tokens))):
        prediction = log_probs[position - 1]
        table.append(
            {
                "target": tokenizer.convert_ids_to_tokens(tokens[position]),
                "top1": tokenizer.convert_ids_to_tokens(int(prediction.argmax())),
                "top1_prob": round(prediction.max().exp().item(), 3),
                "target_loss": round(-prediction[tokens[position]].item(), 2),
            }
        )
    prompt = tokenizer.apply_chat_template(messages[:1], tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda")
    with torch.no_grad():
        generated = model.generate(prompt_ids, max_new_tokens=new_tokens, do_sample=False)
    return {
        "transformers": transformers.__version__,
        "rendered_head": text[:600],
        "rendered_first_answer_start": tokenizer.decode(tokens[start - 12 : start + 12]),
        "generation_prompt_tail": prompt[-80:],
        "first_answer_tokens": table,
        "greedy_continuation": tokenizer.decode(generated[0, prompt_ids.shape[1] :]),
    }


@app.local_entrypoint()
def main(config: str = DEFAULT_CONFIG, max_steps: int = 0) -> None:
    result = smoke.remote(config=config, max_steps=max_steps)
    report = [
        result["log_tail"],
        f"returncode: {result['returncode']}",
        f"peak GPU memory (nvidia-smi): {result['peak_gpu_memory_mib']} MiB on one {GPU}",
        f"adapter saved: {result['adapter_saved']}",
        "saved files:",
        *(f"  {name}" for name in result["saved_files"]),
    ]
    sys.stdout.write("\n".join(report) + "\n")
    if result["returncode"] != 0 or not result["adapter_saved"]:
        raise SystemExit(1)


@app.local_entrypoint()
def diagnose() -> None:
    references = [reference_loss.spawn(dtype_name) for dtype_name in ("bfloat16", "float32")]
    variants = {name: first_steps.spawn(name) for name in VARIANTS}
    report = {"reference": [], "variants": {}}
    for call in references:
        try:
            report["reference"].append(call.get())
        except Exception as error:  # one failed container must not hide the others' results
            report["reference"].append({"error": repr(error)})
    for name, call in variants.items():
        try:
            result = call.get()
            report["variants"][name] = {
                key: result[key] for key in ("returncode", "peak_gpu_memory_mib", "logged")
            } | ({} if result["returncode"] == 0 else {"log_tail": result["log_tail"]})
        except Exception as error:
            report["variants"][name] = {"error": repr(error)}
    sys.stdout.write("DIAGNOSE_REPORT " + json.dumps(report) + "\n")


@app.local_entrypoint()
def probe(row: int = 100) -> None:
    sys.stdout.write("TOKEN_PROBE " + json.dumps(token_probe.remote(row=row), ensure_ascii=False) + "\n")
