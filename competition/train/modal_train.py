"""Runs the tool-decision fine-tune on one Modal GPU, on the Halo 1.3.0 image's own Halo.

    modal run competition/train/modal_train.py::main --rows <rows.jsonl> [--run-name <name>] [--max-steps 2]

`--rows` is the rows.jsonl select_rows.py wrote. The launcher rewrites it into the form a dataset file can hold
(the tool list and each call's arguments as JSON text, every message with the same keys), uploads it to the Modal
Volume `halo-runs`, and launches `halo launch sft` on the config beside this file. Needs the Modal secrets
`huggingface-secret` and `wandb-secret`; the run logs to W&B project halo-ft-gemma. Outputs stay on the volume
under /checkpoints/<run-name>. Exits 1 if the run failed or saved no adapter.
"""

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

import modal

TRAIN_DIR = Path(__file__).parent
CONFIG = "gemma4-26b-a4b-tool-decision-lora-1gpu.yaml"
REMOTE_DIR = "/train"
MOUNT = Path("/mnt/halo")
DATA_PATH = "data/tool-decision/train.jsonl"  # under the volume; the config's `dataset` names it under MOUNT
GPU = "H200"

app = modal.App("halo-gemma4-tool-decision")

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
    .add_local_dir(TRAIN_DIR, REMOTE_DIR, ignore=["*.py", "__pycache__"])
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")
wandb_secret = modal.Secret.from_name("wandb-secret")

_LOGGED_STEP = re.compile(r"\{'(?:loss|eval_loss)': .*?\}")


def dataset_row(row: dict) -> dict:
    """One selected row as a dataset file holds it: JSON text where rows differ in keys, the same keys per message."""
    messages = []
    for message in row["messages"]:
        calls = [
            {
                "type": "function",
                "function": {
                    "name": call["function"]["name"],
                    "arguments": json.dumps(call["function"]["arguments"], ensure_ascii=False),
                },
            }
            for call in message.get("tool_calls") or []
        ]
        messages.append(
            {
                "role": message["role"],
                "content": message.get("content") or "",
                "reasoning_content": message.get("reasoning_content") or "",
                "tool_calls": calls,
            }
        )
    return {"id": row["id"], "messages": messages, "tools": json.dumps(row["tools"], ensure_ascii=False)}


@app.function(image=image, gpu=GPU, volumes={str(MOUNT): volume}, secrets=[hf_secret, wandb_secret], timeout=14400)
def train(run_name: str, max_steps: int = 0) -> dict:
    """One `halo launch sft` of the config; max_steps > 0 shortens it and saves at its last step."""
    for subdir in ("hf/datasets", "tmp", "checkpoints"):
        (MOUNT / subdir).mkdir(parents=True, exist_ok=True)
    output_dir = MOUNT / "checkpoints" / run_name
    overrides = [f"--max_steps={max_steps}", f"--save_steps={max_steps}"] if max_steps else []
    run = subprocess.run(
        [
            "halo",
            "launch",
            "sft",
            f"{REMOTE_DIR}/{CONFIG}",
            "-n",
            "1",
            f"--output_dir={output_dir}",
            f"--run_name={run_name}",
            *overrides,
        ],
        cwd="/workspace",
        check=False,
    )
    log = output_dir / "log" / "run.log"
    log_text = log.read_text(errors="replace") if log.is_file() else ""
    sample = output_dir / "log" / "train_sample.txt"
    saved = sorted(str(p.relative_to(output_dir)) for p in output_dir.rglob("*") if p.is_file())
    volume.commit()
    return {
        "returncode": run.returncode,
        "adapter_saved": any(name.endswith("adapter_model.safetensors") for name in saved),
        "saved_files": saved,
        "logged": [ast.literal_eval(match) for match in _LOGGED_STEP.findall(log_text)],
        "train_sample": sample.read_text(errors="replace")[:6000] if sample.is_file() else "",
        "log_tail": log_text[-6000:],
    }


@app.local_entrypoint()
def main(rows: str, run_name: str = "tool-decision-gemma4-26b-a4b-lora-1gpu", max_steps: int = 0) -> None:
    lines = [json.loads(line) for line in Path(rows).read_text().splitlines() if line.strip()]
    local = Path(rows).with_name("train.dataset.jsonl")
    local.write_text("".join(json.dumps(dataset_row(line), ensure_ascii=False) + "\n" for line in lines))
    with volume.batch_upload(force=True) as batch:
        batch.put_file(str(local), "/" + DATA_PATH)
    sys.stdout.write(f"uploaded {len(lines)} rows to volume halo-runs:/{DATA_PATH}\n")

    result = train.remote(run_name=run_name, max_steps=max_steps)
    report = [
        result["train_sample"],
        result["log_tail"],
        f"returncode: {result['returncode']}",
        f"adapter saved: {result['adapter_saved']}",
        "saved files:",
        *(f"  {name}" for name in result["saved_files"]),
    ]
    sys.stdout.write("\n".join(report) + "\n")
    if result["returncode"] != 0 or not result["adapter_saved"]:
        raise SystemExit(1)
