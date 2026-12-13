"""Runs the tool-decision fine-tune on one Modal GPU, on the Halo 1.3.0 image's own Halo.

    modal run competition/train/modal_train.py::main --rows <rows.jsonl> [--run-name <name>] [--max-steps 2]
    modal run competition/train/modal_train.py::dpo --rows <rows.jsonl> [--run-name <name>] [--max-steps 5] \
        [--overrides "--learning_rate=5e-6 --resume_from_checkpoint={checkpoints}/<run>/checkpoint-N"]
    modal run competition/train/modal_train.py::warm_start --source <run>/checkpoint-N --target <name>
    modal run competition/train/modal_train.py::grpo --rows <grpo.jsonl> --warm-start <name> [--max-steps 10]

`warm_start` copies a finished run's adapter checkpoint into a fresh folder with its trainer state reset (step 0,
no optimizer, scheduler or RNG state), so a new run resumed from it starts from those adapter weights with its own
schedule. `grpo` is the offline GRPO run on onpolicy_rows.py's groups (the v4 plan), from such a warm start.

`main` is the SFT run. `dpo` is the preference run: it takes the rows that carry a `rejected` answer and trains
the pair with the DPO config beside this file.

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
import threading
from pathlib import Path

import modal

TRAIN_DIR = Path(__file__).parent
CONFIG = "gemma4-26b-a4b-tool-decision-lora-1gpu.yaml"
DPO_CONFIG = "gemma4-26b-a4b-tool-decision-dpo-lora-1gpu.yaml"
GRPO_CONFIG = "gemma4-26b-a4b-tool-decision-grpo-offline-lora-1gpu.yaml"
GRPO_PATH = "data/tool-decision/grpo.jsonl"
# Files of a Trainer checkpoint that carry the old run's optimization state rather than its weights.
RUN_STATE = ("optimizer.pt", "scheduler.pt", "scaler.pt")
RUN_STATE_PREFIXES = ("rng_state", "optimizer", "global_step")
REMOTE_DIR = "/train"
MOUNT = Path("/mnt/halo")
DATA_PATH = "data/tool-decision/train.jsonl"  # under the volume; the config's `dataset` names it under MOUNT
PAIRS_PATH = "data/tool-decision/pairs.jsonl"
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


def dataset_messages(turns: list[dict]) -> list[dict]:
    """Messages as a dataset file holds them: each call's arguments as JSON text, the same keys per message."""
    messages = []
    for message in turns:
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
    return messages


def dataset_row(row: dict) -> dict:
    """One selected row as the SFT dataset file holds it; the tool list is JSON text, since rows differ in keys."""
    return {
        "id": row["id"],
        "messages": dataset_messages(row["messages"]),
        "tools": json.dumps(row["tools"], ensure_ascii=False),
    }


def pair_row(row: dict) -> dict:
    """One selected row with a `rejected` answer as a preference pair: the request, the right answer, the wrong one."""
    return {
        "id": row["id"],
        "prompt": dataset_messages(row["messages"][:-1]),
        "chosen": dataset_messages(row["messages"][-1:]),
        "rejected": dataset_messages([row["rejected"]]),
        "tools": json.dumps(row["tools"], ensure_ascii=False),
    }


def grpo_row(row: dict) -> dict:
    """One onpolicy_rows.py group as the offline GRPO dataset file holds it: prompt, completions, rewards, tools."""
    return {
        "id": row["id"],
        "prompt": dataset_messages(row["prompt"]),
        "completions": [dataset_messages(completion) for completion in row["completions"]],
        "rewards": [float(r) for r in row["rewards"]],
        "tools": json.dumps(row["tools"], ensure_ascii=False),
    }


def watch_gpu_memory(stop: threading.Event, peak_mib: list[int]) -> None:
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
            peak_mib[0] = max(peak_mib[0], *readings)


@app.function(image=image, gpu=GPU, volumes={str(MOUNT): volume}, secrets=[hf_secret, wandb_secret], timeout=14400)
def train(
    run_name: str, max_steps: int = 0, method: str = "sft", config: str = CONFIG, overrides: list[str] | None = None
) -> dict:
    """One `halo launch <method>` of a config; max_steps > 0 shortens it and saves at its last step.

    `overrides` are further `--key=value` fields; a `{checkpoints}` in one stands for the volume's checkpoint folder.
    """
    for subdir in ("hf/datasets", "tmp", "checkpoints"):
        (MOUNT / subdir).mkdir(parents=True, exist_ok=True)
    output_dir = MOUNT / "checkpoints" / run_name
    fields = [f"--max_steps={max_steps}", f"--save_steps={max_steps}"] if max_steps else []
    fields += [field.replace("{checkpoints}", str(MOUNT / "checkpoints")) for field in overrides or []]
    stop, peak_mib = threading.Event(), [0]
    watcher = threading.Thread(target=watch_gpu_memory, args=(stop, peak_mib), daemon=True)
    watcher.start()
    run = subprocess.run(
        [
            "halo",
            "launch",
            method,
            f"{REMOTE_DIR}/{config}",
            "-n",
            "1",
            f"--output_dir={output_dir}",
            f"--run_name={run_name}",
            *fields,
        ],
        cwd="/workspace",
        check=False,
    )
    stop.set()
    watcher.join()
    log = output_dir / "log" / "run.log"
    log_text = log.read_text(errors="replace") if log.is_file() else ""
    sample = output_dir / "log" / "train_sample.txt"
    saved = sorted(str(p.relative_to(output_dir)) for p in output_dir.rglob("*") if p.is_file())
    volume.commit()
    return {
        "returncode": run.returncode,
        "peak_gpu_memory_mib": peak_mib[0],
        "adapter_saved": any(name.endswith("adapter_model.safetensors") for name in saved),
        "saved_files": saved,
        "logged": [ast.literal_eval(match) for match in _LOGGED_STEP.findall(log_text)],
        "train_sample": sample.read_text(errors="replace")[:6000] if sample.is_file() else "",
        "log_tail": log_text[-6000:],
    }


def upload(lines: list[dict], local: Path, remote: str) -> None:
    local.write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines))
    with volume.batch_upload(force=True) as batch:
        batch.put_file(str(local), "/" + remote)
    sys.stdout.write(f"uploaded {len(lines)} rows to volume halo-runs:/{remote}\n")


def report(result: dict) -> None:
    lines = [
        result["train_sample"],
        result["log_tail"],
        f"returncode: {result['returncode']}",
        f"peak GPU memory (nvidia-smi): {result['peak_gpu_memory_mib']} MiB on one {GPU}",
        f"adapter saved: {result['adapter_saved']}",
        "saved files:",
        *(f"  {name}" for name in result["saved_files"]),
    ]
    sys.stdout.write("\n".join(lines) + "\n")
    if result["returncode"] != 0 or not result["adapter_saved"]:
        raise SystemExit(1)


def read_rows(rows: str) -> list[dict]:
    return [json.loads(line) for line in Path(rows).read_text().splitlines() if line.strip()]


@app.local_entrypoint()
def main(rows: str, run_name: str = "tool-decision-gemma4-26b-a4b-lora-1gpu", max_steps: int = 0) -> None:
    lines = [dataset_row(row) for row in read_rows(rows)]
    upload(lines, Path(rows).with_name("train.dataset.jsonl"), DATA_PATH)
    report(train.remote(run_name=run_name, max_steps=max_steps))


@app.function(image=image, volumes={str(MOUNT): volume}, timeout=1800)
def copy_warm_start(source: str, target: str) -> dict:
    """Copies checkpoints/<source> to checkpoints/<target>/checkpoint-0 without the old run's optimization state."""
    import shutil  # noqa: PLC0415

    src = MOUNT / "checkpoints" / source
    dst = MOUNT / "checkpoints" / target / "checkpoint-0"
    if not (src / "adapter_model.safetensors").is_file() and not any(src.rglob("adapter_model.safetensors")):
        raise SystemExit(f"{src} holds no adapter_model.safetensors")
    if dst.exists():
        shutil.rmtree(dst)
    skipped = []

    def ignore(folder, names):
        drop = [n for n in names if n in RUN_STATE or n.startswith(RUN_STATE_PREFIXES)]
        skipped.extend(str(Path(folder, n).relative_to(src)) for n in drop)
        return drop

    shutil.copytree(src, dst, ignore=ignore)
    state_path = dst / "trainer_state.json"
    if state_path.is_file():
        state = json.loads(state_path.read_text())
        state.update(
            global_step=0, epoch=0.0, log_history=[], best_metric=None, best_model_checkpoint=None, max_steps=0
        )
        state_path.write_text(json.dumps(state, indent=2))
    volume.commit()
    return {
        "warm_start": str(dst),
        "files": sorted(str(p.relative_to(dst)) for p in dst.rglob("*") if p.is_file()),
        "skipped": skipped,
    }


@app.local_entrypoint()
def warm_start(source: str, target: str) -> None:
    result = copy_warm_start.remote(source, target)
    sys.stdout.write(json.dumps(result, indent=1) + "\n")


@app.local_entrypoint()
def grpo(
    rows: str,
    warm_start: str,
    run_name: str = "tool-decision-grpo-offline-gemma4-26b-a4b-lora-1gpu",
    max_steps: int = 0,
    overrides: str = "",
) -> None:
    """Offline GRPO from `warm_start` (a warm_start target name); check in the log that training starts at step 1
    with the warmup learning rate, i.e. that the reset trainer state was taken."""
    groups = [grpo_row(row) for row in read_rows(rows)]
    if not groups:
        raise SystemExit(f"{rows} holds no group")
    upload(groups, Path(rows).with_name("grpo.dataset.jsonl"), GRPO_PATH)
    fields = [f"--resume_from_checkpoint={{checkpoints}}/{warm_start}/checkpoint-0", *overrides.split()]
    result = train.remote(
        run_name=run_name, max_steps=max_steps, method="grpo/offline", config=GRPO_CONFIG, overrides=fields
    )
    report(result)


@app.local_entrypoint()
def dpo(
    rows: str, run_name: str = "tool-decision-dpo-gemma4-26b-a4b-lora-1gpu", max_steps: int = 0, overrides: str = ""
) -> None:
    pairs = [pair_row(row) for row in read_rows(rows) if row.get("rejected")]
    if not pairs:
        raise SystemExit(f"no row of {rows} carries a rejected answer")
    upload(pairs, Path(rows).with_name("pairs.dataset.jsonl"), PAIRS_PATH)
    result = train.remote(
        run_name=run_name, max_steps=max_steps, method="dpo", config=DPO_CONFIG, overrides=overrides.split()
    )
    report(result)
