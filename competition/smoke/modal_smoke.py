"""Runs the one-GPU Gemma 4 LoRA smoke test on Modal, on the Halo 1.3.0 image's own Halo.

    modal run competition/smoke/modal_smoke.py                 # H200, the default
    modal run competition/smoke/modal_smoke.py --max-steps 3   # shorter

Needs the Modal secret `huggingface-secret` (HF_TOKEN of an account that accepted the Gemma license).
and `wandb-secret` (WANDB_API_KEY; add WANDB_ENTITY to log into a team): the run logs to W&B project halo-ft-gemma.
Prints the run log's tail, the peak GPU memory nvidia-smi saw and the files the run saved; exits 1 if the
run failed or saved no adapter. Outputs stay on the Modal Volume `halo-runs` under /checkpoints.
"""

import subprocess
import sys
import threading
from pathlib import Path

import modal

CONFIG_NAME = "gemma4-26b-a4b-lora-1gpu-smoke.yaml"
REMOTE_CONFIG = f"/smoke/{CONFIG_NAME}"
MOUNT = Path("/mnt/halo")
OUTPUT_DIR = MOUNT / "checkpoints" / "smoke-gemma4-26b-a4b-lora-1gpu"
GPU = "H200"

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
    .add_local_file(Path(__file__).parent / CONFIG_NAME, REMOTE_CONFIG)
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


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


@app.function(
    image=image,
    gpu=GPU,
    volumes={str(MOUNT): volume},
    secrets=[modal.Secret.from_name("huggingface-secret"), modal.Secret.from_name("wandb-secret")],
    timeout=3600,
)
def smoke(max_steps: int = 10) -> dict:
    for subdir in ("hf/datasets", "tmp", "checkpoints"):
        (MOUNT / subdir).mkdir(parents=True, exist_ok=True)

    stop, peak_mib = threading.Event(), [0]
    watcher = threading.Thread(target=_watch_gpu_memory, args=(stop, peak_mib), daemon=True)
    watcher.start()
    run = subprocess.run(
        [
            "halo",
            "launch",
            "sft",
            REMOTE_CONFIG,
            "-n",
            "1",
            f"--output_dir={OUTPUT_DIR}",
            f"--max_steps={max_steps}",
            f"--save_steps={max_steps}",
        ],
        cwd="/workspace",
        check=False,
    )
    stop.set()
    watcher.join()

    log = OUTPUT_DIR / "log" / "run.log"
    saved = sorted(str(p.relative_to(OUTPUT_DIR)) for p in OUTPUT_DIR.rglob("*") if p.is_file())
    volume.commit()
    return {
        "returncode": run.returncode,
        "peak_gpu_memory_mib": peak_mib[0],
        "adapter_saved": any(name.endswith("adapter_model.safetensors") for name in saved),
        "saved_files": saved,
        "log_tail": log.read_text(errors="replace")[-6000:] if log.is_file() else "",
    }


@app.local_entrypoint()
def main(max_steps: int = 10) -> None:
    result = smoke.remote(max_steps=max_steps)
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
