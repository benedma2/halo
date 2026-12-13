"""Runs the one-command tool-decision eval on one Modal GPU, as a rerun would: in the Halo image, from /workspace.

    modal deploy competition/train/modal_evaluate.py
    modal run competition/train/modal_evaluate.py::main [--adapter <Hub repo>] [--seed 0] [--limit 16]

The command is `python scripts/benchmarks/tool_decision/evaluate.py [--adapter ...] --seed N`, with the checkout's
benchmark folder placed where a clone has it. The answers and the score stay on the Modal Volume `halo-runs` under
/eval/command. The Modal secret `huggingface-secret` is attached only so that an adapter repo that is still
private can be read; the command itself needs no token.
"""

import subprocess
import sys
import time
from pathlib import Path

import modal

BENCHMARK = "scripts/benchmarks/tool_decision"
BENCHMARK_DIR = Path(__file__).resolve().parent.parent.parent / BENCHMARK
MOUNT = Path("/mnt/halo")
OUT = MOUNT / "eval" / "command"
GPU = "H200"

app = modal.App("halo-gemma4-tool-decision-evaluate")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": str(MOUNT / "hf"), "TMPDIR": str(MOUNT / "tmp"), "HALO_IN_CONTAINER": "1"})
)
if modal.is_local():  # the container imports this file from /root, where the checkout's folders do not exist
    image = image.add_local_dir(BENCHMARK_DIR, f"/workspace/{BENCHMARK}", ignore=["__pycache__", "results"])

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")


@app.function(image=image, gpu=GPU, volumes={str(MOUNT): volume}, secrets=[hf_secret], timeout=14400)
def evaluate(adapter: str, seed: int, limit: int, batch_size: int) -> dict:
    """Runs evaluate.py and returns its exit code, its seconds and the files it wrote."""
    command = [sys.executable, f"{BENCHMARK}/evaluate.py", f"--seed={seed}", f"--out={OUT}"]
    command += [f"--batch-size={batch_size}"]
    if adapter:
        command.append(f"--adapter={adapter}")
    if limit:
        command.append(f"--limit={limit}")
    started = time.monotonic()
    run = subprocess.run(command, cwd="/workspace", check=False)
    seconds = round(time.monotonic() - started)
    stem = f"{adapter.rstrip('/').split('/')[-1] if adapter else 'base'}.seed{seed}"
    files = {path.name: path.read_text() for path in sorted(OUT.glob(f"{stem}.*")) if path.suffix != ".log"}
    volume.commit()
    return {"returncode": run.returncode, "seconds": seconds, "command": " ".join(command[1:]), "files": files}


@app.local_entrypoint()
def main(adapter: str = "", seed: int = 0, limit: int = 0, batch_size: int = 128, out_dir: str = "") -> None:
    result = evaluate.remote(adapter, seed, limit, batch_size)
    sys.stdout.write(f"{result['command']}: exit {result['returncode']}, {result['seconds']} s\n")
    for file_name, text in result["files"].items():
        if out_dir:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            (Path(out_dir) / file_name).write_text(text)
        if file_name.endswith(".score.json"):
            sys.stdout.write(text)
    if result["returncode"] != 0:
        raise SystemExit(1)
