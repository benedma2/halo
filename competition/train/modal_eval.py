"""Samples a model's answers to a tool-decision test file on one Modal GPU, with plain transformers.

    modal run competition/train/modal_eval.py::main --test <test.jsonl> --out-dir <dir> --name <label> \
        [--adapter <run>/<checkpoint>] [--samples 3] [--seed 0] [--system "<prompt>"] [--limit 8]

Runs scripts/benchmarks/tool_decision/run_local.py in the Halo 1.3.0 image, with Halo's Gemma 4 chat template,
on the base model or on the base model with an adapter that modal_train.py left on the Modal Volume `halo-runs`
(`--adapter tool-decision-v1-gemma4-26b-a4b-lora-1gpu/checkpoint-230`). Writes `<out-dir>/<label>.<k>.jsonl`, one
file per sample, for score.py. Needs the Modal secret `huggingface-secret`.
"""

import subprocess
import sys
from pathlib import Path

import modal

BENCHMARK_DIR = Path(__file__).resolve().parent.parent.parent / "scripts" / "benchmarks" / "tool_decision"
REMOTE_BENCHMARK = "/eval/tool_decision"
MOUNT = Path("/mnt/halo")
GPU = "H200"
MODEL = "google/gemma-4-26B-A4B-it"
CHAT_TEMPLATE = "/workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja"

app = modal.App("halo-gemma4-tool-decision-eval")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": str(MOUNT / "hf"), "TMPDIR": str(MOUNT / "tmp"), "HALO_IN_CONTAINER": "1"})
)
if modal.is_local():  # the container imports this file from /root, where the checkout's folders do not exist
    image = image.add_local_dir(BENCHMARK_DIR, REMOTE_BENCHMARK, ignore=["__pycache__", "results", "data"])

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")


@app.function(image=image, gpu=GPU, volumes={str(MOUNT): volume}, secrets=[hf_secret], timeout=14400)
def sample_answers(
    test: str, name: str, adapter: str, samples: int, system: str, limit: int, batch_size: int, seed: int
) -> dict:
    """Runs run_local.py on a test file's text and returns each sample file's text, with the run's exit code."""
    work = MOUNT / "eval" / name
    work.mkdir(parents=True, exist_ok=True)
    (work / "test.jsonl").write_text(test)
    command = [
        sys.executable,
        f"{REMOTE_BENCHMARK}/run_local.py",
        f"--model={MODEL}",
        f"--chat-template={CHAT_TEMPLATE}",
        f"--test={work / 'test.jsonl'}",
        f"--out={work / name}",
        f"--samples={samples}",
        f"--batch-size={batch_size}",
        f"--seed={seed}",
    ]
    if adapter:
        command.append(f"--adapter={MOUNT / 'checkpoints' / adapter}")
    if system:
        command.append(f"--system={system}")
    if limit:
        command.append(f"--limit={limit}")
    run = subprocess.run(command, cwd="/workspace", check=False)
    files = {path.name: path.read_text() for path in sorted(work.glob(f"{name}.*.jsonl"))}
    volume.commit()
    return {"returncode": run.returncode, "files": files}


@app.local_entrypoint()
def main(
    test: str,
    out_dir: str,
    name: str,
    adapter: str = "",
    samples: int = 3,
    system: str = "",
    limit: int = 0,
    batch_size: int = 16,
    seed: int = 0,
) -> None:
    result = sample_answers.remote(Path(test).read_text(), name, adapter, samples, system, limit, batch_size, seed)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for file_name, text in result["files"].items():
        (Path(out_dir) / file_name).write_text(text)
        sys.stdout.write(f"wrote {Path(out_dir) / file_name}: {len(text.splitlines())} lines\n")
    if result["returncode"] != 0 or not result["files"]:
        raise SystemExit(1)
