"""Samples a model's answers to a tool-decision test file on one Modal GPU, served by Halo's vLLM image.

    modal run competition/train/modal_vllm_eval.py::main --test <test.jsonl> --out-dir <dir> --name <label> \
        [--adapter <run>/<checkpoint>] [--samples 3] [--seed 0] [--system "<prompt>"] [--limit 8]
    modal deploy competition/train/modal_vllm_eval.py      # then spawn_eval.py --app halo-gemma4-tool-decision-vllm

The same job as modal_eval.py, many times faster: the container starts `vllm serve` on the base model, with the
adapter that modal_train.py left on the Modal Volume `halo-runs` loaded as a LoRA module when one is named, and
asks it every item at once through its chat-completions route. Served as the Gemma 4 recipes say: Halo's chat
template, `--moe-backend triton`, the `gemma4` tool-call and reasoning parsers. Thinking is on and no reasoning
effort is stated, as in the training rows. Writes `<out-dir>/<label>.<k>.jsonl`, one file per sample, for score.py;
a call's arguments are JSON text. Needs the Modal secret `huggingface-secret`.
"""

import concurrent.futures
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal

TEMPLATE_DIR = Path(__file__).resolve().parent.parent.parent / "jinja-templates" / "gemma4"
REMOTE_TEMPLATE = "/jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
MOUNT = Path("/mnt/halo")
GPU = "H200"
MODEL = "google/gemma-4-26B-A4B-it"
ADAPTER_NAME = "tool-decision"
PORT = 8000
URL = f"http://127.0.0.1:{PORT}"
MAX_TOKENS = 4096
STARTUP_SECONDS = 1800

app = modal.App("halo-gemma4-tool-decision-vllm")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0")
    .entrypoint([])
    .run_commands('command -v python || ln -s "$(command -v python3)" /usr/local/bin/python')
    .env({"HF_HOME": str(MOUNT / "hf"), "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0"})
)
if modal.is_local():  # the container imports this file from /root, where the checkout's folders do not exist
    image = image.add_local_dir(TEMPLATE_DIR, str(Path(REMOTE_TEMPLATE).parent))

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")


def serve_command(adapter: str) -> list[str]:
    command = [
        "vllm",
        "serve",
        MODEL,
        f"--port={PORT}",
        "--dtype=auto",
        "--gpu-memory-utilization=0.92",
        "--max-model-len=16384",
        "--moe-backend=triton",
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
        "--tool-call-parser=gemma4",
        "--reasoning-parser=gemma4",
        f"--chat-template={REMOTE_TEMPLATE}",
    ]
    if adapter:
        path = MOUNT / "checkpoints" / adapter
        command += ["--enable-lora", "--max-lora-rank=64", f"--lora-modules={ADAPTER_NAME}={path}"]
    return command


def wait_until_healthy(server: subprocess.Popen) -> None:
    """Returns once the server answers /health; raises RuntimeError if it exits or takes too long to start."""
    deadline = time.monotonic() + STARTUP_SECONDS
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vllm serve exited with code {server.returncode} before it was healthy")
        try:
            with urllib.request.urlopen(f"{URL}/health", timeout=5):
                return
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(5)
    raise RuntimeError(f"vllm serve was not healthy after {STARTUP_SECONDS} s")


def ask(item: dict, sample: int, model: str, system: str, seed: int) -> dict:
    """One sampled answer to an item, in the form score.py and select_rows.py read."""
    messages = [{"role": "user", "content": item["question"]}]
    if system:
        messages.insert(0, {"role": "system", "content": system})
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": MAX_TOKENS,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "seed": seed,
    }
    if item["tools"]:
        body["tools"] = item["tools"]
    request = urllib.request.Request(
        f"{URL}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=3600) as response:
            choice = json.load(response)["choices"][0]
    except urllib.error.HTTPError as error:
        return {
            "id": item["id"],
            "sample": sample,
            "error": f"{error.code} {error.read()[:500].decode(errors='replace')}",
        }
    message = choice["message"]
    return {
        "id": item["id"],
        "sample": sample,
        "tool_calls": [
            {"name": call["function"]["name"], "arguments": call["function"]["arguments"]}
            for call in message.get("tool_calls") or []
        ],
        "content": message.get("content") or "",
        "reasoning": message.get("reasoning") or message.get("reasoning_content") or "",
        "finish_reason": choice.get("finish_reason"),
    }


@app.function(image=image, gpu=GPU, volumes={str(MOUNT): volume}, secrets=[hf_secret], timeout=14400)
def sample_answers(
    test: str, name: str, adapter: str, samples: int, system: str, limit: int, batch_size: int, seed: int
) -> dict:
    """Serves the model, asks every item `samples` times with `batch_size` requests in flight, returns the files."""
    items = [json.loads(line) for line in test.splitlines() if line.strip()]
    if limit:
        items = items[:limit]
    log_path = MOUNT / "eval" / name / "vllm.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with log_path.open("w") as log:
        server = subprocess.Popen(serve_command(adapter), stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_until_healthy(server)
            ready = time.monotonic()
            model = ADAPTER_NAME if adapter else MODEL
            jobs = [
                (item, sample, model, system, seed * 1_000_003 + sample * 100_003 + index)
                for index, item in enumerate(items)
                for sample in range(1, samples + 1)
            ]
            with concurrent.futures.ThreadPoolExecutor(batch_size) as pool:
                answers = list(pool.map(lambda job: ask(*job), jobs))
        except RuntimeError:
            log.flush()
            volume.commit()
            return {"returncode": 1, "files": {}, "log_tail": log_path.read_text(errors="replace")[-6000:]}
        finally:
            server.terminate()
    files = {}
    for sample in range(1, samples + 1):
        lines = [answer for answer in answers if answer["sample"] == sample]
        files[f"{name}.{sample}.jsonl"] = "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines)
        (log_path.parent / f"{name}.{sample}.jsonl").write_text(files[f"{name}.{sample}.jsonl"])
    volume.commit()
    failed = sum("error" in answer for answer in answers)
    return {
        "returncode": 1 if failed else 0,
        "files": files,
        "failed_requests": failed,
        "startup_seconds": round(ready - started),
        "sampling_seconds": round(time.monotonic() - ready),
        "log_tail": log_path.read_text(errors="replace")[-3000:] if failed else "",
    }


@app.local_entrypoint()
def main(
    test: str,
    out_dir: str,
    name: str,
    adapter: str = "",
    samples: int = 3,
    system: str = "",
    limit: int = 0,
    batch_size: int = 256,
    seed: int = 0,
) -> None:
    result = sample_answers.remote(Path(test).read_text(), name, adapter, samples, system, limit, batch_size, seed)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for file_name, text in result["files"].items():
        (Path(out_dir) / file_name).write_text(text)
        sys.stdout.write(f"wrote {Path(out_dir) / file_name}: {len(text.splitlines())} lines\n")
    timing = {key: result.get(key) for key in ("startup_seconds", "sampling_seconds", "failed_requests")}
    sys.stdout.write(f"{json.dumps(timing)}\n{result.get('log_tail', '')}\n")
    if result["returncode"] != 0 or not result["files"]:
        raise SystemExit(1)
