"""Starts a tool-decision eval on the deployed Modal app, or collects one, without a client that has to stay up.

    modal deploy competition/train/modal_eval.py          # or modal_vllm_eval.py, with --app <its app name>
    python competition/train/spawn_eval.py [--app <name>] start --test <test.jsonl> --name <label> [--adapter <run>/<checkpoint>] \
        [--seed 0] [--samples 1] [--system "<prompt>"]
    python competition/train/spawn_eval.py collect --call <call id> --out-dir <dir>

`modal run` stops its app when the launching machine sleeps or loses its connection. A deployed app does not:
`start` prints the id of the call it queued and returns, and `collect` writes the sample files once the call is
done, or says that it is still running. The files also stay on the Modal Volume `halo-runs` under /eval/<label>.
"""

import argparse
import sys
from pathlib import Path

import modal

APP = "halo-gemma4-tool-decision-eval"


def main() -> None:
    parser = argparse.ArgumentParser(description="Start or collect a tool-decision eval on the deployed Modal app.")
    parser.add_argument("--app", default=APP, help="the deployed app: modal_eval.py's, or modal_vllm_eval.py's")
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start")
    start.add_argument("--test", type=Path, required=True)
    start.add_argument("--name", required=True)
    start.add_argument("--adapter", default="")
    start.add_argument("--samples", type=int, default=1)
    start.add_argument("--system", default="")
    start.add_argument("--limit", type=int, default=0)
    start.add_argument("--batch-size", type=int, default=128)
    start.add_argument("--seed", type=int, default=0)
    collect = commands.add_parser("collect")
    collect.add_argument("--call", required=True)
    collect.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "start":
        function = modal.Function.from_name(args.app, "sample_answers")
        call = function.spawn(
            args.test.read_text(),
            args.name,
            args.adapter,
            args.samples,
            args.system,
            args.limit,
            args.batch_size,
            args.seed,
        )
        sys.stdout.write(f"{args.name} {call.object_id}\n")
        return

    try:
        result = modal.FunctionCall.from_id(args.call).get(timeout=0)
    except TimeoutError:
        sys.stdout.write(f"{args.call} still running\n")
        raise SystemExit(2) from None
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for file_name, text in result["files"].items():
        (args.out_dir / file_name).write_text(text)
        sys.stdout.write(f"wrote {args.out_dir / file_name}: {len(text.splitlines())} lines\n")
    timing = {key: result[key] for key in ("startup_seconds", "sampling_seconds", "failed_requests") if key in result}
    if timing:
        sys.stdout.write(f"{timing}\n")
    if result["returncode"] != 0 or not result["files"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
