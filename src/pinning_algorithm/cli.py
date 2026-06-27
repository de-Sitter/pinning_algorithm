from __future__ import annotations

import argparse
import json
from pathlib import Path

from .workflow_runner import run_workflow


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pinning-workflow")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="run the VASP/Wannier directory workflow")
    run_parser.add_argument("config", type=Path, help="workflow YAML file")
    run_parser.add_argument("--output", type=Path, required=True, help="output directory for summary files")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        summary = run_workflow(args.config, args.output)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    raise ValueError(f"Unhandled command {args.command!r}.")


if __name__ == "__main__":
    raise SystemExit(main())

