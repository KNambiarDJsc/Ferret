"""Subprocess entry point used by `ferret smoke <script>` and `ferret monitor -- python <script>`.

Runs a target script as `__main__` inside a `monitor()` context, in a fresh
process, so the CLI can observe a real training script's optimizer.step() calls
without requiring the script to import or cooperate with Ferret at all.

    python -m ferret.runtime.bootstrap <script.py> --output-dir DIR [--max-steps N] [-- script args...]
"""

from __future__ import annotations

import argparse
import runpy
import sys


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    parser = argparse.ArgumentParser(prog="ferret.runtime.bootstrap")
    parser.add_argument("script")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("script_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    from ferret.runtime.monitor import monitor

    script_args = args.script_args
    if script_args and script_args[0] == "--":
        script_args = script_args[1:]
    sys.argv = [args.script] + script_args

    with monitor(output_dir=args.output_dir, max_steps=args.max_steps):
        runpy.run_path(args.script, run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
