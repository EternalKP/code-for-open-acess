from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent


def run(script: str, *args: str) -> None:
    print("\n" + "=" * 78 + f"\nRUN {script}\n" + "=" * 78, flush=True)
    subprocess.run([sys.executable, str(CODE / script), *args], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--skip-build", action="store_true")
    args = ap.parse_args()
    if not args.skip_build:
        run("build_sequences.py")
    run("train_dynamic.py", "--jobs", str(args.jobs))
    run("summarize_results.py")
    run("extreme_and_subgroup.py")
    run("build_external_test.py")
    run("external_validation.py")
    run("make_workbook.py")


if __name__ == "__main__":
    main()
