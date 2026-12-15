"""Use the measured native Qwen prefill concurrency for frozen observation extraction."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", nargs="+", required=True, choices=("TRAIN", "TUNE", "TEST", "NAVHARD"))
    args = parser.parse_args()
    gate = json.loads(Path("runtime/qwen_native_tiles_parallel_receipt.json").read_text())
    if gate["passed"] is not True or gate["chosen_processes"] not in (1, 2):
        raise ValueError("Native VLM extraction did not pass the hardware and identity checks")
    if not all(item["bitwise"] for item in gate["parity"].values()):
        raise ValueError("The registered DSW and 16-device references disagree")
    subprocess.run([sys.executable, "-u", "-B", "src/qwen_native_pack.py", "launch", "--plan",
                    "runtime/qwen_native_tiles_full_plan", "--out", "runtime/qwen_native_tiles_features",
                    "--split", *args.split, "--gpus", "16", "--processes", str(gate["chosen_processes"]),
                    "--verify-weights"], check=True)


if __name__ == "__main__":
    main()
