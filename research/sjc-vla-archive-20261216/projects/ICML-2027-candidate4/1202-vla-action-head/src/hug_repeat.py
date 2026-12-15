"""Run registered HUGSIM policy-noise replications of a frozen representative."""
import argparse
from pathlib import Path
import subprocess

from final_evaluation import frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=("primary", "control"))
    args = parser.parse_args()
    selection, models = frozen()
    selected = selection["primary_name" if args.arm == "primary" else "control_name"]
    model = next(item for item in models if item["name"] == selected)
    target = Path(f"runtime/transfer_raw1536_final_{args.arm}_strict_upstream_s12")
    driver = "src/transferraw_hugsim.sh"
    if not (target / "protocol.json").is_file():
        subprocess.run([driver, "prepare", "--root", str(target), "--checkpoint", model["checkpoint"],
                        "--policy-module", "continuous_policy", "--feature-width", "1536",
                        "--controllers", "strict_upstream", "--noises", "1", "2"], check=True)
    subprocess.run([driver, "launch", "--root", str(target), "--gpus", "16"], check=True)


if __name__ == "__main__":
    main()
