"""Use the verified inference-only actor for the frozen causal-prefix intervention."""

import argparse

import hug_counterfactual as counterfactual


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("probe", "expand"))
    args = parser.parse_args()
    counterfactual.HOME = counterfactual.HOME / "isolated"
    counterfactual.launch(args.action)
