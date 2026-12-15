"""Read deployment-only NavHard cases and validate complete stage groups."""
import argparse
import json
from pathlib import Path

from features_data import NAVHARD_INDEX, read_json


SCORING_INDEX = Path("/mnt/workspace/Qwen-Drive/1126-batch1-baseline/resources/navhard-mapping.json")


class NavHardCases:
    def __init__(self):
        protocol = read_json(NAVHARD_INDEX)
        self.cases = {case["token"]: case for case in protocol["cases"]}
        self.groups = protocol["mapping"]
        if self.groups != list(read_json(SCORING_INDEX).values()):
            raise ValueError("NavHard raw-input order differs from the frozen evaluator mapping")
        membership = [
            token
            for a, b, pairs in self.groups
            for token in (a, b, *(t for pair in pairs for t in pair))
        ]
        if (len(self.cases) != 5912 or len(self.groups) != 225
                or len(membership) != len(self.cases) or set(membership) != self.cases.keys()):
            raise ValueError("Invalid NavHard group membership")
        stage_one = {token for a, b, _ in self.groups for token in (a, b)}
        for token, case in self.cases.items():
            if ((token in stage_one) == case["synthetic"]
                    or len(case["images"]) != 1 or len(case["raw_states"]) != 4
                    or case["history_frame_tokens"][-1] != token):
                raise ValueError(f"Invalid observed input at {token}")

    def group_tokens(self, index):
        first, second, pairs = self.groups[index]
        return [first, second, *(token for pair in pairs for token in pair)]

    def smallest_group(self):
        return min(range(len(self.groups)), key=lambda index: len(self.groups[index][2]))

    def selected_cases(self, group=None):
        tokens = self.cases if group is None else self.group_tokens(group)
        return [self.cases[token] for token in tokens]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-images", action="store_true")
    parser.add_argument("--list-smallest-group", action="store_true")
    args = parser.parse_args()
    source = NavHardCases()
    result = {
        "source": str(NAVHARD_INDEX), "scoring_mapping": str(SCORING_INDEX),
        "groups": len(source.groups), "observations": len(source.cases),
        "original": sum(not row["synthetic"] for row in source.cases.values()),
        "synthetic": sum(row["synthetic"] for row in source.cases.values()),
    }
    if args.check_images:
        missing = [row["token"] for row in source.cases.values() if not Path(row["images"][0]).is_file()]
        result["missing_images"] = missing
    if args.list_smallest_group:
        index = source.smallest_group()
        result["smallest_group"] = {"index": index, "tokens": source.group_tokens(index)}
    print(json.dumps(result, indent=2, allow_nan=False))
    if result.get("missing_images"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
