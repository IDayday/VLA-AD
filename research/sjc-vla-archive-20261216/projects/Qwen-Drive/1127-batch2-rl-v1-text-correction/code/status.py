"""Audit review ownership, submitted corrections and final decisions."""
from collections import Counter
import argparse

from common import WORK, read, write

LABELS = ("A1", "A2", "B", "C", "D")


def audit(*, initial=False):
    expected = read(WORK / "population.json")["tokens"]
    coverage = {}
    errors = []
    labels, outcomes = Counter(), Counter()
    rows = []
    for i in range(1, 9):
        assigned = read(WORK / "assignments" / f"{i}.json")
        actual = 0
        directory = WORK / "reviews" / str(i)
        paths = {path.stem: path for path in directory.glob("*.json")}
        if set(paths) - set(assigned):
            errors.append(f"reviewer {i} wrote outside assignment")
        for token in assigned:
            if token in coverage:
                raise ValueError(f"Overlapping assignments for {token}")
            coverage[token] = i
            if token not in paths:
                continue
            path = paths[token]
            if not initial:
                for review in ("d", "spot"):
                    revised = WORK / "adjudication" / review / f"{token}.json"
                    if revised.is_file():
                        path = revised
                        break
            row = read(path)
            label = row.get("label")
            try:
                assert row["token"] == token and label in LABELS and row["evidence"]
                target = WORK / "requests" / token
                attempts = {p.parent.name: read(p) for p in target.glob("[1-9]/decision.json")}
                submitted = {p.parent.name for p in target.glob("[1-9]/request.json")}
                winners = {num for num, receipt in attempts.items() if receipt["status"] == "accepted"}
                selected = row.get("selected_attempt")
                amended = path != paths[token]
                if label in ("A1", "A2"):
                    assert submitted and submitted == attempts.keys() and all(d["status"] != "error" for d in attempts.values())
                    if selected is not None:
                        assert str(selected) in winners
                    elif winners:
                        assert amended and row.get("outcome")
                    assert winners or len(attempts) == 9 or row.get("outcome")
                else:
                    reclassified = amended or row.get("prior_label") in ("A1", "A2")
                    assert selected is None and (not submitted or (reclassified and submitted == attempts.keys()))
            except (AssertionError, KeyError) as exc:
                errors.append(f"{i}/{token} has an incomplete review or missing action receipt ({exc})")
                continue
            if label not in ("A1", "A2"):
                status = "classified"
            elif selected is not None:
                status = "accepted"
            elif winners:
                status = "excluded"
            else:
                states = {receipt["status"] for receipt in attempts.values()}
                status = next(state for state in ("partial", "ineffective", "worse") if state in states)
            labels[label] += 1
            outcomes[status] += 1
            actual += 1
            rows.append({"token": token, "reviewer": i, "label": label, "status": status,
                         "selected_attempt": str(selected) if selected is not None else None,
                         "review_path": str(path.relative_to(WORK))})
    if set(coverage) != set(expected):
        raise ValueError("Assignments do not match frozen population")
    results = {"count": len(expected), "ready": len(rows), "labels": labels, "outcomes": outcomes,
               "errors": errors, "rows": rows}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    result = audit()
    print({k: v for k, v in result.items() if k != "rows"}, flush=True)
    if args.publish:
        if result["ready"] != result["count"] or result["errors"]:
            raise SystemExit("Outstanding cases or evidence gaps")
        write(WORK / "acceptance.json", {"status": "accepted", **result})
