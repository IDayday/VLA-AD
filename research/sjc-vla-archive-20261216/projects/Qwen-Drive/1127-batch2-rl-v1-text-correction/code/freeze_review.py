"""Seal first-pass decisions and select a deterministic stratified spot sample."""
from hashlib import sha256

from common import WORK, read, write
from status import audit


def main():
    result = audit(initial=True)
    if result["ready"] != result["count"] or result["errors"]:
        raise SystemExit(f"Initial reviews pending ({result['ready']}/{result['count']})")
    directory = WORK / "audit"
    if (directory / "initial.json").is_file():
        raise SystemExit("Initial decisions are already frozen")
    sample = []
    for reviewer in range(1, 9):
        pool = [row for row in result["rows"] if row["reviewer"] == reviewer and row["label"] != "D"]
        pool.sort(key=lambda r: sha256(r["token"].encode()).hexdigest())
        selected = []
        filters = (lambda r: r["status"] == "accepted",
                   lambda r: r["label"] in ("A1", "A2") and r["status"] != "accepted",
                   lambda r: r["label"] == "C",
                   lambda r: r["label"] == "B")
        for condition in filters:
            row = next((r for r in pool if condition(r) and r not in selected), None)
            if row is not None:
                selected.append(row)
        selected.extend([r for r in pool if r not in selected][:4-len(selected)])
        sample.extend(selected)
    write(directory / "sample.json", sample)
    write(directory / "d-cases.json", [row for row in result["rows"] if row["label"] == "D"])
    write(directory / "initial.json", {**result, "source_reviews": {
        row["token"]: read(WORK / row["review_path"]) for row in result["rows"]}})
    print(f"Frozen {len(result['rows'])} reviews, selected {len(sample)} for spot checks and "
          f"{result['labels']['D']} for specialist review")


if __name__ == "__main__":
    main()
