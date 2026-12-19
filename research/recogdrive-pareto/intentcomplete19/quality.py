"""Sensitivity to stricter filters on the new V1 records, keeping the frozen V2 set intact."""

from dataset import *


def report(root=ROOT):
    ds = NavTrain8(root=root, split="navtrain_all")
    out = {}
    steps = np.diff(ds.array("offset"))
    row = np.repeat(np.arange(len(ds)), steps)
    for quality in ["complete", "motion", "five", "filtered", "strict_v2"]:
        active = (
            np.ones(len(row), bool)
            if quality == "complete"
            else ds.array("kind") == 1
            if quality == "strict_v2"
            else ds.array(quality)
        )
        count = np.bincount(row[active], minlength=len(ds))
        labels = ds.array("intent")[active]
        table = np.zeros((len(ds), 8), bool)
        table[row[active], labels] = True
        out[quality] = dict(
            plans=int(active.sum()),
            nonempty=int((count > 0).sum()),
            at_least_two=int((count >= 2).sum()),
            multi_class=int((table.sum(1) >= 2).sum()),
            classes=np.bincount(labels, minlength=8).tolist(),
        )
    return out


if __name__ == "__main__":
    stats = report()
    print(json.dumps(stats, indent=2))
    summary = json.loads((ROOT / "READY.json").read_text())
    for k, ref in [
        ("complete", summary["splits"]["navtrain_all"]),
        ("filtered", summary["filtered"]),
        ("strict_v2", summary["strict_v2"]),
    ]:
        for m in ["plans", "nonempty", "at_least_two", "multi_class"]:
            assert stats[k][m] == ref[m]
    assert (
        stats["complete"]["plans"] - stats["motion"]["plans"]
        == summary["added"]["count"] - summary["added"]["both_pass"]
    )
