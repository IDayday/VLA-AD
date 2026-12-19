"""Trace the two upstream sources through the common V1 F gate and cross-library deduplication."""
from assemble import *
import cache8


def describe(split):
    rows = cache8.load(split)
    info = mf.prepare(rows)
    for r in rows:
        i = int(r["row"]["idx"])
        with np.load(Path(os.environ["LAST"]) / "roads" / f"{i}.npz") as a:
            src = a["source"]
            assert src[-1] == 2
            r["raw_source"] = src[:-1]
            r["pass_source"] = src[(src != 2) & a["F"]]
            r["kept_source"] = r["pass_source"][r["ids"]]
    result = {}
    for layer in ("all", "natural", "turn_only"):
        z = [r for r in rows if layer == "all" or r["natural"] == (layer == "natural")]
        sources = {}
        for source, name in enumerate(["navsim", "drivesta"]):
            sources[name] = {
                tag: dict(
                    frames=sum((r[tag + "_source"] == source).any() for r in z),
                    total=sum((r[tag + "_source"] == source).sum() for r in z),
                )
                for tag in ("raw", "pass", "kept")
            }
        support = np.stack([r["support"] for r in z])
        ids = np.array([r["log"] for r in z])
        result[layer] = dict(
            frames=len(z),
            logs=len(set(ids)),
            classes=support.sum(0),
            class_logs=[len(set(ids[v])) for v in support.T],
            hist=np.bincount(support.sum(1), minlength=9),
            sources=sources,
            plans=sum(len(r["ids"]) for r in z),
        )
    write(release / (split + "-archive.json"), result)
    print(split, result["natural"])


if __name__ == "__main__":
    for split in sys.argv[1:]:
        describe(split)
