from common19 import *
from collections import defaultdict

last = Path(os.environ["LAST"])
co = get(last / "acohort.json")


def blocks():
    out = []
    for f in ["fit", "pilot"]:
        d = defaultdict(list)
        for r in samples[f]:
            d[group(r)].append(r)
        out.extend(d[g][:2] for g in sorted(d) if len(d[g]) >= 2)
    assert len(set(group(x[0]) for x in out)) >= 64
    return list(zip(out[:32], out[32:64]))


def key(*a):
    return int.from_bytes(
        hashlib.sha256(json.dumps(["gr19", *a]).encode()).digest()[:8], "little"
    )


def tape(rows, stream, teacher=True, g=16):
    def sample(i, n, role):
        return np.stack(
            [
                np.random.default_rng(
                    key(group(r), r["token"], stream, j, i, role)
                ).standard_normal((8, 3), dtype=np.float32)
                for r in rows
                for j in range(n)
            ]
        )

    return [sample(i, g, "actor") for i in range(6)] + (
        [sample(i, 1, role) for role in ("il", "bc") for i in range(6)]
        if teacher
        else []
    )


if __name__ == "__main__":
    print(len(blocks()), co.keys(), len(co["eval"]))
