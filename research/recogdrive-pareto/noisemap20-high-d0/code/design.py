"""Replace only the multi-solution bank in the existing D0-19 training schedule."""
import hashlib, os, json
from pathlib import Path
import numpy as np

root = Path(os.environ["QROOT"])
old = Path(os.environ["P1"])
high = Path(os.environ["HIGH"])
nav = Path(os.environ["NAV8"])
design = old / "design"
table = root / "table"
table.mkdir(exist_ok=True, parents=True)
if not (root / "design").exists():
    (root / "design").symlink_to(design, target_is_directory=True)


def read(p, k):
    return np.load(p / (k + ".npy"), mmap_mode="r")


def save(k, x):
    np.save(table / (k + ".tmp.npy"), x)
    (table / (k + ".tmp.npy")).replace(table / (k + ".npy"))


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


split = read(design, "split")
assert np.array_equal(split, read(high, "split")) and np.array_equal(
    read(nav, "tokens"), read(high, "tokens")
)
rows = np.flatnonzero(split == 0)
assert len(rows) == 85109
label = read(design, "label")
mapped = read(high, "source_id")
y = read(high, "execution")
assert np.array_equal(y, label[mapped])
off = read(high, "offset")
full = read(nav, "offset")
frame = np.repeat(np.arange(len(split), dtype="int32"), np.diff(off))
assert np.all((full[frame] <= mapped) & (mapped < full[frame + 1]))
assert np.all(np.diff(mapped) > 0)
key = frame * 8 + y
order = np.argsort(key, kind="stable")
count = np.bincount(key, minlength=8 * len(split)).reshape(-1, 8)
support = count > 0
ok = support[rows].any(1)
good = rows[ok]
missing = np.flatnonzero(~ok)
assert len(good) == 83327 and len(missing) == 1782 and int(count[rows].sum()) == 2404826
# Preserve every original nonempty slot. Cycle an independently shuffled training-only
# list through the empty slots. No off-bank plan or GT enters training.
dest = np.broadcast_to(rows.astype(np.int32), (200, len(rows))).copy()
perm = np.random.default_rng([19, 8020]).permutation(good)
dest[:, missing] = np.resize(perm, (200, len(missing)))
assert not split[dest].any() and np.array_equal(
    dest[:, ok], np.broadcast_to(good, (200, len(good)))
)
visits = np.bincount(dest.ravel(), minlength=len(split))
assert set(visits[good]) == {204, 205} and not visits[rows[~ok]].any()


def draw(source_rows, offset, class_count, permute, source_map):
    rng = np.random.default_rng([19, 1957])
    cdf = (class_count > 0).cumsum(1) / np.maximum(1, (class_count > 0).sum(1))[:, None]
    starts = np.cumsum(class_count, 1) - class_count
    result = np.empty((200, len(rows)), np.int32)
    for i in range(0, len(rows), 2048):
        idx = source_rows[:, i : i + 2048]
        u = rng.random(idx.shape)
        z = (u[:, :, None] >= cdf[idx]).sum(2)
        sizes = class_count[idx, z]
        pos = (
            offset[idx]
            + starts[idx, z]
            + (rng.random(idx.shape) * sizes).astype("int32")
        )
        chosen = source_map[permute[pos]]
        assert (sizes > 0).all() and np.array_equal(label[chosen], z)
        result[:, i : i + 2048] = chosen
    return result


original = read(design, "select19")
origkey = np.repeat(np.arange(len(split), dtype="int32"), np.diff(full)) * 8 + label
origcnt = np.bincount(origkey, minlength=8 * len(split)).reshape(-1, 8)
mirror = draw(
    np.broadcast_to(rows, (200, len(rows))),
    full,
    origcnt,
    np.argsort(origkey, kind="stable"),
    np.arange(len(label), dtype="int32"),
)
assert np.array_equal(mirror, original)
selected = draw(dest, off, count, order, mapped)
assert (
    np.all((selected >= full[dest]) & (selected < full[dest + 1]))
    and read(high, "keep_full")[selected].all()
)
save("select", selected)
save("support", support)
save("row", dest)
score = read(high.parent, "v1")


def summarize(idx):
    sizes = np.bincount(idx.ravel(), minlength=len(label))
    ix = np.flatnonzero(sizes)
    values = sizes[ix].astype(float) @ score[ix].astype(float) / idx.size
    return dict(
        indices=sha(idx),
        classes=np.bincount(label[idx].ravel(), minlength=8).tolist(),
        unique=len(ix),
        scores=values.tolist(),
    )


manifest = dict(
    seed=19,
    eligible=len(good),
    slots=len(rows),
    absent=len(missing),
    fill_bounds=[204, 205],
    plans=int(count[rows].sum()),
    multi=int((support[good].sum(1) > 1).sum()),
    table=sha(dest),
    support=sha(support),
    original=summarize(original),
    high=summarize(selected),
    common_raw=summarize(original[:, ok]),
    common_high=summarize(selected[:, ok]),
)
print(manifest, flush=True)
(table / "manifest.tmp").write_text(json.dumps(manifest, allow_nan=False, indent=2))
(table / "manifest.tmp").replace(table / "manifest.json")
