"""Build the paired normalized variant from the sealed primary source. No edit in place."""

import argparse
from pathlib import Path
import hashlib


def make(base, target):
    assert target.resolve() != base.resolve()
    target.mkdir(exist_ok=True, parents=True)

    def transform(file, digest, edits):
        old = (base / file).read_bytes()
        assert hashlib.sha256(old).hexdigest() == digest
        text = old.decode()
        for match, replacement in edits:
            assert text.count(match) == 1, match
            text = text.replace(match, replacement)
        compile(text, file, "exec")
        return text

    training = transform(
        "train_pairs.py",
        "051a425d4737f63b7f5abb9957a62c0b8007d0afdc454d491a53b38e979c7bd4",
        [
            ("draw, batches, update", "draw, batches, gradient"),
            (
                "    d = draw(w, x, b, seed, j)",
                "    seed += 1_000_003\n    d = draw(w, x, b, seed, j)",
            ),
            (
                "        baseline=0.7,",
                '        baseline="group",\n        stabilizer=0.0001,\n        sample_offset=1000003,',
            ),
            (
                "                    grad, after = update(x[idx], b[idx], w, d, table)",
                """                    r = table[..., 0] * table[..., 7]
                    adv = (r - r.mean(-1, keepdims=True)) / (r.std(-1, keepdims=True) + 0.0001)
                    grad = gradient(x[idx], d["p"], d["z"], d["iw"] * adv)
                    after = w + 0.1 * grad
                    assert np.isfinite(after).all()""",
            ),
        ],
    )
    audit = transform(
        "audit_training.py",
        "9a2270572e68b6ae98fb2008681f665e0ce2fbbd7f63da1b8b39bb612f52d85b",
        [
            (
                "    ids, pi = inputs(epoch)",
                '    assert cfg["baseline"]=="group" and cfg["stabilizer"]==1e-4 and cfg["sample_offset"]==1000003\n    ids, pi = inputs(epoch)',
            ),
            (
                "            g = (",
                """            centered=reward-reward.mean(axis=3,keepdims=True)
            adv=centered/(np.sqrt((centered**2).mean(axis=3,keepdims=True))+.0001)
            g = (""",
            ),
            ("local, qimp * (reward - 0.7), direction", "local, qimp * adv, direction"),
            (
                "            hit = z == y",
                """            fixed=np.einsum("tnf,tank,tankz->tafz",local,qimp*(reward-.7),direction)/256
            centred_g=np.einsum("tnf,tank,tankz->tafz",local,qimp*centered,direction)/256
            def similarity(a,b):
                den=np.linalg.norm(a,axis=(-1,-2))*np.linalg.norm(b,axis=(-1,-2))
                assert (den>1e-14).all()
                return np.clip((a*b).sum((-1,-2))/den,-1.,1.)
            hit = z == y""",
            ),
            (
                "                score90=useful,",
                """                score90=useful,
                fixed_cosine=similarity(g,fixed),
                centered_cosine=similarity(g,centred_g),
                fixed_norm=np.linalg.norm(fixed,axis=(-1,-2)),
                relative_clip=np.zeros_like(qimp),""",
            ),
        ],
    )
    for file, src in [
        ("train_pairs.py", training),
        ("audit_training.py", audit),
        ("protocol.md", (base / "relative.md").read_text()),
    ]:
        out = target / file
        if out.exists():
            assert out.read_text() == src
        else:
            out.write_text(src)
        print(file, hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("target", type=Path)
    make(Path(__file__).resolve().parent, p.parse_args().target)
