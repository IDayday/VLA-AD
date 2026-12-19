import json, os, sys, pickle, lzma, numpy as np
from pathlib import Path

P = Path(os.environ["P"])
sys.path[:0] = [
    str(P / d)
    for d in ["noisemap19-intent-learning", "code/noisemap19", "code/b14", "code"]
]
from cache8 import _relative, _passed
from maneuvers import classify
import replay

replay.init()
x = dict(np.load(sys.argv[1]))
row = json.loads((Path(os.environ["BANK_ROOT"]) / "meta/train103.json").read_bytes())[
    int(x["i"])
]
p = np.concatenate([x["target"], x["p"].reshape(-1, 8, 3)])
m, w, c = replay.sim(lzma.decompress(replay.metric(row).read_bytes()), p, False)
base = c.ego_state.rear_axle
y = classify(_relative(w, [base.x, base.y, base.heading]))
assert np.array_equal(y[:2], x["z"])
print(
    json.dumps(
        dict(
            request=x["z"].tolist(),
            steps=[-1] + x["steps"].tolist(),
            plan=classify(p).reshape(-1, 2).tolist(),
            tracked=y.reshape(-1, 2).tolist(),
            all_five=_passed(m).reshape(-1, 2).tolist(),
            grad_diff=float(x["grad_diff"]),
        )
    )
)
