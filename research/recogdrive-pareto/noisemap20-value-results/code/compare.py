"""Same scenes, seeds and orders in both planners. Report paired differences of improvements."""
from discovery import *

a, b = [dict(np.load(ROOT / "pool" / tag / "scored.npz")) for tag in ["D0", "neg"]]
np.testing.assert_array_equal(a["row"], b["row"])
np.testing.assert_array_equal(a["keys"], b["keys"])
ids = a["row"][128:]
logs = GROUP[ids]
pi = a["pi"][128:].astype(float)
pi /= pi.sum(1, keepdims=True)
r = pi.argmax(1)
out = {}
for name in ["guided", "top3", "top3_confirm", "equal", "iid"]:

    def run(d):
        trials = [analyze(d["y"][128:], pi, r, 16, name, 1119 + j) for j in range(4)]
        return {
            k: np.mean([u[k] for u in trials], 0)
            for k in [
                "pool",
                "first_rate",
                "gain_R",
                "R",
                "gain_F",
                "gain_W",
                "gain_WS",
                "gain_W90",
                "discovery",
                "regret",
                "harm",
            ]
        }

    out[name] = ci(change(run(a), run(b)), logs)
print(out["guided"]["gain_R"], out["guided"]["R"])
dump(ROOT / "interaction.json", out)
