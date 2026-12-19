"""Evaluate posterior-averaged raw denoising responses at matched inputs."""
import os, sys, torch, json, time, numpy as np
from pathlib import Path
from curve import read, inputs, cohort
from intent_model import request, create
from scan import AB, offs, label, plan, group, split, root, design
from bank_scan import norm_odo
from condition_gap import condition_gap

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
rank = int(sys.argv[1])
out = Path(sys.argv[2])
arm = sys.argv[3]
ck = sys.argv[4]
out.mkdir(parents=True, exist_ok=True)
times = sorted(
    {
        0,
        5,
        9,
        10,
        15,
        20,
        40,
        60,
        80,
        99,
        json.loads((root / "official256.json").read_text())["peak_t"],
    }
)
tokens, selected = cohort()
support = np.load(design / "support.npy")
# One multi-witness example per independent held-out log, priority fixed by sample order.
pick = {}
for i, fold, turn in selected:
    if fold == 2 and not turn and support[i].sum() >= 2:
        pick.setdefault(int(group[i]), i)
if rank >= len(pick):
    sys.exit(0)
actor = create(arm, "stage2")
actor.load_state_dict(
    {
        k.removeprefix("agent."): v
        for k, v in torch.load(ck, weights_only=False, map_location="cpu")[
            "state_dict"
        ].items()
    },
    strict=True,
)
h = actor.cuda().eval().action_head


@torch.no_grad()
def audit(i):
    x = read(i, str(tokens[i]))
    ctx = h._prepare_dit_context(
        x["last_hidden_state"], inputs(x), training=False, allow_target_tokens=False
    )

    def predict(u, t, z):
        ids = torch.as_tensor(z, dtype=torch.long, device="cuda").repeat(len(u))
        batch = torch.as_tensor(
            u, device="cuda", dtype=torch.float32
        ).repeat_interleave(len(z), dim=0)
        ans = []
        for b in range(0, len(ids), 32):
            ut = batch[b : b + 32]

            def expand(v):
                return v.expand(len(ut), *v.shape[1:])

            c = {
                k: expand(v) if torch.is_tensor(v) and v.ndim and v.shape[0] == 1 else v
                for k, v in ctx.items()
            }
            a = inputs({k: expand(v) for k, v in x.items()})
            with request(ids[b : b + 32]):
                pred = h._denoise_model_output(
                    ut, torch.full((len(ut),), t, dtype=torch.long, device="cuda"), c, a
                )
                ans.append(pred.float())
        return torch.cat(ans).reshape(len(u), len(z), 8, 3).cpu().numpy()

    a, b = offs[i : i + 2]
    return condition_gap(
        norm_odo(plan[a:b]),
        label[a:b],
        AB,
        times=times,
        draws=256,
        batch=256,
        seed=1900 + rank,
        predict=predict,
    )["steps"]


start = time.time()
result = audit(list(pick.values())[rank])
(out / f"{rank}.json").write_text(json.dumps(result, allow_nan=False))
print(len(pick), time.time() - start)
