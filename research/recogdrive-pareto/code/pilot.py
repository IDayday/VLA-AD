"""Matched 20-candidate DSW design. Preserve the first 16 independent candidates."""

from pathlib import Path
import sys, os, fcntl, time, json, hashlib

R = Path(__file__).resolve().parent
assert len(sys.argv) == 2 and sys.argv[1] in [
    "A0B0",
    "A1B0",
    "A0B1",
    "A1B1",
    "T1B0",
    "T1B1",
]
H = R / ("split15" if sys.argv[1].startswith("T") else "factor15")
sys.path[:0] = [str(H), str(R / "src")]
sys.path.insert(0, str(R / "unity14"))
sys.path.insert(0, str(R / "b14"))
os.chdir(R / "b14")
from il87_common import verify, make_e170, WEIGHT
from il87_control_train import Combined, native, setup
from core import torch, np, write
import train103 as t
import il87_pairs as pairs
from reflect import reflect

sys.path.insert(0, str(R / "findings15"))
from design import draw, ARMS, FactorObjective, gate

KEYS = list(ARMS)


def sample(arm, m, r, seed):
    return draw(m, arm, r, seed, "cuda:0")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(arm, out):
    verify()
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed = 12139900
    indices = t.schedule(0)[:64]
    assert len(set(indices.ravel())) == 4096
    rows = json.loads((R / "meta/train103.json").read_text())
    choice = dict(
        arm=arm,
        train_updates=64,
        initial="E170",
        seed=seed,
        lr=t.recipe(0)[0],
        batch=64,
        slots=16,
        native=16,
        scored=20,
        pg=20,
        extra=4,
        flags=list(ARMS[arm]),
        source=digest(R / "meta/train103.json"),
        ids=hashlib.sha256(indices.tobytes()).hexdigest(),
        code={
            p.name: digest(p)
            for p in [
                Path(__file__),
                R / "unity14/reflect.py",
                H / "design.py",
                R / "findings15/rules.py",
                R / "b14/triad_policy.py",
                R / "b14/triad_kernel.py",
                Path(pairs.__file__),
                Path(t.__file__),
                R / "b14/il87_control_train.py",
            ]
        },
    )
    p = out / "protocol.json"
    if p.exists():
        assert json.loads(p.read_text()) == choice
    else:
        write(p, choice)
    dest = out / "resume.pt"
    torch.manual_seed(seed)
    m = make_e170([], "cuda:0").train()
    m.old_policy.eval()
    setup(m)
    obj = FactorObjective(m)
    pars = [u for u in m.parameters() if u.requires_grad]
    opt = torch.optim.AdamW(
        pars, lr=t.recipe(0)[0], weight_decay=0.0001, betas=(0.9, 0.95), foreach=False
    )
    start = t.resume(m, opt, dest, arm, choice)
    frozen = m.old_policy.feature_encoder.weight.detach().clone()
    print(time.ctime(), arm, start, "of 64", flush=True)
    for k in range(start + 1, 65):
        tic = time.monotonic()
        opt.zero_grad(set_to_none=True)
        stats = []
        total = 0.0
        for rank in range(16):
            for j in range(4):
                ix = int(indices[k - 1, j, rank])
                s = seed + (k - 1) * 64 + j * 16 + rank
                o = sample(arm, m, rows[ix], s)
                if k == 1 and j == rank == 0:
                    other = native(m, rows[ix], s, "cuda:0")
                    assert torch.allclose(o["s"][:16], other["s"], rtol=0, atol=0.0001)
                    assert torch.allclose(o["p"][:16], other["p"], rtol=0, atol=0.0001)
                    print(
                        "Matched first sixteen native plans and scores", arm, flush=True
                    )
                    del other
                torch.manual_seed(s + 1500000)
                loss, v = obj(o)
                assert torch.isfinite(loss) and torch.isfinite(v).all()
                (loss / 64).backward()
                total += float(loss) / 64
                stats.append(v.detach().cpu())
                del o, loss, v
            if (rank + 1) % 4 == 0:
                print(
                    arm,
                    k,
                    rank + 1,
                    "/16",
                    round(time.monotonic() - tic, 1),
                    flush=True,
                )
        gn = torch.nn.utils.clip_grad_norm_(
            pars, 1.0, error_if_nonfinite=True, foreach=False
        )
        assert float(gn) > 0 and all(p.grad is None for p in m.old_policy.parameters())
        opt.step()
        assert torch.equal(frozen, m.old_policy.feature_encoder.weight)
        diag = torch.stack(stats).mean(0).tolist()
        if k == 1:
            assert abs(diag[3]) < 1e-4
            assert abs(diag[9] - 80.0) < 1.0e-5 and diag[13] > 0
        record = dict(
            arm=arm,
            step=k,
            time=time.ctime(),
            elapsed=time.monotonic() - tic,
            loss=total,
            gn=float(gn),
            stats=diag,
        )
        if k == 1 or k % 4 == 0:
            t.save_state(m, opt, dest, arm, k, choice)
        write(out / f"update_{k:03d}.json", record)
        write(out / "progress.json", record)
        print("updated", record, flush=True)
    check = {
        k: v.detach().cpu()
        for k, v in m.state_dict().items()
        if not k.startswith("old_policy.")
    }
    assert len(check) == 347
    torch.save(
        dict(
            global_step=64,
            arm=arm,
            state_dict={"agent.action_head." + k: v for k, v in check.items()},
        ),
        out / "actor.tmp",
    )
    (out / "actor.tmp").replace(out / "actor.ckpt")
    write(
        out / "trained.json",
        dict(step=64, arm=arm, state="COMPLETE", actor=digest(out / "actor.ckpt")),
    )


if __name__ == "__main__":
    arm = sys.argv[1]
    assert arm in KEYS
    out = H / "runs" / arm
    out.mkdir(parents=True, exist_ok=True)
    with (out / "train.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (out / "trained.json").exists():
            main(arm, out)
