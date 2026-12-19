"""Apply the locked cohort selector only to log groups outside both old lists."""

from pathlib import Path
import os

p = Path(os.environ["K"]).parent / "code/noisemap19/cohort.py"
s = p.read_text()


def substitute(a, b):
    global s
    assert s.count(a) == 1
    s = s.replace(a, b)


substitute(
    "D = Path(__file__).resolve().parent\nR = D.parent",
    """D=Path(os.environ['RUN_ROOT'])/'extra'
D.mkdir(exist_ok=False)
R=Path(os.environ['BANK_ROOT'])""",
)
substitute(
    "rng = np.random.default_rng(20261219)\norder = rng.permutation(n)[:6144].tolist()",
    """old=Path(os.environ['NOISE_INPUT'])
log=lambda r:r['log'].rsplit('_',2)[0]
seen={log(r)for name in ['random','paired'] for r in load(old/(name+'.json'))}
order=np.random.default_rng(19190).permutation([i for i,r in enumerate(rows) if log(r) not in seen]).tolist()""",
)
substitute("len(kept) == 2048", "len(kept) == 256")
substitute("len(kept) >= 512", "len(kept) > 0")
substitute(
    '(D / "cohort.json").write_text',
    """stats.update(extra_groups=len({log(r)for r in kept}),excluded_groups=len(seen))
(D / "cohort.json").write_text""",
)
exec(compile(s, str(p), "exec"))
