"""Verify the repair on the three failed lanes and an already accepted fixture."""
from infer_stable import Runner
from prepare import MAIN, WORK, read, write
from score_campaign import score_case

runner = Runner()
cases = read(WORK/"cases.json")
oracle = read(WORK/"dsw/rank-0.json")["rows"]
saved = {}
name = "105-end-96-covariance-1.5"
for token in ("767ad0fc424e5e2d", "affce8ee5b3d53ad", "00d9383a3dc05530"):
    case = cases[token]
    inputs = runner.scene(case)
    with runner.visit():
        output = runner.run(inputs, case, name, (MAIN,))
    assert output["intervention"]["norms_recomputed_in_fp64"] > 0
    score = score_case(case, output["plans"][str(MAIN)])
    saved[token] = output | {"score":score}
    print(token, output["intervention"]["norms_recomputed_in_fp64"], score["score"], flush=True)
token = "007d04f550d3514b"
case = cases[token]
inputs = runner.scene(case)
with runner.visit():
    for name in ("65-period-32-mean-1", "65-period-32-covariance-likelihood", "156-end-96-ot-likelihood"):
        expected = oracle[f"{token}/{name}"]
        output = runner.run(inputs, case, name, (MAIN,))
        assert output == {k:v for k,v in expected.items() if k != "score"}
        assert score_case(case, output["plans"][str(MAIN)]) == expected["score"]
write(WORK/"norm-recovery-dsw.json", {"status":"accepted","recovered":saved,"unchanged":3})
