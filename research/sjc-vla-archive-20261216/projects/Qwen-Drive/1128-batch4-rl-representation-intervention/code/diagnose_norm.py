"""Reproduce production's first failed checkpoint and distinguish FP32 norm overflow."""
from pathlib import Path
import sys
import types
from unittest.mock import patch

from prepare import MAIN, WORK, read

original = Path(__file__).with_name("infer.py")
source = original.read_text()
line = "return (h.float()+delta).to(h.dtype), d.norm(dim=-1), gate"
assert source.count(line) == 1
source = source.replace(line, "return (h.float()+delta).to(h.dtype), diagnostic_norm(h, delta, d, layer), gate")
module = types.ModuleType("infer", "Instrument the frozen production source in this process only")
module.statistics = []

def diagnostic_norm(h, delta, d, layer):
    old = d.norm(dim=-1)
    stable = module.torch.linalg.vector_norm(d, dim=-1, dtype=module.torch.float64)
    module.statistics.append((layer, old, stable, h.abs().amax(), delta.abs().amax()))
    return stable

module.diagnostic_norm = diagnostic_norm
exec(compile(source, str(original), "exec"), module.__dict__)


def main(token):
    cases = read(WORK/"cases.json")
    case = cases[token]
    runner = module.Runner()
    inputs = runner.scene(case)
    names = [f"105-end-96-{m}-{s}" for m in ("covariance","ot") for s in ("1","1.5","likelihood")]
    with runner.visit():
        for name in names:
            module.statistics.clear()
            try:
                result = runner.run(inputs, case, name, (MAIN,))
                print(name, "trajectory_finite", len(result["turn"]["generated_token_ids"]), flush=True)
            except Exception as e:
                print(name, type(e).__name__, str(e), flush=True)
            if module.statistics:
                data = module.torch.stack([module.torch.stack([old.max().double(), stable.max(), h.double(),
                                           delta.double()]) for _, old,stable,h,delta in module.statistics])
                old, stable, h, delta = data.cpu().numpy().T
                import numpy as np
                print(name, "native_bad",sum(~np.isfinite(old)), "stable_bad",sum(~np.isfinite(stable)),
                      "h_absmax",float(np.nanmax(h)), "delta_absmax",float(np.nanmax(delta)),
                      "first_native_bad",np.flatnonzero(~np.isfinite(old))[:3].tolist(), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
