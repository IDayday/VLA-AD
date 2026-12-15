"""Check the exact substitution, physical Jacobian and decoded actions on real FIT observations."""
import json
from pathlib import Path

import numpy as np
import torch

from head import DirectActor, basis, design, embed, jacobian, latent_states, make_head, pca, roll, systems

TASK = Path(__file__).resolve().parents[2]
SOURCE = TASK / "runtime/edge_student/priority-pack-v1/sft-g2/fit"
OUT = TASK / "runtime/edge-tangent/check"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    program = np.random.default_rng(270998)
    torch.manual_seed(270998)
    torch.set_num_threads(3)
    rows = np.arange(16)
    arrays = {k: np.load(SOURCE / (k + ".npy"), mmap_mode="r")[rows] for k in ("z", "query", "aux", "gt", "teacher", "token")}
    z, q = [torch.from_numpy(arrays[k]).view(torch.bfloat16) for k in ("z", "query")]
    a, y = torch.from_numpy(arrays["aux"]), torch.from_numpy(arrays["gt"])
    net = make_head("bc")
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4)
    for _ in range(2):
        opt.zero_grad()
        loss = (embed(net(z, q, a)) - embed(y)).square().mean()
        loss.backward()
        opt.step()
    file = OUT / "engineering-only.pt"
    torch.save(net.state_dict(), file)
    h, ctrl, anchor = latent_states(SOURCE, file, "bc", rows)
    analytic = jacobian(ctrl, a.numpy())
    direction = torch.tensor(program.normal(size=ctrl.shape), dtype=torch.float64)
    midpoint, aux = torch.from_numpy(ctrl).double(), a.double()
    epsilon = 2e-5
    values = [embed(DirectActor.integrate(aux, midpoint + sign * epsilon * direction)) for sign in (-1, 1)]
    numeric = ((values[1] - values[0]) / (2 * epsilon)).numpy()
    desired = np.einsum("nktc,ntc->nk", analytic, direction.numpy())
    error = np.max(np.abs(desired - numeric))
    if error > 3e-3:
        raise ArithmeticError(f"Native dynamics directional derivative disagrees with finite differences: {error}")
    latent = basis(h, pca(h))
    phi = design(analytic, latent)
    ground, teach, base = (embed(torch.as_tensor(b, dtype=torch.float64)).numpy() for b in (arrays["gt"], arrays["teacher"], anchor))
    groups = np.arange(len(h)) % 4
    coefs, _, refit_error = systems(phi, ground - base, teach - ground, groups, groups[::-1], groups < 2)
    original, correction = roll(ctrl, a.numpy(), latent, coefs["original"])
    alt, applied = roll(ctrl, a.numpy(), latent, coefs["structured-06"])
    if (not np.array_equal(original, anchor) or correction.any() or not np.isfinite(alt).all()
            or np.max(np.abs(applied)) > .35 + 1e-9 or np.allclose(alt, anchor)):
        raise ValueError("Original command or bounded physical intervention failed")
    np.savez(OUT / "commands.npz", tokens=arrays["token"].astype(str), poses=np.stack((original, alt), 1),
             candidate_ids=np.tile(["original", "replacement"], (len(h), 1)))
    result = {"status": "REAL_FIT_ENGINEERING_ONLY", "rows": len(rows), "directional_derivative_max_abs_error": float(error),
              "refit_max_abs_error": refit_error, "zero_residual_max_pose_error": float(np.max(np.abs(original - anchor))),
              "max_applied_logit_change": float(np.max(np.abs(applied))),
              "mean_xy_command_displacement_m": float(np.linalg.norm(alt[..., :2] - anchor[..., :2], axis=-1).mean())}
    (OUT / "complete.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
