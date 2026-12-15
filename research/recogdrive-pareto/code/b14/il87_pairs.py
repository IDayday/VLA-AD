from triad_policy import *


def pair_labels(base, other, ref_ep):
    """Columns are PDMS, NC, DAC, EP, TTC, comfort, DDC. Positive means the proposal wins."""

    def better(a, b):
        safe = (
            (a[:, 1] == 1)
            & (a[:, 2] == 1)
            & (a[:, 4] == 1)
            & (a[:, 5] == 1)
            & (a[:, 6] >= 0.95)
            & (a[:, 6] >= b[:, 6])
        )
        ep_ok = (a[:, 3] >= ref_ep - 0.02) & (a[:, 3] >= b[:, 3] - 0.02)
        return safe & ep_ok & (a[:, 0] > b[:, 0] + 0.003)

    return better(other, base).float() - better(base, other).float()


def last_logratio(m, o):
    # The two trajectories have exactly the same prefix. Only the final conditional density differs.
    a = o["a"]
    rep = lambda x: x.repeat_interleave(4, 0)
    short = o["ch"][8:12, -2:]
    d = m._chain_transition_distribution(
        rep(o["h"]), rep(a.his_traj), rep(a.status_feature), short
    )
    return (d.log_prob(o["other"]) - d.log_prob(short[:, 1])).sum((1, 2))


def pair_loss(m, o):
    with torch.no_grad():
        frozen = last_logratio(m.old_policy, o)
    relative = last_logratio(m, o) - frozen
    sign = o["sign"]
    return (torch.nn.functional.softplus(-0.5 * relative * sign) * sign.abs()).mean()
