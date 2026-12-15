"""Two independent, ordered queues of scene scores. No worker depends on another scene or accesses a PPU."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "graphs15"), str(ROOT / "perf15")]
from reuse15 import (
    Pipeline,
    ProcessPoolExecutor,
    mp,
    init_cpu,
    cpu_feat,
    rollout,
    prepare,
    clock,
)
from reuse15 import SharedJoint, advantage, preference, slice_dist, kl_divergence, torch


class Pending:
    """Keep the original future and its accounting together, including across DDP's input traversal."""

    def __init__(self, tail, stats, pos):
        self.tail, self.stats, self.pos = tail, stats, pos

    def consume(self, m, head, o):
        assert self.tail is not None and self.stats["received"] == self.pos
        start = clock()
        before = self.stats["wait"]
        result = prepare(m, head, (o, *self.tail), self.stats)
        self.tail = None
        self.stats["prep"] += clock() - start
        self.stats["received"] += 1
        self.stats["wait12" if self.pos < 2 else "wait34"] += (
            self.stats["wait"] - before
        )
        return result


class ParallelPipeline(Pipeline):
    def __init__(self, m, head, dev):
        super().__init__(m, head, dev)
        self.second = ProcessPoolExecutor(
            1,
            mp_context=mp.get_context("spawn"),
            initializer=init_cpu,
            initargs=(m.config.grpo_cfg,),
        )

    def close(self):
        try:
            super().close()
        finally:
            self.second.shutdown(wait=True)

    def iterate(self, requests):
        assert len(requests) == 4
        futures = [self.io.submit(cpu_feat, row) for row, _ in requests]
        self.stats = {
            k: 0.0
            for k in (
                "feat",
                "cache",
                "cpu",
                "wait",
                "gen",
                "io_wait",
                "prep",
                "wait12",
                "wait34",
                "received",
            )
        }
        parts = []
        for i, ((row, seed), future) in enumerate(zip(requests, futures)):
            start = clock()
            feat = future.result(timeout=90)
            self.stats["io_wait"] += clock() - start
            start = clock()
            o, *tail = rollout(
                self.m,
                self.head,
                row,
                seed,
                self.dev,
                feat,
                self.score if i % 2 == 0 else self.second,
            )
            self.stats["gen"] += clock() - start
            o["pending"] = Pending(tail, self.stats, i)
            parts.append(o)
        yield from parts


class DeferredJoint(SharedJoint):
    """The locked SharedJoint loss, with reward materialization immediately before the first dependent operation."""

    def forward(self, obs, seeds, bc):
        m = self.planner
        g = 12
        m.set_frozen_modules_to_eval_mode()
        m.old_policy.eval()
        assert len(obs) == len(seeds) and len(obs) in (1, 2, 4)
        h = torch.cat([o["h"] for o in obs])
        hist = torch.cat([o["a"].his_traj for o in obs])
        status = torch.cat([o["a"].status_feature for o in obs])
        chains = torch.cat([o["ch"] for o in obs])
        rep = lambda a: a.repeat_interleave(g, 0)
        args = (rep(h), rep(hist), rep(status), chains)
        # One differentiable distribution for the chain log-likelihood, KL and final-step pair.
        current = m._chain_transition_distribution(*args)
        teacher = []
        with torch.no_grad():
            frozen = m.old_policy._chain_transition_distribution(*args)
            for o, seed in zip(obs, seeds):
                torch.manual_seed(seed + 1500000)
                a = o["a"]
                x, _ = m.old_policy.sample_chain(
                    o["h"],
                    a.his_traj,
                    a.status_feature,
                    deterministic=False,
                    action_input=a,
                )
                teacher.append(x)
        bc_lp = m.get_logprobs(h, hist, status, torch.cat(teacher), deterministic=False)
        # None of the forward passes above consume a score. Keep the original order at the join.
        obs = [o.pop("pending").consume(m, self.local, o) for o in obs]
        adv = [advantage(m, o) for o in obs]
        discount = (
            float(m.gamma_denoising) ** (5 - torch.arange(5, device=h.device) - 1)
        ).to(adv[0])
        stats = []
        losses = []
        for i, o in enumerate(obs):
            s = slice(i * 60, (i + 1) * 60)
            cur, old = slice_dist(current, s), slice_dist(frozen, s)
            lp = cur.log_prob(o["ch"][:, 1:].reshape(60, 8, 3))
            pg = -(m._reduce_chain_logprobs(lp, 1, 12, 5, discount) * adv[i]).mean()
            kl = kl_divergence(cur, old).mean((1, 2)).reshape(12, 5)
            if m.trajectory_logprob_reduce == "discounted_mean":
                kl = (
                    kl * (discount / discount.sum().clamp(min=1.0e-8)).view(1, 5)
                ).sum(1)
            else:
                assert m.trajectory_logprob_reduce == "mean"
                kl = kl.mean(1)
            kl = kl.mean().to(pg)
            bc_loss = (
                -bc_lp[i * 5 : (i + 1) * 5]
                .clamp(-5, 2)
                .view(-1, 5, 8, 3)
                .mean(dim=[1, 2, 3])
                .mean()
            )
            main = pg + m.reference_kl_coeff * kl + m._current_bc_coeff(bc) * bc_loss
            pair = preference(cur, old, o)
            local = self.local.objective(o["x"], o["r"])
            losses.append(main + 0.01 * pair + local)
            stats.append(
                torch.stack(
                    [
                        main,
                        pg,
                        bc_loss,
                        kl,
                        o["s"].mean(),
                        o["s"].max(),
                        o["valid"].float().mean(),
                        o["eligible"].float().mean(),
                        o["s"].masked_fill(~o["eligible"], 0.0).max(),
                        o["s"].new_tensor(float(o["cost"])),
                        pair,
                        o["sign"].abs().sum(),
                        local,
                        o["rate"],
                        o["turn"],
                    ]
                ).detach()
            )
            m.grpo_update_counter += 1
        return torch.stack(losses).mean(), torch.stack(stats)
