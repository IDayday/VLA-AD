"""Observe original C2 forward_grpo. Retain only local traces."""
from blocks19 import *
from device import dev, rank, world, k, torch, save
import policy103 as c, inspect, contextlib
from unittest.mock import patch
from torch import nn

ai = Path(os.environ["BANK_ROOT"]) / "outputs/ai01/reward_ai.json"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def create(actor=True):
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    m = c.make_model([], dev)
    if actor:
        w = c.retry(lambda: torch.load(k.C2, map_location="cpu", weights_only=True))
        assert w["global_step"] == 15000
        a, b = m.load_state_dict(
            {
                i.removeprefix("agent.action_head."): v
                for i, v in w["state_dict"].items()
            },
            strict=False,
        )
        assert len(a) == 347 and all(i.startswith("old_policy.") for i in a) and not b
    m.train()
    m.old_policy.eval()
    c.configure(m, "C2", {}, get(ai))
    assert not any(
        isinstance(z, nn.Dropout) and z.p and z.training for z in m.modules()
    )
    assert not getattr(m, "grpo_use_support_relative", False)
    return m


def data(m, rr):
    m.metric_cache_loader.metric_cache_paths.update(
        {r["token"]: c.metric(r) for r in rr}
    )
    return c.batch(rr, dev)


def parts(m):
    layers = [i for i in m.action_decoder.modules() if isinstance(i, nn.Linear)]
    return dict(
        out=list(layers[-1].parameters()),
        first=list(m.model.transformer_blocks[0].parameters()),
        last=list(m.model.transformer_blocks[-1].parameters()),
    )


def npy(x):
    return x.detach().float().cpu().numpy().copy()


@contextlib.contextmanager
def supply(t, log):
    def hook(f):
        def take(*a, **kw):
            i = len(log)
            if t is None:
                v = f(*a, **kw)
            else:
                v = torch.as_tensor(t[i], device=dev).clone()
                assert tuple(v.shape) == tuple(
                    a[0].shape if torch.is_tensor(a[0]) else a[0]
                )
            log.append(v.clone())
            return v

        return take

    with patch.object(torch, "randn", hook(torch.randn)), patch.object(
        torch, "randn_like", hook(torch.randn_like)
    ):
        yield


def episode(m, b, t=None, det=False, detail=False):
    log = []
    z = {}
    calls = []
    ref = []
    cur = []

    def wrap(f):
        def obs(*args, **kw):
            if f == m_sample:
                kw["deterministic"] = det
            v = f(*args, **kw)
            if f == m_sample:
                assert not v[0].requires_grad and not v[1].requires_grad
                z["chain"], z["plan"] = v
            if f == reverse and m.in_rollout:
                calls.append(v[:2])
            if f == gl and "adv" not in z:
                env = sys._getframe(1).f_locals
                for n in [
                    "adv",
                    "adv_before",
                    "group_weight",
                    "discount",
                    "advantages",
                    "rewards",
                    "hard_safe_mask",
                ]:
                    z[n] = env[n]
                z["scores"] = torch.stack([env["components"][j] for j in c.KEYS], -1)
                z["lp"] = v
                z["source_lp"] = v
                for n, x in env["advantage_aux"].items():
                    if n.endswith("_mask") and torch.is_tensor(x) and x.numel() == 32:
                        z[n] = x.flatten()
            if f == cr:
                cur.append(v)
            if f == rf:
                ref.append(v)
            return v

        return obs

    m_sample = m.sample_chain
    reverse = m.p_mean_variance
    gl = m.get_logprobs
    cr = m._chain_transition_distribution
    rf = m.old_policy._chain_transition_distribution
    with contextlib.ExitStack() as st:
        for mod, f, n in [
            (m, m_sample, "sample_chain"),
            (m, reverse, "p_mean_variance"),
            (m, gl, "get_logprobs"),
            (m, cr, "_chain_transition_distribution"),
            (m.old_policy, rf, "_chain_transition_distribution"),
        ]:
            st.enter_context(patch.object(mod, n, wrap(f)))
        with supply(t, log):
            a = m.forward_grpo(*b, sample_time=16, bc_coeff=0.05)
    assert len(log) == 18 and len(calls) == 5, ([x.shape for x in log], len(calls))
    for n in c.METRIC_NAMES:
        z[n] = a[n]
    z["mean"] = torch.stack([x for x, y in calls], 1)
    z["native"] = torch.stack([(0.5 * y).exp().expand_as(x) for x, y in calls], 1)
    z["scale"] = (
        z["native"] * 0 if det else z["native"].clamp_min(m.min_sampling_denoising_std)
    )
    z["raw"] = torch.stack(log[:6], 1)
    z["bc_raw"] = torch.stack(log[6:], 1)
    z["inc"] = z["raw"][:, 1:].clamp(-m.randn_clip_value, m.randn_clip_value)
    z["before"] = z["mean"] + z["scale"] * z["inc"]
    z["lp"] = z["lp"].view(32, 5, 8, 3)
    z["score_std"] = cur[0].scale.reshape_as(z["lp"])
    z["kl"] = torch.cat(
        [torch.distributions.kl_divergence(x, y) for x, y in zip(cur[1:], ref)]
    ).reshape_as(z["lp"])
    z["tracked"] = torch.as_tensor(np.stack(m.simulator.groups))
    assert all(torch.isfinite(z[n]).all() for n in c.METRIC_NAMES)
    return z


def flatten(gs, ps):
    return torch.cat(
        [
            (g if g is not None else torch.zeros_like(p)).reshape(-1)
            for g, p in zip(gs, ps)
        ]
    )


def gradients(m, z, detail=False):
    blocks = parts(m)
    ps = sum(blocks.values(), [])
    counts = [sum(p.numel() for p in v) for v in blocks.values()]
    y = {"total": z["loss"]}
    if detail:
        d = z["discount"]
        if m.use_trajectory_level_objective:
            d = (
                d / d.sum()
                if m.trajectory_logprob_reduce == "discounted_mean"
                else torch.ones_like(d) / 5
            )
        else:
            d = d / 5
        steps = -(z["lp"].clamp(-5, 2).mean((2, 3)) * z["adv"][:, None] * d).mean(0)
        assert torch.allclose(steps.sum(), z["policy_loss"], atol=1e-6)
        seed = torch.autograd.grad(z["policy_loss"], z["source_lp"], retain_graph=True)[
            0
        ]
        steps = (seed * z["source_lp"]).reshape(32, 5, 24).sum((0, 2))
        y.update(
            policy=z["policy_loss"],
            BC=0.05 * z["bc_loss"],
            KL=0.02 * z["reference_kl_loss"],
            **{"step" + str(i + 1): x for i, x in enumerate(steps)}
        )
    out = {}
    for i, (n, l) in enumerate(y.items()):
        grad = torch.autograd.grad(
            l, ps, allow_unused=True, retain_graph=i < len(y) - 1
        )
        out[n] = dict(zip(blocks, flatten(grad, ps).split(counts)))
    return out


def projection(g):
    gen = torch.Generator(device=dev).manual_seed(190732)
    return {
        n: torch.randint(2, (64, len(x)), device=dev, generator=gen, dtype=torch.int32)
        .float()
        .mul_(0.25)
        .sub_(0.125)
        for n, x in g.items()
    }


def manifest(m):
    methods = [
        c.configure,
        c.comparisons,
        c.make_model,
        c.attach_scorer,
        c.Tracked.simulate_proposals,
    ] + [
        getattr(type(m), n)
        for n in [
            "forward_grpo",
            "sample_chain",
            "p_mean_variance",
            "get_logprobs",
            "_chain_transition_distribution",
            "_chain_transition_reference_kl",
            "_compute_core_pareto_advantages",
            "reward_fn",
        ]
    ]
    return dict(
        head="f17ea9ebf67693c259955b029fd14ef24148ad28",
        python=sys.version.split()[0],
        torch=torch.__version__,
        numpy=np.__version__,
        reward=sha(ai),
        actor_sha256=sha(k.C2),
        il_sha256=sha(c.WEIGHT),
        functions={
            f.__qualname__: dict(
                file=Path(inspect.getfile(f)).name,
                sha256=hashlib.sha256(inspect.getsource(f).encode()).hexdigest(),
                module=sha(inspect.getfile(f)),
            )
            for f in methods
        },
        historical="IL to C2, AdamW, 16 ranks x 2 microbatches x 2 scenes, mean reduction, BC .10 to .05, cosine epoch LR",
        here="C2 step 15000 actor only, IL frozen teacher, no optimizer restored. Independent local losses, no DDP. S3 reset AdamW step 0, beta .9/.95, wd .0001, lr .0001, no AMP or scheduler",
        trainable={
            n: list(p.shape) for n, p in m.named_parameters() if p.requires_grad
        },
        dtype="fp32",
        G=16,
        B=2,
        t=m.ddim_t.tolist(),
        teacher="IL",
        behavior="current actor; no delayed synchronization",
        BC=0.05,
        scorer="V1 5/5/2 + C2 AI comparisons",
        group_weight="original core Pareto × advantage then local standardization",
        config={
            n: getattr(m, n, None)
            for n in "min_sampling_denoising_std min_logprob_denoising_std eval_min_sampling_denoising_std randn_clip_value eval_randn_clip_value final_action_clip_value gamma_denoising reference_kl_coeff reference_kl_chunk_size use_trajectory_level_objective trajectory_logprob_reduce normalize_advantage_batch advantage_clip_abs use_gspo_ratio".split()
        },
    )
