"""Factorial intervention on the five-step sampler in code/noisemap19/run.py.

call must match kernel.call. DS and N0 are diagnostic hybrids only. For DS the
native log variance is evaluated at the current hybrid state before updating it.
"""
ARMS = ("D0", "DS", "N0", "NS")


def generate(model, ctx, z, e, arm, call):
    if arm not in ARMS:
        raise ValueError(arm)
    if z.ndim != 4 or tuple(z.shape[-2:]) != (8, 3):
        raise ValueError("z must have shape [B,Q,8,3]")
    if arm[1] == "S" and (e is None or tuple(e.shape) != (*z.shape[:2], 5, 8, 3)):
        raise ValueError("e must have shape [B,Q,5,8,3]")
    x = z.flatten(0, 1)
    floor = getattr(model, "eval_min_sampling_denoising_std", 0.0001)
    clip = getattr(model, "eval_randn_clip_value", 1.0)
    for j in range(5):
        ts = model.ddim_t[j].expand(len(x)).contiguous()
        idx = ts.new_full(ts.shape, j)
        mu, lv = call(model, ctx, x, ts, idx, arm[0] == "D")
        if arm == "DS":
            _, lv = call(model, ctx, x, ts, idx, False)
        x = mu
        if arm[1] == "S":
            sd = (0.5 * lv).exp().clamp_min(floor)
            x = x + sd * e[:, :, j].flatten(0, 1).clamp(-clip, clip)
    return model.denorm_odo(x.clamp(-1, 1)).reshape(z.shape)
