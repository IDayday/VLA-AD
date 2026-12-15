"""Reuse the original sampler's read-only per-scene noise and fixed conditions."""


class SceneSampler:
    def __init__(self, head, z, aux, token):
        from b10_driver_teacher import conditions
        self.head = head
        self.token = token
        _, self.history, self.ego = conditions(head, z, aux)
        self.device = z.device
        self.streams = {}

    def sample(self, z, noise):
        import torch
        from b10_driver_teacher import random_stream

        if noise not in self.streams:
            self.streams[noise] = random_stream(self.token, noise=noise)
        initial, increments = self.streams[noise]
        model = self.head
        x = initial.clone()
        mid = None
        for j in range(5):
            t = model.make_timesteps(1, model.ddim_t[j], z.device)
            index = model.make_timesteps(1, j, z.device)
            mean, logvar, _ = model.p_mean_variance(x, t, index, z, self.history, self.ego, False)
            std = torch.exp(.5 * logvar).to(z.dtype).clamp_min(getattr(model, "eval_min_sampling_denoising_std", .0001))
            x = mean + std * increments[j]
            if j == 1:
                mid = x.clone()
            if j == 4:
                x = x.clamp(-getattr(model, "final_action_clip_value", 1.), getattr(model, "final_action_clip_value", 1.))
        return torch.stack([initial[0], mid[0], x[0]]), model.denorm_odo(x)[0]
