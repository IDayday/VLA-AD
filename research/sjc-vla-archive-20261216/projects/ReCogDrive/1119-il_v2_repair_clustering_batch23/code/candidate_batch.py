"""Apply the stock five-step G to a candidate microbatch with shared noise."""
import torch


class CandidateSampler:
    def __init__(self, model, z, aux, token):
        from b10_driver_teacher import conditions, random_stream

        self.model = model
        self.z = z
        _, self.history, self.ego = conditions(model, z, aux)
        self.token = token
        self.random_stream = random_stream
        self.streams = {}

    def sample(self, edited, noise):
        if noise not in self.streams:
            self.streams[noise] = self.random_stream(self.token, noise=noise)
        initial, increments = self.streams[noise]
        n = len(edited)
        x = initial.expand(n, -1, -1).clone()
        history = self.history.expand(n,-1,-1)
        ego = self.ego.expand(n,-1)
        model = self.model
        mid = None
        for j in range(5):
            t = model.make_timesteps(n, model.ddim_t[j], edited.device)
            step = model.make_timesteps(n, j, edited.device)
            mean, logvar, _ = model.p_mean_variance(x, t, step, edited, history, ego, False)
            std = torch.exp(.5*logvar).to(edited.dtype).clamp_min(getattr(model, "eval_min_sampling_denoising_std", .0001))
            x = mean + std*increments[j]
            if j == 1:
                mid = x.clone()
            if j == 4:
                x = x.clamp(-getattr(model, "final_action_clip_value", 1.), getattr(model, "final_action_clip_value", 1.))
        return torch.stack([initial.expand(n,-1,-1), mid, x], dim=1), model.denorm_odo(x)
