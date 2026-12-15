"""Remove per-candidate host synchronization while preserving each kernel's shape."""
import torch


class ExactStepper:
    def __init__(self, head, cache, device):
        from b10_driver_teacher import conditions, random_stream

        self.head = head
        self.cache = cache
        self.conditions = conditions
        self.random_stream = random_stream
        self.time = [head.make_timesteps(1, int(head.ddim_t[j]), device) for j in range(5)]
        self.step = [head.make_timesteps(1, j, device) for j in range(5)]

    def begin(self, z, aux, token, noise):
        _, self.history, self.ego = self.conditions(self.head,z,aux)
        self.initial,self.increments = self.random_stream(token,noise=noise)

    def step_one(self, z):
        x = self.initial.clone()
        head = self.head
        self.cache.begin(True)
        try:
            for j in range(5):
                mu,variance,_=head.p_mean_variance(x,self.time[j],self.step[j],z,self.history,self.ego,False)
                std=torch.exp(.5*variance).to(z.dtype).clamp_min(getattr(head,"eval_min_sampling_denoising_std",.0001))
                x=mu+std*self.increments[j]
                if j==4:
                    x=x.clamp(-getattr(head,"final_action_clip_value",1.),getattr(head,"final_action_clip_value",1.))
            return x[0],head.denorm_odo(x)[0]
        finally:
            self.cache.end()

    def many(self, z, mask, deltas):
        output = [self.step_one(z + mask*delta[None,None]) for delta in deltas]
        if not output:
            return torch.empty((0,8,3),device=z.device),torch.empty((0,8,3),device=z.device)
        states, plans = zip(*output)
        return torch.stack(states),torch.stack(plans)
