"""Optional fixed-shape exact graph replay for the frozen five-step sampler."""
import torch


class CapturedG:
    def __init__(self, head, z, aux, kv):
        from b10_driver_teacher import conditions

        self.head = head
        self.kv = kv
        self._conditions = conditions
        self.z = z.clone()
        self.aux = aux.clone()
        self.initial = torch.zeros((1,8,3),device=z.device,dtype=torch.float32)
        self.increments = [torch.zeros_like(self.initial) for _ in range(5)]
        self.timesteps = [head.make_timesteps(1,int(head.ddim_t[j]),z.device) for j in range(5)]
        self.indices = [head.make_timesteps(1,j,z.device) for j in range(5)]
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream), torch.no_grad():
            for _ in range(2):
                self._execute()
        torch.cuda.current_stream().wait_stream(self.stream)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph),torch.no_grad():
            self.endpoints,self.trajectory = self._execute()

    def _execute(self):
        head, z = self.head,self.z
        vl, history, ego = self._conditions(head,z,self.aux)
        x = self.initial.clone()
        steps = [x.clone()]
        self.kv.begin(True)
        try:
            for j in range(5):
                t = self.timesteps[j]
                index = self.indices[j]
                mean,logvar,_ = head.p_mean_variance(x,t,index,vl,history,ego,False)
                std = torch.exp(.5*logvar).to(z.dtype).clamp_min(getattr(head,"eval_min_sampling_denoising_std",.0001))
                x = mean+std*self.increments[j]
                if j==4:
                    x=x.clamp(-getattr(head,"final_action_clip_value",1.),getattr(head,"final_action_clip_value",1.))
                if j in (1,4):
                    steps.append(x.clone())
            return torch.stack([p[0] for p in steps]),head.denorm_odo(x)[0]
        finally:
            self.kv.end()

    def set_scene(self, aux, token, noise=0):
        from b10_driver_teacher import random_stream

        initial,increments = random_stream(token,noise=noise)
        self.aux.copy_(aux)
        self.initial.copy_(initial)
        for dst,src in zip(self.increments,increments):
            dst.copy_(src)

    def sample(self, z):
        self.z.copy_(z)
        self.graph.replay()
        return self.endpoints,self.trajectory
