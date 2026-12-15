"""Own updated projector + frozen native G5; exact original cached VLM prefix."""
from b19_common import *

class Reader:
    def __init__(self):
        import numpy as np
        self.gt = np.load(NATIVE / 'cache/REAL_GT.npy', mmap_mode='r')
        self.cases = read(W / '1028-drivor_trajectory_selection_batch8/stage2/manifests/CASES.json')['cases']
    def one(self, index):
        import torch, numpy as np
        case = self.cases[index]
        hidden = W / '1027-route_information_diagnosis_batch7/cache/hidden_native_v1/cases' / case['token'] / 'final.npy'
        a = np.load(hidden, mmap_mode='r')
        assert a.dtype == np.uint16 and a.shape == (2800, 1536)
        h = torch.from_numpy(a.copy()).view(torch.bfloat16).float()
        path = case['cache']['path']
        old = '/mnt/sjc_workspace/ReCogDrive/'
        if path.startswith(old): path = str(W / path[len(old):])
        cache = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        mask = cache['attention_mask'].flatten().bool()
        aux = cache['aux'].float().flatten()
        assert mask.shape == (2800,) and aux.shape == (24,)
        return h, mask, aux, torch.from_numpy(self.gt[index].copy()).float(), hidden

def load_head(branch, device='cuda'):
    import torch
    from model.recogdrive_diffusion_planner import ReCogDriveDiffusionPlanner
    proof = read(branch_root(branch) / 'base/COMPLETE.json')
    assert ref(proof['weights']['path']) == proof['weights']
    package = torch.load(proof['weights']['path'], map_location='cpu', weights_only=False)
    head = ReCogDriveDiffusionPlanner(package['config'])
    head.load_state_dict(package['state'], strict=True)
    for key, value in package['native_runtime_overrides'].items(): setattr(head, key, value)
    head = head.float().to(device).eval().requires_grad_(False)
    return head

class Model:
    def __init__(self, branch):
        import torch
        self.branch = branch; self.root = branch_root(branch)
        self.head = load_head(branch)
        self.reader = Reader(); self.data = read(NV / 'resources/DATA.json')
        self.baseline = read(self.root / 'base/BASELINE.json')
        self.identity = ref(self.root / 'base/COMPLETE.json')
        self.versions = {k: p._version for k, p in self.head.named_parameters()}
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    def prepare(self, row):
        import torch, numpy as np
        i = row['global_index']; assert self.data['rows'][i]['token'] == row['token']
        h, mask, aux, target, hidden = self.reader.one(i)
        self.h = h[None].cuda(); self.mask = mask.cuda(); self.aux = aux[None].cuda()
        self.target = target.cuda()
        with torch.no_grad(): self.z = self.head.feature_encoder(self.h).detach()
        assert self.z.shape == (1, 2800, 384)
        with torch.no_grad(): native = self.predict(None, row['token'], 0)
        pop = row['population']; base = self.baseline['populations'][pop]['root']
        reference = read(Path(base) / 'generation/cases' / row['token'] / 'COMPLETE.json')
        expected = np.load(reference['array']['path'])[0]
        err = float(np.max(abs(native.cpu().numpy() - expected)))
        assert err < 2e-4, (self.branch, i, err)
        return dict(native=native.detach(), native_error=err,
                    feature=dict(index=i, token=row['token'], hidden=str(hidden), model=self.identity))
    def predict(self, edited, token, n=0):
        from b10_driver_teacher import sample_chain
        return sample_chain(self.head, self.z if edited is None else edited, self.aux, token, noise=n)[1]
    def edit(self, delta, cap):
        from r2_counterfactual import edited_value
        owner = self
        class View:
            prefix = {'interface_post': owner.z}
            def mask(self, block, group): return owner.mask, True
        return edited_value(View(), 'interface_post', 'valid_mean', delta, cap)
    def verify(self):
        for key, value in self.head.named_parameters():
            assert not value.requires_grad and value._version == self.versions[key], key
