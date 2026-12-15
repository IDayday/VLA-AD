"""Frozen released IL suffix on freshly encoded synthetic inputs, differentiable edits."""
from s215_common_v1 import *

class Model:
    def __init__(self):
        sys.path.insert(0, str(B16/'frozen/train_v1'))
        from b13_common import environment
        environment('S216_synthetic_GT_pair')
        import torch
        from b13_il_library import head
        self.head = head().requires_grad_(False)
        self.source = read(W/'1102-repair_framework_consolidation_batch13/stage4_v2/behavior_teacher/COMPLETE.json')
        self.versions = {k:p._version for k,p in self.head.named_parameters()}
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    def prepare(self, case):
        import numpy as np, torch
        assert case['population'] == 'TRAIN' and case['domain'] == 'enterprise'
        generation, cache = read(case['generation']['path']), read(case['cache']['path'])
        assert generation['token'] == cache['token'] == case['token']
        assert generation['raw'] == cache['raw']
        assert generation['IL_head_identity']['all_action_head_tensors_exact']
        assert cache['frame_type'] == 'SYNTHETIC' and cache['no_original_only_human_exemption']
        assert ref(generation['arrays']['path']) == generation['arrays']
        pack = np.load(generation['arrays']['path'])
        self.z = torch.from_numpy(pack['z'].copy()).cuda()[None]
        self.mask = torch.from_numpy(pack['mask'].copy()).cuda().bool()
        self.aux = torch.from_numpy(pack['aux'].copy()).cuda()[None]
        assert self.z.shape == (1,2800,384) and self.aux.shape == (1,24)
        assert ref(cache['GT_geometry']['path']) == cache['GT_geometry']
        self.target = torch.from_numpy(np.load(cache['GT_geometry']['path'])['trajectory'].copy()).cuda().float()
        with torch.no_grad():
            native = self.predict(self.z, case['token'])
        error = float(abs(native.cpu().numpy()-pack['G5_actual'][0,0]).max())
        assert error < 2e-4, (case['token'],error)
        return dict(native=native.detach(),native_error=error,feature=case['generation'])

    def predict(self, z, token, n=0):
        from b10_driver_teacher import sample_chain
        return sample_chain(self.head,self.z if z is None else z,self.aux,token,noise=n)[1]

    def edit(self, delta, cap):
        from r2_counterfactual import edited_value
        model = self
        class View:
            prefix = {'interface_post':model.z}
            def mask(self,block,group):
                return model.mask, True
        return edited_value(View(),'interface_post','valid_mean',delta,cap)

    def verify(self):
        for k,p in self.head.named_parameters():
            assert not p.requires_grad and p._version == self.versions[k], k
