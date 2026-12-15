"""Clean native objectives: real GT only, or on-policy native DiffGRPO.

No repair library, repaired trajectory, expert ID, or Oracle file is read here.
Only the strictly frozen pre-language input is reused for full-language SFT.
"""
from cpt_common_v1 import *
import copy, dataclasses, types
import numpy as np
import torch
from torch import nn


def digest(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


class Masters(nn.Module):
    """FP32 update masters; nonmutating functional casts preserve checkpoint grads."""
    def __init__(self, base):
        super().__init__()
        self.base = base
        items = list(base.named_parameters(recurse=False))
        self.names = [k for k, _ in items]
        self.dtypes = [v.dtype for _, v in items]
        self.masters = nn.ParameterList([nn.Parameter(v.detach().float().clone()) for _, v in items])

    def forward(self, *args, **kwargs):
        replacements = {k: v.to(t) for k, v, t in zip(self.names, self.masters, self.dtypes)}
        return torch.func.functional_call(self.base, replacements, args, kwargs, strict=False)


class Checkpoint(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.inner = base

    def forward(self, *args, **kwargs):
        if torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            return checkpoint(self.inner, *args, use_reentrant=False, preserve_rng_state=True, **kwargs)
        return self.inner(*args, **kwargs)


def load_head():
    setup('head')
    from model.recogdrive_diffusion_planner import ReCogDriveDiffusionPlanner, GRPOConfig
    # Despite the historical folder name, this is the exact original IL head export,
    # not an optimized representation or a repair teacher. Identity audited separately.
    exported = read(B13 / 'stage4_v2/behavior_teacher/COMPLETE.json')
    state = torch.load(exported['weights']['path'], map_location='cpu', weights_only=False)
    cfg = copy.deepcopy(state['config'])
    cfg.grpo = False
    cfg.tune_projector = True
    cfg.tune_diffusion_model = True
    head = ReCogDriveDiffusionPlanner(cfg).cuda().float()
    head.load_state_dict(state['state'], strict=True)
    for name, value in dataclasses.asdict(GRPOConfig()).items():
        if name not in ('metric_cache_path', 'reference_policy_checkpoint', 'scorer_config'):
            setattr(head, name, value)
    for name, value in head.named_parameters():
        value.requires_grad_(not name.startswith('eta.'))
    return head


class Reader:
    def __init__(self):
        self.gt = np.load(NATIVE / 'cache/REAL_GT.npy', mmap_mode='r')
        self.cases = read(W / '1028-drivor_trajectory_selection_batch8/stage2/manifests/CASES.json')['cases']

    def one(self, row, language=False, need_base=True):
        assert row.get('domain', 'REAL') == 'REAL'
        i, token = row['global_index'], row['token']
        case = self.cases[i]
        assert case['token'] == token
        path = case['cache']['path'].replace('/mnt/sjc_workspace/ReCogDrive/', str(W) + '/')
        cache = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        item = dict(row=row, aux=cache['aux'].float().flatten().clone(),
                    mask=cache['attention_mask'].flatten().bool().clone(),
                    gt=torch.from_numpy(self.gt[i].copy()))
        assert item['gt'].shape == (8, 3) and torch.isfinite(item['gt']).all()
        if need_base:
            a = np.load(W / '1027-route_information_diagnosis_batch7/cache/hidden_native_v1/cases' / token / 'final.npy', mmap_mode='r')
            item['base'] = torch.from_numpy(a.copy()).view(torch.bfloat16).float()
            assert item['base'].shape == (2800, 1536)
        if language:
            source = read(VP / 'cache/language_inputs/cases' / token / 'COMPLETE.json')
            assert source['status'] == 'COMPLETE_EXACT_FROZEN_LANGUAGE_INPUT'
            assert source['index'] == i and source['token'] == token
            assert source['trainable_language_outputs_not_cached']
            item['prefix'] = torch.load(source['array']['path'], map_location='cpu', weights_only=True, mmap=True)
        return item

    def batch(self, rows, language=False):
        items = [self.one(r, language=language, need_base=not language) for r in rows]
        if language:
            assert len(items) == 1
            return items[0]
        return dict(rows=rows, base=torch.stack([v['base'] for v in items]).pin_memory(),
                    aux=torch.stack([v['aux'] for v in items]).pin_memory(),
                    gt=torch.stack([v['gt'] for v in items]).pin_memory())


class Model(nn.Module):
    def __init__(self, cfg, reward_pool=None, deployment=False):
        super().__init__()
        setup('model')
        self.cfg = cfg
        self.details = {}
        self.pool = reward_pool
        self.backbone = None
        self.reference = None
        self.head = load_head()
        self.initial_head = digest(self.head)
        adapted = []
        if cfg['kind'] == 'SFT':
            from model.recogdrive_backbone import RecogDriveBackbone
            self.backbone = RecogDriveBackbone('internvl', read(IL / 'resources/MODEL.json')['VLM'], 'cuda')
            self.backbone.eval().requires_grad_(False)
            self.backbone.model.language_model.lm_head.forward = lambda x: x
            lm = self.backbone.model.language_model.model
            expected = sum(p.numel() for p in lm.parameters()) - sum(p.numel() for p in lm.embed_tokens.parameters())
            count = 0
            for name, module in list(lm.named_modules()):
                if name and not name.startswith('embed_tokens') and list(module.named_parameters(recurse=False)):
                    count += sum(p.numel() for p in module.parameters(recurse=False))
                    parent, leaf = name.rsplit('.', 1) if '.' in name else ('', name)
                    lm.get_submodule(parent).__setattr__(leaf, Masters(module))
                    adapted.append(name)
            assert count == expected
            for j in range(len(lm.layers)):
                lm.layers[j] = Checkpoint(lm.layers[j])
        elif cfg['kind'] == 'GRPO':
            # Native _init_grpo scalar settings and original IL state already loaded.
            # Only legacy v1 reward construction/loading is dependency-injected.
            self.head.config.grpo = True
            if not deployment:
                self.head.old_policy = copy.deepcopy(self.head).eval().requires_grad_(False)
                self.reference = self.head.old_policy
                self.reference_hash = digest(self.reference)

                def reward(_head, trajectories, tokens, _unused_v1_cache):
                    from cpt_reward_v1 import reward_group
                    rows = self.current_rows
                    assert tokens == [r['identity'] for r in rows for _ in range(8)]
                    plans = trajectories.detach().float().cpu().numpy()
                    futures = [self.pool.submit(reward_group, dict(row=r, trajectories=plans[j*8:(j+1)*8])) for j, r in enumerate(rows)]
                    result = [f.result(timeout=1800) for f in futures]
                    values = torch.tensor([[v['score'] for v in group] for group in result], device=trajectories.device, dtype=torch.float32)
                    assert values.shape == (len(rows), 8) and torch.isfinite(values).all()
                    self.details = dict(reward=float(values.mean()), reward_SD=float(values.std(1).mean()),
                                        ties=float((values.max(1).values == values.min(1).values).float().mean()),
                                        rewards=values.tolist(), native_group_size=8,
                                        current_policy_trajectories=len(plans), reference_own_original_projector=True)
                    return values.flatten().detach()

                self.head.reward_fn = types.MethodType(reward, self.head)
        else:
            raise ValueError(cfg['kind'])
        self.frozen = [(p, p._version) for p in self.parameters() if not p.requires_grad]
        self.manifest = dict(kind=cfg['kind'], language_scope=cfg['language_scope'], adapted=adapted,
                             original_head_digest=self.initial_head,
                             trainable=[dict(name=n, shape=list(p.shape), parameters=p.numel(), dtype=str(p.dtype))
                                        for n, p in self.named_parameters() if p.requires_grad],
                             trainable_parameters=sum(p.numel() for p in self.parameters() if p.requires_grad))
        self.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.backbone is not None:
            # Only language layers are trainable. Visual, connector and embedding stay eval.
            self.backbone.eval()
            self.backbone.model.language_model.train(mode)
            self.backbone.model.language_model.model.embed_tokens.eval()
            self.backbone.model.language_model.lm_head.eval()
        self.head.train(mode)
        if self.reference is not None:
            self.reference.eval()
        return self

    def hidden(self, item):
        if self.backbone is None:
            return item['base'].cuda(non_blocking=True) if 'rows' in item else item['base'][None].cuda(non_blocking=True)
        inputs = {k: v.cuda(non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in item['prefix'].items()}
        with torch.autocast('cuda', enabled=False):
            return self.backbone.model.language_model(**inputs).hidden_states[-1].float()

    def forward(self, item):
        from transformers.feature_extraction_utils import BatchFeature
        h = self.hidden(item)
        batched = 'rows' in item
        aux = (item['aux'] if batched else item['aux'][None]).cuda(non_blocking=True)
        gt = (item['gt'] if batched else item['gt'][None]).cuda(non_blocking=True)
        inputs = BatchFeature(data=dict(his_traj=aux[:, :12], status_feature=aux[:, 12:20], action=gt))
        with torch.autocast('cuda', dtype=torch.float16):
            if self.cfg['kind'] == 'SFT':
                value = self.head(h, inputs)
                self.details = dict(native_GT_diffusion_noise_MSE=float(value['loss'].detach()))
            else:
                self.current_rows = item['rows'] if batched else [item['row']]
                self.head.metric_cache_loader = types.SimpleNamespace(metric_cache_paths={r['identity']: str(ROOT / 'manifests/CPU_V2_REWARD_DISPATCH_V1.pkl.xz') for r in self.current_rows})
                value = self.head.forward_grpo(h, inputs, [r['identity'] for r in self.current_rows], sample_time=8, bc_coeff=.1)
                self.details.update(policy_loss=float(value['policy_loss'].detach()), BC=float(value['bc_loss'].detach()))
        return value['loss']

    def trajectory(self, h, aux, token, noise=0):
        from transformers.feature_extraction_utils import BatchFeature
        with torch.random.fork_rng(devices=[0]), torch.autocast('cuda', enabled=False):
            torch.manual_seed(evaluation_seed(token, noise))
            torch.cuda.manual_seed_all(evaluation_seed(token, noise))
            return self.head.get_action(h, BatchFeature(data=dict(his_traj=aux[:, :12], status_feature=aux[:, 12:20])), deterministic=False)['pred_traj'][0]

    def optimizer_groups(self):
        groups = []
        for prefix, lr in [('backbone.', self.cfg['language_lr']), ('head.', self.cfg['head_lr'])]:
            values = [p for n, p in self.named_parameters() if n.startswith(prefix) and p.requires_grad]
            if values:
                groups.append(dict(params=values, lr=lr, initial_lr=lr, name=prefix))
        return groups

    def verify(self, full_reference=False):
        assert all(not p.requires_grad and p.grad is None and p._version == version for p, version in self.frozen)
        if full_reference and self.reference is not None:
            assert digest(self.reference) == self.reference_hash

    def actor_state(self):
        return {n: p.detach().cpu().clone() for n, p in self.named_parameters() if p.requires_grad}

    def restore_actor(self, state):
        current = dict(self.named_parameters())
        assert {n for n, p in current.items() if p.requires_grad} == set(state)
        with torch.no_grad():
            for n, p in state.items():
                current[n].copy_(p)
