"""Read-only fixed A outputs / true labels; bounded spatial-feature reads."""
from vis_common_v1 import *
from collections import OrderedDict
import numpy as np
import torch
from vis_model_v1 import pool_raw


class Features:
    def __init__(self, raw_fallback=False):
        self.meta = read(NV / 'resources/DATA.json')
        self.raw_fallback = raw_fallback
        self.cache = OrderedDict()
        self.packed = None
        if not raw_fallback:
            proof = read(ROOT / 'cache/pooled_v1/COMPLETE.json')
            assert proof['status'] == 'PASS_FULL_CURRENT_FRONT_RAW_SPATIAL_PACK'
            assert proof['scenes'] == 115434
            self.packed = [np.load(p['path'], mmap_mode='r') for p in proof['shards']]

    def one(self, index):
        index = int(index)
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        if self.packed is not None:
            shard, offset = index % 4, index // 4
            value = torch.from_numpy(np.array(self.packed[shard][offset])).view(torch.bfloat16)
        else:
            token = self.meta['rows'][index]['token']
            item = read(RAW / 'cases' / token / 'COMPLETE.json')
            assert item['index'] == index and item['token'] == token and item['bridge_bit_exact']
            with np.load(item['raw']['path']) as f:
                raw = torch.from_numpy(f['raw'].copy())
            value = pool_raw(raw)
        assert value.shape == (576, 1024) and torch.isfinite(value).all()
        self.cache[index] = value
        if len(self.cache) > 256:
            self.cache.popitem(last=False)
        return value

    def batch(self, indices):
        return torch.stack([self.one(i) for i in indices]).pin_memory()


class FixedData:
    def __init__(self, parts, cfg, device='cuda', engineering=False):
        self.cfg = cfg
        self.meta = read(NV / 'resources/DATA.json')
        sources = read(ROOT / 'manifests/SOURCES_V1.json')
        proof = read(sources['feedback']['path'])
        assert ref(sources['feedback']['path']) == sources['feedback']
        paths = proof['arrays']
        components = np.load(paths['components'], mmap_mode='r')
        marginal = np.load(paths['conditional_marginal'], mmap_mode='r')
        assert components.shape[:3] == (115434, 33, 5)
        self.train = np.asarray(self.meta['indices']['TRAIN'], np.int64)
        truth = np.asarray(marginal.mean(2) / 100, np.float32)
        target = np.asarray(components.mean(2), np.float32)
        # Formal source computes the same natural-TRAIN gap normalization.
        self.left, self.right = torch.triu_indices(33, 33, 1, device=device)
        self.truth = torch.as_tensor(truth, device=device)
        self.target = torch.as_tensor(target, device=device)
        self.pair_scale = max(1e-5, float((self.truth[self.train][:, self.left] -
                                         self.truth[self.train][:, self.right]).abs().sum(1).mean()))
        pred = read(sources['behavior_prediction']['path'])
        assert ref(sources['behavior_prediction']['path']) == sources['behavior_prediction']
        cache = np.load(pred['result']['path'])
        assert np.array_equal(cache['indices'], np.arange(115434))
        plans = cache['trajectories']
        cache.close()
        self.queries = []
        with torch.no_grad():
            for first in range(0, 115434, 256):
                trajectories = torch.as_tensor(plans[first:first+256], device=device)
                self.queries.append(parts['position'](trajectories.flatten(2)).detach())
        self.queries = torch.cat(self.queries)
        del plans
        self.ego = torch.as_tensor(np.array(np.load(B8 / 'cache/native_scene_v1/ego.npy', mmap_mode='r')), device=device)
        self.features = Features(raw_fallback=engineering) if cfg['mode'] == 'REUSE_RCD' else None
        self.reference_scene = None
        if cfg['mode'] == 'REF':
            self.reference_scene = torch.as_tensor(np.array(np.load(B8 / 'cache/native_scene_v1/scene.npy', mmap_mode='r')[:, :16]), device=device)

    def source_scene(self, indices):
        return self.features.batch(indices) if self.features else None

    def loss(self, logits, scores, indices, valid):
        ii = torch.as_tensor(indices, device=scores.device)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, self.target[ii], reduction='none').mean((1, 2))
        gap = self.truth[ii][:, self.left] - self.truth[ii][:, self.right]
        ranking = (torch.nn.functional.softplus(-(scores[:, self.left] - scores[:, self.right]) * gap.sign()) * gap.abs()).sum(1) / self.pair_scale
        weight = torch.as_tensor(valid, device=scores.device)
        return ((bce + ranking) * weight).sum(), bce.detach().mean(), ranking.detach().mean()
