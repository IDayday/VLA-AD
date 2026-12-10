"""Complete103288 native-student64 scorer data, preserving both source origins."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from tools.qwen_drive_64.bank_records import LABEL_KEYS, validate_record
from tools.qwen_drive_64.complete_navtrain_sources import CompleteNavtrainSources
from tools.qwen_drive_64.prefix import DEFAULT_CHECKPOINT, FEATURE_SPEC
from tools.qwen_drive_64.training_data import INPUT_KEYS


class CompleteNavtrainScorerScenes:
    def __init__(self, registry, features, bank, generator_checkpoint, tokens=None, io_threads=2,
                 generator_step=60000):
        self.sources = CompleteNavtrainSources(registry)
        self.tokens = self.sources.tokens
        self.features = Path(features); self.bank = Path(bank)
        manifest = json.loads((self.bank / 'manifest.json').read_text())
        self.generator = str(Path(generator_checkpoint).resolve())
        self.generator_step = int(generator_step)
        if (manifest.get('schema') != 'qwendrive64_complete_student64_bank_v1' or manifest.get('state') != 'passed'
                or manifest.get('scene_count') != 103288 or manifest.get('origin_partition_counts') != {'train': 85109, 'validation': 18179}
                or manifest.get('feature_spec') != FEATURE_SPEC or manifest.get('candidate_count') != 64
                or manifest.get('generator_checkpoint') != self.generator or manifest.get('generator_step') != self.generator_step
                or manifest.get('candidate_slots') != 103288 * 64):
            raise ValueError('formal scorer requires the complete bank of its declared frozen generator')
        self.banks = manifest['sources']
        if set(self.banks) != {'train', 'validation'}:
            raise ValueError('complete scorer data cannot omit either original source partition')
        self.metadata = {}
        for origin, count in (('train', 85109), ('validation', 18179)):
            entry = self.banks[origin]
            metadata = json.loads((Path(entry['scored']) / 'generator.json').read_text())
            if (entry['scene_count'] != count or metadata['partition'] != origin
                    or metadata['generator_checkpoint'] != self.generator or metadata['generator_step'] != self.generator_step
                    or metadata['feature_spec'] != FEATURE_SPEC or metadata['candidate_count'] != 64
                    or metadata['sanity_only'] or metadata.get('subset_tokens') is not None
                    or json.loads((Path(entry['candidates']) / 'generator.json').read_text()) != metadata):
                raise ValueError('formal scorer source metadata differs from the complete native student pool')
            self.metadata[origin] = metadata
        if tokens is not None:
            selected = json.loads(Path(tokens).read_text())
            if (len(selected) != 64 or len(set(selected)) != 64 or not set(selected).issubset(self.tokens)
                    or {self.sources.origin(token) for token in selected} != {'train', 'validation'}):
                raise ValueError('scorer numerical fixture must include64 unique actual scenes from both sources')
            self.tokens = sorted(selected)
        self.io = ThreadPoolExecutor(max_workers=io_threads)

    def __len__(self): return len(self.tokens)

    def one(self, index):
        token = self.tokens[index]; origin = self.sources.origin(token)
        feature = torch.load(self.features / (token + '.pt'), map_location='cpu', weights_only=False)
        if (feature['token'] != token or feature['feature_spec'] != FEATURE_SPEC
                or feature['backbone_checkpoint'] != str(DEFAULT_CHECKPOINT)
                or feature['prefix'].shape != (352, 2560) or feature['prefix'].dtype != torch.bfloat16
                or not torch.isfinite(feature['prefix']).all() or feature['ego'].shape != (8,)
                or not torch.isfinite(feature['ego']).all()):
            raise ValueError('complete scorer observed feature identity/shape/dtype differs')
        result = {key: feature[key] for key in INPUT_KEYS}
        with np.load(Path(self.banks[origin]['scored']) / (token + '.npz'), allow_pickle=False) as record:
            validate_record(record, token, origin, 64, self.metadata[origin], scored=True)
            result.update({key: torch.from_numpy(record[key].copy()) for key in ('candidate_trajectories',) + LABEL_KEYS})
        return result

    def batch(self, indices, device):
        rows = list(self.io.map(self.one, indices))
        result = {key: torch.stack([row[key] for row in rows]) for key in rows[0]}
        if device.type == 'cpu': result['prefix'] = result['prefix'].float()
        return {key: value.to(device, non_blocking=True) for key, value in result.items()}

    def close(self): self.io.shutdown(wait=True)
