"""Bind the historically selected fourth-epoch joint NAVSIM SFT checkpoint."""

import hashlib
import json
from pathlib import Path


ALPA = Path('/mnt/workspace/Alpamayo')
BATCH = ALPA / '1127-batch4-edge-navsim-posttraining'
CHECKPOINT = BATCH / 'runs/g2-through-epoch-006/checkpoint-5268'
RECIPE = BATCH / 'vendor/alpamayo-recipes-622f9d23ff9e4961ba8c6aac71367776cdf6b016'
EDGE = BATCH / 'vendor/alpamayo2-edge-02f55a7aeabc1a2b9f7a80445c08e40bddc89f5e'
OPTICS = ALPA / '1126-edge-single-85/checkpoints/v023-stock-rig-motion/policy'
WEIGHTS_SHA256 = 'e1019667a2986b6c0e5372ef99dd64d196e1a71f1bc09c7522d3ea69904c40cf'


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def sft_identity(*, verify_weights=False):
    weights = CHECKPOINT / 'model.safetensors'
    if verify_weights and digest(weights) != WEIGHTS_SHA256:
        raise ValueError('G2 weight SHA differs')
    stats = json.loads((BATCH / 'selection/records/complete.json').read_text())['global_best']
    if any(row['group'] != 'g2' or row['epoch'] != 4 or row['checkpoint'] != str(CHECKPOINT)
           for row in stats.values()):
        raise ValueError('The selected native g2 checkpoint differs')
    recipe = RECIPE / 'recipes/alpamayo2edge_sft'
    files = [BATCH / name for name in (
        'selection/code/generation.py', 'selection/code/visuals.py', 'code/navsim_data.py',
        'code/prepare.py', 'cache_opt/code/cache_format.py', 'work/index/summary.json',
        'selection/index/accepted.json', 'selection/records/complete.json',
    )]
    files += [recipe / name for name in ('processor.py', 'models/utils.py', 'models/public_inference.py',
                                        'models/trainable_alpamayo2_edge.py')]
    files += [CHECKPOINT / name for name in ('config.json', 'processor_config.json', 'chat_template.jinja',
                                            'tokenizer.json', 'tokenizer_config.json')]
    binding = {str(path): {'sha256': digest(path), 'bytes': path.stat().st_size} for path in files}
    binding[str(weights)] = {'sha256': WEIGHTS_SHA256, 'bytes': weights.stat().st_size}
    return dict(variant='sft-g2-e004', checkpoint=str(CHECKPOINT), group='g2', epoch=4,
                train_steps=5268, input='official g2 optical crop, nominal captures and anchored prompt',
                files=binding)
