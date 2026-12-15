"""Run the unchanged official export with its JSON serializer explicitly bound."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys

import numpy as np
import torch

ENTRY = Path(__file__).resolve()
ORIGINAL = ENTRY.with_name('evaluate.py')
spec = spec_from_file_location('candidate4_full_support_evaluation', ORIGINAL)
calibration = module_from_spec(spec)
spec.loader.exec_module(calibration)
ROOT = calibration.ROOT / 'engineering/full-evaluation-json'


def smoke(split):
    lock = calibration.locked()
    sys.path.insert(0, str(calibration.TASK / 'src/edge_proposals'))
    from full_eval import external_observation

    mapped, aux, feature_sha = external_observation('sft-g2', split)
    count = 32
    ids = np.arange(count)
    x = mapped.gather(ids)
    tokens = mapped.tokens[ids].tolist()
    models = {}
    critics = {}
    for seed in calibration.SEEDS:
        for method in calibration.EXTERNAL:
            model = calibration.model_from_weights(calibration.checkpoint(seed, method),
                                                  lock['weights'][f'{method}-{seed}'])
            if method == 'original':
                models[seed] = model
            else:
                critics[seed, method] = model.value
    results = calibration.inference_for_batch(models, critics, x['z'], x['query'], torch.from_numpy(aux[ids]))
    out = ROOT / split
    files = {}
    for name, values in results.items():
        if values.shape != (count, 8, 3) or not np.isfinite(values).all():
            raise ValueError(f'Unexpected real {split} exported trajectory batch')
        path = out / (name + '.json')
        payload = dict(zip(tokens, values.tolist(), strict=True))
        calibration.atomic(path, lambda stream: stream.write(
            calibration.json.dumps(payload, separators=(',', ':'), allow_nan=False).encode()))
        committed = json.loads(path.read_bytes())
        if list(committed) != tokens:
            raise ValueError('Official JSON changed the token set or row order')
        np.testing.assert_array_equal(np.asarray(list(committed.values()), dtype=np.float32), values)
        files[name] = calibration.sha(path)
    calibration.write(out / 'complete.json', dict(status='accepted', count=count, split=split,
        feature_sha256=feature_sha, freeze_sha256=calibration.sha(calibration.LOCK), writes=files,
        entry_sha256=calibration.sha(ENTRY), original_sha256=calibration.sha(ORIGINAL),
        token_and_pose_roundtrip_exact=True))
    print(split, count, len(files), 'real registered-policy JSON write/read replay exact', flush=True)


def full(split):
    p = ROOT / split
    proof = calibration.read(p / 'complete.json')
    if (proof['status'] != 'accepted' or proof['split'] != split or proof['count'] != 32
            or proof['entry_sha256'] != calibration.sha(ENTRY)
            or proof['original_sha256'] != calibration.sha(ORIGINAL)
            or proof['freeze_sha256'] != calibration.sha(calibration.LOCK)
            or any(calibration.sha(p / (name + '.json')) != sha for name, sha in proof['writes'].items())):
        raise ValueError(f'The real {split} JSON replay proof changed')
    calibration.official_exports(split)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('smoke','full'))
    parser.add_argument('--split', choices=('TEST','NAVHARD'), required=True)
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args()
    calibration.json = json
    torch.set_num_threads(args.threads)
    (smoke if args.phase == 'smoke' else full)(args.split)
