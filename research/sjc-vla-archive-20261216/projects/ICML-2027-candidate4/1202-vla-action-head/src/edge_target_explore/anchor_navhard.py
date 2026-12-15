"""Replay an identical HUGSIM-qualified replacement reference on full native NavHard."""

import argparse

import numpy as np

from anchor_explore import ANCHORS, BASE, ROOT, RULES, package, source
from hug_search import RUNTIME, digest, read
from navhard_after_hug import replay_exact
from readout import apply


def run(name):
    import torch

    path = ROOT / 'hug-full-accepted.json'
    h = read(path)
    formal = RUNTIME / ('anchor-' + name) / 'full/complete.json'
    if (h['strategy'] != name or h['formal_native_sha256'] != digest(formal) or h['full']['scenes'] != 436
            or h['full']['reconstructions'] != 81 or h['full']['hd'] < .45
            or h['rule'] != RULES[name] or not h['NAVTEST']):
        raise ValueError('This exact A/B strategy does not yet pass the full HUGSIM gate')
    rule = RULES[name]

    def predict(tokens, poses, ranking):
        torch.set_num_threads(1)
        actions = []
        for tag in ANCHORS[rule['reference']]:
            folder = BASE / 'benchmark-v1/NAVHARD/sft-g2/exports' / tag
            trajectory = folder / 'official-predictions.json'
            receipt = read(folder / 'official-complete.json')
            raw = read(trajectory)
            existing = source(tag)
            if (receipt['rows'] != 5912 or receipt['weights_sha256'] != existing['sha256']
                    or receipt['official_predictions_sha256'] != digest(trajectory) or set(raw) != set(tokens)):
                raise ValueError('The frozen direct seed is not the same physical full NavHard identity')
            actions.append(torch.from_numpy(np.array([raw[key] for key in tokens], dtype=np.float32)))
        core = package().core
        reference = actions[0] if len(actions) == 1 else core.decode(core.encode(torch.stack(actions, dim=1)).mean(1))
        return apply(np.concatenate((poses[:, :64], reference.numpy()[:, None]), axis=1), ranking, rule)

    replay_exact(name, {'full_hug_receipt': digest(path), 'HUGSIM_HD': h['full']['hd'], 'NAVTEST': h['NAVTEST'],
                        'rule': rule}, predict, ROOT / 'NAVHARD' / name)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name', choices=RULES)
    run(p.parse_args().name)
