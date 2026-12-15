"""Bind the full recording-separated A teacher labels, with explicit student row identities."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from data import ROOT, TASK, WORLD, read, sha, teacher_values, write

FULL = ROOT / 'full'
SOURCE = TASK / 'runtime/edge-full-controls/source-v1'
PARTS = ('priority-fit', 'full-fit-part-1', 'full-fit-part-2', 'full-fit-part-3')


def bind():
    out = FULL / 'labels'
    FULL.mkdir(parents=True, exist_ok=True)
    if (out / 'complete.json').is_file():
        proof = read(out / 'complete.json')
        if any(sha(out / k) != v for k, v in proof['files'].items()):
            raise ValueError('Changed full teacher binding')
        return proof
    source = read(SOURCE / 'complete.json')
    for name in ('token.npy', 'fit-rows.npy'):
        if sha(SOURCE / name) != source['files_sha256'][name]:
            raise ValueError('Full-A observation roster changed')
    tokens = np.load(SOURCE / 'token.npy')[np.load(SOURCE / 'fit-rows.npy')].astype(str)
    if len(set(tokens)) != 72075 or len(tokens) != 72075:
        raise ValueError('Invalid A population')
    lookup = {t: i for i, t in enumerate(tokens)}
    with TemporaryDirectory(dir=FULL, prefix='.bind-') as tmp:
        stage = Path(tmp) / 'labels'
        stage.mkdir()
        seen, refs = np.zeros(len(tokens), dtype=bool), {}
        poses = np.lib.format.open_memmap(stage / 'poses.npy', 'w+', dtype='float32', shape=(len(tokens), 64, 8, 3))
        values = np.lib.format.open_memmap(stage / 'values.npy', 'w+', dtype='float32', shape=(len(tokens), 64, 2))
        chosen = np.empty((len(tokens), 2), dtype=np.int64)
        for part in PARTS:
            raw = WORLD / 'exports' / part
            canonical = WORLD / 'author-selection' / part
            a, b = read(raw / 'complete.json'), read(canonical / 'complete.json')
            if (a['teacher_npz_sha256'] != sha(raw / 'teacher.npz') or b['raw_npz_sha256'] != a['teacher_npz_sha256']
                    or sha(canonical / 'selected.npz') != b['selected_sha256'] or b['weights'][1][-1] != 2.1):
                raise ValueError(f'Changed public teacher source: {part}')
            with np.load(raw / 'teacher.npz') as z, np.load(canonical / 'selected.npz') as selected:
                ts, traj = z['tokens'].astype(str), z['proposals']
                prob, top = teacher_values(z['logits']), selected['selected'].astype(np.int64)
                rows = np.array([lookup[t] for t in ts])
                maximum_loss = prob.max(1) - np.take_along_axis(prob, top[:, None, :], axis=1)[:, 0]
                if (seen[rows].any() or len(set(ts)) != len(rows) or not np.array_equal(selected['tokens'].astype(str), ts)
                        or np.max(maximum_loss) > .000002 or not np.isfinite(traj).all() or not np.isfinite(prob).all()
                        or not np.array_equal(traj[np.arange(len(ts)), top[:, 0]], selected['v1_plan'])
                        or not np.array_equal(traj[np.arange(len(ts)), top[:, 1]], selected['v2_plan'])):
                    raise ValueError(f'Unmatched corrected slot identities: {part}')
                poses[rows], values[rows], chosen[rows] = traj, prob, top
                seen[rows] = True
            refs[part] = [sha(raw / 'complete.json'), sha(canonical / 'complete.json')]
        if not seen.all():
            raise ValueError('Incomplete full-A labels')
        poses.flush(); values.flush()
        del poses, values
        np.save(stage / 'selected.npy', chosen, allow_pickle=False)
        np.save(stage / 'tokens.npy', tokens, allow_pickle=False)
        files = {f.name: sha(f) for f in stage.glob('*.npy')}
        result = {'status': 'FULL_A_AUTHOR_SUPERVISION_BOUND', 'rows': len(tokens), 'files': files, 'upstream': refs,
                  'observation_roster_sha256': sha(SOURCE / 'complete.json')}
        write(stage / 'complete.json', result)
        stage.rename(out)
    return result


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(bind()['rows'], flush=True)
