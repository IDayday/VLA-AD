"""Check observed prefixes against the public CPU pose recurrence after replay is frozen."""

from collections import Counter
from pathlib import Path
import sys

import numpy as np

from audit import OUT, FIRST, CONFIRM, confirm_inputs, exact_key, first_inputs, load_cases, native_replay
from qwen_cohort import digest, read, write_local


def check():
    replay_lock = OUT / "replay-lock.json"
    if not replay_lock.is_file():
        raise ValueError("Freeze the teacher before opening native pose traces")
    expected = {b: read(b/'binding.json')['sample'] for b in (FIRST, CONFIRM)}
    cases = {c['id']:c for c in load_cases([r['id'] for k in expected.values() for r in k])}
    output = {}
    for label, root, name in [('12_mixed26',FIRST,'mixed26'), ('12_qwen5',FIRST,'qwen5'), ('8_confirm_qwen5',CONFIRM,'qwen5')]:
        records = []
        total = Counter()
        for r in expected[root]:
            point = root / ('private-oracle' if root == CONFIRM else f'private-oracle/{name}') / r['id'] / 'exhaustive.json'
            public = root / ('cases' if root == CONFIRM else f'cases/{name}') / f"{r['id']}.json"
            if not (point.is_file() and public.is_file()):
                continue
            meta = read(public)['strategies']['exhaustive']
            native_sha = meta.get('private_oracle_sha256', meta.get('private_sha256'))
            if digest(point) != native_sha:
                raise ValueError('Observed trace checksum differs from original exhaustive receipt')
            package = confirm_inputs(r) if root == CONFIRM else first_inputs(r,name)
            paths = [native_replay(cases[r['id']], u) for u in package['controls']]
            stats = Counter()
            places = []
            maximum = 0.
            for run in read(point):
                if 'trace' not in run:
                    stats['refused'] += 1
                    continue
                arm = run['trace']
                a = run['action']
                stats['arms'] += 1
                stats['steps'] += len(arm['steps'])
                for j, tick in enumerate(arm['steps'],1):
                    real = np.asarray(tick['world_ego_state'][:3])
                    cpu = paths[a][j,:3]
                    diff = float(np.max(np.abs(real-cpu)))
                    maximum = max(maximum,diff)
                    if exact_key(real) != exact_key(cpu):
                        stats['different_steps'] += 1
                        if len(places) < 6:
                            places.append([run['world'],a,j,diff])
            total.update(stats)
            records.append({'id':r['id'],'native_sha256':native_sha,'counts':dict(stats),
                            'max_position_or_heading_ulp_visible_difference':maximum,'first_differences_world_action_step_abs':places})
        output[label] = {'coverage':len(records),'frozen_cases':len(expected[root]),'counts':dict(total),'cases':records}
        print(label,len(records),dict(total),flush=True)
    write_local(OUT/'native-pose-parity.json', {'replay_lock_sha256':digest(replay_lock),'by_menu':output})


if __name__ == '__main__':
    check()
