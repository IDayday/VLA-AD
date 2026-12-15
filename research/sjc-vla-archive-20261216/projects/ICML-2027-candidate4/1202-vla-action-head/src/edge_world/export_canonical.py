"""Read author single-frame choices from immutable FIT logits on 16 physical PPUs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import socket
from time import monotonic

import numpy as np
import torch

import official_selection
from export import CUDA_COUNT, PARTS, ROOT, read, teacher, write_arrays, write_json


COHORTS = (*PARTS, 'full-fit')
SELECTORS = (official_selection.V1, official_selection.ARCHIVED_V2, official_selection.V2)


def canonical(cohort, executor):
    started = monotonic()
    folder = ROOT / cohort
    accepted = read(folder / 'complete.json')
    expected_status = 'accepted-full-fit' if cohort == 'full-fit' else 'accepted'
    sha_field = 'unified_sha256' if cohort == 'full-fit' else 'teacher_npz_sha256'
    path = folder / 'teacher.npz'
    source_sha = teacher.sha(path)
    if accepted['status'] != expected_status or accepted[sha_field] != source_sha:
        raise ValueError(f'Unaccepted or changed raw World4Scorer output: {cohort}')
    source = teacher.UPSTREAM / 'tools/inertial_reranking/run_navsim_v2.sh'
    author_line = 'agent.config.ttc=14 agent.config.ep=15 agent.config.comfort=2.1'
    if author_line not in source.read_text():
        raise ValueError('Pinned World4Scorer single-frame author weights changed')
    with np.load(path, allow_pickle=False) as z:
        tokens, logits, archived, poses = (z[k] for k in ('tokens', 'logits', 'selected', 'proposals'))
    if len(tokens) != accepted['count'] or len(tokens) != np.unique(tokens).size:
        raise ValueError(f'Wrong author selection FIT coverage: {cohort}')
    split = np.array_split(logits, CUDA_COUNT)

    def choose_device(i):
        device = f'cuda:{i}'
        selected = [official_selection.choose(split[i], weights, device) for weights in SELECTORS]
        uuid = str(torch.cuda.get_device_properties(i).uuid)
        return np.stack(selected, axis=1), uuid

    computed = list(executor.map(choose_device, range(CUDA_COUNT)))
    rows = np.concatenate([chosen for chosen, _ in computed])
    devices = {uuid for _, uuid in computed}
    if len(devices) != CUDA_COUNT or not np.array_equal(rows[:, :2], archived):
        mismatches = np.count_nonzero(rows[:, :2] != archived, axis=0).tolist()
        raise ValueError(f'Replayed v1/old-v2 decisions differ from archive: {cohort}, {mismatches}, {len(devices)} devices')
    corrected = rows[:, [0, 2]]
    output = teacher.ROOT / 'author-selection' / cohort
    output.mkdir(parents=True, exist_ok=True)
    destination = output / 'selected.npz'
    indices = np.arange(len(tokens))
    write_arrays(destination, dict(tokens=tokens, selected=corrected, v1_plan=poses[indices, corrected[:, 0]],
                                   v2_plan=poses[indices, corrected[:, 1]]))
    receipt = dict(status='AUTHOR_SINGLE_FRAME_SELECTIONS', cohort=cohort, count=len(tokens),
                   weights=[official_selection.V1, official_selection.V2],
                   archived_v2_weights=official_selection.ARCHIVED_V2, archived_selection_exactly_reproduced=True,
                   corrected_v2_different=int(np.count_nonzero(corrected[:, 1] != archived[:, 1])),
                   v1_vs_corrected_v2_different=int(np.count_nonzero(corrected[:, 0] != corrected[:, 1])),
                   device='cuda', physical_devices=sorted(devices), raw_npz_sha256=source_sha,
                   selected_sha256=teacher.sha(destination), author_script_sha256=teacher.sha(source),
                   source_sha256=teacher.sha(Path(official_selection.__file__)), elapsed_s=monotonic() - started)
    write_json(output / 'complete.json', receipt)
    print({k: v for k, v in receipt.items() if k != 'physical_devices'}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cohorts', nargs='+', choices=COHORTS)
    args = parser.parse_args()
    if (socket.gethostname() != 'dlc1y655hnd6ohva-master-0' or not os.environ.get('COMPUTE_POOL_TASK')
            or torch.cuda.device_count() != CUDA_COUNT):
        raise RuntimeError('Expected the authorized live 16-PPU World4Scorer node')
    torch.set_num_threads(1)
    with ThreadPoolExecutor(max_workers=CUDA_COUNT) as executor:
        for cohort in args.cohorts:
            canonical(cohort, executor)


if __name__ == '__main__':
    main()
