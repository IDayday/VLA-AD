"""Freeze twelve INNER MLP endpoints before any held-session G feedback."""
from pathlib import Path
import pickle
import sys
import numpy as np
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent


def main():
    manifest=read(ROOT/'S203_K1/SOURCE_MANIFEST.json')
    states=pickle.loads(Path(manifest['artifact']['path']).read_bytes());inner=states['INNER']
    rows=[];operators=[]
    for width in manifest['widths']:
        for seed in manifest['fit_initializations']:
            for updates in manifest['checkpoints']:
                path=ROOT/f'S203_K1/fit/INNER/MLP_W{width}_S{seed}/U{updates:05d}/COMPLETE.json'
                row=read(path);assert row['stage']=='INNER' and row['width']==width and row['seed']==seed
                operator=pickle.loads(Path(row['artifact']['path']).read_bytes())
                assert operator['completed']==updates
                rows.append(dict(slot=len(rows)+1,width=width,seed=seed,updates=updates,checkpoint=ref(path)))
                operators.append(dict(snapshot=operator,lambda_fixed=1.,source=ref(path)))
    folder=ROOT/'libraries/S203_INNER_CAL'
    folder.mkdir(parents=True,exist_ok=False)
    with (folder/'CONDITIONAL.pkl').open('xb') as stream:
        pickle.dump(dict(basis=inner['basis'],center=inner['center'],D0=inner['D0'],operators=operators),stream,protocol=5)
    np.savez(folder/'PLACEHOLDER.npz',delta=np.zeros((13,384),np.float32))
    np.save(folder/'CAL_indices.npy',np.asarray([r['global_index'] for r in manifest['CAL_cases']],np.int64))
    save(folder/'COMPLETE.json',dict(status='FROZEN_B16_S2_CONDITIONAL_LIBRARY',branch='S2',
        variant='S203_INNER_CAL',kind='S203_CONDITIONAL_MLP',K=12,dose=1.,
        artifact=ref(folder/'PLACEHOLDER.npz'),conditional_operator_payload=ref(folder/'CONDITIONAL.pkl'),
        evaluation_indices_path=str((folder/'CAL_indices.npy').resolve()),evaluation_count=2048,
        candidates=rows,source_manifest=ref(ROOT/'S203_K1/SOURCE_MANIFEST.json'),
        native_alpha=2.,native_cap_D0=2.,physical_rule='Delta=2*q*B.T, clip RMS at 2*INNER_D0, then apply lambda.',
        no_TUNE_or_TEST=True,selection_is_only_WITHIN_WIDTH=True,
        not_an_online_thirteen_candidate_K1_method=True))
    print('STRONG_K1_CAL_13_CANDIDATES_FROZEN',len(rows),flush=True)


if __name__=='__main__':main()
