"""Independent Gaussian directions within the frozen main D48, scalar RMS only."""
from pathlib import Path
import os,sys,json,pickle,hashlib,datetime
import numpy as np
ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent;W=B16.parent
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib.common import read,atomic,stamp

def ref(p):return dict(path=str(p.resolve()),sha256=hashlib.sha256(p.read_bytes()).hexdigest())

def random_vectors(basis,slot_rms,seed):
    # This pure generator cannot read learned expert coordinates or scores.
    rng=np.random.default_rng(seed);r=rng.standard_normal((32,48))
    mapped=r@basis.T;direction=mapped/np.linalg.norm(mapped,axis=1,keepdims=True)
    physical=direction*(slot_rms[:,None]*np.sqrt(384.))
    return r,direction,physical


def main():
    ROOT.joinpath('libraries').mkdir(exist_ok=True)
    main=read(B16/'resources/NEW_BASELINE.json');fit=read(main['fit']['path'])
    proposal=pickle.load(open(fit['artifact']['path'],'rb'));basis=proposal['basis']
    assert basis.shape==(384,48) and np.max(abs(basis.T@basis-np.eye(48)))<1e-10
    original=np.load(Path(main['main_native_unit_deltas']['path']).parent/'delta.npy',mmap_mode='r')
    first=np.array(original[0],np.float64);assert first.shape==(33,384) and np.array_equal(original[-1],original[0])
    rms=np.sqrt(np.square(first[1:]).mean(1));assert np.max(abs(rms-np.array(main['physical_RMS_before_outer_lambda'])))<1e-7
    source_residual=np.max(abs(first[1:]-(first[1:]@basis)@basis.T));assert source_residual<1e-6
    assert main['dose']==1 and main['native_alpha']==main['native_cap_D0']==2
    models=[];sourcecfg=read(W/'1106-il_v2_k32_cross_benchmark_evaluation/configs/K32_L1_S20261027_R2.json')
    for seed in [2026111601,2026111602,2026111603]:
        raw,unit,physical=random_vectors(basis,rms,seed)
        value=np.concatenate([np.zeros((1,384)),physical],0).astype(np.float32)
        slot_rms=np.sqrt(np.square(value[1:].astype(np.float64)).mean(1))
        residual=float(np.max(abs(value[1:]-(value[1:]@basis)@basis.T)))
        assert np.max(abs(slot_rms-rms))<1e-7 and residual<1e-6
        assert np.isfinite(value).all() and not value[0].any()
        variant='S255_LEARNED_D48_RANDOM_C'+str(seed);folder=ROOT/'libraries'/variant;folder.mkdir(exist_ok=False)
        artifact=folder/'LIBRARY.npz';np.savez(artifact,delta=value,basis=basis,random_coordinates=raw,random_unit_physical=unit,unit_delta_float64=np.vstack([np.zeros((1,384)),physical]))
        proof=dict(status='FROZEN_B16_FIXED_CENTRE_LIBRARY',time=stamp(),branch='S255_LEARNED_D48_RANDOM_V1',variant=variant,
            kind='S255_LEARNED_D48_RANDOM_DIRECTIONS',K=32,dimension=48,dose=1.,D0=main['D0'],native_alpha=2.,native_cap_D0=2.,
            construction_seed=seed,training_seed=20261027,artifact=ref(artifact),source_baseline=ref(B16/'resources/NEW_BASELINE.json'),
            source_fit=main['fit'],source_basis_artifact=fit['artifact'],source_space='exact unchanged main learned D48',
            operator_family='fixed bias (same structure as all main K32 centroid_D0)',RNG='numpy.default_rng PCG64 standard_normal shape(32,48)',numpy_version=np.__version__,
            physical_RMS=slot_rms.tolist(),source_physical_RMS=rms.tolist(),maximum_RMS_error=float(abs(slot_rms-rms).max()),
            maximum_out_of_subspace_residual=residual,source_expert_subspace_residual=float(source_residual),
            pre_cap_physical_RMS=slot_rms.tolist(),post_cap_physical_RMS=slot_rms.tolist(),native_cap_rounding_tolerance=1e-7,
            alpha_lambda_already_in_delta=True,no_second_scaling=True,source_fixed_deltas_audit_only=True,
            random_generator_inputs=['original basis','per-slot scalar physical RMS','predeclared seed'],
            no_original_coordinates_angles_labels_or_scores_used_by_generator=True,no_feedback_guided_rejection_or_sign_flip=True,
            retains_GT_only_through_learned_D48=True,matching_source_pair_count=2386)
        atomic(folder/'COMPLETE.json',proof)
        feedback=B16/'feedback'/proof['branch']/variant
        config=dict(sourcecfg,name='S255_C'+str(seed)+'_S20261027',ablation='S255_LEARNED_D48_RANDOM',
            feedback=str(feedback/'K32/merged/v1/L0/COMPLETE.json'),delta_path=str(feedback/'teacher/delta.npy'),
            behavior_teacher=str(feedback/'teacher/COMPLETE.json'),workflow_root=str(ROOT/'workflow'),
            source_library=str(folder/'COMPLETE.json'),construction_seed=seed)
        config.pop('engineering_recovery',None)
        cp=ROOT/'configs'/(variant+'.json');atomic(cp,config)
        models.append(dict(slug='C'+str(seed),construction_seed=seed,library=str(folder/'COMPLETE.json'),folder=str(feedback),config=str(cp)))
    atomic(ROOT/'resources/MODELS_V1.json',dict(status='FROZEN_THREE_LEARNED_D48_RANDOM_MODELS',time=stamp(),models=models,training_seed=20261027))
    atomic(ROOT/'resources/LIBRARIES_V1.json',dict(status='FROZEN_THREE_LEARNED_D48_RANDOM_LIBRARIES',time=stamp(),libraries=[m['library'] for m in models]))
    print(json.dumps(dict(status='PASS_THREE_LIBRARIES_FROZEN',models=[m['slug'] for m in models],original_D48_preserved=True)),flush=True)
if __name__=='__main__':main()
