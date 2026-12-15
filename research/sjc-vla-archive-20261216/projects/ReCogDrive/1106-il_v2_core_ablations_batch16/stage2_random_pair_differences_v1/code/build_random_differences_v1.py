"""Replace every fitted paired difference by an independent random vector.

One global RMS unit is matched to the frozen main method; no individual GT
direction, amplitude, success score or endpoint participates in generation.
All downstream spherical clustering/SVD/centroid equations are unchanged.
"""
from pathlib import Path
import os,sys,json,datetime,hashlib,pickle
import numpy as np
ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(B16/'frozen/train_v1'))
from b13_common import environment

def read(p):return json.loads(Path(p).read_text())
def ref(p):return dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
def write(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def build(seed):
    environment('random_pair_diff_v1/build/'+str(seed),'v2')
    import torch
    torch.set_num_threads(1)
    from b13_expert_fit import modules
    from scipy.optimize import linear_sum_assignment
    geo,_=modules();geo.K_MENU=tuple(range(1,33))
    baseline=read(B16/'resources/NEW_BASELINE.json')
    assert baseline['K']==32 and baseline['dose']==1 and baseline['seed']==20261027
    source=read(baseline['pairs']['path']);z=np.load(source['artifact']['path'])
    f=z['base'].astype(np.float64);indices=z['indices'].copy();n,width=f.shape
    assert n==baseline['pairs_count']==2386 and width==384
    # Read only the Base side, roster and a single frozen global scale.
    # No z['teacher'], z['delta'], case reward or individually matched RMS.
    rng=np.random.default_rng(seed);directions=rng.standard_normal((n,width))
    directions/=np.linalg.norm(directions,axis=1,keepdims=True)
    raw_lengths=rng.uniform(0.,2.,size=n)
    lengths=raw_lengths/np.median(raw_lengths)*baseline['D0']
    differences=directions*lengths[:,None]*np.sqrt(width)
    s=f+differences;actual=s-f;rms=np.sqrt(np.square(actual).mean(1));D0=float(np.median(rms))
    assert np.all(rms>0) and abs(D0-baseline['D0'])<1e-12
    assert np.allclose(actual,differences,rtol=0,atol=1e-12)
    assert np.max(abs(np.linalg.norm(directions,axis=1)-1))<1e-12
    tokens=[r['token'] for r in source['rows']];sessions=[r['session'] for r in source['rows']]
    space=geo.fit_space(f,s,rms,'D','valid_shared384',48);assert space['status']=='VALID_SPACE'
    basis=space['basis'];geometry=geo.geometry(basis,dict(view='valid_shared384'),np.full(n,.5),actual,rms)
    identity=hashlib.sha256(actual.astype('<f8').tobytes()+str(seed).encode()).hexdigest()
    clustering=geo.cluster(geometry,'C_to_P',32,tokens,sessions,identity)
    assert clustering['status']=='VALID_DIRECTION_CLUSTER'
    # C_to_P clusters the raw full384 unit directions, independently of B.
    anchors=np.random.default_rng(2026111326+32).normal(size=(32,384));anchors/=np.linalg.norm(anchors,axis=1,keepdims=True)
    rr,cc=linear_sum_assignment(-(anchors@clustering['centers'].T));assert np.array_equal(rr,np.arange(32))
    labels=clustering['labels'];F=f@basis;S=s@basis;values=[np.zeros(384)];groups=[]
    for k in cc:
        ix=np.flatnonzero(labels==k);assert len(ix)
        d=S[ix]-F[ix];unit=d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-12)
        mean=unit.mean(0);q=mean/max(float(np.linalg.norm(mean)),1e-12)*D0*np.sqrt(384.)
        physical=(2*q)@basis.T
        physical*=min(1.,2*D0/max(float(np.sqrt(np.square(physical).mean())),1e-20))
        values.append(baseline['dose']*physical)
        groups.append(dict(original_cluster=int(k),pairs=len(ix),members=ix.tolist(),
            sessions=sorted(set(sessions[j] for j in ix)),angular_dispersion=float(1-np.linalg.norm(unit.mean(0)))))
    unrounded=np.stack(values);values=unrounded.astype(np.float32)
    assert values.shape==(33,384) and not values[0].any() and np.isfinite(values).all()
    physical_rms=np.sqrt(np.square(values[1:].astype(float)).mean(1))
    assert np.max(abs(physical_rms-2*baseline['D0']))<1e-7
    variant=f'A8_RANDOM_PAIR_DIFF_D48_K32_C{seed}';out=ROOT/'libraries'/variant;out.mkdir(parents=True,exist_ok=False)
    pairs=out/'RANDOM_PAIRS.npz';np.savez(pairs,base=f,synthetic_teacher=s,delta=actual,indices=indices,
        independent_directions=directions,raw_uniform_lengths=raw_lengths,random_RMS=rms)
    artifact=out/'LIBRARY.npz';np.savez(artifact,delta=values,unit_delta_float64=unrounded,basis=basis,
        labels=labels,teacher_permutation=np.arange(n),canonical=cc)
    details=out/'GEOMETRY.pkl';details.write_bytes(pickle.dumps(dict(space=space,clustering=clustering),protocol=pickle.HIGHEST_PROTOCOL))
    proof=dict(status='FROZEN_B16_FIXED_CENTRE_LIBRARY',time=stamp(),branch='RANDOM_PAIR_DIFF_V1',variant=variant,
        kind='A8_RANDOM_PAIR_DIFF',K=32,dimension=48,construction_seed=seed,training_seed=baseline['seed'],dose=baseline['dose'],
        D0=D0,native_alpha=2.,native_cap_D0=2.,physical_RMS=physical_rms.tolist(),groups=groups,
        source_baseline=ref(B16/'resources/NEW_BASELINE.json'),pairs=ref(pairs),source_roster=baseline['pairs'],
        artifact=ref(artifact),geometry=ref(details),original_pair_count=n,all_fitting_TRAIN_only=True,no_TUNE_or_TEST_scores_used=True,
        operator_family='fixed centroid_D0 (same actual source family)',source_SVD_definition_replayed=True,
        randomness='independent full384 isotropic Gaussian unit directions; independent Uniform(0,2) lengths, common median-RMS calibration only',
        raw_random_RMS_quantiles=np.quantile(rms,[0,.1,.5,.9,1]).tolist(),
        per_sample_GT_directions_amplitudes_endpoints_and_scores_not_read=True,
        no_ePDMS_qualification_or_random_sample_rejection=True,full384_clustering_before_projection=True,
        retains_same_GT_qualified_TRAIN_source_roster_as_control=True,
        normalization_removes_most_individual_amplitude_effect_and_centroid_sets_final_shared_RMS=True,
        no_favorable_bank_selection=True)
    write(out/'COMPLETE.json',proof);print('B16_RANDOM_DIFF_LIBRARY_FROZEN',seed,n,D0,flush=True)
    return str(out/'COMPLETE.json')

def main():
    paths=[build(seed) for seed in [2026111601,2026111602,2026111603]]
    write(ROOT/'resources/LIBRARIES_V1.json',dict(status='FROZEN_THREE_RANDOM_DIFFERENCE_LIBRARIES',time=stamp(),libraries=paths,
        fixed_construction_seeds=[2026111601,2026111602,2026111603],training_seed=20261027,
        no_reading_true_pair_targets=True,no_new_GT_optimization=True))

if __name__=='__main__':main()
