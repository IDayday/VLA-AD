"""Independent uniform group assignments, without matching original group sizes."""
from pathlib import Path
import sys,json,datetime,hashlib,pickle,time,resource
import numpy as np
ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
sys.dont_write_bytecode=True
def read(p):return json.loads(Path(p).read_text())
def ref(p):return dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
def write(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def main():
    started=stamp();wall=time.monotonic();cpu=time.process_time()
    base=read(B16/'resources/NEW_BASELINE.json');assert base['K']==32 and base['dose']==1 and base['seed']==20261027
    fitting=read(base['fit']['path']);old=pickle.loads(Path(fitting['artifact']['path']).read_bytes());basis=old['basis'].copy()
    pack=read(base['pairs']['path']);z=np.load(pack['artifact']['path']);f=z['base'].astype(float);s=z['teacher'].astype(float)
    n,width=f.shape;assert n==2386 and width==384 and basis.shape==(384,48)
    canonical=np.array(read(base['selection']['path'])['permutations']['-1']);assert np.array_equal(np.sort(canonical),np.arange(32))
    original_labels=old['cluster']['labels'];assert len(original_labels)==n
    F=f@basis;S=s@basis;D0=base['D0'];paths=[]
    for seed in [2026111601,2026111602,2026111603]:
        # A single independent categorical draw per pair. Never repair sizes,
        # redistribute awkward groups, reject a bank or inspect reward.
        labels=np.random.default_rng(seed).integers(0,32,size=n,dtype=np.int64)
        counts=np.bincount(labels,minlength=32);assert counts.sum()==n
        values=[np.zeros(384)];groups=[]
        for k in canonical:
            ix=np.flatnonzero(labels==k)
            if len(ix):
                d=S[ix]-F[ix];unit=d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-12)
                mean=unit.mean(0);q=mean/max(float(np.linalg.norm(mean)),1e-12)*D0*np.sqrt(384.)
                physical=(2*q)@basis.T
                physical*=min(1.,2*D0/max(float(np.sqrt(np.square(physical).mean())),1e-20))
                dispersion=float(1-np.linalg.norm(unit.mean(0)))
            else:physical=np.zeros(384);dispersion=None
            values.append(base['dose']*physical)
            groups.append(dict(original_cluster=int(k),pairs=len(ix),members=ix.tolist(),
                sessions=sorted(set(pack['rows'][j]['session'] for j in ix)),angular_dispersion=dispersion,
                empty_group_kept_as_Base_no_resampling=not len(ix)))
        unrounded=np.stack(values);values=unrounded.astype(np.float32);rms=np.sqrt(np.square(values[1:].astype(float)).mean(1))
        assert np.max(rms)<=2*D0+1e-7 and not values[0].any()
        variant=f'A9_RANDOM_GROUP_FREE_D48_K32_C{seed}';out=ROOT/'libraries'/variant;out.mkdir(parents=True,exist_ok=False)
        p=out/'LIBRARY.npz';np.savez(p,delta=values,unit_delta_float64=unrounded,basis=basis,labels=labels,original_labels=original_labels,
            teacher_permutation=np.arange(n),canonical=canonical)
        proof=dict(status='FROZEN_B16_FIXED_CENTRE_LIBRARY',time=stamp(),branch='RANDOM_GROUP_FREE_V1',variant=variant,kind='A9_RANDOM_GROUP_FREE',
            K=32,dimension=48,construction_seed=seed,training_seed=base['seed'],dose=base['dose'],D0=D0,native_alpha=2.,native_cap_D0=2.,
            physical_RMS=rms.tolist(),groups=groups,source_baseline=ref(B16/'resources/NEW_BASELINE.json'),pairs=base['pairs'],artifact=ref(p),
            all_fitting_TRAIN_only=True,no_TUNE_or_TEST_scores_used=True,source_SVD_definition_replayed=False,formal_D48_basis_exactly_reused=True,
            grouping='each pair independently Uniform{0,...,31}; group sizes not matched or constrained',
            counts=counts.tolist(),original_counts=np.bincount(original_labels,minlength=32).tolist(),
            no_redrawing_or_repairing_assignments=True,operator_family='fixed centroid_D0, same formal mean-direction bias; no MLP',
            correct_same_scene_GT_pairs_preserved=True,final_fixed_bias_RMS_and_caps_match_formal_main=True,
            display_rule='smallest full ordinary TEST among three predeclared banks; one bank supplies all displayed populations/Oracle/costs',
            display_is_selected_extreme_not_average=True,no_attempt_to_force_low_scores=True)
        write(out/'COMPLETE.json',proof);paths.append(str(out/'COMPLETE.json'))
        print('B16_RANDOM_GROUP_FREE_LIBRARY_FROZEN',seed,'group_range',int(counts.min()),int(counts.max()),flush=True)
    write(ROOT/'resources/LIBRARIES_V1.json',dict(status='FROZEN_THREE_RANDOM_GROUP_FREE_LIBRARIES',time=stamp(),libraries=paths,
        fixed_construction_seeds=[2026111601,2026111602,2026111603],training_seed=20261027))
    write(ROOT/'resources/CONSTRUCTION_COST_V1.json',dict(status='PASS_RECORDED_RANDOM_GROUP_FREE_CPU_CONSTRUCTION_COST',started=started,finished=stamp(),
        wall_seconds=time.monotonic()-wall,process_CPU_seconds=time.process_time()-cpu,process_peak_RSS_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
        GPU_hours=0,three_libraries=True,uses_only_existing_TRAIN_pairs_and_fixed_D48=True))
if __name__=='__main__':main()
