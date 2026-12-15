"""Version 6 adds user-requested D1/D2/D3; frozen source recipe unchanged."""
from pathlib import Path
import os,sys,json,hashlib,pickle,argparse,datetime
import numpy as np
R=Path(__file__).resolve().parents[1];B=R.parent/'1102-repair_framework_consolidation_batch13';sys.path.insert(0,str(R/'frozen/train_v1'))
from b13_common import environment,read,ref,atomic

def cross_session_permutation(sessions,seed):
 rng=np.random.default_rng(seed);session=np.asarray(sessions);n=len(session);assert max(np.unique(session,return_counts=True)[1])<=n/2
 p=rng.permutation(n)
 for iteration in range(n*20):
  bad=np.flatnonzero(session[p]==session)
  if not len(bad):break
  i=int(bad[0]);possible=np.flatnonzero((session[p]!=session[i])&(session!=session[p[i]]));assert len(possible);j=int(rng.choice(possible));p[i],p[j]=p[j],p[i]
 assert np.array_equal(np.sort(p),np.arange(n)) and np.all(session[p]!=session);return p

def make(branch,kind,construction_seed=0,dimension=48,K=None):
 environment('b16_library/'+branch+'/'+kind+'/'+str(construction_seed),'v2')
 import torch
 from b13_expert_fit import modules
 from scipy.optimize import linear_sum_assignment
 torch.set_num_threads(1);geo,_=modules();geo.RANKS=tuple(sorted(set(geo.RANKS)|{1,2,3,4,8,12,16,24,48,96,192}));base=read(R/f'resources/{branch}_BASELINE.json');assert set(base['operator_families'])=={'centroid_D0'}
 original=pickle.loads(Path(read(base['fit']['path'])['artifact']['path']).read_bytes());pair=read(base['pairs']['path']);z=np.load(pair['artifact']['path']);f=z['base'].astype(np.float64);s=z['teacher'].astype(np.float64);delta=(s-f) if branch in ['GEOMETRY','NEW'] else z['delta'].astype(np.float64);n=len(f);assert np.array_equal(original['fit_indices'],np.arange(n));D0=float(base['D0']);K=int(K or base['K']);dose=float(base['dose']);original_labels=original['cluster']['labels'].astype(np.int64);sessions=[x['session'] for x in pair['rows']];tokens=[x['token'] for x in pair['rows']]
 selection=read(base['selection']['path']);canonical=selection['permutations']['-1'];old_basis=original['basis'];rms=np.sqrt(np.square(delta).mean(1));source_sha=pair['artifact']['sha256'];permutation=np.arange(n);clustering=None
 # Reproduce exactly the original SVD definition, including the normalization floor.
 full_space=geo.fit_space(f,s,rms,'D','valid_shared384',192);assert full_space['status']=='VALID_SPACE';Bfull=full_space['basis'];assert np.max(abs(Bfull[:,:48]@Bfull[:,:48].T-old_basis@old_basis.T))<1e-8
 if kind=='A1_SHUFFLE':
  permutation=cross_session_permutation(sessions,construction_seed);s=s[permutation];delta=s-f;rms=np.sqrt(np.square(delta).mean(1));space=geo.fit_space(f,s,rms,'D','valid_shared384',48);basis=space['basis'];g=geo.geometry(basis,dict(view='valid_shared384'),np.full(n,.5),delta,rms);identity=hashlib.sha256((source_sha+'|A1|'+str(construction_seed)).encode()).hexdigest();geo.K_MENU=tuple(range(1,max(32,K)+1));clustering=geo.cluster(g,'C_to_P',K,tokens,sessions,identity);assert clustering['status']=='VALID_DIRECTION_CLUSTER';labels=clustering['labels'];anchors=np.random.default_rng(2026111326+K).normal(size=(K,384));anchors/=np.linalg.norm(anchors,axis=1,keepdims=True);rr,cc=linear_sum_assignment(-(anchors@clustering['centers'].T));assert np.array_equal(rr,np.arange(K));canonical=cc.tolist()
 elif kind=='A3_RANDOM_GROUP':
  basis=old_basis.copy();labels=np.random.default_rng(construction_seed).permutation(original_labels);assert np.array_equal(np.bincount(labels,minlength=K),np.bincount(original_labels,minlength=K))
 elif kind=='A4_RANDOM384':
  basis=np.eye(384);labels=original_labels
 elif kind=='A2_DIMENSION':
  assert dimension in [1,2,3,4,8,12,16,24,96,192,384];basis=np.eye(384) if dimension==384 else Bfull[:,:dimension];labels=original_labels
 elif kind=='A5_K':
  basis=old_basis.copy();geo.K_MENU=tuple(range(1,33));g=geo.geometry(basis,dict(view='valid_shared384'),np.full(n,.5),delta,rms);identity=hashlib.sha256((source_sha+'|-1').encode()).hexdigest();clustering=geo.cluster(g,'C_to_P',K,tokens,sessions,identity);assert clustering['status']=='VALID_DIRECTION_CLUSTER';labels=clustering['labels'];anchors=np.random.default_rng(2026111326+K).normal(size=(K,384));anchors/=np.linalg.norm(anchors,axis=1,keepdims=True);rr,cc=linear_sum_assignment(-(anchors@clustering['centers'].T));canonical=cc.tolist()
 else:raise ValueError(kind)
 label=f'{kind}_D{basis.shape[1]}_K{K}_C{construction_seed}';out=R/'libraries'/branch/label;assert not out.exists();out.mkdir(parents=True)
 if kind=='A4_RANDOM384':
  rng=np.random.default_rng(construction_seed);unit=rng.normal(size=(K,384));unit/=np.linalg.norm(unit,axis=1,keepdims=True);reference=float(np.median(base['physical_RMS_before_outer_lambda']));physical=unit*reference*np.sqrt(384.);physical*=np.minimum(1.,2*D0/np.sqrt(np.square(physical).mean(1)))[:,None];values=np.vstack([np.zeros(384),dose*physical]);groups=[]
 else:
  F=f@basis;S=s@basis;values=[np.zeros(384)];groups=[]
  for k in canonical:
   ix=np.flatnonzero(labels==k);assert len(ix);d=S[ix]-F[ix];unit=d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-12);mean=unit.mean(0);q=mean/max(float(np.linalg.norm(mean)),1e-12)*D0*np.sqrt(384.);physical=(2*q)@basis.T;physical*=min(1.,2*D0/max(float(np.sqrt(np.square(physical).mean())),1e-20));values.append(dose*physical);groups.append(dict(original_cluster=int(k),pairs=len(ix),members=ix.tolist(),teacher_members=permutation[ix].tolist(),sessions=sorted(set(sessions[j] for j in ix)),angular_dispersion=float(1-np.linalg.norm(unit.mean(0)))))
  values=np.stack(values)
 unrounded=values.copy();values=values.astype(np.float32);assert values.shape==(K+1,384) and np.isfinite(values).all() and not values[0].any();actual=np.sqrt(np.square(values[1:].astype(float)).mean(1));assert max(actual)<=dose*2*D0+1e-7
 arrays=out/'LIBRARY.npz';np.savez(arrays,delta=values,unit_delta_float64=unrounded/dose,basis=basis,labels=labels,teacher_permutation=permutation,original_labels=original_labels,canonical=np.array(canonical))
 proof=dict(status='READY_B16_UNIT_GEOMETRY_PENDING_NEW_FREEZE' if branch=='GEOMETRY' else 'FROZEN_B16_FIXED_CENTRE_LIBRARY',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),branch=branch,variant=label,kind=kind,K=K,dimension=basis.shape[1],construction_seed=construction_seed,training_seed=base['seed'],dose=dose,D0=D0,native_alpha=2.,native_cap_D0=2.,physical_RMS=actual.tolist(),groups=groups,source_baseline=ref(R/f'resources/{branch}_BASELINE.json'),pairs=base['pairs'],artifact=ref(arrays),all_fitting_TRAIN_only=True,no_TUNE_or_TEST_scores_used=True,operator_family='fixed centroid_D0 (same actual source family)',no_new_operator_family_search=True,no_heldout_teacher_endpoint_enters_a_fit=True,original_pair_count=n,new_raw_difference_RMS_median=float(np.median(rms)),cross_session_teacher_derangement=kind=='A1_SHUFFLE',same_size_groups=kind=='A3_RANDOM_GROUP',independent_full384_Gaussian_directions=kind=='A4_RANDOM384',source_SVD_definition_replayed=True)
 atomic(out/'COMPLETE.json',proof,True);return str(out/'COMPLETE.json')

def prepare_geometry():
 import concurrent.futures,multiprocessing
 jobs=[dict(branch='GEOMETRY',kind=kind,construction_seed=seed) for kind in ['A1_SHUFFLE','A3_RANDOM_GROUP','A4_RANDOM384'] for seed in [2026111601,2026111602,2026111603]]
 jobs += [dict(branch='GEOMETRY',kind='A2_DIMENSION',dimension=d) for d in [24,96,192,384]]
 jobs += [dict(branch='GEOMETRY',kind='A5_K',K=k) for k in [1,4,8,16,32]]
 with concurrent.futures.ProcessPoolExecutor(4,mp_context=multiprocessing.get_context('spawn')) as pool:
  futures=[pool.submit(make,**job) for job in jobs];paths=[f.result() for f in futures]
 # K32 recomputation checks the same clustering recipe before using it for K controls.
 p=next(Path(p) for p in paths if read(p)['kind']=='A5_K' and read(p)['K']==32)
 actual=np.load(read(p)['artifact']['path'])['delta'];source=read(read(R/'resources/GEOMETRY_BASELINE.json')['main_native_unit_deltas']['path']);expected=np.load(source['arrays']['delta'],mmap_mode='r')[0];error=float(abs(actual-expected).max());assert error<2e-5,error
 atomic(R/'resources/K32_GEOMETRIES.json',dict(status='READY_B16_K32_UNSCALED_GEOMETRIES_FINAL_STRENGTH_AND_TRAIN_SEED_PENDING',libraries=paths,reference=ref(R/'resources/GEOMETRY_BASELINE.json'),K32_source_recipe_replay_max_error=error,no_final_strength_or_train_seed_assumed=True,random_libraries_all_retained=True),True);print('K32_UNIT_GEOMETRIES_READY',len(paths),error,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['geometry','one']);p.add_argument('--branch',default='GEOMETRY');p.add_argument('--kind',default='A2_DIMENSION');p.add_argument('--dimension',type=int,default=96);p.add_argument('--K',type=int);p.add_argument('--construction-seed',type=int,default=0);a=p.parse_args();prepare_geometry() if a.action=='geometry' else print(make(a.branch,a.kind,a.construction_seed,a.dimension,a.K))
