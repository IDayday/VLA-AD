"""Read-only construction diagnostics, never used to choose or redraw banks."""
from pathlib import Path
import sys,json,pickle,time,datetime,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent;A9=B16/'stage2_random_group_free_v1'
def read(p):return json.loads(Path(p).read_text())
def ref(p):return dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
def adjusted_rand(a,b):
    _,a=np.unique(a,return_inverse=True);_,b=np.unique(b,return_inverse=True)
    tab=np.zeros((a.max()+1,b.max()+1),dtype=np.int64);np.add.at(tab,(a,b),1)
    comb=lambda x:np.sum(x*(x-1)/2)
    hits=comb(tab);ca=comb(tab.sum(1));cb=comb(tab.sum(0));total=len(a)*(len(a)-1)/2
    expected=ca*cb/total;den=(ca+cb)/2-expected
    return float((hits-expected)/den) if den else 1.
def coherence(d,labels):
    d=d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-15);value=0
    for k in np.unique(labels):
        ix=labels==k;value+=int(ix.sum())*float(np.linalg.norm(d[ix].mean(0)))
    return value/len(d)
def main():
    started=time.monotonic();cpu=time.process_time();base=read(B16/'resources/NEW_BASELINE.json')
    fitted=read(base['fit']['path']);fit=pickle.loads(Path(fitted['artifact']['path']).read_bytes());B=fit['basis'];gtlabels=fit['cluster']['labels']
    pairs=read(base['pairs']['path']);z=np.load(pairs['artifact']['path']);gt=z['teacher'].astype(float)-z['base'].astype(float)
    mainfeedback=read(base['feedback']['path']);delta=np.array(np.load(mainfeedback['arrays']['delta'],mmap_mode='r')[0]);items=[dict(name='FORMAL_MAIN',kind='GT_DIRECTION_CLUSTERS',seed=None,delta=delta,basis=B,labels=gtlabels,own_difference=gt,source=base['feedback'])]
    for p in read(B16/'resources/NEW_LIBRARIES.json')['libraries']:
        lib=read(p)
        if lib['kind']!='A3_RANDOM_GROUP':continue
        a=np.load(lib['artifact']['path']);items.append(dict(name=lib['variant'],kind='SIZE_MATCHED_RANDOM_GROUP',seed=lib['construction_seed'],delta=a['delta'],basis=a['basis'],labels=a['labels'],own_difference=gt,source=ref(p)))
    for folder,kind in [(ROOT,'RANDOM_DIFFERENCES'),(A9,'INDEPENDENT_UNIFORM_RANDOM_GROUP')]:
        for p in read(folder/'resources/LIBRARIES_V1.json')['libraries']:
            lib=read(p);a=np.load(lib['artifact']['path']);own=np.load(lib['pairs']['path'])['delta'] if kind=='RANDOM_DIFFERENCES' else gt
            items.append(dict(name=lib['variant'],kind=kind,seed=lib['construction_seed'],delta=a['delta'],basis=a['basis'],labels=a['labels'],own_difference=own,source=ref(p)))
    rows=[]
    for item in items:
        v=item['delta'][1:].astype(float);unit=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-15);gram=unit@unit.T;pairwise=gram[np.triu_indices(32,1)]
        eig=np.maximum(np.linalg.eigvalsh(gram),0);raw=item['own_difference'];raw_unit=raw/np.maximum(np.linalg.norm(raw,axis=1,keepdims=True),1e-15)
        basis=item['basis'];energy=np.square(raw_unit@basis).sum(1);counts=np.bincount(item['labels'],minlength=32)
        rms=np.sqrt(np.square(v).mean(1))
        rows.append(dict(name=item['name'],kind=item['kind'],construction_seed=item['seed'],source=item['source'],
            pair_count=len(item['labels']),group_min=int(counts.min()),group_max=int(counts.max()),counts=counts.tolist(),
            adjusted_rand_vs_main=adjusted_rand(gtlabels,item['labels']),same_raw_GT_direction_coherence=coherence(gt,item['labels']),
            own_input_direction_coherence=coherence(raw,item['labels']),
            mean_normalized_difference_energy_in_own_D48=float(energy.mean()),
            D48_overlap_with_formal_main=float(np.square(B.T@basis).sum()/48),
            D48_bitwise_equal_to_formal_main=bool(np.array_equal(B,basis)),
            final_bias_physical_RMS_min=float(rms.min()),final_bias_physical_RMS_max=float(rms.max()),
            final_expert_cosine_q10_median_q90=np.quantile(pairwise,[.1,.5,.9]).tolist(),
            normalized_bias_Gram_participation_ratio=float(eig.sum()**2/max(np.square(eig).sum(),1e-30)),
            geometry_is_not_behavior_quality_or_ePDMS=True))
    assert len(rows)==10
    assert all(abs(r['adjusted_rand_vs_main'])<.05 for r in rows if r['kind']=='INDEPENDENT_UNIFORM_RANDOM_GROUP')
    assert all(r['D48_bitwise_equal_to_formal_main'] for r in rows if r['kind']=='INDEPENDENT_UNIFORM_RANDOM_GROUP')
    assert all(abs(r['final_bias_physical_RMS_min']-2*base['D0'])<1e-6 and abs(r['final_bias_physical_RMS_max']-2*base['D0'])<1e-6 for r in rows)
    out=ROOT/'analysis/FRONTEND_GEOMETRY_DIAGNOSTICS_V2.json';out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as f:json.dump(dict(status='PASS_FROZEN_FRONTEND_CONSTRUCTION_INVARIANTS_AND_READ_ONLY_GEOMETRY',
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(),rows=rows,wall_seconds=time.monotonic()-started,process_CPU_seconds=time.process_time()-cpu,
        no_trajectory_or_score_arrays_loaded=True,score_metadata_not_used_to_choose_or_redraw_banks=True,no_random_bank_resampled_or_selected=True,not_a_substitute_for_complete_ePDMS=True),f,indent=2);f.write('\n')
    previous=read(ROOT/'analysis/FRONTEND_GEOMETRY_DIAGNOSTICS_V1.json');assert previous['rows']==rows
    print('B16_RANDOM_FRONTENDS_GEOMETRY_DIAGNOSTICS_PASS',len(rows),flush=True)
    for r in rows:print(r['kind'],r['construction_seed'],'ARI',round(r['adjusted_rand_vs_main'],4),'bias_cosine_median',round(r['final_expert_cosine_q10_median_q90'][1],4),flush=True)
if __name__=='__main__':main()
