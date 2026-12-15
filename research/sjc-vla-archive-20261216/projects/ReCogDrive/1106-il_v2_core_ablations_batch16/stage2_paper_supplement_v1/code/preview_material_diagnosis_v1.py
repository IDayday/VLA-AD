"""Bounded read-only diagnosis of learned A3 versus the original G's x3."""
from pathlib import Path
import sys
import numpy as np
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib.monitor import progress

def main():
    baseline=read(ROOT.parent/'resources/NEW_BASELINE.json')
    source=read(ROOT/'cache/S210_211_A_direct/INPUTS.json')
    A=np.load(source['S0_artifact']['path'])['trajectories']
    native=read(baseline['feedback']['path']);G=np.load(native['arrays']['trajectories'],mmap_mode='r')
    metadata=read(ROOT.parent.parent/'1102-navsim_v2_epdms_evaluation/resources/DATA.json')
    code=np.full(115434,-1,np.int8)
    for j,population in enumerate(['TRAIN','TUNE','TEST']):code[metadata['indices'][population]]=j
    assert np.all(code>=0) and A.shape==(115434,33,8,3)
    totals={(population,kind):np.zeros(7,np.float64) for population in ['TRAIN','TUNE','TEST'] for kind in ['learned_A3','native_G_x3']}
    seen=np.zeros(115434,bool)
    for rank in range(16):
        folder=ROOT/f'cache/S212_native_prefix3_v2/formal/rank{rank:02d}'
        ids=np.load(folder/'indices.npy');material=np.load(folder/'MATERIAL.npy',mmap_mode='r');x3=np.load(folder/'X3.npy',mmap_mode='r')
        assert not np.any(seen[ids]);seen[ids]=True
        for start in range(0,len(ids),256):
            selected=ids[start:start+256];teacher=np.asarray(G[selected,:,0],np.float64)
            for kind,predicted in [('learned_A3',np.asarray(A[selected],np.float64)),('native_G_x3',np.asarray(material[start:start+256],np.float64))]:
                for j,population in enumerate(['TRAIN','TUNE','TEST']):
                    use=code[selected]==j
                    if not np.any(use):continue
                    p=predicted[use];g=teacher[use]
                    xy=(p-g)[...,:2];angle=(p-g)[...,2];angle=np.arctan2(np.sin(angle),np.cos(angle))
                    pd=(p[:,1:,:,:2]-p[:,:1,:,:2]);gd=(g[:,1:,:,:2]-g[:,:1,:,:2])
                    row=totals[population,kind]
                    row+=np.array([xy.size,np.square(xy).sum(),np.abs(xy).sum(),np.abs(angle).sum(),
                                   angle.size,np.square(pd-gd).sum(),np.square(gd).sum()])
        progress(rank+1,16,'preview_material_full_coverage')
    assert seen.all()
    rows=[]
    for (population,kind),v in totals.items():
        rows.append(dict(population=population,material=kind,scenes=len(metadata['indices'][population]),
            XY_coordinate_RMSE_m=float(np.sqrt(v[1]/v[0])),XY_coordinate_MAE_m=float(v[2]/v[0]),
            circular_heading_MAE_rad=float(v[3]/v[4]),
            relative_to_Base_XY_difference_error_over_true_difference_energy=float(v[5]/max(v[6],1e-20)),
            last_ratio_is_not_a_quality_score=True))
    cfg=read(ROOT/'configs/S212_G_PREFIX3.json');run=Path(cfg['workflow_root'])/'scorers'/cfg['name']/'formal'
    curves=[]
    for epoch in range(5):
        ev=read(run/f'epoch{epoch}/evaluation/TUNE/COMPLETE.json')
        trace=read(run/f'epoch{epoch}/COMPLETE.json').get('trace',[]) if epoch else []
        curves.append(dict(epoch=epoch,TUNE_ePDMS=ev['ePDMS'],final_logged_training=trace[-1] if trace else None))
    out=ROOT/'analysis/preview_material_diagnosis_v1';out.mkdir(parents=True,exist_ok=False)
    save(out/'COMPLETE.json',dict(status='COMPLETE_READONLY_A3_VS_NATIVE_G_X3_DIAGNOSIS',rows=rows,
        S212_TUNE_curve=curves,source_baseline=ref(ROOT.parent/'resources/NEW_BASELINE.json'),
        learned_A3_source=source['S0_artifact'],native_prefix_source=ref(ROOT/'cache/S212_native_prefix3_v2/formal/COMPLETE.json'),
        all_115434_scenes_all33_candidates_S0=True,no_new_training_or_GENERATION=True,
        metrics_compare_to_same_branch_native_G5_not_GT=True,
        this_is_not_a_pure_training_ablation_because_A_and_G_prefix_schedules_differ=True,
        no_claim_native_prefix_information_is_impossible_to_use=True))
    print('PREVIEW_MATERIAL_DIAGNOSIS_COMPLETE',rows,curves,flush=True)

if __name__=='__main__':main()
