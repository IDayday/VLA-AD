"""Actual updated-model DLC generation vs independent DSW raw-image replay."""
from vp_common_v2 import *
import fcntl
def main():
    meta=read(NV/'resources/DATA.json');indices=meta['indices']['TUNE'][:2]
    source=ROOT/'runs/S228/formal/segment00/COMPLETE.json';folder=ROOT/'evaluation/S228/segment00/TUNE/generation/cases'
    paths=[folder/meta['rows'][i]['token']/'COMPLETE.json' for i in indices];deadline=time.monotonic()+240
    while not all(p.exists() for p in paths):
        if time.monotonic()>deadline:raise RuntimeError('First updated TUNE predictions not yet available; do not infer a scientific failure')
        time.sleep(10)
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);setup('first_actual_TUNE_serial_raw_replay')
        import torch,numpy as np
        from vp_model_v3 import Model,Reader
        from vlm_core import raw_features
        torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        packet=read(source);saved=torch.load(packet['weights']['path'],map_location='cpu',weights_only=False,mmap=True)
        model=Model(saved['config']);model.restore_actor(saved['actor']);model.eval().requires_grad_(False);reader=Reader();records=[]
        for i,p in zip(indices,paths):
            row=dict(meta['rows'][i],domain='REAL',identity='REAL|'+meta['rows'][i]['token']);item=reader.one(row);proof=read(p)
            assert proof['model_source']==ref(source)
            with torch.no_grad():
                h,_=model.hidden(raw_features(row));hc,_=model.hidden(item['features']);herr=float((h-hc).abs().max());assert herr==0.
                predictions=np.array([model.trajectory(h,item['aux'][None].cuda(),row['token'],n).float().cpu().numpy() for n in range(5)])
            expected=np.load(proof['array']['path']);error=float(np.abs(predictions-expected).max());assert error==0.,(i,error)
            records.append(dict(index=i,token=row['token'],generation=ref(p),raw_vs_cached_hidden_error=herr,
                DSW_serial_vs_DLC_generation_five_noise_error=error,student_hidden_change_from_original_IL=float((h[0].cpu()-item['base']).abs().max())))
        save(ROOT/'acceptance/FIRST_UPDATED_TUNE_SERIAL_RAW_REPLAY_V1.json',dict(status='PASS_FIRST_UPDATED_MODEL_TUNE_GENERATION_INDEPENDENT_RAW_REPLAY',
            source=ref(source),cases=records,ordinary_generation_uses_updated_weights=True,
            not_a_full_population_quality_score=True,no_new_training_or_selection=True,time=stamp()))
        print('FIRST_UPDATED_TUNE_DLC_VS_RAW_DSW_REPLAY_PASS',len(records),'all5noise',flush=True)
if __name__=='__main__':main()
