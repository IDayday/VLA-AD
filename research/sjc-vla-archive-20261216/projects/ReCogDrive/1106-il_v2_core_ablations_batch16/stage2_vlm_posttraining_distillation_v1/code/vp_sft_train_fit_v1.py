"""Paired fixed-TRAIN native GT corruption loss: original IL versus one checkpoint.

No parameter updates or teacher-representation supervision. Diagnose optimization
versus objective/behavior mismatch before interpreting a poor full-TUNE score.
"""
from vp_common_v2 import *
import argparse,fcntl

def main(a):
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);setup('sft_fit_dsw/'+a.experiment)
        import torch,numpy as np
        from vp_model_v3 import Model,Reader,load_head
        from transformers.feature_extraction_utils import BatchFeature
        torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        source=ROOT/'runs'/a.experiment/'formal'/f'segment{a.segment:02d}/COMPLETE.json';proof=read(source)
        saved=torch.load(proof['weights']['path'],map_location='cpu',weights_only=False,mmap=True)
        assert saved['config']['kind']=='SFT'
        model=Model(saved['config']);model.restore_actor(saved['actor']);model.eval().requires_grad_(False)
        original=load_head().eval().requires_grad_(False);reader=Reader();meta=read(NV/'resources/DATA.json')
        panels=read(ROOT/'manifests/DIAGNOSTIC_PANELS_V1.json')['panels']['TRAIN'];rows=[]
        for panel in ['natural_512','extra_hard_S0_lt70']:
            for i in panels[panel][:32]:
                row=dict(meta['rows'][i],domain='REAL',identity='REAL|'+meta['rows'][i]['token']);item=reader.one(row)
                with torch.no_grad():
                    h,_=model.hidden(item['features']);h0=item['base'][None].cuda();aux=item['aux'][None].cuda()
                    args=BatchFeature(data=dict(his_traj=aux[:,:12],status_feature=aux[:,12:20],action=item['gt'][None].cuda()))
                    for corruption in range(2):
                        def value(head,hidden):
                            with torch.random.fork_rng(devices=[0]),torch.autocast('cuda',dtype=torch.float16):
                                torch.manual_seed(seed(row['token'],corruption));torch.cuda.manual_seed_all(seed(row['token'],corruption))
                                return float(head(hidden,args)['loss'])
                        before=value(original,h0);after=value(model.head,h)
                        assert np.isfinite([before,after]).all() and min(before,after)>=0
                        rows.append(dict(index=i,token=row['token'],panel=panel,corruption=corruption,Base_native_SFT_loss=before,updated_native_SFT_loss=after))
        assert len(rows)==128 and len(set(x['index'] for x in rows))==64
        summaries=[]
        for panel in ['natural_512','extra_hard_S0_lt70']:
            part=[x for x in rows if x['panel']==panel];b=float(np.mean([x['Base_native_SFT_loss'] for x in part]));s=float(np.mean([x['updated_native_SFT_loss'] for x in part]))
            summaries.append(dict(panel=panel,actual_scenes=32,paired_corruptions=2,Base_native_SFT_loss=b,updated_native_SFT_loss=s,relative_loss_change=s/b-1 if b else None))
        save(ROOT/'analysis'/f'{a.experiment}_s{a.segment:02d}_TRAIN_NATIVE_SFT_FIT_V1.json',dict(status='PASS_PAIRED_TRAIN_ONLY_NATIVE_SFT_LOSS_DIAGNOSIS',source=ref(source),
             summaries=summaries,records=rows,exact_same_GT_noise_and_timestep_for_each_pair=True,no_gradient_or_update=True,no_teacher_representation_loss=True,
             updated_VLM_recomputed_frozen_original_IL_may_use_exact_hidden_cache=True,small_stratified_panel_not_population_or_ePDMS=True,time=stamp()))
        print('PAIRED_TRAIN_NATIVE_SFT_DIAGNOSIS_COMPLETE',a.experiment,summaries,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--experiment',required=True);p.add_argument('--segment',type=int,default=0);main(p.parse_args())
