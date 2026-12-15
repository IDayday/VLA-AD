"""Generate the frozen six-head main recipe with only matched extra BCE slots added."""
from s215_common_v1 import *
import copy
def main():
    import numpy as np
    baseline=read(B16/'resources/NEW_BASELINE.json');base_cfg=read(baseline['config']['path'])
    initial=read(Path(baseline['scorer']['path']).parents[1]/'INITIALIZATION.json')
    old=ROOT/'synthetic_generation_v1/DSW/SimScale/cases'
    g=next(read(p) for p in old.glob('*/COMPLETE.json'));token=g['token']
    context=read(ROOT/'synthetic_front_context_v1/DSW/cases'/token/'COMPLETE.json')
    metric=read(ROOT/'synthetic_feedback_v1/DSW/SimScale/cases'/token/'COMPLETE.json')
    gz=np.load(g['arrays']['path']);cz=np.load(context['arrays']['path']);mz=np.load(metric['arrays']['path'])
    assert g['raw']==context['raw'];assert context['current_front_only']
    assert context['single_front_vs_four_batched_first_camera_error']<2e-4
    folder=ROOT/'S217_score_aux/engineering/extra_inputs_v1';folder.mkdir(parents=True,exist_ok=False)
    source=folder/'SYN_EXTRA.npz';np.savez(source,scene=cz['scene'][None],ego=cz['ego'][None],
        trajectory=gz['A3_prediction_S0'][None],components=mz['components'].mean(1)[None].astype(np.float32),
        valid=mz['valid'].all(1)[None],tokens=np.asarray([token]))
    train=np.asarray(read(NV/'resources/DATA.json')['indices']['TRAIN']);r=folder/'REAL_EXTRA_INDICES.npy'
    np.save(r,np.random.default_rng(20261027+217).choice(train,1,replace=False))
    save(folder/'COMPLETE.json',dict(status='READY_ENGINEERING_ONLY_MATCHED_EXTRA_INPUTS',scenes=1,
        synthetic=ref(source),real_extra_indices=ref(r),engineering_only=True,
        frozen_main_A3=baseline['auxiliary'],visual_weights=context['weights'],beta=.25))
    configs=[]
    for kind in ['REAL_EXTRA','SYN_EXTRA']:
        cfg=copy.deepcopy(base_cfg);cfg.update(name=f'S217_{kind}_S20261027',workflow_root=str(ROOT/'S217_score_aux/workflow'),
            no_synthetic=kind=='REAL_EXTRA',synthetic_use='none' if kind=='REAL_EXTRA' else 'additional F component-only BCE',main_A3_and_candidate_library_remain_real_only=True,extra_kind=kind,fixed_main_prediction=initial['behavior_prediction']['path'],
            source_baseline=ref(B16/'resources/NEW_BASELINE.json'),
            extra_inputs_proof=str(ROOT/'S217_score_aux/inputs_v1/COMPLETE.json'),
            engineering_extra_inputs_proof=str(folder/'COMPLETE.json'))
        path=ROOT/'S217_score_aux/configs'/(kind+'_v2.json');save(path,cfg);configs.append(ref(path))
    source_path=B16/'code/score_ddp.py';s=source_path.read_text()
    def replace(old,new):
        nonlocal s
        assert s.count(old)==1,(old[:80],s.count(old));s=s.replace(old,new)
    s='from pathlib import Path\nimport sys\nsys.path.insert(0,str(Path(__file__).resolve().parents[2]/"frozen/train_v1"))\n'+s
    replace("prediction=read(workflow/'predictions'/cfg['name']/a.prediction_scope/'COMPLETE.json')","prediction=read(cfg['fixed_main_prediction'])")
    replace("ref(workflow/'predictions'/cfg['name']/a.prediction_scope/'COMPLETE.json')","ref(cfg['fixed_main_prediction'])")
    replace(" terms=np.load(paths['terms'],mmap_mode='r');",''' extra_proof_path=cfg['engineering_extra_inputs_proof'] if a.steps else cfg['extra_inputs_proof'];extra_proof=read(extra_proof_path)
 assert extra_proof['frozen_main_A3']==read(TASKROOT/'resources/NEW_BASELINE.json')['auxiliary']
 extra_data=np.load(extra_proof['synthetic']['path']);extra_n=extra_proof['scenes'];extra_real_ids=np.load(extra_proof['real_extra_indices']['path'])
 assert len(extra_real_ids)==extra_n and set(extra_real_ids).issubset(set(train.tolist()))
 extra_valid_np=extra_data['valid'];extra_valid=torch.tensor(extra_valid_np,device='cuda')
 if cfg['extra_kind']=='REAL_EXTRA':
  extra_q=xq[extra_real_ids];extra_scene=scene[extra_real_ids];extra_ego=ego[extra_real_ids];extra_y=yt[extra_real_ids]
 else:
  assert cfg['extra_kind']=='SYN_EXTRA'
  with torch.no_grad():extra_q=parts['position'](torch.tensor(extra_data['trajectory'],device='cuda').flatten(2)).detach()
  extra_scene=torch.tensor(extra_data['scene'],device='cuda');extra_ego=torch.tensor(extra_data['ego'],device='cuda');extra_y=torch.tensor(np.nan_to_num(extra_data['components'],nan=0.),device='cuda')
 extra_slots=math.ceil(extra_n/16);slot_map={int(math.floor((i+.5)*1341/extra_slots)):i for i in range(extra_slots)}
 assert len(slot_map)==extra_slots
 terms=np.load(paths['terms'],mmap_mode='r');''')
    replace("no_new_component_heads=True,no_historical_learned_init=True)","no_new_component_heads=True,no_historical_learned_init=True,no_A3_training=True,extra_kind=cfg['extra_kind'],extra_inputs=ref(extra_proof_path),beta=.25,extra_batch=16,extra_slots_per_epoch=extra_slots,main_exposure_unchanged=85813,main_updates_unchanged=5364)")
    replace("def forward(self,ii):\n   tokens=self.attention(xq[ii],scene[ii])+ego[ii];",'''def forward(self,ii,ei=None):
   q,m,e=xq[ii],scene[ii],ego[ii]
   if ei is not None and ei.numel():q=torch.cat([q,extra_q[ei]]);m=torch.cat([m,extra_scene[ei]]);e=torch.cat([e,extra_ego[ei]])
   tokens=self.attention(q,m)+e;''')
    replace("def forward(ii):return ddp(ii) if torch.is_grad_enabled() else joint(ii)","def forward(ii,ei=None):return ddp(ii,ei) if torch.is_grad_enabled() else joint(ii,ei)")
    replace("start=time.monotonic();trace=[]", "start=time.monotonic();trace=[];extra_order=np.random.default_rng(cfg['seed']+217003+epoch).permutation(extra_n);extra_exposed=0")
    replace("optimizer.zero_grad(set_to_none=True);logits,scores=forward(ii);bce=",'''optimizer.zero_grad(set_to_none=True)
   slot=step if a.steps else slot_map.get(step);global_extra=extra_order if a.steps else (extra_order[slot*16:(slot+1)*16] if slot is not None else np.array([],np.int64))
   extra_exposed+=len(global_extra);ei=None;extra_loss=yt.new_zeros(())
   if len(global_extra):
    epad=np.r_[global_extra,np.repeat(global_extra[0],(-len(global_extra))%a.world)];elocal=epad[a.rank::a.world]
    ei=torch.tensor(elocal,device='cuda',dtype=torch.long);ev=torch.tensor(np.arange(len(elocal))*a.world+a.rank<len(global_extra),device='cuda')
   all_logits,all_scores=forward(ii,ei);logits=all_logits[:len(ii)];scores=all_scores[:len(ii)]
   if len(global_extra):
    extra_raw=torch.nn.functional.binary_cross_entropy_with_logits(all_logits[len(ii):],extra_y[ei],reduction='none')
    denominator=max(1,int(extra_valid_np[global_extra].sum()));extra_loss=(extra_raw*extra_valid[ei]*ev[:,None,None]).sum()*a.world/denominator
   bce=''')
    replace("loss=((bce+ranking)*valid).sum()*a.world/valid_count;loss.backward()", "loss=((bce+ranking)*valid).sum()*a.world/valid_count+.25*extra_loss;loss.backward()")
    replace("gradient=float(gradient)))", "gradient=float(gradient),extra_component=float(extra_loss),extra_global_batch=len(global_extra)))")
    replace("exposed=len(order),trace=trace,distributed_world=a.world", "exposed=len(order),extra_exposed=extra_exposed,trace=trace,distributed_world=a.world")
    replace("original_IL_G_frozen=True,no_historical_learned_init=True)", "original_IL_G_frozen=True,no_historical_learned_init=True,no_A3_training=True,extra_kind=cfg['extra_kind'],extra_inputs=ref(extra_proof_path),main_updates=5364,extra_steps_added=0)")
    target=ROOT/'code/s217_extra_score_v1.py';compile(s,str(target),'exec');assert not target.exists();target.write_text(s)
    save(ROOT/'resources/S217_EXTRA_TRAIN_PREPARATION_V1.json',dict(status='READY_TWO_MATCHED_F_EXTRA_BCE_CONFIGS',
        configs=configs,source=ref(target),main_recipe=ref(source_path),engineering_inputs=ref(folder/'COMPLETE.json'),
        extra_only_component_BCE=True,real_ranking_and_pair_scale_unchanged=True,no_extra_optimizer_step=True,
        full_formal_inputs_still_required=True))
    print('S217_MATCHED_F_EXTRA_BCE_SOURCE_PREPARED',flush=True)
if __name__=='__main__':main()
