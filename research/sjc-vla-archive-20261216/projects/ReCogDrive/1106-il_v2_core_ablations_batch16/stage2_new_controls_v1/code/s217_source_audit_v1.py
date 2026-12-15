"""Reuse natural source-only selection, never historical RL predictions or labels."""
from s215_common_v1 import *
from s216_source_audit_v1 import CompatibleUnpickler
import argparse,collections,concurrent.futures,io

def inspect(row):
    import numpy as np
    frames=CompatibleUnpickler(io.BytesIO(Path(row['raw_path']).read_bytes())).load()
    assert isinstance(frames,list) and len(frames)>=12
    timestamps=np.asarray([f['timestamp'] for f in frames],float)/1e6
    history=float(timestamps[3]-timestamps[0]);future=float(timestamps[-1]-timestamps[3])
    images=[Path(row['sensor_root'])/f['cams']['CAM_F0']['data_path'] for f in frames[:4]]
    geometry=all(np.isfinite(np.asarray(f['ego2global_translation'],float)).all() and
        np.isfinite(np.asarray(f['ego2global_rotation'],float)).all() and isinstance(f.get('anns'),dict) for f in frames)
    physical=bool(geometry and np.all(np.diff(timestamps)>0) and future>=3.99 and all(p.is_file() for p in images))
    mask=[physical,physical,physical and future>=4.99,physical,physical,physical and history>=1.49]
    return dict(**row,token=frames[3]['token'],frames=len(frames),history_seconds=history,future_seconds=future,
        raw=ref(row['raw_path']),front_current=str(images[3]),observable_provisional_mask=mask,
        mask_is_not_yet_a_generated_label=True,needs_actual_partial_v2_metric_gate=True,
        unknown_TTC_not_filled_one=True,no_old_RL_states_or_scores_reused=True)

def main(a):
    setup('s217_audit/'+a.scope,'metric');r13=W/'1102-repair_framework_consolidation_batch13'
    source=r13/'stage5_synthetic_rl/resources/source_v2/DATA32.json'
    audit_path=source.with_name('SYN_RL_DATA_AUDIT.json');audit=read(audit_path);d=read(source)
    assert not audit['failure_only'] and not audit['GT_qualified_only']
    assert audit['full_pool']==384660 and d['NAVHARD_known_source_overlap']==0
    assert d['real_TUNE_TEST_source_overlap']==0 and 'no Base/GT-quality selection' in d['selection']
    assert ref(d['manifest']['path'])==d['manifest']
    data=read(NV/'resources/DATA.json');by_token={}
    held_sessions=set()
    for pop in ['TRAIN','TUNE','TEST']:
        for i in data['indices'][pop]:
            c=data['rows'][i];by_token[c['token']]=(pop,c['session'])
            if pop!='TRAIN':held_sessions.add(c['session'])
    selected=d['TRAIN'][:8192];assert len(selected)==len({x['source_token'] for x in selected})==8192
    for row in selected:
        assert by_token[row['source_token']][0]=='TRAIN'
        assert by_token[row['source_token']][1] not in held_sessions
    rows=selected[:8] if a.scope=='DSW' else selected
    with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
        records=[]
        for j,record in enumerate(pool.map(inspect,rows)):
            records.append(record)
            if (j+1)%64==0:progress(j+1,len(rows),'S217_natural_source_and_label_support')
    counts=[sum(r['observable_provisional_mask'][k] for r in records) for k in range(6)]
    save(ROOT/'S217_score_aux/audit'/a.scope/'COMPLETE.json',dict(
        status='READY_S217_NATURAL_SIM_SCALE_CURRENT_IL_INPUT_AUDIT',scope=a.scope,engineering_only=a.scope=='DSW',
        selected_budget=8192,audited=len(records),records=records,
        source_manifest=ref(source),source_filter=ref(audit_path),raw_pool_manifest=d['manifest'],
        selection='First8192 independent sources from prior outcome-free natural source-uniform manifest; no prior model outputs',
        head_order=['NC','DAC','TTC','EP','DDC','HC'],observable_support_counts=counts,
        no_proxy_total_score_or_full_ePDMS_ranking=True,source_weight_per_scene=1.,
        current_IL_raw_encoding_and_true_candidate_component_labels_still_required=True,
        official_partial_metric_and_human_filter_gate_still_required=True))
    print('S217_NATURAL_SOURCE_SUPPORT_AUDIT_DONE',a.scope,len(records),counts,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',choices=['DSW','formal'],default='DSW');p.add_argument('--workers',type=int,default=8);main(p.parse_args())
