"""Authoritative post-probe source gate: actual v2 window and synthetic metadata.

The earlier immutable source audits remain useful raw inventories. This gate
adds the now-confirmed scene type, exact official four-second observation
support, and known navhard ancestry exclusion; it does not generate labels.
"""
from s215_common_v1 import *
import argparse,collections,concurrent.futures,csv

def main(a):
    setup('eligibility_v2/'+a.domain,'metric')
    assert read(ROOT/'resources/SYNTHETIC_CURRENT_IL_V2_FEEDBACK_DSW_ACCEPTANCE_V1.json')['status'].startswith('PASS')
    policy=read(ROOT/'resources/SYNTHETIC_FRAME_TYPE_SEMANTICS_V1.json')
    data=read(NV/'resources/DATA.json');by_token={};held=set()
    for pop in ['TRAIN','TUNE','TEST']:
        for i in data['indices'][pop]:
            r=data['rows'][i];by_token[r['token']]=dict(population=pop,session=r['session'])
            if pop!='TRAIN':held.add(r['session'])
    hard=read(NV/'resources/NAVHARD_CASES.json');hard_tokens={r['token'].split('-')[0] for r in hard['cases']}
    records=[]
    if a.domain=='enterprise':
        from s216_source_audit_v1 import inspect
        manifest=Path('/mnt/data/navsim/generator_navsim_logs_manifest.csv')
        with manifest.open() as f:inputs_list=list(csv.DictReader(f))
        assert len(inputs_list)==3613
        def one(row):
            d=inspect(row,by_token,held);s=d['observable_support']
            if d['source_A'] in hard_tokens or d['target_B'] in hard_tokens:
                d['legal_TRAIN_ancestry']=False;d['exclusion_reasons'].append('known_navhard_ancestry')
            support=all(s[k] for k in ['monotonic_timestamps','finite_ego','all_frame_annotations','valid_front_images',
                'nominal_official_history_1_5s','roadblock_ids_present']) and s['future_seconds']>=3.99 and s['frames']>=12
            d.update(eligible=bool(d['legal_TRAIN_ancestry'] and support),actual_v2_observation_support_candidate=bool(support),
                v2_observation_window_seconds=4.,frame_type='SYNTHETIC',source_domain='enterprise')
            return d
        out=ROOT/'S216_targeted_build/ELIGIBILITY_V2.json'
    else:
        from s217_source_audit_v1 import inspect
        source=W/'1102-repair_framework_consolidation_batch13/stage5_synthetic_rl/resources/source_v2/DATA32.json'
        original=read(source);inputs_list=original['TRAIN'][:8192]
        assert len(inputs_list)==len({r['source_token'] for r in inputs_list})==8192
        manifest=Path(original['manifest']['path'])
        def one(row):
            parent=by_token.get(row['source_token']);d=inspect(row)
            legal=bool(parent and parent['population']=='TRAIN' and parent['session'] not in held and row['source_token'] not in hard_tokens)
            base=d['observable_provisional_mask'];support=all(base[k] for k in [0,1,3,4,5]) and d['future_seconds']>=3.99
            d.update(eligible=bool(legal and support),actual_v2_observation_support_candidate=bool(support),
                legal_TRAIN_ancestry=legal,exclusion_reasons=[] if legal else ['held_or_unknown_source'],
                provisional_mask_before_actual_v2_probe=base,supported_heads_candidate=[bool(support)]*6,
                v2_observation_window_seconds=4.,frame_type='SYNTHETIC',source_domain='SimScale')
            return d
        out=ROOT/'S217_score_aux/ELIGIBILITY_V2.json'
    with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
        for j,d in enumerate(pool.map(one,inputs_list)):
            records.append(d)
            if (j+1)%64==0:progress(j+1,len(inputs_list),'synthetic_authoritative_source_eligibility_v2')
    selected=[r for r in records if r['eligible']]
    if a.domain=='enterprise':
        counts=collections.Counter(r['ancestry_group'] for r in selected)
        for r in selected:r['ancestor_variant_weight']=1/counts[r['ancestry_group']]
    else:
        for r in selected:r['ancestor_variant_weight']=1.
    d=dict(status='READY_SYNTHETIC_AUTHORITATIVE_TRAIN_ELIGIBILITY_V2',domain=a.domain,
        pool=len(records),eligible=len(selected),excluded=len(records)-len(selected),records=records,
        exclusion_reasons=dict(collections.Counter(k for r in records for k in r['exclusion_reasons'])),
        source_manifest=ref(manifest),frame_policy=ref(ROOT/'resources/SYNTHETIC_FRAME_TYPE_SEMANTICS_V1.json'),
        actual_official_v2_TTC_probe=ref(ROOT/'synthetic_v2_metric_probe_v1'/('enterprise' if a.domain=='enterprise' else 'SimScale')/'COMPLETE.json'),
        actual_current_IL_feedback_gate=ref(ROOT/'resources/SYNTHETIC_CURRENT_IL_V2_FEEDBACK_DSW_ACCEPTANCE_V1.json'),
        no_quality_filter_or_old_RL_labels=True,known_navhard_source_overlap=0,
        full_current_IL_raw_prediction_and_actual_cache_creation_still_required=True)
    save(out,d);print('SYNTHETIC_AUTHORITATIVE_TRAIN_ELIGIBILITY',a.domain,len(selected),d['exclusion_reasons'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--domain',choices=['enterprise','SimScale'],required=True);p.add_argument('--workers',type=int,default=8);main(p.parse_args())
