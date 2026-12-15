"""Endpoint/exposure audit of completed learning-rate pilots, CPU only, no score-based decisions."""
from b22_common_v1 import *
import math
POOL=Path('/mnt/workspace/compute-pool/pools/main')

def main():
    mapping=read(ROOT/'resources/SUPERSEDED_TASKS_V6.json')['mapping'];meta=read(ROOT/'manifests/DATA_V2.json');allowed=set(meta['indices']['TRAIN']);accepted=[]
    for group in GROUPS:
        slug=group.lower().replace('-','_');hard=set(read(ROOT/'cold_start'/group/'hard_mining_v2/COMPLETE.json')['hard']) if group.endswith('BAL') else None
        for n in [1,2,3]:
            old=slug+f'_LR{n}_pilot_train_v1';task=mapping.get(old,old);out=ROOT/'acceptance'/group/(f'LR{n}_FULL_UPDATES_INDEPENDENT_V1.json')
            if out.exists():continue
            result=POOL/'results'/(task+'.json')
            if not result.exists() or read(result)['status']!='COMPLETE':continue
            definition=read(POOL/'tasks'/(task+'.json'));args=definition['argv'];trial=args[args.index('--trial')+1]
            folder=ROOT/'runs'/group/trial/'pilot/attempts'/task;d=read(folder/'COMPLETE.json');init=read(folder/'INITIALIZATION.json');cfg=init['config']
            target=2682 if cfg['kind']=='SFT' else 672
            assert cfg['seed']==20261027 and d['starting_update']==init['inherited']==0 and d['world']==16 and d['completed_updates']==target
            assert cfg['search_only'] and len(d['ranks'])==16 and len({r['physical_device'] for r in d['ranks']})==16
            assert init['original_or_own_checkpoint_only'] and init['manifest']['trainable_parameters']==33739011
            total=padding=hard_count=0;seen=set();losses=signals=0
            for rank in range(16):
                r=d['ranks'][rank];assert r['rank']==rank and r['completed_updates']==r['actual_updates']==target and r['frozen_modules_verified']
                assert r['manifest']['original_public_head_digest']==init['manifest']['original_public_head_digest']
                assert len(r['updates'])==target and all(math.isfinite(v['gradient']) for v in r['updates'])
                valid=pad=0
                with (folder/f'rank{rank:02d}_EXPOSURE.jsonl').open() as f:
                    for line in f:
                        row=json.loads(line);assert set(row['indices']).issubset(allowed)
                        assert len(row['indices'])==len(row['valid'])==4
                        for index,keep in zip(row['indices'],row['valid']):
                            if keep:valid+=1;seen.add(index);hard_count+=int(hard is not None and index in hard)
                            else:pad+=1
                assert valid==r['valid_scene_exposures'] and pad==r['padded_scene_exposures']
                total+=valid;padding+=pad
                with (folder/f'rank{rank:02d}_UPDATES.jsonl').open() as f:
                    for line in f:
                        row=json.loads(line);assert math.isfinite(row['gradient'])
                        for part in row['details']:
                            assert math.isfinite(part['loss']);losses+=1
                            if cfg['kind']=='GRPO' and part.get('valid'):
                                assert part['hook_is_upstream_logprob_gradient_not_net_parameter_gradient'] and part['signal_is_opportunity_not_guaranteed_parameter_gradient'];signals+=1
            expected=2*85813 if cfg['kind']=='SFT' else 43008
            assert total==expected and total+padding==target*64
            if hard is not None:assert abs(hard_count-total/2)<=2
            if group.endswith('NAT') and cfg['kind']=='SFT':assert seen==allowed
            save(out,dict(status='PASS_B22_COMPLETE_PILOT_INITIALIZATION_UPDATES_AND_TRAIN_ONLY_EXPOSURE',time=stamp(),group=group,task=task,
                actual_devices=16,actual_updates=target,valid_exposures=total,padding_exposures=padding,unique_TRAIN_scenes=len(seen),
                hard_exposures=hard_count if hard is not None else None,loss_records_checked=losses,RL_signal_records_checked=signals,
                original_public_head_digest=init['manifest']['original_public_head_digest'],original_IL_initialization=True,
                source=ref(folder/'COMPLETE.json'),configuration=cfg,TEST_read=False,TUNE_quality_decisions_not_in_this_audit=True))
            accepted.append((group,trial,total));print('PILOT_FULL_UPDATE_AUDIT_PASS',group,trial,total,flush=True)
    print('NEW_PILOTS_INDEPENDENTLY_ACCEPTED',len(accepted),flush=True)

if __name__=='__main__':main()
