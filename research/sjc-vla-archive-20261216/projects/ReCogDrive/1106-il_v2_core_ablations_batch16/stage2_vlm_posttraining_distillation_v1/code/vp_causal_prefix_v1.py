"""TRAIN panel only: measure actual teacher conflicts for identical causal prefixes."""
from vp_common_v2 import *
def main():
    setup('causal_prefix');import torch,numpy as np
    torch.set_num_threads(1)
    data=read(NV/'resources/DATA.json');indices=read(ROOT/'manifests/DIAGNOSTIC_PANELS_V1.json')['panels']['TRAIN']['natural_512']
    bank=read(read(B16/'resources/NEW_BASELINE.json')['feedback']['path']);delta=np.load(bank['arrays']['delta'],mmap_mode='r')
    with np.load(Path(bank['arrays']['delta']).parent/'TRAIN_ORACLE.npz') as z:choice={int(i):int(k) for i,k in zip(z['indices'],z['choice'])}
    source=read(B13/'stage4_v2/behavior_teacher/COMPLETE.json');state=torch.load(source['weights']['path'],map_location='cpu',weights_only=False,mmap=True)['state']
    weight=state['feature_encoder.weight'].float().numpy();bias=state['feature_encoder.bias'].float().numpy()
    # The original image-context token is present 256 times per image patch.
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(read(IL/'resources/MODEL.json')['VLM'],trust_remote_code=True,use_fast=False)
    imageid=tokenizer.convert_tokens_to_ids('<IMG_CONTEXT>');groups={};initial=0.;missing=[]
    for index in indices:
        row=data['rows'][index];token=row['token'];prefix=W/'1026-route_token_batch6/cache/prefix_kv_v1/cases'/token/'PREFIX.pt'
        if not prefix.exists():missing.append(index);continue
        packet=torch.load(prefix,map_location='cpu',weights_only=True,mmap=True)
        ids=packet['input_ids'].numpy();mask=packet['attention_mask'].numpy().astype(bool);positions=packet['position_ids'].numpy();first=int(np.flatnonzero(ids==imageid)[0]);prefixmask=mask[:first]
        key=hashlib.sha256(ids[:first].tobytes()+mask[:first].tobytes()+positions[:first].tobytes()).hexdigest()
        h=np.load(W/'1027-route_information_diagnosis_batch7/cache/hidden_native_v1/cases'/token/'final.npy',mmap_mode='r')
        valid=torch.from_numpy(np.array(h[:first][prefixmask],copy=True)).view(torch.bfloat16).float().mean(0).numpy()
        base=valid@weight.T+bias;shift=np.array(delta[index,choice[index]],copy=True);target=base+shift
        groups.setdefault(key,[]).append(dict(index=index,teacher_k=choice[index],base=base,target=target,n_prefix=int(prefixmask.sum())))
        initial+=float(np.square(shift).mean())*int(mask.sum())/len(mask)
    records=[];bound=0.;maximum_base_difference=0.;conflicts=0;scenes=0
    for key,items in groups.items():
        scenes+=len(items);b=np.asarray([x['base'] for x in items]);t=np.asarray([x['target'] for x in items]);v=float(np.mean(np.square(t-t.mean(0))))
        drift=float(np.max(abs(b-b[0])));maximum_base_difference=max(maximum_base_difference,drift)
        contribution=v*items[0]['n_prefix']/2800*len(items);bound+=contribution
        if len({x['teacher_k'] for x in items})>1:conflicts+=len(items)
        records.append(dict(key=key,scenes=len(items),teacher_choices=sorted({x['teacher_k'] for x in items}),valid_prefix_tokens=items[0]['n_prefix'],base_mean_max_difference=drift,target_mean_variance=v,whole_interface_MSE_sum_lower_bound_proxy=contribution))
    assert scenes and not missing
    save(ROOT/'analysis/CAUSAL_PREFIX_TEACHER_DIAGNOSIS_V1.json',dict(status='COMPLETE_TRAIN_PANEL_CAUSAL_TARGET_CONFLICT_DIAGNOSIS',scenes=scenes,exact_input_prefix_groups=len(groups),conflicting_choice_scenes=conflicts,maximum_original_prefix_mean_difference=maximum_base_difference,empirical_prefix_mean_variance_MSE=bound/scenes,initial_teacher_interface_MSE=initial/scenes,relative_fraction=bound/initial if initial else None,records=records,
         interpretation='Identical effective input prefix and positions cannot use later image content. Mean-prefix Jensen variance estimates the unavoidable H target conflict on this fixed finite TRAIN panel; arithmetic drift is explicitly reported, not claimed a universal bound. T may realize similar behavior elsewhere.',no_TUNE_TEST_model_outputs_used=True))
    print('CAUSAL_PREFIX_PANEL',scenes,len(groups),conflicts,maximum_base_difference,bound/initial,flush=True)
if __name__=='__main__':main()
