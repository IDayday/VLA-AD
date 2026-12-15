"""Add every untouched original-TRAIN observation from the same 96 fitting recordings."""
from collections import defaultdict
from pathlib import Path
from pack_labels import atomic_json
from policy_credit_panel import PANEL as ORIGINAL
from residual_panel import ROOT,read,sha

BASE=ROOT/'cache/scale-native-v1'
PANEL=BASE/'panel.json'


def main():
    original=read(ORIGINAL);prior=original['rows'];allrows=ROOT/'cache/vlm-manifests/TRAIN.json'
    roles={r['session']:r['part'] for r in prior};used={r['token'] for r in prior}
    grouped=defaultdict(list)
    for r in read(allrows)['rows']:
        if roles[r['session']]=='fit' and r['token'] not in used:grouped[r['raw_path']].append(r)
    new=[];blocks=0
    for log,group in sorted(grouped.items()):
        last=-100;inblock=0
        for r in sorted(group,key=lambda x:x['frame_index']):
            if r['frame_index']!=last+1 or inblock>=12:blocks+=1;inblock=0
            new.append({'token':r['token'],'log':r['log_name'],'frame_index':r['frame_index'],'session':r['session'],'part':'fit','block':blocks})
            last=r['frame_index'];inblock+=1
    whole=prior+new
    if len(set(r['token'] for r in whole))!=len(whole) or len(set(r['session'] for r in new))!=96:raise ValueError('Expanded source overlap')
    record={'seed_panel':sha(ORIGINAL),'source_manifest':sha(allrows),'initial_rows':len(prior),'append_rows':len(new),
            'total_fit':sum(r['part']=='fit' for r in whole),'append_segments':blocks,'rows':new,'model':original['model']}
    BASE.mkdir(parents=True,exist_ok=True)
    if PANEL.exists() and read(PANEL)!=record:raise ValueError('Expansion panel changed')
    if not PANEL.exists():atomic_json(PANEL,record)
    print({k:v for k,v in record.items() if k not in ['rows','model']},flush=True)


if __name__=='__main__':main()
