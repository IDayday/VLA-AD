"""Measure native planning quality and select only source-window protocols on the real development panel."""
from pathlib import Path
import sys,numpy as np
from credit_inertia_select import no_ec
from four_frame_emissions import BASE,MODES
from four_frame_replay import BETAS
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
sys.path.insert(0,str(ROOT/'src/native'))
import paired_native as pair


def main():
    src=ROOT/'evidence/native/four-frame-v1/TUNE-dev';p=BASE/'TUNE-dev/predictions';out=ROOT/'results/four-frame-dev-v1.json'
    if read(src/'PASS.json')['status']!='PASS':raise ValueError('Missing complete official native develop results')
    names=[item['name'] for item in read(p/'policies.json')['policies']];tables={};detail={}
    for v in ('v1.1','v2.2'):
        split,tok,cases,mapping,rec,proof=pair.cohort('tune-dev',v)
        fields=pair.score.V1_FIELDS if v=='v1.1' else pair.score.V2_FIELDS
        refs=pair.native_rows(src/v,names,split,v,tok);tables[v]={}
        for r in refs:
            name=r['name'];frame=pair.load_scores(r,tok,cases,fields,False).loc[tok,list(fields)]
            tables[v][name]=frame[list(fields)].to_numpy();d=detail.setdefault(name,{})
            d['pdms' if v=='v1.1' else 'epdms']=float(frame['score'].mean())
            if v=='v2.2':
                d['noec']=float(no_ec(frame).mean())
                for k in ('no_at_fault_collisions','drivable_area_compliance','ego_progress','time_to_collision_within_bound'):
                    d[k]=float(frame[k].mean())
    choices={};analysis={};elig=[]
    for mode in MODES:
        base=detail[f'four-{mode}-d0-b0000']
        for depth in (1,2,3):
            curves=[(f'four-{mode}-d{depth}-b{round(b*10000):04d}',b) for b in BETAS]
            chosen,beta=max(((nm,b) for nm,b in curves if detail[nm]['pdms']>=base['pdms']-.001-1e-12 and detail[nm]['noec']>=base['noec']-.001-1e-12),
                      key=lambda row:(detail[row[0]]['epdms'],-row[1]))
            choices[f'{mode}-{depth}']={'name':chosen,'beta':beta,**detail[chosen]}
        k=choices[f'{mode}-3']['name'];control=choices[f'{mode}-1']['name']
        analysis[mode]={}
        for v in tables:
            fields=pair.score.V1_FIELDS if v=='v1.1' else pair.score.V2_FIELDS
            stats=pair.contrasts([tables[v][k]],[tables[v][control]],[rec[t] for t in tok],fields,4000,20261202)
            analysis[mode][v]={m:{('control' if i=='IL' else 'control_each_stream' if i=='IL_each_stream' else i):j for i,j in d.items()}
                               for m,d in stats.items()}
        if 100*analysis[mode]['v2.2']['score']['difference']>=.2:elig.append(mode)
    with np.load(p/'diagnostics.npz') as z:
        usable=(z['depth']>=3)&(z['first'][:,3]==0)
        exact={str(b):{'windows':int(usable.sum()),'certified':int(z['checked'][usable,i].sum()),
                      'point_matches_online':float((z['online'][usable,i]==z['chosen'][usable,1,3,i]).mean())} for i,b in enumerate(BETAS)}
    atomic_json(out,{'status':'PASS','choices':choices,'paired_3_vs_1':analysis,'named_native':detail,'eligible_formal':elig,
                     'snapshot_online':exact,'observations':len(tok),'source_recordings':len(set(rec[t] for t in tok)),
                     'native':sha(src/'PASS.json'),'registration':sha(ROOT/'notes/strict-four-frame-replay.md')})
    print('eligible',elig,[(k,round(x['epdms']*100,3)) for k,x in choices.items()],flush=True)


if __name__=='__main__':main()
