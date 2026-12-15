"""Export the selected, individually verified text pairs and minimal-edit statistics without storing activations."""
import csv
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from state import DATA,SEEDS,case,read,write,atomic

def difference(a,b):
    return [{'original_chars':[i,j],'corrected_chars':[k,l]} for tag,i,j,k,l in SequenceMatcher(None,a,b,autojunk=False).get_opcodes() if tag!='equal']

def main():
    pairs=read(DATA/'accepted-pairs.json');trace=read(DATA/'replay-index.json')
    assert set(pairs)==set(trace)
    rows=[];changes={}
    for t in sorted(pairs):
        p=pairs[t];ch=p['chosen'];s=ch['style'];z=trace[t];c=case(t)['query']
        assert Path(z['corrected_path'])==Path(ch['path'])
        a,b=s['original'],s['corrected'];different=difference(a,b)
        changes[t]={'span_unit':'Unicode characters, half-open [start,end)','spans':different}
        rows.append([t,c['log_name'],c['frame_index'],p['label'],p['execution_alignment'],int(p['three_seeds_70']),int(p['matched_for_intervention']),
             s['sentence_delta'],s['token_delta'],int(s['same_anchor']),round(100*sum(m['score'] for m in p['baseline_scores'].values())/3,6),
             *[round(ch['scores'][str(k)]['score']*100,6) for k in SEEDS],
             a,b,ch['path'],p.get('window_review',p.get('execution_review',p['review']))])
    columns=['scene_token','driving_log','frame_index','failure_class','action_execution','all_three_at_70','same_sentences_tokens_anchor',
        'sentence_delta','assistant_token_delta','same_action_anchor','baseline_PDMS_mean','corrected_PDMS_20261121','corrected_PDMS_20261122','corrected_PDMS_20261123',
        'original_text','corrected_text','corrected_trajectory_directory','execution_review']
    def export(name,selection):
        with atomic(DATA/name) as tmp:
            with tmp.open('w',encoding='utf-8',newline='') as stream:
                writer=csv.writer(stream,delimiter='\t');writer.writerow(columns);writer.writerows(selection)
    export('text-pairs.tsv',rows)
    freeze=DATA/'threshold-snapshot.json'
    if freeze.exists():
        from statistics import mean,median
        snapshot=read(freeze);initial=list(snapshot['selected']);goal=snapshot['goal']
        primary=[t for t in initial if t in pairs][:goal]
        remaining=[t for t in sorted(pairs) if t not in set(primary)]
        primary.extend(remaining[:goal-len(primary)])
        assert len(primary)==goal
        pr=set(primary);main_rows=[r for r in rows if r[0] in pr];extra_rows=[r for r in rows if r[0] not in pr]
        export('primary-pairs.tsv',main_rows);export('additional-pairs.tsv',extra_rows)
        export('primary-matched-pairs.tsv',[r for r in main_rows if r[6]])
        def stats(subset):
            return dict(n=len(subset),logs=len({r[1] for r in subset}),labels=dict(Counter(r[3] for r in subset)),
                execution=dict(Counter(r[4] for r in subset)),all_three=sum(r[5] for r in subset),
                exact=sum(r[6] for r in subset),exact_all_three=sum(r[5]*r[6] for r in subset),
                same_sentences=sum(r[7]==0 for r in subset),within_two_tokens=sum(abs(r[8])<=2 for r in subset),
                median_absolute_token_delta=median(abs(r[8]) for r in subset) if subset else None,
                gained_two_sentences=sum(r[7]>=2 for r in subset),mean_before=mean(r[10] for r in subset) if subset else None,
                mean_after=mean(mean(r[11:14]) for r in subset) if subset else None)
        write(DATA/'primary-cohort.json',dict(goal=goal,at_threshold_utc=snapshot['time_utc'],primary_tokens=primary,
            additional_tokens=[r[0] for r in extra_rows],replaced_scene_tokens=sorted(set(initial)-pr),
            original_zero=sum(all(m['score']==0 for m in pairs[t]['baseline_scores'].values()) for t in primary),
            primary=stats(main_rows),additional=stats(extra_rows)))
    write(DATA/'text-edits.json',changes)
    print(len(rows),len({r[1] for r in rows}),flush=True)
if __name__=='__main__':main()
