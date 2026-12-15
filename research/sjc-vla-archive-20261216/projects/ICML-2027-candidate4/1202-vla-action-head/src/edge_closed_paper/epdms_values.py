"""Bind the two ePDMS columns to the same designated B, independently of joint-score ablations."""
from hashlib import file_digest
import json
from pathlib import Path
from values import full_navsafe_score

TASK=Path(__file__).resolve().parents[2]
SOURCE=TASK/'runtime/edge-closed-paper/source'
OUT=TASK/'results/evening-scorecard/closed-deployment'
PACKAGE=TASK/'delivery/edge-g2-ab-human-v2hard'
NATIVE_ARM='v2-e40-a00'


def digest(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def checked(record):
    path=TASK/record['path']
    if digest(path)!=record['sha256']:
        raise ValueError(f'Changed pinned result: {path}')
    return path


def read(path):
    return json.loads(path.read_bytes())


def main():
    proof=read(PACKAGE/'shared-evidence.json')
    models=read(checked(proof['models']))
    arm=models['roles']['B']
    assert arm==proof['roles']['B'] and models['readout']['B']['score_columns']==['v2']
    assert proof['WOD_full_independent_bitwise']['differences']=={'A':0,'B':0}
    source=proof['B_native_v1_v2_NavHard'].copy()
    receipts={k:read(checked(v)) for k,v in source.items()}
    assert all(d['full_split_covered'] for d in receipts.values())
    assert receipts['v1']['predictions'][NATIVE_ARM]['sha256']==receipts['v2']['predictions'][NATIVE_ARM]['sha256']
    assert receipts['v2']['scenes']==12146 and receipts['navhard']['scenes']==5912 and receipts['navhard']['groups']==225
    values={k:receipts[p]['models'][NATIVE_ARM]['value'] for k,p in [('BVone','v1'),('BVtwo','v2'),('BHard','navhard')]}
    values.update({'BFirstStage':receipts['navhard']['models'][NATIVE_ARM]['stage1'],
                   'BSecondStage':receipts['navhard']['models'][NATIVE_ARM]['stage2']})
    source['WOD']=proof['B_WOD_official']
    wod=read(checked(source['WOD']))
    assert wod['arm']==arm and wod['results']['paired']['count']==479
    values['BWod']=wod['results']['paired']['rfs_overall']
    values['BHug']=values['BNavSafe']=r'\textemdash'
    values['BReadout']=r'v2 alone, $\epsilon=.004$ and $\alpha=0$'
    values['BHugSentence']=''
    hug=TASK/'runtime/edge-evening/hugsim/corrected_heading_v1'/arm/'full/complete.json'
    if hug.is_file():
        d=read(hug)
        assert (d['arm'],d['controller'],d['scenes'],d['reconstructions'],d['devices'])==(arm,'corrected_heading_v1',436,81,16)
        values['BHug']=d['scores']['hdscore']
        values['BHugSentence']=f"The ePDMS readout scores {values['BHug']:.4f} HD on the same 436-episode HUGSIM controller. "
        source['HUGSIM']={'path':str(hug.relative_to(TASK)),'sha256':digest(hug)}
    safe=TASK/'runtime/edge-external/navsafe/human-hard-b/matched-with-b/complete.json'
    if safe.is_file():
        d=read(safe)
        assert digest(safe.with_name('paired-scenes.csv'))==d['csv']
        values['BNavSafe']=full_navsafe_score(d,arm)
        source['NavSafe']={'path':str(safe.relative_to(TASK)),'sha256':digest(safe)}
    def output(k,v):
        return v if isinstance(v,str) else format(v,'.4f' if k=='BHug' else '.3f')
    (SOURCE/'epdms-role-values.tex').write_text(''.join(r'\newcommand{\%s}{%s}'%(k,output(k,v))+'\n' for k,v in values.items()))
    (OUT/'epdms-role-sources.json').write_text(json.dumps({'models':proof['models'],'B':arm,'v2_and_NavHard_same_deployed_readout':True,
              'population':{'NAVTEST':12146,'NavHard_requests':5912,'NavHard_groups':225,'Waymo':479},'sources':source,'values':values},indent=2)+'\n')

if __name__=='__main__':
    main()
