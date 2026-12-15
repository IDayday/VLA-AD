"""Separate direct transfer of operating points from fresh validation calibration."""
from argparse import Namespace
from pathlib import Path
import paired_motion_assess as prior
import whole_field_assess as field
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha

OUT=ROOT/'evidence/paired-motion-transfer-v1'
DATA=ROOT/'cache/local-motion-v1/independent-baseline/assessment/supervision.npz'
PAIR=ROOT/'runs/paired-alt-v1'
FIELD=ROOT/'runs/wholefield-alt-v1'


def main():
    if not all(read(f)['status']=='PASS' for f in [DATA.parent/'PASS.json',PAIR/'PASS.json',FIELD/'PASS.json']):
        raise ValueError('Incomplete alternate reference predictions or native scores')
    original=prior.DEFAULT/'selection.json';original_field=field.OUT/'selection.json'
    # Frozen transfer must use operating points chosen without this reference family.
    prior.assess(PAIR,DATA,OUT/'paired',original,'frozen-original',False)
    args=Namespace(freeze=original_field,out=OUT/'whole',full=FIELD,pairs=PAIR,data=DATA,tag='frozen-original',alternate=True)
    field.test(args)
    # The separate validation set gives a matched second estimate after recalibration.
    alt=OUT/'calibration-paired';prior.select(PAIR,DATA,alt)
    field.FIRST=alt/'selection.json'
    new=Namespace(out=OUT/'calibration-whole',data=DATA,full=FIELD,pairs=PAIR)
    field.freeze(new)
    prior.assess(PAIR,DATA,OUT/'paired',alt/'selection.json','alternate-calibrated',True)
    args.freeze=new.out/'selection.json';args.tag='alternate-calibrated';args.alternate=False
    field.test(args)
    files=[OUT/k/tag/'summary.json' for k in ('paired','whole') for tag in ('frozen-original','alternate-calibrated')]
    atomic_json(OUT/'PASS.json',{'status':'PASS','pairs':sha(PAIR/'PASS.json'),'full':sha(FIELD/'PASS.json'),
        'complete_native_scenarios':2048,'holdout':1280,'summaries':{str(p.relative_to(OUT)):sha(p) for p in files}})


if __name__=='__main__':main()
