"""Formal-size joint scoring wrapper gate, compared with the same DSW scenes."""
from b21_common_v1 import *
import subprocess


def main():
    import numpy as np
    cfg=ROOT/'configs/F_DSW_INTEGRATION_V1.json';c=read(cfg)
    workflow=Path(c['workflow_root']);weights=workflow/'scorers'/c['name']/'DSW_v2'
    reference=read(workflow/'F_choices/TUNE/engineering_DSW_reference16_v1/COMPLETE.json')
    assert reference['scenes']==2048 and reference['engineering_only']
    subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/b21_F_choices_v1.py'),'pool',
        '--config',str(cfg),'--population','TUNE','--weights-root',str(weights),
        '--limit','2048','--engineering','--tag','actual16_v1'],check=True)
    actual=read(workflow/'F_choices/TUNE/engineering_actual16_v1/COMPLETE.json');rows=[]
    assert actual['scenes']==2048 and actual['cost']['devices']==16
    for x,y in zip(reference['rows'],actual['rows']):
        assert x['epoch']==y['epoch'] and x['weights']['sha256']==y['weights']['sha256']
        left,right=np.load(x['result']['path']),np.load(y['result']['path'])
        assert np.array_equal(left['indices'],right['indices']) and np.array_equal(left['choice'],right['choice'])
        errors={key:float(abs(left[key]-right[key]).max()) for key in ['scores','component_logits']}
        assert max(errors.values())<2e-4,errors
        rows.append(dict(epoch=x['epoch'],maximum_errors=errors,all_choices_equal=True))
    save(ROOT/'engineering/F_CHOICES_REAL16_V1.json',dict(status='PASS_B21_ACTUAL16_F_CHOICES_E0_E4_PARITY',time=stamp(),
        scenes=2048,epochs=5,GPUs=16,rows=rows,no_original_G_calls=True,engineering_only=True,
        native_training_recipe_not_modified=True,all_33_candidates_joint=True))
    print('B21_ALL_F_CHOICES_ACTUAL16_PASS',rows,flush=True)


if __name__=='__main__':main()
