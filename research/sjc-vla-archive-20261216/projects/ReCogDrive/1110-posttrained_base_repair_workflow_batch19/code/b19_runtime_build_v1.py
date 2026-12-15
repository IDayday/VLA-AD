"""Private copy of accepted mainline kernels, explicit new Base and output roots."""
from b19_common import *
import shutil

def main():
    source=B16/'frozen/train_v1';dest=ROOT/'frozen/workflow_v1';dest.mkdir(parents=True,exist_ok=False)
    changed={}
    for path in source.glob('*.py'):
        text=path.read_text();edits=[]
        if path.name=='b13_common.py':
            old="TASKROOT=Path('/mnt/workspace/ReCogDrive/1106-il_v2_core_ablations_batch16')"
            assert text.count(old)==1;text=text.replace(old,'TASKROOT=Path('+repr(str(ROOT))+')')
            old="RUN=ROOT/'stage4_v2';sys.dont_write_bytecode=True"
            assert text.count(old)==1
            text=text.replace(old,"B19_BRANCH=os.environ['B19_BRANCH'];assert B19_BRANCH in ['SFT_H50','GRPO_H50']\nRUN=TASKROOT/'stage1'/B19_BRANCH;IL=RUN/'baseline_context';sys.dont_write_bytecode=True")
            edits+=['task write root','own branch RUN and fixed Base-neighbor IL context']
        if path.name=='b13_il_core.py':
            old="head.load_state_dict(saved['state'],strict=True)"
            assert text.count(old)==1
            text=text.replace(old,old+"\n   for key,value in saved.get('native_runtime_overrides',{}).items():setattr(head,key,value)")
            edits+=['restore declared native G runtime defaults, identical to source posttraining actor']
        compile(text,str(dest/path.name),'exec');(dest/path.name).write_text(text)
        if edits:changed[path.name]=edits
    feedback=B16/'frozen/feedback_v1'
    for name in ['b16_feedback_worker.py','b16_feedback_merge.py','b16_cross_kv.py']:
        text=(feedback/name).read_text();edits=[]
        if name=='b16_feedback_worker.py':
            old="LIBRARY_PATH=Path(os.environ['B16_LIBRARY_PATH']);LIBRARY=read(LIBRARY_PATH);PHYSICAL=read(TASKROOT/'resources/PHYSICAL_INPUTS.json')"
            assert old in text;text=text.replace(old,"LIBRARY_PATH=RUN/'library/COMPLETE.json';LIBRARY=read(LIBRARY_PATH);PHYSICAL=read(RUN/'resources/PHYSICAL_INPUTS.json')")
            text=text.replace("BASE=TASKROOT/'feedback'/LIBRARY['branch']/LIBRARY['variant']","BASE=RUN/'feedback'")
            start=text.index('def baseline_plans(case):');end=text.index('\ndef root(',start)
            text=text[:start]+'''def baseline_plans(case):
 import numpy as np
 source=read(RUN/'base/BASELINE.json')['populations'][case['population']]['root']
 d=read(Path(source)/'generation/cases'/case['token']/'COMPLETE.json')
 value=np.load(d['array']['path']);assert value.shape==(5,8,3) and np.isfinite(value).all()
 return np.array(value,np.float32)
'''+text[end:]
            text=text.replace('from b13_il_library import Inputs,head','from b13_il_library import Inputs\n from b19_model_v1 import load_head')
            text=text.replace('model=head();destination=',"model=load_head(B19_BRANCH);destination=")
            old="assert LIBRARY['status']=='FROZEN_B16_FIXED_CENTRE_LIBRARY' and read(TASKROOT/'resources/NEW_BASELINE.json')['status']=='FROZEN_B16_NEW_K32_MAIN_CONFIGURATION'"
            assert old in text;text=text.replace(old,"assert LIBRARY['status']=='FROZEN_B19_FIXED_CENTRE_LIBRARY' and LIBRARY['branch']==B19_BRANCH")
            edits+=['own manifest, native head and historical native trajectories','own output root','own updated Base gate']
            text=text.replace("else:indices=list(range(115434))", "else:\n  subset=os.environ.get('B19_FEEDBACK_SUBSET','all');assert subset in ['all','teacher','rest']\n  indices=manifest['teacher32'] if subset=='teacher' else [i for i in range(115434) if i not in teacher_ids] if subset=='rest' else list(range(115434))")
            text=text.replace("f'workers/rank{a.rank:03d}/LIVE.json'", "f'workers/{os.environ.get(\"B19_FEEDBACK_SUBSET\",\"all\")}/rank{a.rank:03d}/LIVE.json'")
            text=text.replace("f'workers/rank{a.rank:03d}/COMPLETE.json'", "f'workers/{os.environ.get(\"B19_FEEDBACK_SUBSET\",\"all\")}/rank{a.rank:03d}/COMPLETE.json'")
            edits+=['teacher/rest are disjoint scheduling partitions; all write identical formal per-scene feedback, separate worker markers']
        compile(text,str(dest/name),'exec');(dest/name).write_text(text)
        if edits:changed[name]=edits
    save(ROOT/'resources/WORKFLOW_RUNTIME_BUILD_V1.json',dict(status='BUILT_B19_PRIVATE_MAIN_WORKFLOW_KERNELS',
        source=str(source),feedback_source=str(feedback),files={p.name:ref(p) for p in dest.glob('*.py')},
        changes=changed,scientific_losses_courses_and_policy_math_unchanged=True,source_files_not_modified=True))
    print('B19_PRIVATE_RUNTIME_BUILT',len(list(dest.glob('*.py'))),flush=True)

if __name__=='__main__':main()
