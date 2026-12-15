"""Mechanical checkpoint-only extension; native forward/backward and selection points unchanged."""
from pathlib import Path
import ast
ROOT=Path(__file__).resolve().parents[1]

def build(source,destination):
    text=(ROOT/'code'/source).read_text()
    old="        elif (run/'LATEST.json').exists():resume=Path(read(run/'LATEST.json')['weights']['path'])"
    new="""        else:
            available=[read(p) for p in [run/'LATEST.json',run/'recovery/LATEST.json'] if p.exists()]
            if available:resume=Path(max(available,key=lambda r:r['completed_updates'])['weights']['path'])"""
    assert old in text;text=text.replace(old,new)
    text=text.replace("        if resume:\n            saved=", "        if resume:\n            assert resume.is_file()\n            saved=")
    text=text.replace("manifest=model.manifest,reference_fixed_original_IL=", "manifest=model.manifest,recovery_interval_updates=a.recovery_interval,reference_fixed_original_IL=")
    # train_v9 additionally records extension_spec; insert before that field.
    if 'recovery_interval_updates=a.recovery_interval' not in text:
        text=text.replace("manifest=model.manifest,extension_spec=", "manifest=model.manifest,recovery_interval_updates=a.recovery_interval,extension_spec=")
    text=text.replace('def checkpoint(update):','def checkpoint(update,recovery=False):')
    text=text.replace("            path=run/'checkpoints'/f'U{update:08d}_{task}.pt'", """            slot=(update//max(1,a.recovery_interval))%2
            path=run/'recovery'/f'SLOT{slot}_{task}.pt' if recovery else run/'checkpoints'/f'U{update:08d}_{task}.pt'""")
    text=text.replace("                os.link(tmp,path);tmp.unlink()", "                if recovery:os.replace(tmp,path)\n                else:os.link(tmp,path);tmp.unlink()")
    text=text.replace("receipt=dict(status='COMPLETE_B22_FULL_RECOVERY_CHECKPOINT'", "receipt=dict(status='COMPLETE_B22_RECOVERY_ONLY_NO_MODEL_SELECTION' if recovery else 'COMPLETE_B22_FULL_RECOVERY_CHECKPOINT'")
    text=text.replace("                save(run/'checkpoints'/f'U{update:08d}_{task}.json',receipt)\n                save(run/'LATEST.json',receipt,replace=True)", """                if recovery:
                    receipt.update(recovery_only=True,normal_validation_checkpoint=False,temporary_rolling_slots_per_task=2)
                    save(run/'recovery'/f'SLOT{slot}_{task}.json',receipt,replace=True)
                    save(run/'recovery/LATEST.json',receipt,replace=True)
                else:
                    save(run/'checkpoints'/f'U{update:08d}_{task}.json',receipt)
                    save(run/'LATEST.json',receipt,replace=True)""")
    text=text.replace("                if current in cfg['checkpoints']", "                if a.recovery_interval and current%a.recovery_interval==0:checkpoint(current,recovery=True)\n                if current in cfg['checkpoints']")
    text=text.replace("            if a.resume:cmd+=['--resume',a.resume]", "            cmd+=['--recovery-interval',str(a.recovery_interval)]\n            if a.resume:cmd+=['--resume',a.resume]")
    text=text.replace("    a=p.parse_args();rank(a)", "    p.add_argument('--recovery-interval',type=int,default=0)\n    a=p.parse_args();assert a.recovery_interval>=0\n    rank(a)")
    ast.parse(text);target=ROOT/'code'/destination
    assert not target.exists();target.write_text(text)

if __name__=='__main__':
    build('b22_train_v8.py','b22_train_v14.py')
    build('b22_train_v9.py','b22_train_v15.py')
    print('RECOVERY_ONLY_ENTRIES_PREPARED_NO_SELECTION_POINT_ADDED')
