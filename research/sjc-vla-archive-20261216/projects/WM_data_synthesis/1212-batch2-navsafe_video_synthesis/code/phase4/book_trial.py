"""Reserve a single, locked set of 16 diagnostic renders in the project ledger."""
from cohort import TASK, WORK, REC, read, lines, digest, save
import sys
sys.path.insert(0,str(TASK/'code/phase3'))
from budget import register

path=WORK/'condition-test/inputs.jsonl'
proof=read(REC/'condition-inputs.json')
assert digest(path)==proof['sha256']
reports=[]
for row,spec in zip(lines(path),proof['samples'],strict=True):
    assert row['sample_id']==spec['sample_id']+'--'+spec['first_camera']
    old,=lines(TASK/spec['before'])
    assert old['source_frames_sha256']==row['source_frames_sha256']
    assert old['objects'][0]['mask']==row['objects'][0]['mask']
    reports.append(dict(sample_id=spec['sample_id'],cameras=[row]))
assert len(reports)==16
register('phase4-condition-test-01','reserve',reports,'16 路原片同种子复验，核对跟骑朝向、机器人落点及车辆方向')
ledger=read(TASK/'records/phase3/video-budget.json')
save(REC/'trial-reservation.json',dict(sha256=digest(path),remaining=ledger['remaining'],reserved=ledger['reserved']))
print(proof['sha256'])
