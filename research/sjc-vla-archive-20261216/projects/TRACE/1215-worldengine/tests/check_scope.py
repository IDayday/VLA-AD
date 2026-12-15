"""Report prepared entries, official split counts and overlap without counting a token twice."""
import sys, json
from pathlib import Path
sys.path.insert(0,'code')
from verify_release import check,read
from catalog import write
m=check()
r=m['publication.json']
nt=m['navtest-scenes.json'];tr=m['navtrain-scenes.json']
f=read('receipts/packs/original--navtest_failures.json')['ids']
ids={v['anchor'] for v in f.values()}
assert len(ids)==len(f)==288
union=ids|nt.keys()
audit={'official':r['official']['counts'],'total_original':len(nt)+len(tr),'failures_pack':len(f),
       'overlap':len(ids&nt.keys()),'extra':len(ids-nt.keys()),'navtest_union':len(union),
       'with_failures_total':len(union|tr.keys()),'pack_available':sum(r['pack_entries'].values())}
for name,group in [('navtrain',tr),('navtest',nt)]:
    recovered=[v for row in group.values() for v in row.get('nuplan_recovered_frames',[])]
    audit[name]=dict(original_entries=len(group),clean=sum(not x.get('nuplan_recovered_frames') for x in group.values()),
                     long=sum(x['max_steps']>=12 for x in group.values()),long_clean=sum(x['max_steps']>=12 and not x.get('nuplan_recovered_frames') for x in group.values()),
                     recovered_frames=len({v['token'] for v in recovered}),commands_agree=all(v.get('commands_agree') for v in recovered))
assert audit['pack_available']==425 and audit['overlap']==149 and audit['extra']==139
write('receipts/existing-coverage.json',audit)
print(audit)
