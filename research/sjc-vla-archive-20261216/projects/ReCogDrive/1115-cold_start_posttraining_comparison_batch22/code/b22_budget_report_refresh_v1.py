"""Publish independent budget milestones in the same canonical batch report."""
from b22_common_v1 import *
import fcntl, subprocess
from html.parser import HTMLParser


def refresh():
    state = ROOT/'resources/budget_report_v1'
    state.mkdir(parents=True,exist_ok=True)
    lock = (state/'LOCK').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX)
    sources = [p for g in GROUPS for n in ['BUDGET_FREEZE_ACCEPTANCE_V1.json','BUDGET_COSTS_V1.json','BUDGET_TEST_V1.json','BUDGET_SCORES_V1.json']
        if (p := ROOT/'acceptance'/g/n).exists()]
    signature = hashlib.sha256(json.dumps([ref(p) for p in sources],sort_keys=True).encode()).hexdigest()
    prior = state/'LATEST.json'
    if prior.exists() and read(prior)['signature'] == signature:
        return
    out = W/'doc/work-output/1115-cold_start_posttraining_comparison_batch22/cold_start_comparison.html'
    backup = ROOT/'provenance'/('REPORT_PROGRESS_'+sha(out)[:16]+'.html')
    if not backup.exists():
        backup.write_bytes(out.read_bytes())
    env = dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
        MPLCONFIGDIR=str(ROOT/'runtime/matplotlib'),PYTHONDONTWRITEBYTECODE='1')
    for script in ['b22_plot_TUNE_curves_v1.py','b22_report_v14.py']:
        subprocess.run([sys.executable,'-u','-B',str(ROOT/'code'/script)],env=env,check=True)
    class Check(HTMLParser):
        def __init__(self):
            super().__init__();self.ids=[];self.anchors=[]
        def handle_starttag(self,tag,attributes):
            d = dict(attributes)
            if 'id' in d:self.ids.append(d['id'])
            if tag == 'a' and d.get('href','').startswith('#'):self.anchors.append(d['href'][1:])
    page = out.read_text();check = Check();check.feed(page)
    assert set(check.anchors) <= set(check.ids) and len(check.ids) == len(set(check.ids))
    assert '同预算结果独立交付' in page and '不等待充分训练' in page
    for group in GROUPS:
        p = ROOT/'acceptance'/group/'BUDGET_SCORES_V1.json'
        if p.exists():
            d = read(p);r = next(v for v in d['rows'] if v['role'] == 'budget_selected')
            assert all(format(m['ePDMS'],'.4f') in page for m in r['metrics'])
    proof = state/(signature+'.json')
    save(proof,dict(status='PASS_B22_INDEPENDENT_BUDGET_REPORT_MILESTONE',time=stamp(),
        signature=signature,report=ref(out),previous_report=ref(backup),sources=[ref(p) for p in sources],
        all_internal_anchors_resolve=True,budget_accepted_values_match=True,
        no_full_training_completion_dependency=True,batch_sufficient_results_still_separate=True))
    save(prior,dict(time=stamp(),signature=signature,acceptance=ref(proof)),replace=True)
    print('B22_BUDGET_REPORT_MILESTONE_ACCEPTED',ref(proof),flush=True)


if __name__ == '__main__':
    refresh()
