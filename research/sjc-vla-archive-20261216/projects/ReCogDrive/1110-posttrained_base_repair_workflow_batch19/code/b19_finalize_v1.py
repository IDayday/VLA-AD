"""Retained foreground wait; final report only after both independent full acceptances."""
from b19_common import *
import subprocess,re

def main():
    print('B19_FINALIZER_WAITING_FOR_TWO_BRANCH_ACCEPTANCES',flush=True)
    while not all((branch_root(b)/'acceptance/FULL_RESULTS_V1.json').exists() for b in BRANCHES):time.sleep(30)
    for b in BRANCHES:
        p=Path('/mnt/workspace/compute-pool/pools/main/results')/f'b19_{b.lower()}_full_results_accept_v1.json'
        while not p.exists():time.sleep(5)
        assert read(p)['status']=='COMPLETE'
    subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/b19_report_v1.py')],check=True)
    proof=read(ROOT/'resources/REPORT_BUILD_V1.json');assert proof['formal_final']
    html=Path(proof['report']['path']).read_text()
    assert '计算中' not in html and '尚无最终结论' not in html
    anchors=set(re.findall(r'id="([^"]+)"',html))
    assert all(k in anchors for k in re.findall(r'href="#([^"]+)"',html))
    assert html.count('<details>')==html.count('</details>') and html.count('<table>')==html.count('</table>')
    rows=[]
    for b in BRANCHES:
        d=read(branch_root(b)/'acceptance/FULL_RESULTS_V1.json');assert d['status']=='PASS_B19_FULL_OWN_BASE_WORKFLOW_ACCEPTANCE'
        t=next(r for r in d['rows'] if r['population']=='TEST')
        assert fmt_token(t['ordinary_ePDMS']) in html
        rows.append(dict(branch=b,TEST=t['ordinary_ePDMS'],gain=t['gain'],training_seed=d['training_seed'],
             result=ref(branch_root(b)/'acceptance/FULL_RESULTS_V1.json')))
    save(ROOT/'acceptance/STAGE1_COMPLETE.json',dict(status='ACCEPTED_B19_STAGE1_TWO_SINGLE_SEED_WORKFLOWS_AND_REPORT',
         time=stamp(),rows=rows,report=proof['report'],nodes_and_public_launchers_retained=True,
         other_batches_not_modified=True,historical_superseded_dependency_jobs_retained=True))
    with (ROOT/'CURRENT_HANDOFF.md').open('a') as f:
        f.write('\n## 第一阶段最终接受\n'+stamp()+'\n')
        for row in rows:f.write(f"- {row['branch']}：TEST {row['TEST']:.4f}，相对自身Base {row['gain']:+.4f}，仅训练seed20261027。\n")
        f.write('- 两分支完整科学接受及正式报告QA通过；节点、启动器与公共队列保留。没有操作其他线程的第16批任务。\n')
    print('B19_STAGE1_FINAL_DELIVERY_ACCEPTED',json.dumps(rows),flush=True)

def fmt_token(x):return f'{x:.4f}'
if __name__=='__main__':main()
