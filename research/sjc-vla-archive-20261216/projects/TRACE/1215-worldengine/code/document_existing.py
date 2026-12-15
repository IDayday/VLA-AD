"""Register the initial verified delivery only after the team-path checks have succeeded."""
from pathlib import Path
import os,json
from catalog import ROOT
from verify_release import read
from unpack import TEAM
from publish import release_root
os.chdir(ROOT)
assert TEAM==release_root()
release=read('receipts/released.json')
audit=read('receipts/release-sample.json')
inv=read('receipts/inventory-final.json')
qa=read('receipts/release-qa.json')
assert inv['base']==str(TEAM)
assert qa['official']['counts']==dict(train=1355,val=0,test=8017)
assert release['scenes']==dict(navtrain=1355,navtest=8017)
assert len(qa['sources'])==28 and audit['files']>=27
assert (TEAM/'README.md').is_file()
report=ROOT.parent/'doc/work-output/1215-worldengine/report.html'
assert '首版已发布' in report.read_text()

def insert(file,mark,row):
    assert file.is_file() and not file.is_symlink()
    before=file.read_text()
    if row in before:return
    if '/mnt/data/WorldEngine/' in before:raise ValueError('review existing WorldEngine entry in '+str(file))
    if mark:
        assert before.count(mark)==1
        s=before.replace(mark,row+'\n'+mark,1)
    else:
        assert '## 历史任务包索引和概述' in before and before.rstrip().splitlines()[-1].startswith('|')
        s=before.rstrip()+'\n'+row+'\n'
    temp=file.with_name('.'+file.name+'.we-1215')
    with temp.open('x') as f:f.write(s)
    temp.chmod(file.stat().st_mode&0o777)
    if file.read_text()!=before:raise RuntimeError('concurrent file edit, please re-read')
    temp.replace(file)
    assert row in file.read_text()
    print(file)

insert(ROOT.parent/'README.md','| 团队 AlpaSim / AlpaGym |',
       '| 团队 WorldEngine | [使用说明](/mnt/data/WorldEngine/README.md) · [验收报告](doc/work-output/1215-worldengine/report.html) | 真武 810E 闭环渲染、批量导出、BWM 及 NAVSIM v1.1 与 v2.2 单阶段评价。当前可用场景见 \u0060bin/we inventory\u0060。 |')
insert(ROOT.parents[1]/'团队已有资产索引.md','| NAVSIM 原始轨迹 |',
       '| WorldEngine 闭环仿真 | [团队入口](/mnt/data/WorldEngine/README.md) · [已发布清单](/mnt/data/WorldEngine/manifests/publication.json) | 真武 810E 的 SimEngine、BWM、批量仿真导出和 NAVSIM v1.1 / v2.2 单阶段评价。首版含部分 NAVTRAIN 与 NAVTEST 重建、完整失败子包。用 \u0060/mnt/data/WorldEngine/bin/we inventory navtest\u0060 查看覆盖。 |')
insert(ROOT.parent/'doc/研究导航.md',None,
       '| [1215 WorldEngine 设施搭建](../1215-worldengine/README.md) | [团队版 WorldEngine](/mnt/data/WorldEngine/README.md) 可在真武 810E 上运行八相机闭环、BWM、批量导出和两版 NAVSIM 评价。首版覆盖 1,355 个官方训练起点及 8,017 个 NAVTEST 起点，未覆盖官方验证集。 | [HTML 报告](work-output/1215-worldengine/report.html) |')
