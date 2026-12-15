"""Summarize immutable parentage and distinguish pilot, independent development and full scores."""
from datetime import datetime,timezone
from pathlib import Path
import os
import tempfile
from checkpoint import TASK,ROOT,ACTIVE,read

def metric(rec,stage):
    folder=rec/stage
    if stage=='dev96':
        if (folder/'ACCEPTED.json').exists():
            scores=read(folder/'ACCEPTED.json')['scores']
            return f"[{scores['1']:.2f} / {scores['2']:.2f}]({(folder/'ACCEPTED.json').relative_to(TASK)})"
    elif all((folder/f'v{v}.json').exists() for v in (1,2)):
        values=[read(folder/f'v{v}.json')['score'] for v in (1,2)]
        proof=next((folder/file for file in ('ACCEPTED.json','comparison.json','PARENT_COMPARISON.json') if (folder/file).exists()),folder)
        return f"[{values[0]:.2f} / {values[1]:.2f}]({proof.relative_to(TASK)})"
    if stage=='fulltest' and rec.name=='v000-wide':
        ref=TASK/'records/v000-reference/full-statistics.json';q=read(ref)
        return f"[{q['1']['full']['new']:.2f} / {q['2']['full']['new']:.2f}]({ref.relative_to(TASK)})"
    return '待验收' if any(folder.glob('edge85*.json')) else '—'

def main():
    if (TASK/'records/native-contract/CONTRACT.json').exists():
        from native_report import version_index
        return version_index()
    active=read(ACTIVE)['id'];rows=[]
    for path in sorted(ROOT.glob('v*/CHECKPOINT.json')):
        m=read(path);v=m['id'];rec=TASK/'records'/v
        smoke=f'[通过](records/{v}/smoke.json)' if (rec/'smoke.json').exists() else '待验收'
        cells=[f"**{v}**" if v==active else v,m['parent'] or '上轮基线',m['change'],smoke,
              *[metric(rec,s) for s in ('dev96','dev2048','confirm3072','fulltest')],
              f'[配置](checkpoints/{v}/policy/config.json) · [源码和哈希](checkpoints/{v}/CHECKPOINT.json) · [运行](records/{v}/)']
        rows.append('| '+' | '.join(cells)+' |')
    header=f"""# 单轨迹版本记录

默认版本为 **{active}**。成绩依次为 v1.1 PDMS / v2.2 单阶段 ePDMS，均按 100 分制。TUNE96 采用一个固定种子；2,048 个开发端点、3,072 个确认端点及完整 NAVTEST 均采用三个预定种子。两个大开发组分属独立的 16 个采集会话。横线表示该阶段未作正式评价。完整测试对象按开发数据冻结后决定。更新时间 {datetime.now(timezone.utc).isoformat()}。

[回退说明](CHECKPOINTS.md) · [当前指针及历次切换](ACTIVE.json) · [全部版本完整性核查](records/archive-audit.json)

| 版本 | 父版本 | 实际改动 | DSW | TUNE 96 | TUNE 2,048 | TUNE 3,072 | 完整 NAVTEST 12,146 | 复核 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
"""
    with tempfile.NamedTemporaryFile('w',dir=TASK,delete=False) as f:f.write(header+'\n'.join(rows)+'\n')
    os.replace(f.name,TASK/'VERSIONS.md')
if __name__=='__main__':main()
