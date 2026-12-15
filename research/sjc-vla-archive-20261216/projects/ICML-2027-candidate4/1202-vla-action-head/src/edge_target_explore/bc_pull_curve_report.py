"""Bind the six fixed BC interpolations and regenerate their cross-benchmark table."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

import anchor_hug
from anchor_explore import TASK, digest, read
from bc_expand import atomic_file, bind
from hug_panel import CONTROLLER, HOME
from hug_panel_replication import paired
from hug_search import RUNTIME, episode


LAB=TASK/'runtime/edge-target-explore'
ROOT=LAB/'bc-pull-curve'
REPORT=TASK/'research/edge-bc-pull-curve.md'
B='anchor-bc-mean-joint-a33'
DISTANCE_READOUTS=[
    ('0',0.,'anchor-bc-mean-hard-control','anchor-bc-mean-hard-control','bc-less-pull'),
    ('1/6',1/6,'anchor-bc-mean-joint-a16','bc-mean-joint-a16','bc-less-pull'),
    ('1/3',1/3,B,'bc-mean-joint-a33','anchor-probe'),
    ('1/2',.5,'anchor-bc-mean-joint-a50','bc-mean-joint-a50','anchor-probe'),
    ('2/3',2/3,'anchor-bc-mean-joint-a67','bc-mean-joint-a67','bc-more-pull'),
    ('1',1.,'anchor-bc-mean-pure-control','bc-mean-pure','anchor-probe'),
]


def raw_hug(arm,phase,rows=None):
    directory=RUNTIME/arm/phase
    f=directory/'complete.json'
    if not f.is_file():
        return None,None
    proto=f.with_name('protocol.json')
    p=read(f)
    cfg=read(proto)['models'][arm]
    published=Path(cfg['weights'])
    if ((p['controller'],p['scenes'],p['reconstructions'])!=(CONTROLLER,32 if phase=='gate' else 436,32 if phase=='gate' else 81)
            or p['protocol_sha256']!=digest(proto) or cfg['weights_sha256']!=digest(published)
            or published!=HOME/arm/'policy.json'):
        raise ValueError('Out-of-scope HUGSIM actor, corrected controller or completeness')
    witness=None
    if rows is not None:
        with ThreadPoolExecutor(6) as workers:
            witness=dict(workers.map(episode,[directory/'episodes'/arm/t/'accepted.json' for t in rows]))
        m=np.mean([r['metrics']['hdscore'] for r in witness.values()])
        if set(witness)!=set(rows) or abs(m-p['scores']['hdscore'])>1e-10:
            raise ValueError('The original independent 32 scenario set or official mean changed')
    return {'HD':p['scores']['hdscore'],'scenes':p['scenes'],'reconstructions':p['reconstructions'],'receipt':bind(f)},witness


def table():
    panel=anchor_hug.roster()
    tokens=[r['scenario_id'] for r in panel]
    records={}; traces={}
    if len(tokens)!=32 or len(set(tokens))!=32:
        raise ValueError('Original same 32 independent scenario selection changed')
    _,baseline=raw_hug(B,'gate',tokens)
    source=[LAB/'bc-more-pull/WOD/accepted.json',ROOT/'WOD/accepted.json']
    waymo={}
    for proof in source:
        if not proof.is_file():
            continue
        obj=read(proof)
        value=obj.get('scopes',obj.get('matched'))
        if value['paired']['rated_frames']!=479 or value['complete_history_only']['rated_frames']!=478:
            raise ValueError('Different Waymo evaluation scope')
        for k,v in value['paired']['RFS'].items():
            if k in waymo and waymo[k]['RFS']!=v:
                raise ValueError('Differing identical-actor Waymo scores')
            waymo[k]={'RFS':v,'full_rated_frames':479,'receipt':obj['native'][k]}
    base=read(HOME/B/'policy.json')
    for key,alpha,arm,nav,study in DISTANCE_READOUTS:
        path=HOME/arm/'policy.json'
        model=read(path)
        known={**base['rule'],'alpha':alpha}
        if (model['rule']!=known or model['programs']!=base['programs'] or model['reference_weights']!=base['reference_weights']
                or (alpha==1 and model['mode']!='pure')):
            raise ValueError('A curve point changed something beyond the final mixture fraction')
        home=LAB/study/'NAVTEST'
        predicted=home/(nav+'.json')
        native={}
        for v in ('v1','v2'):
            ledger=home/(v+'-ledger.json')
            row=read(ledger)['strategies'][nav]
            proof=TASK/row['native_receipt']
            accepted=read(proof)
            if (digest(predicted)!=row['forecast_sha256'] or digest(proof)!=row['native_receipt_sha256']
                    or accepted['scenes']!=12146 or v=='v2' and row['valid_EC']!=10040):
                raise ValueError('The same actual forecast is needed across both formal protocols')
            native[v]={'value':row['value'],'coverage':12146,'valid_EC':row['valid_EC'],'receipt':bind(proof)}
        gate,witness=raw_hug(arm,'gate',tokens)
        full,_=raw_hug(arm,'full')
        if gate is not None:
            traces[arm]=witness
            gate['minus_one_third']=paired({arm:witness,'curve_anchor':baseline},arm,'curve_anchor',tokens)
        records[key]={'alpha':alpha,'same_actor':bind(path),'NAV_forecast':bind(predicted),'NAVSIM':native,
                      'Waymo':waymo.get(arm),'HUGSIM_same32':gate,'HUGSIM_full436':full}
    support=ROOT/'signed-identity.json'
    release={'original_32_roster':bind(anchor_hug.ROSTER),'holdout_policy':B,'points':records,
             'alpha_one_direct_equivalence':bind(support) if support.is_file() else None,
             'navigational_scope':'NAVSIM actual v1/v2 full common 12,146. WOD 479 paired RFS. HUG corrected-heading actual 32 or 436 only.'}
    dst=ROOT/'curve.json'
    dst.parent.mkdir(exist_ok=True,parents=True)
    atomic_file(dst,lambda f:f.write((json.dumps(release,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()))
    def shown(v,metric,places):
        return f'{v[metric]:.{places}f}' if v else '—'
    lines=['# 同三 BC 的固定插值曲线','',
           '固定相同的 G2 64 条提案、同三份 BC 参考、同一联合 ε=.008 可选集合和实际近邻槽。只有末端插值系数变化。α=1 等价于纯三 BC 直出，真实保留特征逐位核验。','',
           '| α | NAVSIM v1 · 12,146 | NAVSIM v2 · 12,146 | Waymo RFS · 479 | 航向修正 HUG 同32 HD | 航向修正 HUG 全436 HD |',
           '| ---: | ---: | ---: | ---: | ---: | ---: |']
    for k,r in records.items():
        v1,v2=(shown(r['NAVSIM'][v],'value',5) for v in ('v1','v2'))
        w=shown(r['Waymo'],'RFS',5)
        gate=shown(r['HUGSIM_same32'],'HD',5)
        full=shown(r['HUGSIM_full436'],'HD',5)
        lines.append(f'| {k} | {v1} | {v2} | {w} | {gate} | {full} |')
    lines.extend(['','NAVSIM v2 的有效两帧扩展舒适场数统一为10,040。Waymo使用项目已冻结的4秒实际预测与5秒官方RFS计时口径，479个有评分观测，另保留不含首帧历史填充的478个敏感性对照。HUG同32独立实跑用于选择，完整覆盖为436场/81重建。缺项表示尚无相应的真实覆盖。','','[逐行原生回执与统计源](../runtime/edge-target-explore/bc-pull-curve/curve.json) · [下半区 Waymo 成对结果](../runtime/edge-target-explore/bc-pull-curve/WOD/accepted.json) · [上半区 Waymo 成对结果](../runtime/edge-target-explore/bc-more-pull/WOD/accepted.json)',''])
    atomic_file(REPORT,lambda f:f.write('\n'.join(lines).encode()))
    print(REPORT,flush=True)
    for k,r in records.items():
        print(k,shown(r['NAVSIM']['v1'],'value',5),shown(r['NAVSIM']['v2'],'value',5),shown(r['Waymo'],'RFS',5),
              shown(r['HUGSIM_same32'],'HD',5),shown(r['HUGSIM_full436'],'HD',5))


if __name__=='__main__':
    table()
