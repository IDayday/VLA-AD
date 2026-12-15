"""Measure overlap among four fully replayed and globally fixed NavHard policies."""

from pathlib import Path

import numpy as np
import pandas as pd

from anchor_explore import OLD, TASK, digest, read, unchanged
from bc_expand import bind
from ensemble_navhard_exact import HOME as B_RUN, NAME as B
from navhard_b_control_decomposition import HARD, ROOT as B_CONTROLS
from navhard_a_search import COMPARATOR, LEADER, ROOT as INITIAL


COMMITTEE=OLD/'navhard-six-drivor'
OUTPUT=OLD/'navhard-command-complementarity'


def analysis():
    from official import BINDING,HARD_MAPPING,METRICS,load_cohort,load_mapping,official_rows

    simple, committee = (read(p/'accepted.json') for p in (INITIAL,COMMITTEE))
    if simple['selected_for_A'] or committee['selected_for_A']:
        raise ValueError('This negative-result digest follows two completed families without an A reaching 45')
    eligible={(p,k):row for p,bank in ((INITIAL,simple),(COMMITTEE,committee))
              for k,row in bank['candidates'].items() if row['v1']['value']>=94 and (p!=INITIAL or k!=LEADER)}
    location,key=max(eligible,key=lambda key:eligible[key]['navhard']['scores']['value'])
    best=eligible[location,key]
    name=f'{location.name}/{key}'
    alias=read(location/'NAVHARD/exports.json')['aliases'][key]
    baseline=COMPARATOR/'native/complete.json'
    alternative=TASK/best['navhard']['native']['path']
    binary={
        'current_A':(LEADER,baseline),
        'six_hard':(HARD,B_CONTROLS/'native/complete.json'),
        'six_interpolated_B':(B,B_RUN/'native/complete.json'),
        'nearest_eligible_A':(alias,alternative),
    }
    cohort=load_cohort(BINDING.read_bytes(),'NAVHARD')
    mapping=load_mapping(HARD_MAPPING.read_bytes(),cohort,cohort)
    sources={}
    values={}
    for tag,(key,p) in binary.items():
        event=read(p)
        if ((event['scenes'],event['groups'],event['protocol'],event['hard_mapping_sha256'],event['binding_sha256'])!=(
            5912,225,'navhard',digest(HARD_MAPPING),digest(BINDING)) or not event['full_split_covered']):
            raise ValueError('Complements must use all the same official joint multi-stage groups')
        per_group=100*official_rows(p.parent,event,key,set(cohort),mapping)
        native=event['models'][key]
        formal={metric:native[metric] for metric in METRICS}
        if not np.allclose(per_group.mean(0),list(formal.values()),atol=1e-8,rtol=0):
            raise ValueError('Official aggregate does not match group effects')
        values[tag]=per_group
        sources[tag]={'model':key,'native':bind(p),'prediction':event['predictions'][key]['sha256'],'observed':formal}
    logs=pd.read_csv(baseline.parent/LEADER/'per-scene.csv.gz',dtype={'token':str},usecols=['token','log_name']).set_index('token').log_name
    records, index, sizes=np.unique([logs.loc[a].rsplit('_',2)[0] for a,_ in mapping],return_inverse=True,return_counts=True)
    if len(records)!=34:raise ValueError('The original cross-validation unit changed')
    generator=np.random.default_rng(271828)
    resamples=generator.multinomial(len(records),np.full(len(records),1/len(records)),size=10000)
    def stat(effect):
        score=(resamples@np.bincount(index,weights=effect,minlength=len(records)))/(resamples@sizes)
        return {'value':float(effect.mean()),'ci95':np.quantile(score,[.025,.975]).tolist()}
    comparisons={}
    for left in values:
        for right in values:
            if list(values).index(left)>=list(values).index(right):continue
            delta=values[left]-values[right]
            outcome,first,later=(delta[:,METRICS.index(k)] for k in ('value','stage1','stage2'))
            comparisons[f'{left} minus {right}']={
                'scores':{k:stat(delta[:,j]) for j,k in enumerate(METRICS)},
                'left_wins_joint':int((outcome>1e-8).sum()),'right_wins_joint':int((outcome < -1e-8).sum()),
                'tied_joint':int((abs(outcome)<=1e-8).sum()),
                'left_stage1_up_stage2_down':int(((first>1e-8)&(later < -1e-8)).sum()),
                'left_stage1_down_stage2_up':int(((first < -1e-8)&(later>1e-8)).sum()),
                'left_wins_joint_by_at_least_5':int((outcome>=5.).sum()),'right_wins_joint_by_at_least_5':int((outcome<=-5.).sum()),
            }
    grid=np.stack([d[:,METRICS.index('value')] for d in values.values()])
    # These precomputed and separately deployed scenario-group outcomes are never used as predictions.
    ceiling=grid.max(0)
    observed=values['six_interpolated_B'][:,METRICS.index('value')]
    unchanged(OUTPUT/'accepted.json',{'NavHard_groups':225,'NavHard_requests':5912,'recordings':34,
              'populations':[bind(INITIAL/'accepted.json'),bind(COMMITTEE/'accepted.json')],'models':sources,
              'closest_eligible_A':name,'closest_A_v1':best['v1'],'same_group_comparisons':comparisons,
              'mechanism_only_upper_bound':{'mean_existing_best_group_outcome':float(ceiling.mean()),
                 'minus_already_observed_B':stat(ceiling-observed),'groupwise_truth_is_unavailable_online':True,
                 'new_policy_must_emit_fixed_full_commands_and_rescore_joint_EC':True}})
    lines=['# NavHard 同 225 组的动作互补性','',
           '四个策略均直接发出完整轨迹，并用实际原生两阶段和联合 EC 聚合。', '',
           '| 策略 | 原生组合分 | 一级 | 二级 |', '| --- | ---: | ---: | ---: |']
    for tag,r in sources.items():
        x=r['observed']; label=name if tag=='nearest_eligible_A' else r['model']
        lines.append(f"| `{label}` | {x['value']:.3f} | {x['stage1']:.3f} | {x['stage2']:.3f} |")
    lines+=['','| 配对（左−右） | 联合差 [95% 区间] | 左赢／右赢／同分 | 一级增、二级减／相反 |',
            '| --- | ---: | ---: | ---: |']
    for tag,r in comparisons.items():
        d=r['scores']['value']; lo,hi=d['ci95']
        lines.append(f"| `{tag}` | {d['value']:+.3f} [{lo:+.3f}, {hi:+.3f}] | {r['left_wins_joint']}／{r['right_wins_joint']}／{r['tied_joint']} | {r['left_stage1_up_stage2_down']}／{r['left_stage1_down_stage2_up']} |")
    lines+=['',f'按组读取真实结果后挑既有各策略中的最高值，诊断均值为 {ceiling.mean():.3f}。它依赖目标真值，不能作为部署分数。新的选择器须从当前因果观察产生真实整轨，全量原生联动重评联合 EC。',
            '', '[完整数据和正式来源](accepted.json)', '']
    file=OUTPUT/'summary.md'
    payload='\n'.join(lines)
    if file.exists() and file.read_text()!=payload:
        raise ValueError('Previously written human complementarity audit changed')
    file.write_text(payload)
    print(payload,flush=True)


if __name__=='__main__':analysis()
