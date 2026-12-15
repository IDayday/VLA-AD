"""Verify strict-policy full evaluation, input isolation, reproducibility and report links."""
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
import pandas as pd

from checkpoint import TASK, checked, digest, now, read, save, verify
from native_cohorts import REC, NAMES, SEEDS
from native_optics_branches import EXTRA
from native_report import main as publish

COMMANDS = {0:'左转', 1:'直行', 2:'右转', 3:'其他指令'}
METRICS = ['score','drivable_area_compliance','no_at_fault_collisions','ego_progress','time_to_collision_within_bound']


def audit_results(result):
    population = read(REC/'cohorts/nativefull/MANIFEST.json')
    observations = pd.read_csv(TASK.parent/'1126-navsim-adaptation/work/observations.csv',dtype={'token':str})
    assert observations.token.is_unique
    commands = observations.set_index('token').cmd
    checked_runs = {}
    for name in result['complete_tested']:
        folder = TASK/'records'/name/'nativefull'
        receipt = read(folder/'ACCEPTED.json')
        assert receipt['archive'] == digest(checked(name)/'CHECKPOINT.json')
        assert receipt['status'] == 'accepted' and receipt['seeds'] == SEEDS
        assert receipt['endpoints'] == 12146 and receipt['rows_per_protocol'] == 36438
        tags = []
        for file in population['parts']:
            p = TASK/'work/nativefull'/name/Path(file).stem/'INFERRED.json'
            rr = read(p)
            assert rr['status'] == 'accepted' and rr['archive'] == receipt['archive']
            assert rr['seeds'] == SEEDS and rr['candidate_count'] == 1 and len(set(rr['devices'])) == 16
            tags.append({'part':file,'observations':rr['observations'],'inference_receipt':digest(p)})
        assert len(tags) == 24 and sum(q['observations'] for q in tags) == 12146
        statistics = {}
        for v in (1,2):
            path = folder/f'v{v}-paired.csv'
            assert digest(path) == read(folder/f'v{v}.json')['csv']
            frame = pd.read_csv(path,dtype={'token':str})
            assert frame.token.nunique() == 12146 and len(frame) == 36438
            assert not frame.duplicated(['token','seed']).any() and sorted(frame.seed.unique()) == SEEDS
            assert np.allclose(frame.groupby('seed').score.mean()*100,[receipt['by_seed'][str(v)][str(s)] for s in SEEDS])
            frame['cmd'] = frame.token.map(commands)
            assert frame.cmd.notna().all() and set(frame.cmd) <= set(COMMANDS)
            by_route = {}
            for command,group in frame.groupby('cmd'):
                by_route[COMMANDS[int(command)]] = dict(scenes=group.token.nunique(), metrics=(100*group[METRICS].mean()).to_dict())
            historical = pd.read_csv(TASK.parent/f'1126-navsim-adaptation/work/full/v{v}-paired.csv',dtype={'token':str})
            match = frame.merge(historical[['token','seed','old','new']],on=['token','seed'],validate='one_to_one')
            assert len(match) == len(frame) and np.allclose(match.old,match.legacy_original,atol=1e-12,rtol=0)
            statistics[str(v)] = dict(score=receipt['scores'][str(v)],gap_to_85=85-receipt['scores'][str(v)],
                components=(100*frame[METRICS].mean()).to_dict(),routes=by_route,
                legacy_original=float(100*match.old.mean()),legacy_wide=float(100*match.new.mean()),
                paired_delta_vs_legacy_wide=float(100*(match.score-match.new).mean()),
                paired_equal_vs_legacy_wide=int(np.isclose(match.score,match.new,atol=1e-10,rtol=0).sum()))
        checked_runs[name] = dict(acceptance=digest(folder/'ACCEPTED.json'),shards=tags,statistics=statistics)
    save(REC/'FULL-AUDIT.json',dict(status='verified',utc=now(),partition='TEST',sessions=population['sessions'],
        logs=population['logs'],scenes=12146,trajectories_per_configuration=36438,seeds=SEEDS,versions=checked_runs))


def check_links(report):
    from closeout import Links
    parser=Links()
    parser.feed(report.read_text())
    for item in parser.urls:
        ref=urlsplit(item)
        if ref.scheme:continue
        target=report.parent/unquote(ref.path) if ref.path else report
        assert target.exists(), item
        if ref.fragment:
            inner=Links()
            inner.feed(target.read_text())
            assert unquote(ref.fragment) in inner.ids, item
    return len(parser.urls)


def main():
    if not (REC/'RESULT.json').is_file():
        raise SystemExit('完整原生双协议验收尚未完成；原有实验和进行中状态已保留。')
    result = read(REC/'RESULT.json')
    selected = result['recommended']
    assert result['status']=='accepted' and read(TASK/'ACTIVE.json')['id']==selected
    freeze = read(REC/'FREEZE.json')
    assert freeze['winner']==result['selected_on_development'] and freeze['rule']==digest(REC/'SELECTION-2.json')
    sdk = read(REC/'SDK.json')
    assert sdk['status']=='verified' and sdk['additional_weights']==[]
    assert read(REC/'CONTRACT.json')['training'] is False
    records = {}
    for n in (*NAMES,*EXTRA):
        verify(n)
        checks = {}
        for filename in ('smoke.json','causal-input-check.json','native384/ACCEPTED.json'):
            p = TASK/'records'/n/filename
            receipt = read(p)
            assert receipt['archive']==sdk['versions'][n]['archive'] and receipt['status']=='accepted'
            checks[filename]=digest(p)
        records[n]=checks
    audit_results(result)
    p=TASK/'records'/selected/'nativefull/ACCEPTED.json'
    full=read(p)
    goal=all(s>85 for s in full['scores'].values())
    assert goal==result['threshold_met']
    publish()
    report=TASK.parent/'doc/work-output'/TASK.name/'report.html'
    links=check_links(report)
    assert all(f'{score:.2f}' in report.read_text() for score in full['scores'].values())
    assert (TASK.parent/'doc/研究导航.md').read_text().count('work-output/1126-edge-single-85/report.html')==1
    save(TASK/'CLOSEOUT.json',dict(status='accepted',utc=now(),experiment='standard NAVTEST original 2 Edge input calibration',
        goal_85_verified=goal,previous_trained_scores_eligible=False,training=False,external_planner=False,
        selected=selected,selected_on_development=freeze['winner'],archive=full['archive'],scores=full['scores'],seeds=full['seeds'],
        endpoints=full['endpoints'],logs=full['logs'],sessions=full['sessions'],rows_per_metric=full['rows_per_protocol'],
        archive_evidence=records,source_audit=digest(REC/'SDK.json'),population_audit=digest(REC/'FULL-AUDIT.json'),
        freeze=digest(REC/'FREEZE.json'),decision=digest(REC/'RESULT.json'),report_sha256=digest(report),checked_links=links))


if __name__=='__main__':
    main()
