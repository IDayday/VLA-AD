"""Freeze the independent team 280-scene NavSafe catalog and provenance without copying results."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
from collections import Counter

TASK=Path(__file__).resolve().parents[1]
ROOT=TASK/'runtime/navsafe_senior_ppu'
TEAM=Path('/mnt/zhangt_workspace/project/1127-navsafe-repair-evaluation')
DATA=Path('/mnt/data_and_weight/Public_Space/NavSafe/full_test')
SOURCE=TEAM/'NavSafe-infty'
PANELS=TEAM/'dlc_deployment'
ARMS=('il-base','il-repair','rl-base','rl-repair')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def put(path,value):
    with path.open('x') as f:
        json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')


def git(proj,*args):
    return subprocess.check_output(['git','-C',str(proj),*args],text=True,env=dict(os.environ,GIT_OPTIONAL_LOCKS='0')).strip()


def main():
    terminal={(r['policy'],r['token']):r for r in read(PANELS/'previous_terminal.json')}
    for path in (PANELS/'results').glob('*.json'):
        r=read(path)
        terminal[r['policy'],r['token']]=r
    original_manifest=read(PANELS/'manifest.json')
    assert original_manifest['total']==len(terminal)==1120
    cases=sorted(p for p in DATA.iterdir() if (p/'manifest.json').is_file())
    tokens={p.name for p in cases}
    assert len(tokens)==280 and set(terminal)=={(a,t) for a in ARMS for t in tokens}
    result_by_arm={}
    for arm in ARMS:
        chosen=[r for (a,_),r in terminal.items() if a==arm]
        counts=Counter(x['state'] for x in chosen)
        times=sorted(r['elapsed_s'] for r in chosen if r.get('elapsed_s') is not None)
        result_by_arm[arm]={'reserved':len(chosen),'statuses':dict(counts),
                            'elapsed_points_percentiles_50_90_99_100':[times[round(q*(len(times)-1))] for q in (.5,.90,.99,1)],
                            'summed_elapsed_device_hours':sum(times)/3600,
                            'elapsed_scene_count':len(times)}
    catalog=[]
    for path in cases:
        token=path.name
        arrow=path/'arrow'
        usdz=path/f'{token}.usdz'
        if not arrow.is_dir() or not usdz.is_file():
            raise FileNotFoundError(path)
        edited=terminal['il-base',token]['edited']
        catalog.append({'token':token,'edited':edited,'manifest_sha256':sha(path/'manifest.json'),
                        'usdz_bytes':usdz.stat().st_size})
    assert Counter(x['edited'] for x in catalog)=={False:218,True:62}
    put(ROOT/'catalog280.json',{'status':'FROZEN_TEAM_SCOPE_ONLY','count':280,'source':'historical team experimental PPU task',
             'data_root':str(DATA),'scenes':catalog,'seed':0,'initial_ego_replay_frames':8,
             'sim_dt':.1,'replan_rate_frames':5,'time_limit_s':120,'traffic':'semi_reactive','controller':'lqr'})
    modified=git(SOURCE,'status','--short')
    possible=set()
    for line in modified.splitlines():
        name=line[3:]
        if name.startswith('navsafe/') and (SOURCE/name).is_file():
            possible.add(name)
    scored=sorted((SOURCE/'navsafe/benchmark/scoring').glob('*.py'))
    score_hash={}
    for f in scored:
        rel=f.relative_to(SOURCE)
        g=ROOT/'engine/NavSafe-infty'/rel
        if sha(f)!=sha(g):
            raise ValueError(f'Modified native scorer {rel}')
        score_hash[str(rel)]=sha(f)
    put(ROOT/'source-provenance.json',{'navsafe_upstream_commit':git(SOURCE,'rev-parse','HEAD'),
          'navsafe_upstream_describe':git(SOURCE,'describe','--always','--tags'),
          'team_nurec_source_dir_commit':git(TEAM/'NuRec','rev-parse','HEAD'),'team_nurec_source_dir_tag':git(TEAM/'NuRec','describe','--always','--tags'),
          'native_nrec_service_used':False,'dirty_and_added_navsafe_files':{n:sha(SOURCE/n) for n in sorted(possible)},
          'native_v8_scorer_byte_identical_to_team':score_hash,'source_mount_resolution':str(TEAM),
          'source_archive_bytes':{name:(PANELS/(name+'.tar')).stat().st_size for name in
                                  ('py310-runtime','native-runtime','ppu-runtime','ppu-headers','ppu-compilers','python-headers')},
          'historical_status':result_by_arm,'old_manifest_sha256':sha(PANELS/'manifest.json'),
          'old_summary_sha256':sha(PANELS/'final_summary.json'),'catalog_sha256':sha(ROOT/'catalog280.json'),
          'primary_dsw_historical_scene':'0027991369e05ab2','edited_technical_candidate':'0057ce5b81c35a81'})


if __name__=='__main__':
    main()
