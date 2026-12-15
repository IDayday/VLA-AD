"""Bind the first actual HUG score of the six-head hard mean to the qualified original B."""

from collections import defaultdict

import numpy as np

import anchor_hug
from anchor_explore import TASK,read,unchanged,digest
from bc_expand import bind
from hug_search import episode
from hug_panel_replication import paired
from six_hard_closure import ACTOR,B,CONTROLLER,HARD,LOCK,MAIN,NEW,ROOT


def pair():
    study=read(LOCK)
    frozen_original=read(MAIN/'protocol.json')
    applied=read(NEW/'protocol.json')
    if {k for k in frozen_original if frozen_original[k]!=applied[k]}!={'models','sources'}:
        raise ValueError('The two native runs need identical dynamics, layout and scenario metadata')
    hard_entry=applied['models'][HARD]
    if hard_entry['weights_sha256']!=study['hard_weights']['sha256'] or hard_entry['plugin_sha256']!=bind(ACTOR)['sha256']:
        raise ValueError('The same qualified hard-mean native actor is required')
    cases=read(TASK/study['full_roster']['path'])
    roster=anchor_hug.roster()
    excluded={a['reconstruction'] for a in roster}
    cohorts=defaultdict(list)
    for r in cases:cohorts[r['dataset']].append(r['scenario_id'])
    cohorts['full']=[r['scenario_id'] for r in cases]
    cohorts['independent_of_32_reconstructions']=[r['scenario_id'] for r in cases if r['reconstruction'] not in excluded]
    d={}; signature={}; layouts={}
    for actor,location in ((B,MAIN),(HARD,NEW)):
        file=location/'complete.json'; receipt=read(file)
        if (receipt['scenes'],receipt['reconstructions'],receipt['controller'],receipt['devices'])!=(436,81,CONTROLLER,16) or receipt['protocol_sha256']!=digest(location/'protocol.json'):
            raise ValueError('Both controls must be true complete simulator calls')
        d[actor]=dict(episode(location/'episodes'/actor/t/'accepted.json') for t in cohorts['full'])
        signature[actor]=bind(file)
        devices=[read(location/f'worker-{r:03}'/(actor+'.device.json')) for r in range(16)]
        if len({card['uuid'] for card in devices})!=16 or {card['device'] for card in devices}!={'PPU-ZW810E'}:
            raise ValueError('The distinct sixteen cards must share the correct device profile')
        layouts[actor]=devices
    if len({card['torch'] for devices in layouts.values() for card in devices})!=1:
        raise ValueError('Unexpected cross-node torch change')
    rows={}
    for cohort,items in cohorts.items():
        blocks={actor:{k:float(np.mean([d[actor][t]['metrics'][k] for t in items])) for k in ('hdscore','rc','pdms','nc','dac','ttc','c')}
                for actor in d}
        rows[cohort]={'scenes':len(items),'native':blocks,'B_minus_hard':paired(d,B,HARD,items)}
    unchanged(ROOT/'first-full-paired.json',{'same_initial_causal_observation':True,'actual':signature,
              'device_layouts':layouts,'matched':rows,'same_trajectory_rule_except_pull':bind(LOCK)})
    print(rows['full'],flush=True)


if __name__=='__main__':pair()
