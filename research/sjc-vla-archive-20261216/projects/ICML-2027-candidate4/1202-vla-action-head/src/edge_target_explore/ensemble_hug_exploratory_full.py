"""Run a separate optional full test for the previously stopped ensemble."""

import argparse
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

import ensemble_hug as locked
from anchor_explore import ROOT as ANCHOR, TASK, digest, read, unchanged, validated_score
from bc_expand import bind
from hug_panel_replication import paired
from hug_search import RUNTIME, episode


NAME = locked.NAME
ROOT = TASK / 'runtime/edge-target-explore/ensemble-hug-exploratory-full'
PLAN = TASK / 'research/edge-six-proposal-hug-exploratory-full.md'
AUTHORITY = ROOT / 'release.json'
START = ROOT / 'launch-decision.json'
NAVSAFE = TASK / 'runtime/edge-external/navsafe'
CONTROLLER = locked.CONTROLLER


def prepare():
    first_study = read(locked.SELECT)
    if first_study['full_nomination'] is not None or first_study['means'][NAME] - first_study['means']['anchor-bc-mean-joint-a33'] >= .015:
        raise ValueError('The separate scientific stop from the existing ensemble panel changed')
    proof = read(locked.REAL)
    name, config = locked.model(NAME)
    source = Path(proof['prediction_file'])
    if name != NAME or proof['prediction_sha256'] != digest(source) or proof['v2_native']['absolute'] < 92:
        raise ValueError('The exact already NAVTEST-qualified six-source B identity changed')
    forecast = bind(source)
    prior = {v: validated_score(source.parent / f'native-{v}/complete.json', NAME, forecast['sha256'], v)
             for v in ('v1', 'v2')}
    current = {'full_nomination': NAME, 'plan': bind(PLAN), 'existing_stopped_study': bind(locked.SELECT), 'scope': 436,
               'policy': bind(config), 'same_prediction': forecast, 'native_navtest': prior, 'live_parity': bind(locked.REAL),
               'weights_and_parameters_unchanged': True, 'conditional': 'Run only if no qualifying full closed-loop goal had been met'}
    unchanged(AUTHORITY, current)


def existing_qualified_results():
    target = TASK / 'runtime/edge-target-explore'
    studies = ((target / 'NAVTEST', 'v1-e25-a33', 'target-v1-e25-a33', 'v1'),
               (ANCHOR / 'NAVTEST', 'bc-mean-joint-a33', 'anchor-bc-mean-joint-a33', 'v2'),
               (target / 'NAVTEST', 'v2-e80-a50', 'target-v2-e80-a50', 'v2'),
               (target / 'NAVTEST', 'joint-a50', 'target-joint-a50', 'v2'),
               (target / 'bc-less-pull/NAVTEST', 'bc-mean-joint-a16', 'anchor-bc-mean-joint-a16', 'v2'),
               (target / 'bc-less-pull/NAVTEST', 'anchor-bc-mean-hard-control', 'anchor-bc-mean-hard-control', 'v2'))
    teacher_nav = TASK/'runtime/edge-external/gtrs-teacher/matched-students/official/TEST'
    teacher_arm = 'source-reference-g2-ungated'
    native_folders = {arm: (folder/protocol/'complete.json', folder/(name+'.json'), name, protocol)
                      for folder,name,arm,protocol in studies}
    native_folders[teacher_arm] = (teacher_nav/'native-v2/complete.json', teacher_nav/(teacher_arm+'.json'), teacher_arm, 'v2')
    outcomes = {}
    for arm, (scored, forecast, name, protocol) in native_folders.items():
        trial = RUNTIME / arm / 'full/complete.json'
        if scored.is_file() and trial.is_file():
            nav = validated_score(scored, name, digest(forecast), protocol)
            result = read(trial)
            threshold = 94 if protocol == 'v1' else 92
            if nav['value'] < threshold or (result['scenes'], result['reconstructions'], result['controller']) != (436, 81, CONTROLLER):
                continue
            outcomes[f'HUGSIM/{arm}'] = {'benchmark': 'HUGSIM', 'score': result['scores']['hdscore'], 'threshold': .45,
                                         'native': bind(trial), 'qualification': nav}
    campaigns = ('bc-final-b', 'gtrs-final-eligible', 'registered-transfer/target-v2-e80-a50')
    for campaign in campaigns:
        folder = NAVSAFE / campaign
        registered = folder / 'B-eligible.json'
        complete = folder / 'matched-full/complete.json'
        if not registered.is_file() or not complete.is_file():
            continue
        doc = read(complete)
        if (doc['scope'], doc['scenes'], doc['scored'], doc['v2_eligible']) != ('full', 280, 280, digest(registered)):
            raise ValueError(f'An existing prospective NavSafe acceptance is irregular: {campaign}')
        outcomes[f"NavSafe/{doc['main']}"] = {'benchmark': 'NavSafe', 'score': doc['ds'], 'threshold': 70.,
                                              'native': bind(complete), 'qualification': bind(registered)}
    return outcomes


def launch():
    prepare()
    known = existing_qualified_results()
    hits = [k for k, x in known.items() if x['score'] >= x['threshold']]
    chosen = 'skip-qualified-closed-loop-goal-already-achieved' if hits else 'run-436-once'
    if not START.is_file():
        unchanged(START, {'action': chosen, 'existing_qualified_full': known, 'met_goal': hits, 'release': bind(AUTHORITY)})
    decision = read(START)
    if decision['release'] != bind(AUTHORITY):
        raise ValueError('The optional execution decision does not belong to this registered study')
    if decision['action'] == 'run-436-once':
        with patch.object(locked, 'SELECT', AUTHORITY):
            locked.launch('full')
    else:
        print(decision, flush=True)


def compare():
    decision = read(START)
    if decision['action'] != 'run-436-once':
        unchanged(ROOT / 'skipped.json', decision)
        return
    rows = read(Path(locked.anchor_hug.hug.simulator_run.POPULATION))
    keys = [row['scenario_id'] for row in rows]
    earlier = {row['scenario_id'] for row in locked.anchor_hug.roster()}
    if len(keys) != 436 or len(set(keys)) != 436 or len(earlier) != 32 or not earlier <= set(keys):
        raise ValueError('Changed complete or previously tested HUGSIM scenario roster')
    controls = ('anchor-bc-mean-joint-a33', 'anchor-bc-mean-pure-control', 'expert')
    raw = {}
    sources = {}
    for actor in (NAME, *controls):
        home = RUNTIME / actor / 'full'
        native = home / 'complete.json'
        state = read(native)
        if (state['scenes'], state['reconstructions'], state['controller']) != (436, 81, CONTROLLER):
            raise ValueError('Partial native loop or non-matching corrected-heading controller')
        raw[actor] = dict(episode(home / 'episodes' / actor / row / 'accepted.json') for row in keys)
        sources[actor] = bind(native)
    strata = defaultdict(list)
    for example in rows:
        strata[example['dataset']].append(example['scenario_id'])
    groups = {'full': keys, 'earlier_panel_32_independently_replayed': sorted(earlier),
              'outside_panel_404': [row for row in keys if row not in earlier], **strata}
    matched = {label: {'episodes': len(ids), 'means': {arm: {
        name: float(np.mean([case[k]['metrics'][name] for k in ids])) for name in ('hdscore', 'rc', 'pdms')}
        for arm, case in raw.items()}, 'ensemble_minus': {ref: paired(raw, NAME, ref, ids) for ref in controls}}
        for label, ids in groups.items()}
    score = matched['full']['means'][NAME]['hdscore']
    if abs(score - read(TASK / sources[NAME]['path'])['scores']['hdscore']) > 1e-9:
        raise ValueError('Native uniform HD differs from the actual paired episodes')
    evidence = {'scope': 'separately registered full exploratory validation', 'controller': CONTROLLER, 'policy': bind(AUTHORITY),
                'native': sources, 'matched': matched, 'full_HD': score, 'full_HUG_goal_met': score >= .45,
                'previous_stop_preserved': bind(locked.ROOT / 'panel.json')}
    unchanged(ROOT / 'paired-full.json', evidence)
    print(matched['full'], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('prepare', 'full', 'pair'))
    {'prepare': prepare, 'full': launch, 'pair': compare}[cli.parse_args().action]()
