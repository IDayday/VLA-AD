"""Keep verified ungated coverage separate from the completed-group native scores."""

from datetime import datetime, timezone
from statistics import mean

from navsafe_expert_comparison import ARMS as LOCAL_ARMS, EXPERT_NAMES, LOCAL, LOCAL_NAMES, ROOT
from navsafe_hard_reference import OLD_NAMES
from navsafe_live_comparisons import ready_episodes
from navsafe_runner import read, sha, write
from submit_campaign import BASELINE
from ungated_entry import ALPA, ARM, NAV, RUNTIME
from ungated_results import ALPA_CASES, NAV_CASES


def navsafe(manifest):
    indexed = ((ROOT, OLD_NAMES, BASELINE), (LOCAL, LOCAL_NAMES, LOCAL_ARMS), (ROOT, EXPERT_NAMES, ('expert',)))
    roster = [manifest['nav_gate'], *manifest['nav_shards']]
    groups = {}
    weights = {place: sha(place/'freeze.json') for place in (ROOT, LOCAL, NAV)}
    for i, (label, cases) in enumerate(zip(NAV_CASES, roster, strict=True)):
        current = ready_episodes(NAV, label, ARM, cases, weights[NAV])
        paired = {}
        for root, labels, arms in indexed:
            for arm in arms:
                prior = ready_episodes(root, labels[i], arm, cases, weights[root])
                scenarios = sorted(current.keys() & prior.keys())
                if any(current[scene]['observed']['first'] != prior[scene]['observed']['first'] for scene in scenarios):
                    raise ValueError(f'Ungated live observation does not match receipt {arm}/{label}')
                pair = {'verified':len(scenarios),'scenes':scenarios,'ungated_only':len(current.keys()-prior.keys()),
                        'reference_only':len(prior.keys()-current.keys())}
                if (NAV/label/'accepted.json').is_file() and len(scenarios) == len(cases):
                    native = [(current[k]['score'],prior[k]['score']) for k in scenarios
                              if current[k]['state'] == prior[k]['state'] == 'SCORED']
                    pair['complete_group_native'] = {'paired_scorable':len(native),
                         'means':{ARM: mean(a for a,b in native),arm: mean(b for a,b in native)},
                         'delta':mean(a-b for a,b in native)}
                paired[arm] = pair
        groups[label] = {'expected':len(cases),'new_verified':len(current),'references':paired}
    return {'expected':280,'new_verified':sum(g['new_verified'] for g in groups.values()),'groups':groups}


def alpasim(manifest):
    roster = [manifest['alpa_gate'], *manifest['alpa_shards']]
    groups = {}
    for label, scenes in zip(ALPA_CASES, roster, strict=True):
        root = ALPA/label
        accept, rpc = root/'accepted.json', root/'native-rpc-proof.json'
        data = {'expected':len(scenes),'native_rollouts':0,'verified_rpc':0}
        if accept.is_file():
            native = read(accept)
            plan = read(root/'plan.json')
            if (native['status']!='VERIFIED_REAL_ALPASIM_ROLLOUTS' or native['scenes']!=len(scenes) or native['arms']!=[ARM]
                    or native['plan_sha256']!=sha(root/'plan.json') or set(x['clip_id'] for x in plan['cases'])!=set(scenes)):
                raise ValueError(f'Native ungated AlpaSim roster or frozen outputs changed at {root}')
            data['native_rollouts']=len(scenes)
            if rpc.is_file():
                audit = read(rpc)
                if (audit['status']!='NATIVE_RPC_PLANS_VERIFIED' or audit['plan_sha256']!=native['plan_sha256']
                        or {(r['clip'],r['arm'],r['submitted_poses']) for r in audit['records']}!={(token,ARM,8) for token in scenes}):
                    raise ValueError(f'Native ungated driver RPC changed at {root}')
                data['verified_rpc']=len(scenes)
        groups[label]=data
    return {'expected':875,'native_rollouts':sum(g['native_rollouts'] for g in groups.values()),
            'verified_rpc':sum(g['verified_rpc'] for g in groups.values()),'groups':groups}


if __name__ == '__main__':
    manifest = read(RUNTIME/'ungated-populations.json')
    report = RUNTIME/'ungated-live-progress.json'
    write(report, {'snapshot_utc':datetime.now(timezone.utc).isoformat(),'navsafe':navsafe(manifest),'alpasim':alpasim(manifest),
                   'interpretation':'Any in-flight group may be selected by termination duration; only frozen and completely matched groups have scored means.'})
    print(report)
