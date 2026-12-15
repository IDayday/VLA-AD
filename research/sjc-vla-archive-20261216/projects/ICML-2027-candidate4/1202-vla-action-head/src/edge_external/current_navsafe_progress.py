"""Record physically matched coverage for the frozen NavSafe candidates and current ensemble."""

from datetime import datetime, timezone
from statistics import mean

from navsafe_expert_comparison import ARMS as LOCAL_ARMS, EXPERT_NAMES, LOCAL, LOCAL_NAMES, ROOT
from navsafe_hard_reference import OLD_NAMES
from navsafe_live_comparisons import ready_episodes
from navsafe_runner import read, sha, write
from submit_campaign import BASELINE
from ungated_entry import ARM as UNGATED, NAV as EARLIER, RUNTIME
from ungated_results import NAV_CASES

CAMPAIGNS = {
    'stage-B': ROOT/'registered-transfer/target-v2-e80-a50',
    'gtrs-qualified': ROOT/'gtrs-final-eligible',
    'latest-delivery-B': ROOT/'bc-final-b',
    'delivery-ensemble-B': ROOT/'ensemble-final-b',
}
REFS = ((ROOT,OLD_NAMES,BASELINE), (LOCAL,LOCAL_NAMES,LOCAL_ARMS),
        (ROOT,EXPERT_NAMES,('expert',)), (EARLIER,NAV_CASES,(UNGATED,)))


def coverage(home, source):
    phase = read(home/'B-eligible.json')
    arm = phase['arm']
    primary = sha(home/'freeze.json')
    references=REFS
    if home==CAMPAIGNS['delivery-ensemble-B']:
        references=(*REFS,(CAMPAIGNS['latest-delivery-B'],NAV_CASES,('bc-mean-joint-a33',)))
    roots = {root:sha(root/'freeze.json') for root,_,_ in references}
    groups = {}
    for i,(label,scenes) in enumerate(zip(NAV_CASES,[source['nav_gate'],*source['nav_shards']],strict=True)):
        group = ready_episodes(home,label,arm,scenes,primary)
        comparisons = {}
        for root, names, chosen in references:
            for ref in chosen:
                original = ready_episodes(root,names[i],ref,scenes,roots[root])
                pairs = sorted(group.keys() & original.keys())
                if any(group[s]['observed']['first']!=original[s]['observed']['first'] for s in pairs):
                    raise ValueError(f'Initial physical observation differs against {ref} / {label}')
                result = {'matched':len(pairs),'verified_tokens':pairs,
                          'current_only':len(group.keys()-original.keys()),'reference_only':len(original.keys()-group.keys())}
                if (home/label/'accepted.json').is_file() and len(pairs)==len(scenes):
                    scored = [(group[s]['score'],original[s]['score']) for s in pairs
                              if group[s]['state']==original[s]['state']=='SCORED']
                    if scored:
                        result['complete_group']={'n':len(scored),'ds':mean(a for a,b in scored),
                                     'reference_ds':mean(b for a,b in scored),'delta':mean(a-b for a,b in scored)}
                comparisons[ref]=result
        groups[label]={'expected':len(scenes),'new_native_verified':len(group),'references':comparisons}
    return {'expected':280,'current_arm':arm,'verified':sum(d['new_native_verified'] for d in groups.values()),
            'groups':groups,'source_qualification_sha256':sha(home/'B-eligible.json')}


if __name__=='__main__':
    manifest=read(RUNTIME/'ungated-populations.json')
    data={key:coverage(path,manifest) for key,path in CAMPAIGNS.items() if (path/'queue.json').is_file()}
    write(RUNTIME/'phase-b-and-gtrs-navsafe-progress.json', {'captured_utc':datetime.now(timezone.utc).isoformat(),
          'campaigns':data,'reporting':'Use incomplete groups for coverage only. Official result requires all 280 paired native scenes.'})
