"""Foreground event delivery from the existing public observer's durable cache.

Does not run another pool/cloud scan or consume other monitors' terminal output.
Computations, the public observer and all scientific reviewers remain untouched.
"""
from s215_common_v1 import *

SUP = B16 / 'stage2_paper_supplement_v1'
HERE = ROOT / 'resources/cached_final_events_v3'


def main():
    previous = None
    alerted = set()
    while True:
        live = read(SUP / 'resources/shared_public_observer_v2/LIVE.json')
        graph = read(ROOT / 'resources/S216_FULL_WORKFLOW_TASK_GRAPH_V2.json')
        ids = set(graph['tasks'])
        extra = ROOT / 'resources/S216_REPEAT_TASK_GRAPH_V1.json'
        if extra.exists():
            ids.update(read(extra)['tasks'])
        state = {t['id']: t['status'] for t in live['tasks'] if t['id'] in ids}
        # Conditional repeats may not be in the older observer's group list.
        # Their durable results/claims remain canonical; do not add pool scans.
        q = Path('/mnt/workspace/compute-pool/pools/main')
        for ident in ids - state.keys():
            result = q / 'results' / (ident + '.json')
            claim = q / 'claims' / ident / 'STARTED.json'
            state[ident] = read(result)['status'] if result.exists() else 'RUNNING' if claim.exists() else 'WAITING_DEPENDENCY'
        reviews = ROOT / 'resources/s216_weighted_scientific_reviews_v1'
        marks = {str(p): p.exists() for p in [
            reviews / 'scorers_TRAIN_EARLY_V1.json',
            ROOT / 'S216_targeted_build/ACCEPTANCE_V1.json',
            ROOT / 'resources/REPORT_SCOPE_ACCEPTANCE_V1.json',
            SUP / 'resources/COMPREHENSIVE_DELIVERY_ACCEPTANCE_V1.json']}
        now = datetime.datetime.now(datetime.timezone.utc)
        age = (now - datetime.datetime.fromisoformat(live['time'])).total_seconds()
        if age <= 180: alerted.discard('observer_stale')
        if age > 180 and 'observer_stale' not in alerted:
            alerted.add('observer_stale')
            print(json.dumps(dict(event='PUBLIC_CACHED_OBSERVER_STALE', age_seconds=age, snapshot=live['time'])), flush=True)
        data = dict(time=now.isoformat(), snapshot=live['time'], tasks=state, marks=marks)
        if previous is not None:
            changes = [dict(id=k, before=previous['tasks'].get(k), status=v)
                       for k, v in state.items() if previous['tasks'].get(k) != v]
            completed_marks = [k for k, v in marks.items() if v and not previous['marks'].get(k)]
            if changes or completed_marks:
                print(json.dumps(dict(event='CACHED_PUBLIC_OR_SCIENTIFIC_STATE_CHANGE',
                                      changes=changes, evidence_ready=completed_marks,
                                      time=now.isoformat())), flush=True)
        for entry in read(B16 / 'resources/temporary_extra_four_20261108_v1/FOUR_EXTRA_ADMISSION_ACCEPTANCE_V1.json')['nodes'].values():
            left = (datetime.datetime.fromisoformat(entry['expires_at']) - now).total_seconds()
            if left <= 5400 and entry['job'] not in alerted:
                alerted.add(entry['job'])
                print(json.dumps(dict(event='TEMPORARY_NODE_LEASE_REVIEW', job=entry['job'],
                                      remaining_seconds=left, expires_at=entry['expires_at'])), flush=True)
        if live['alerts']:
            key = json.dumps(live['alerts'], sort_keys=True)
            if key not in alerted:
                alerted.add(key)
                print(json.dumps(dict(event='PUBLIC_OBSERVER_ALERT', alerts=live['alerts'])), flush=True)
        HERE.mkdir(parents=True, exist_ok=True)
        temporary = HERE / 'LIVE.tmp'
        temporary.write_text(json.dumps(data, indent=2) + '\n')
        os.replace(temporary, HERE / 'LIVE.json')
        previous = data
        if marks[str(SUP / 'resources/COMPREHENSIVE_DELIVERY_ACCEPTANCE_V1.json')]:
            print('COMPREHENSIVE_DELIVERY_ACCEPTED_CACHED_EVENT_MONITOR_DONE', flush=True)
            return
        time.sleep(60)


if __name__ == '__main__':
    main()
