"""Foreground wait on existing public-facility observer receipts, never cloud polling."""
from b21_common_v1 import *


def main():
    folder = ROOT / 'resources/critical_stage_wait_v1'
    folder.mkdir(parents=True, exist_ok=True)
    seenpath = folder / 'SEEN.json'
    seen = read(seenpath)['signature'] if seenpath.exists() else None
    started = time.time()
    while True:
        observer = ROOT / 'resources/campaign_observer_v2/LIVE.json'
        supervisor = B16 / 'stage2_core_posttraining_long_budget_v1/resources/private_monitor_supervision_v11/LIVE.json'
        public = read(observer); managed = read(supervisor)
        now = datetime.datetime.now(datetime.timezone.utc)
        ages = dict(public=(now-datetime.datetime.fromisoformat(public['time'])).total_seconds(),
                    private=(now-datetime.datetime.fromisoformat(managed['time'])).total_seconds())
        issues = public['alerts'] + managed['issues']
        if max(ages.values()) > 300:
            issues.append(dict(code='STALE_OWN_OBSERVER',ages=ages))
        if issues:
            print(json.dumps(dict(event='MONITOR_ATTENTION',time=stamp(),issues=issues)),flush=True)
            return
        groups = public['groups']
        b21 = groups[GROUP]
        cpt = groups['b16_core_posttraining_long_budget_v1']
        running = [r['id'] for r in b21['running']]
        notable = [s for s in running if any(t in s for t in ['native_DIRECT3_A','native_F_','own_A_E4','g2_own_feedback','TUNE_only_selected','frozen_by_complete_TUNE'])]
        trains = [r['id'].split('_u')[0] for r in cpt['running'] if '_train_' in r['id']]
        signature = dict(notable=sorted(notable),training_families=sorted(trains),
            complete_feedback_quarters=sum(1 for p in (ROOT/'G1_FULL_REFERENCE/feedback/v1/K32/formal/launches').glob('*/COMPLETE.json'))//4,
            model_acceptances=[g for g in ['G1_FULL_REFERENCE','G2_INITIAL_ONLY'] if (ROOT/'acceptance'/(g+'.json')).exists()],
            B21_final=(ROOT/'acceptance/FINAL_DELIVERY_V1.json').exists(),
            K23_ready=(B16/'a5_k2_k3_extension_v1/resources/RESULTS_READY_V1.json').exists())
        if seen is None:
            seen=signature;save(seenpath,dict(signature=seen,time=stamp()),replace=True)
        elif signature != seen:
            save(seenpath,dict(signature=signature,time=stamp()),replace=True)
            print(json.dumps(dict(event='NEW_RESEARCH_OR_RESOURCE_STAGE',time=stamp(),signature=signature,
                public_source=ref(observer),monitor_source=ref(supervisor))),flush=True)
            return
        save(folder/'LIVE.json',dict(status='SILENT_FOREGROUND_WAIT_ON_EXISTING_OBSERVERS',time=stamp(),
            pid=os.getpid(),elapsed_seconds=time.time()-started,no_cloud_or_device_queries=True),replace=True)
        time.sleep(60)


if __name__=='__main__':main()
