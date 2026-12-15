"""Offline release-policy and safe-action regression checks. No live stop requests."""
import contextlib
import datetime as dt
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import rotation_dec07 as r

OPEN = r.OPEN
BEFORE = OPEN-dt.timedelta(minutes=1)
AFTER = OPEN+dt.timedelta(minutes=10)


def old(status=('Running','Running')):
    return {j:{'start':s, 'limit_minutes':4320,'status':v}
            for j,s,v in zip(r.OLD,('2026-12-03T22:10:50Z','2026-12-04T01:08:55Z'),status)}


def arrivals(count, t=BEFORE):
    return {j:t.isoformat() for j in r.NEW[:count]}


class Rotation(unittest.TestCase):
    def test_early_counts(self):
        for n in range(4):
            decision=r.decision(BEFORE,arrivals(n),old())
            self.assertEqual((decision['target_old_exits'],decision['next_old']),(0,None))

    def test_boundary_matrix(self):
        for n,target in enumerate((0,0,1,2)):
            decision=r.decision(OPEN,arrivals(n),old())
            self.assertEqual(decision['target_old_exits'],target)
            self.assertEqual(decision['next_old'],r.OLD[0] if target else None)

    def test_late_both_thresholds(self):
        a=arrivals(1)
        a[r.NEW[1]]=AFTER.isoformat()
        d=r.decision(AFTER,a,old(('Stopped','Running')))
        self.assertEqual(d['target_old_exits'],1)
        self.assertIsNone(d['next_old'])
        a[r.NEW[2]]=(AFTER+dt.timedelta(seconds=1)).isoformat()
        self.assertIsNone(r.decision(AFTER,a,old(('Stopped','Running')))['next_old'])
        d=r.decision(AFTER+dt.timedelta(seconds=1),a,old(('Stopped','Running')))
        self.assertEqual(d['next_old'],r.OLD[1])
        self.assertEqual(d['running_before_0800'],list(r.NEW[:1]))

    def test_arrival_at_0800_and_at_expiry(self):
        a=arrivals(2,OPEN)
        a[r.NEW[2]]=r.expiry(old()[r.OLD[1]]).isoformat()
        d=r.decision(AFTER,a,old())
        self.assertEqual(d['running_before_0800'],[])
        self.assertEqual(d['target_old_exits'],1)
        self.assertEqual(r.decision(r.parsed(a[r.NEW[2]])+dt.timedelta(minutes=1),a,old())['target_old_exits'],1)

    def test_no_over_release_when_old_exits(self):
        self.assertIsNone(r.decision(AFTER,arrivals(2),old(('Stopping','Running')))['next_old'])
        self.assertIsNone(r.decision(AFTER,arrivals(3),old(('Stopped','Stopping')))['next_old'])
        self.assertIsNone(r.decision(AFTER,arrivals(3),old(('Failed','Succeeded')))['next_old'])

    def test_read_failures(self):
        self.assertIsNone(r.decision(AFTER,arrivals(3),{}))
        self.assertIsNone(r.decision(AFTER,arrivals(3),old(('Unknown','Running')))['next_old'])

    def test_count_ever_running_once_through_restart(self):
        state={'arrivals':{}}
        def view(status, value):
            return {r.NEW[0]:{'status':status,'checked_at_utc':AFTER.isoformat(),'start':value}}
        r.remember_starts(state,view('EnvPreparing',BEFORE.isoformat()))
        self.assertEqual(state['arrivals'],{})
        r.remember_starts(state,view('Running',None))
        r.remember_starts(state,view('Stopped',BEFORE.isoformat()))
        r.remember_starts(state,view('Running',AFTER.isoformat()))
        self.assertEqual(state['arrivals'],arrivals(1))

    def test_drain_gates(self):
        ctrl={'drain':True,'time':BEFORE.isoformat()}; live={'status':'DRAINED','time':OPEN.isoformat(),
               'tasks':[],'unresolved':[],'idle_fill':{'status':'STOPPED','pid':None}}
        self.assertTrue(r.stopping_safe(live,ctrl,[],OPEN))
        for change in ({'tasks':[{'id':'science'}]},{'unresolved':['x']},{'status':'COMPUTING'},
                       {'time':(OPEN-dt.timedelta(minutes=3)).isoformat()},
                       {'idle_fill':{'status':'RUNNING','pid':9}}):
            self.assertFalse(r.stopping_safe({**live,**change},ctrl,[],OPEN))
        self.assertFalse(r.stopping_safe(live,{'drain':False},[],OPEN))
        self.assertFalse(r.stopping_safe(live,ctrl,['unpublished-owner:race'],OPEN))

    def test_exact_cloud_operation_and_id(self):
        def mock_run(cmd,**kwargs):
            self.assertEqual(cmd,[r.CLI,'pai-dlc','StopJob','--JobId',r.OLD[1],'--region',r.REGION])
            return Mock(returncode=0,stdout=json.dumps({'JobId':r.OLD[1],'RequestId':'example'}))
        self.assertEqual(r.cli_job(r.OLD[1],'StopJob',authorize=lambda j:True,call=mock_run)['RequestId'],'example')
        blocked=Mock(side_effect=AssertionError)
        for j in r.NEW+('other-job',):
            with self.assertRaises(ValueError):
                r.cli_job(j,'StopJob',authorize=lambda x:True,call=blocked)
        with self.assertRaises(ValueError):
            r.cli_job(r.OLD[0],'StopJob',call=blocked)
        blocked.assert_not_called()

    def test_post_handoff_recheck_intent_and_ambiguous_response(self):
        j=r.OLD[1]; live={'status':'DRAINED','tasks':[],'unresolved':[], 'time':AFTER.isoformat(),
                          'idle_fill':{'status':'STOPPED','pid':None}}
        control={'drain':True,'time':BEFORE.isoformat()}
        state={'stop_intents':{},'handoff':{j:{'drained':{'file':'example','sha256':'0123'}}},'arrivals':arrivals(3)}
        reads=old(('Stopped','Running'))
        def cloud(ident,op,authorize=None):
            self.assertEqual(ident,j)
            if op=='GetJob':
                return {'status':'Running'}
            self.assertTrue(authorize(ident))
            self.assertIn(j,state['stop_intents'])
            raise TimeoutError('ambiguous')
        with contextlib.ExitStack() as stack:
            for name, val in [('pool_state',({'status':'BOUND'},live,control)),('unresolved',[]),
                              ('sha','0123'),('snapshots',reads),('now',AFTER),('save',None),('events',None)]:
                stack.enter_context(patch.object(r,name,return_value=val))
            call=stack.enter_context(patch.object(r,'cli_job',side_effect=cloud))
            with self.assertRaises(TimeoutError):r.release(j,state)
            count=call.call_count
            r.release(j,state)
            self.assertEqual(count,call.call_count)
            reads[j]['status']='Stopping'
            state['stop_intents'][j]['utc']=BEFORE.isoformat()
            r.release(j,state)
            self.assertEqual(count,call.call_count)

    def test_scoped_transfer_lock_must_have_durable_signed_original(self):
        with tempfile.TemporaryDirectory(dir=r.RUNTIME) as temp:
            root=Path(temp);main=root/'main';records=root/'receipts'
            name='c4-e4-navsafe-human-hard-b-gate-v1'
            claim=main/'claims'/name;claim.mkdir(parents=True)
            (main/'results').mkdir();(main/'tasks').mkdir()
            saved=records/'admission/hard-b-navsafe/original-tasks'/(name+'.json')
            r.atomic(saved,{'id':name})
            sha=r.sha(saved)
            r.atomic(claim/'CANDIDATE4_TRANSFER_HOLD.json',{'pool_transfer_reservation':True,'old_task':name,
                      'original_raw_sha256':sha,'new_job':r.NEW[0]})
            upgrade=records/'admission/hard-b-navsafe/gate-handoff.json'
            proof={'new_job':r.NEW[0],'old_never_claimed_by_worker':True,'archived_original_task':str(saved),
                   'original_task_sha256':sha}
            with patch.object(r,'MAIN',main),patch.object(r,'RECORDS',records):
                self.assertEqual(r.unresolved(r.OLD[0]),['unpublished-owner:'+name])
                r.atomic(upgrade,proof)
                self.assertEqual(r.unresolved(r.OLD[0]),[])
                r.atomic(upgrade,{**proof,'new_job':'outside'})
                self.assertEqual(r.unresolved(r.OLD[0]),['unpublished-owner:'+name])
                r.atomic(upgrade,proof)
                r.atomic(claim/'OWNER.json',{'node':r.OLD[0]+'-master-0'})
                self.assertEqual(r.unresolved(r.OLD[0]),[name])
                self.assertEqual(r.unresolved(r.OLD[1]),[])

    def test_local_archive_lock_requires_matching_preclaim_receipt(self):
        with tempfile.TemporaryDirectory(dir=r.RUNTIME) as temp:
            root=Path(temp); main=root/'main'; records=root/'records'
            name='c4-e4-human-v1-endpoint-closure-hug436'
            claim=main/'claims'/name; claim.mkdir(parents=True)
            (main/'tasks').mkdir(); (main/'results').mkdir()
            archive=records/'stop-order-race'/(name+'.json')
            r.atomic(archive,{'id':name})
            sha=r.sha(archive)
            marker=claim/'CANDIDATE4_WITHDRAWN_AFTER_CLOSE.json'
            r.atomic(marker,{'task':name,'source_sha256':sha})
            proof=records/'stop-order-race/receipt.json'
            with patch.object(r,'MAIN',main),patch.object(r,'TASK',root),patch.object(r,'RECORDS',records):
                self.assertEqual(r.unresolved(r.OLD[0]),['unpublished-owner:'+name])
                r.atomic(proof,{'race':{name:{'status':'WITHDRAWN_BEFORE_WORKER_CLAIM','sha256':sha,
                                             'archived':str(archive.relative_to(root))}}})
                self.assertEqual(r.unresolved(r.OLD[0]),[])
                r.atomic(main/'tasks'/(name+'.json'),{'id':name})
                self.assertEqual(r.unresolved(r.OLD[0]),['unpublished-owner:'+name])

    def test_no_lost_before_cloud_terminal(self):
        with patch.object(r,'unresolved',return_value=['c4-probe']),patch.object(r,'cli_job',return_value={'status':'Running'}),patch.object(r.subprocess,'run') as call:
            r.reconcile_terminal_claims(r.OLD[0],{}, {})
            call.assert_not_called()

    def test_restart_saved_arrivals(self):
        with tempfile.TemporaryDirectory(dir=r.RUNTIME) as folder:
            p=Path(folder)/'state.json'
            s={'arrivals':arrivals(2)}
            with patch.object(r,'STATE',p):
                r.save(s)
                restored=r.read(p)
            restored['arrivals'][r.NEW[2]]=AFTER.isoformat()
            self.assertEqual(r.decision(AFTER,restored['arrivals'],old(('Stopped','Running')))['next_old'],r.OLD[1])

if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Rotation)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
