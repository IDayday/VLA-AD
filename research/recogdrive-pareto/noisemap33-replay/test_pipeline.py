"""Local synthetic fixtures only; no model, simulator, private data or job queue is used."""
import json
import gzip
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np

from panels import Panel, old_eligible, root
from replay33 import atomic_np, paths, x_live, y_fresh, z_semantic


class Study(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        folder=Path(self.tmp.name)
        self.dir=folder
        self.out=folder/'private33'
        self.env=patch.dict(os.environ,dict(G=str(folder/'checkout'),P1=str(folder/'input'),
                    OUT33=str(self.out),RUNTIME32=str(folder/'32'), OUT32_A='', OUT32_B=''))
        self.env.start()
        self.addCleanup(self.env.stop)
        self.logs=np.array([4,4,2,2,2,13])
        support=np.array([[1]*8]*6);support[-1,1:]=0
        d=folder/'input/design'
        d.mkdir(parents=True)
        np.save(d/'group.npy',self.logs)
        np.save(d/'support.npy',support)
        for arm,node,ep in [('D0','a',0),('E','b',5),('F','a',5)]:
            f=root(node)/'evaluation'/'dev'/arm/f'epoch{ep:02}'
            order=np.arange(6) if arm!='E' else np.arange(6)[::-1]
            z=np.array([0,1,1,2,3,1]) if arm=='F' else np.zeros(6,int)
            alt=np.where(z==0,1,z)
            pi=np.zeros((6,8))
            pi[:,1]=.1
            pi[np.arange(6),z]=.9
            audit=np.ones((6,8,2,9))
            audit[...,8]=np.arange(8)[None,:,None]
            if arm=='F':
                audit[:,1,1,8]=2
            live=np.ones((6,6,9));live[...,8]=z[:,None]
            al=live.copy();al[...,8]=alt[:,None]
            atomic_np(f/'scores.npz',**{k:v[order] for k,v in dict(
                row=np.arange(6),z=z,pi=pi,alt_z=alt,audit=audit,live=live,alt_live=al).items()})
        for node in 'ab':
            (root(node)/'queue.json').write_text(json.dumps({'finished':
                {'dev/D0/00':0,'dev/E/05':0,'dev/F/05':0}}))
        self.panel=Panel('dev')
        self.calls=0

    def engine(self,panel,kind,arm,epoch,todo):
        for i,pairs in todo:
            self.calls+=len(pairs)
            yy=np.ones((len(pairs),9))
            yy[:,8]=np.array([z for z,k in pairs])
            keys=dict(y=yy)
            if kind=='semantic':
                keys['tracks']=np.ones((16,41,3))
                keys['outlines']=np.zeros((10,2))
                for k in ('known','success','margin_known','near_request'):
                    keys['obs_'+k]=np.full(len(pairs),float(k!='near_request'))
            atomic_np(paths(panel,kind,arm,epoch)/f'{i}.npz',**keys)

    def test_cache_workers_and_resume(self):
        cmd=[sys.executable,'-B',str(Path(__file__).with_name('jobs.py')),'cache',
             '--epochs','5','--workers','2','--arms','EF']
        subprocess.run(cmd,check=True,capture_output=True)
        with gzip.open(self.out/'public/loss-dev-F-05.json.gz') as src:
            data=json.load(src)['data']
        self.assertEqual(sum(r['sums']['W90_s1p1m0'][1][1] for r in data['slot']
                             if r['stratum']=='all'),6)
        second=subprocess.run(cmd,check=True,capture_output=True)
        self.assertNotIn(b'start',second.stdout)
        self.assertEqual(len(list((self.out/'public').glob('*.json.gz'))),5)

    def test_live_complete_and_resume(self):
        d=x_live(self.panel,'E',5,self.engine)
        self.assertEqual(self.calls,12) # target z2,z3, native/alt duplicates deduplicated
        self.assertEqual(d['supplementary_calls'],12)
        for cell in d['cells']:
            for r in cell['live']:
                self.assertTrue(all(x==r['n'] for x in r['sums']['W90']))
        x_live(self.panel,'E',5,self.engine)
        self.assertEqual(self.calls,12)

    def test_independent_keys_and_semantics(self):
        p=self.panel
        self.assertEqual(old_eligible(p).sum(),40)
        y_fresh(p,'D0',0,self.engine)
        data=y_fresh(p,'F',5,self.engine)
        self.assertEqual(self.calls,160)
        for row in data['counts']:
            if row['stratum']=='single':
                for v in row['sums'].values():
                    self.assertEqual(np.sum(v),0)
        self.assertEqual(sum(x['sums']['fresh_W90_lost_hit'][1][1] for x in data['counts']
                             if x['stratum']=='all'),5)
        z_semantic(p,'D0',0,self.engine)
        t=z_semantic(p,'F',5,self.engine)
        self.assertEqual(t['sample_size'],5)
        self.assertEqual(sum(x['sums']['lost_high_pass_semantic_kept'][1][1] for x in t['slot']
                             if x['stratum']=='all'),5)


    def test_blind_packets_and_device_isolation(self):
        from blind import combine
        from jobs import Job, agenda, read_states
        states=read_states()
        self.assertTrue(Job('swaps','dev','F',5).ready(states))
        self.assertFalse(Job('swaps','dev','F',10).ready(states))
        self.assertEqual(len(list(agenda('cache',[5,10,15,20],['dev','extra'],'ABCDEF'))),41)
        self.assertEqual(len(list(agenda('device',[5,10,15,20],['dev','extra'],'ABCDEF'))),60)
        for a in ['D0',*'ABCDEF']:
            from blind import packets
            idx=self.panel.subset()
            packets(self.panel,a,0 if a=='D0' else 5,idx,
                {i:dict(tracks=np.zeros((16,41,3)),outlines=np.zeros((2,2))) for i in idx})
        self.assertEqual(combine(5)['pairs'],35)
        with np.load(self.out/'private/review/epoch05/pair0000.npz') as f:
            self.assertEqual(set(f.files),{'xy_speed','lane_outlines'})
        self.assertFalse((self.out/'public/mapping').exists())
        env=dict(os.environ, R33_EXCLUSIVE='0',CUDA_VISIBLE_DEVICES='0')
        result=subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('jobs.py')),'device'],
                              capture_output=True,env=env)
        self.assertEqual(result.returncode,2)


if __name__=='__main__':
    unittest.main()
