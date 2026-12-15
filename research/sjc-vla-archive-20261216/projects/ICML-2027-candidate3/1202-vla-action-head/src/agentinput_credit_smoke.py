"""Recheck an actual official-API causal menu against an independent readout pass on the DSW."""
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
from agentinput_credit import INPUT,rank_work


def main():
    target=ROOT/'evidence/agentinput-credit-dsw'
    ready=INPUT/'TUNE-dev/current/PASS.json'
    while not ready.is_file():time.sleep(10)
    r=read(ready)
    if r['status']!='PASS':raise ValueError('Only verified AgentInput may be used')
    target.mkdir(parents=True,exist_ok=True)
    rank_work(SimpleNamespace(split='TUNE-dev',rank=0,dsw_out=target))
    with np.load(target/'rank-00.npz') as z:
        tags=z['name'].tolist();source=INPUT/'TUNE-dev/current/rank-00/menu.npz'
        with np.load(source) as v:
            np.testing.assert_array_equal(z['token'],v['token']);np.testing.assert_array_equal(z['score'][tags.index('base')],v['base'])
            np.testing.assert_array_equal(v['ids'][np.arange(len(v['base'])),z['score'][tags.index('base')].argmax(1)],v['chosen'])
        n=len(z['token'])
    atomic_json(target/'PASS.json',{'status':'PASS','real_requests':n,'readout_replays':len(tags),'official_menu':sha(ready),
             'output':sha(target/'rank-00.npz'),'scope':'DSW matched official current AgentInput observations'})
    print('official-input engineering gate accepted',n,flush=True)


if __name__=='__main__':main()
