"""R38 resource lease for the already assigned node's synthetic idle load.

This uses its documented mode/status interface, without importing or executing
old reservation or research entry points. Scientific inputs remain read only.
Only R38-owned metadata is stored below OUT38.
"""
import datetime
import json
import os
from pathlib import Path
import time


def write(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.r38-'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(value)+'\n')
    tmp.replace(path)


class Lease:
    def __init__(self):
        self.control=Path(os.environ['R38_RESOURCE_CONTROL'])
        self.status=Path(os.environ['R38_RESOURCE_STATUS'])
        self.folder=Path(os.environ['OUT38'])/'private'
        self.token='r38-'+str(os.getpid())

    def request(self,mode):
        value=json.loads(self.control.read_text())
        value.update(mode=mode,r38_owner=self.token,
            requested_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
        write(self.control,value)

    def wait(self,desired):
        until=time.monotonic()+90
        while time.monotonic()<until:
            value=json.loads(self.status.read_text())
            if value.get('state')==desired and (desired!='IDLE_HELD' or not value.get('load_pid')):
                return
            time.sleep(1)
        raise RuntimeError('synthetic resource mode transition pending')

    def acquire(self):
        previous=self.folder/'resource-previous.json'
        if not previous.exists():
            write(previous,json.loads(self.control.read_text()))
        self.request('idle')
        self.wait('IDLE_HELD')
        write(self.folder/'resource-state.json',dict(state='R38_ACTIVE'))

    def release(self):
        value=json.loads(self.control.read_text())
        if value.get('r38_owner')!=self.token:
            return
        previous=json.loads((self.folder/'resource-previous.json').read_text())
        mode=previous.get('mode','load')
        self.request(mode)
        self.wait('LOAD_RUNNING' if mode=='load' else 'IDLE_HELD')
        write(self.folder/'resource-state.json',dict(state='RELEASED'))
