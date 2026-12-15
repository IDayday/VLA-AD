"""Continue the already authorized frozen AlpaSim schedule after a verified first wave, recording its actual speed."""
import math
from types import SimpleNamespace
import zero_wave_alpa_autorelease as original


def main():
    alpa=original.alpa;queue=original.QUEUE;output=original.OUTPUT
    schedule,roster,checksum=original.audit_registry(check_live=True)
    result=queue/'results'/(original.ACTIVE_JOB+'.json');completed=alpa.protocol.read(result)
    if completed['status']!='COMPLETE' or completed['node']!='dlcapsaa397jh5ti-master-0':
        raise ValueError('First wave must have succeeded on the bound node')
    folder=alpa.wave_dir(output,1)
    alpa.accepted_wave(output,roster,1,checksum)
    if alpa.protocol.read(output/'RUN.json')!=roster['run']:raise ValueError('Different AlpaSim model or execution devices')
    actual=alpa.protocol.read(folder/'TIMING.json')
    if actual['episodes']!=roster['waves'][0]['episodes'] or not math.isfinite(actual['wall_seconds']) or actual['wall_seconds']<=0:
        raise ValueError('Complete positive measured timing is required')
    dst=original.ready_path(1)
    original.publish_ready(SimpleNamespace(output=output,wave=1,schedule_sha=checksum,schedule=schedule,receipt=dst),roster)
    alpa.protocol.write(original.EVIDENCE/'alpa-wave-01-scientific-continuation.json',
             {'status':'PASS','wall_seconds':actual['wall_seconds'],'episodes':actual['episodes'],'duration_is_advisory':True,
              'ready':alpa.protocol.fingerprint(dst),'schedule':checksum,'job':alpa.protocol.fingerprint(result)},immutable=True)


if __name__=='__main__':main()
