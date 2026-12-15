"""One substantive 5-minute check of the new formal raw timing campaign."""
from ob_common_v1 import *


def main():
 ident='b21_s3_infer_main_graph_raw128_v2';started=POOL/'claims'/ident/'STARTED.json'
 while not started.exists():time.sleep(10)
 record=read(started);begin=datetime.datetime.fromisoformat(record['time']).timestamp()
 while time.time()-begin<300 and not (POOL/'results'/(ident+'.json')).exists():time.sleep(10)
 import numpy as np
 folder=ROOT/'main_graph_timing_v2/formal/card00/K32_MAIN';complete=folder/'COMPLETE.json';actual=folder/'VALIDATION.npz'
 assert actual.exists(),('No complete five-noise first-card validation by formal stage check',folder)
 p=read(S2/'manifests/PROTOCOL.json');gold=np.load(p['reference_sources']['K32_MAIN']['reference']['path']);z=np.load(actual)
 assert np.array_equal(z['indices'],gold['indices']) and np.array_equal(z['choices'],gold['choices'])
 error=float(abs(z['trajectories']-gold['trajectories']).max());assert error<2e-4
 progress_file=folder/'LIVE.json';value=read(progress_file) if progress_file.exists() else None
 save(ROOT/'engineering/FIRST_FORMAL_GRAPH_CONTENT_V1.json',dict(status='PASS_S3_FIRST_FORMAL_128_FIVE_NOISE_COVERAGE_AND_PROTOCOL',time=stamp(),task=ident,
  elapsed_seconds=time.time()-begin,scene_count=128,noises=5,choices_exact=True,maximum_trajectory_error=error,
  raw_timing_progress=value,finished=complete.exists(),source=ref(actual),started=ref(started),
  not_just_process_or_GPU_utilization_check=True))
 print('B21_S3_FIRST_FORMAL_GRAPH_CONTENT_ACCEPTED',value,flush=True)


if __name__=='__main__':main()
