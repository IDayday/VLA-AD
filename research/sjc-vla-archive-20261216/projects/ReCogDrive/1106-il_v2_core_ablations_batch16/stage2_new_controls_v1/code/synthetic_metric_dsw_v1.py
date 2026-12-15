"""End-to-end production path parity for both domains; no proxy labels."""
from s215_common_v1 import *
import subprocess,numpy as np
if __name__=='__main__':
    records=[]
    for domain in ['enterprise','SimScale']:
        subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/synthetic_generation_v1.py'),'merge','--domain',domain,'--scope','DSW'],check=True)
        subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/synthetic_metric_v1.py'),'worker','--domain',domain,'--scope','DSW',
            '--shards','1','--workers','1'],check=True)
        old=read(ROOT/'synthetic_il_engineering_v1'/domain/'V2_FEEDBACK_ACCEPTANCE_V1.json');expected=np.load(old['feedback']['path'])
        path=ROOT/'synthetic_feedback_v1/DSW'/domain/'cases'/old['token']/'COMPLETE.json';d=read(path);z=np.load(d['arrays']['path'])
        count=1 if domain=='enterprise' else 33
        error=float(abs(z['components']-expected['components'][:count]).max());assert error<1e-10,(domain,error)
        assert np.isfinite(z['singleton_ePDMS']).all() and z['valid'].all()
        records.append(dict(domain=domain,source=ref(path),component_max_error=error,
            candidates=count,noises=5,all_six_valid=True,states_float64=str(z['states'].dtype)))
    save(ROOT/'resources/SYNTHETIC_PRODUCTION_METRIC_DSW_ACCEPTANCE_V1.json',dict(
        status='PASS_BOTH_DOMAINS_END_TO_END_FRESH_IL_OFFICIAL_SYNTHETIC_LABEL_PARITY',rows=records,
        no_old_RL_model_or_proxy_used=True,source=ref(ROOT/'code/synthetic_metric_v1.py')))
    print('SYNTHETIC_PRODUCTION_METRIC_DSW_PASS',flush=True)
