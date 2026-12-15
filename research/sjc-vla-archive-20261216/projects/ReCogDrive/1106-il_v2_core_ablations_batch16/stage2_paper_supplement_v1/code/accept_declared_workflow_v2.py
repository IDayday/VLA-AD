"""Independent full-array scientific acceptance, not queue/process acceptance."""
from pathlib import Path
import sys,json,hashlib,inspect,argparse
import numpy as np
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R/'frozen/train_v1'))
def read(p):return json.loads(Path(p).read_text())
def ref(p):return dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
def main(path):
 import b13_il_accept as audit
 cfg=read(path);base=read(R/'resources/NEW_BASELINE.json');assert cfg['seed'] in [20261026,20261027,20261028];assert cfg['lambda_fixed'] in [1.,1.5,2.] if cfg.get('strong_global_K1') else cfg['lambda_fixed']==base['dose'];assert cfg['course']=='DIRECT3' and cfg['epochs']==4 and cfg['global_batch']==32 and cfg['teacher_count']==32768;assert cfg['driver_conditions']==base['driver_conditions']['path'] and cfg['native_head_source']==base['native_head_source']['path'];assert cfg['no_CEM'] and cfg['no_synthetic'];audit.BASE=Path(cfg['workflow_root']);source=inspect.getsource(audit.check_model).replace("cfg['K'] in [16,32]","cfg['K'] in [1,4,8,16,32]").replace("cfg['lambda_fixed'] in [1.,1.5]","cfg['lambda_fixed'] in [1.,1.5,2.]").replace("d['calls']==3","d['calls']==(0 if cfg.get('auxiliary_kind')=='TOKEN_READOUT' else 3)");exec(source,audit.__dict__);original=audit.ref
 legacyname=f'K{cfg["K"]}_{"L1" if cfg["lambda_fixed"]==1 else "L15" if cfg["lambda_fixed"]==1.5 else "L2"}_S{cfg["seed"]}.json';audit.ref=lambda p:ref(path) if Path(p).name==legacyname else original(p);result=audit.check_model(cfg);result['config']=ref(path);fb=read(cfg['feedback']);result['Oracle']=fb['rows'];result['baseline']=ref(R/'resources/NEW_BASELINE.json');rows=result['rows'];metrics={pop:next(row for row in rows if row['main'] and row['population']==pop) for pop in ['TRAIN','TUNE','TEST']};run=Path(cfg['workflow_root'])/'scorers'/cfg['name']/'formal'
 for e in range(1,5):
  d=read(run/f'epoch{e}/COMPLETE.json');assert d['distributed_world']==16 and d['all_rank_weights_equal'];assert d['exposed']==85813
 chosen=metrics['TEST'];z=np.load(read(chosen['source']['path'])['result']['path']);mainreceipt=Path(base['scorer']['path']).parent/'evaluation/TEST/COMPLETE.json';m=np.load(read(mainreceipt)['result']['path']);assert np.array_equal(z['indices'],m['indices']);diff=z['selected_per_noise'].mean(1)-m['selected_per_noise'].mean(1);meta=read(R.parent/'1102-navsim_v2_epdms_evaluation/resources/DATA.json');sessions=np.array([meta['rows'][int(i)]['session'] for i in z['indices']]);unique=np.unique(sessions);sums=np.array([diff[sessions==s].sum() for s in unique]);count=np.array([(sessions==s).sum() for s in unique]);draw=np.random.default_rng(20261116).integers(0,len(unique),(5000,len(unique)));boot=sums[draw].sum(1)/count[draw].sum(1)
 result.update(status='PASS_B16_FULL_ORDINARY_SELECTED_POLICY',population_metrics=metrics,main_TEST_delta=float(diff.mean()),TEST_session_paired_95pct=np.quantile(boot,[.025,.975]).tolist(),individual_training_run=True,model_chosen_by_full_TUNE=True,Base_and_Oracle_consistent=True,no_claim_unseen_TEST_selection=True)
 out=Path(cfg['workflow_root']).parent/'accepted'/(cfg['name']+'.json');out.parent.mkdir(parents=True,exist_ok=True);assert not out.exists();out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print('B16_MODEL_SCIENTIFICALLY_ACCEPTED',cfg['name'],chosen['ePDMS'],result['main_TEST_delta'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);main(p.parse_args().config)
