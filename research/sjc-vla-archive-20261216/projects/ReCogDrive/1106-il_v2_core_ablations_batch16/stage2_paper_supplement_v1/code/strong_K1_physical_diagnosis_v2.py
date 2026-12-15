"""Read saved K1 fits and actual feedback shifts; no training or generation."""
from pathlib import Path
import pickle
import numpy as np
from comprehensive_data_v1 import ROOT,read,ref
from s201_actual_matching_v1 import save

def main():
    metadata=read(ROOT.parent.parent/'1102-navsim_v2_epdms_evaluation/resources/DATA.json')
    inputs=read(ROOT/'resources/S203_SIX_K1_WORKFLOW_INPUTS_V1.json')
    rows=[];fits={}
    for model in inputs['models']:
        cfg=read(model['config']['path']);library=read(cfg['ablation_library']['path'])
        assert ref(library['conditional_operator_payload']['path'])==library['conditional_operator_payload']
        payload=pickle.loads(Path(library['conditional_operator_payload']['path']).read_bytes())
        D0=float(payload['D0']);cap=2*D0*model['dose']
        fitted=library['fitted_operator']['checkpoint'];fit=read(fitted['path'])
        assert ref(fitted['path'])==fitted and ref(fit['artifact']['path'])==fit['artifact']
        saved=pickle.loads(Path(fit['artifact']['path']).read_bytes())
        fits[str(model['width'])]=dict(width=model['width'],parameters=fit['parameters'],
            training_normalized_MSE=fit['training_normalized_MSE'],updates=fit['updates'],
            fit_seed=fit['seed'],curve=saved['curve'],source=fitted,
            loss_units='normalized coefficient MSE, not trajectory error or ePDMS')
        path=Path(cfg['delta_path']);delta=np.load(path,mmap_mode='r')
        assert delta.shape==(115434,2,384) and not np.any(delta[:,0])
        populations=[]
        for population in ['TRAIN','TUNE','TEST']:
            ids=np.asarray(metadata['indices'][population]);rms=[]
            for first in range(0,len(ids),4096):
                values=np.asarray(delta[ids[first:first+4096],1],np.float64)
                assert np.isfinite(values).all()
                rms.append(np.sqrt(np.square(values).mean(-1)))
            rms=np.concatenate(rms);assert rms.max()<=cap*(1+1e-6)
            populations.append(dict(population=population,scenes=len(ids),
                physical_RMS_mean=float(rms.mean()),physical_RMS_P50=float(np.median(rms)),
                physical_RMS_P95=float(np.quantile(rms,.95)),physical_RMS_max=float(rms.max()),
                fraction_at_clip_boundary=float(np.isclose(rms,cap,rtol=1e-6,atol=1e-9).mean()),
                at_boundary_is_not_an_estimate_of_unclipped_requested_size=True))
        rows.append(dict(width=model['width'],dose=model['dose'],D0=D0,physical_RMS_cap=cap,
            populations=populations,delta=ref(path),source_accept=model['source_accept'],
            library=cfg['ablation_library']))
    out=ROOT/'analysis/strong_K1_physical_v2';out.mkdir(parents=True,exist_ok=False)
    save(out/'COMPLETE.json',dict(status='COMPLETE_READONLY_STRONG_K1_PHYSICAL_AND_FIT_DIAGNOSIS',
        rows=rows,fits=list(fits.values()),all115434_scenes_all_six_frozen_libraries=True,
        no_new_training_or_model_or_dose_selection=True,
        physical_RMS_and_normalized_fit_loss_are_not_driving_quality=True,
        saved_fit_curves_used_without_reconstruction=True))
    print('STRONG_K1_PHYSICAL_AND_SAVED_CURVES_COMPLETE',flush=True)

if __name__=='__main__':main()
