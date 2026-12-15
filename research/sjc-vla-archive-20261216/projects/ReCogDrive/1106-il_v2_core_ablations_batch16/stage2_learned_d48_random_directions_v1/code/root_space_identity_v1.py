"""Verify all three bases against the unchanged main-fit artifact, not metadata alone."""
from pathlib import Path
import json,hashlib,pickle,datetime
import numpy as np
ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
def read(p):return json.loads(Path(p).read_text())
def ref(p):return dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
def main():
    graph=read(ROOT/'resources/TASK_GRAPH_V1.json');main=read(B16/'resources/NEW_BASELINE.json');fit=read(main['fit']['path']);source=Path(fit['artifact']['path'])
    assert ref(source)['sha256']==fit['artifact']['sha256']
    with source.open('rb') as f:proposal=pickle.load(f)
    basis=proposal['basis'];assert basis.shape==(384,48);del proposal
    original=np.load(Path(main['main_native_unit_deltas']['path']).parent/'delta.npy',mmap_mode='r');first=np.array(original[0],np.float64);assert np.array_equal(first,original[-1])
    RMS=np.sqrt(np.square(first[1:]).mean(1));rows=[]
    for model in graph['models']:
        lib=read(model['library']);arrays=np.load(lib['artifact']['path']);assert np.array_equal(arrays['basis'],basis)
        assert lib['source_fit']==main['fit'] and lib['source_basis_artifact']==fit['artifact']
        assert abs(lib['dose']-main['dose'])<1e-12 and lib['native_alpha']==main['native_alpha'] and lib['native_cap_D0']==main['native_cap_D0']
        assert np.max(abs(np.asarray(lib['source_physical_RMS'])-RMS))<1e-12
        rows.append(dict(construction_seed=model['construction_seed'],exact_main_basis=True,exact_main_RMS_metadata=True,library=ref(model['library'])))
    out=ROOT/'acceptance/GIVEN_D48_IDENTITY_INDEPENDENT_V1.json';assert not out.exists()
    out.write_text(json.dumps(dict(status='PASS_THREE_RANDOM_BANKS_USE_EXACT_FROZEN_MAIN_D48_AND_RMS',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),rows=rows,
        original_fit=ref(source),main_baseline=ref(B16/'resources/NEW_BASELINE.json'),no_new_subspace_fitted=True,no_full_original_delta_loaded_into_memory=True),indent=2)+'\n')
    print('EXACT_MAIN_D48_AND_RMS_IDENTITY_INDEPENDENT_PASS',len(rows),flush=True)
if __name__=='__main__':main()
