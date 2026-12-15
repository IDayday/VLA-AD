"""Reuse identity-matched official-Nav2 four-view scene/ego encodings offline."""
from s215_common_v1 import *
import numpy as np

def main():
    source=B16/'native_nav2_v1';accepted=read(B16/'accepted/A7_OFFICIAL_NAV2_REFERENCE_V1.json')
    assert accepted['official_v2_weights_and_coefficients'] and accepted['zero_training_or_front_adaptation']
    assert accepted['scoring_view']=='native four cameras'
    assert ref(B16/'resources/OFFICIAL_NAV2_CHECKPOINT_V1.json')==accepted['checkpoint']
    destination=ROOT/'S214_native_random/context';destination.mkdir(parents=True,exist_ok=False)
    scene=None;ego=None;seen=np.zeros(115434,bool);sources=[]
    for rank in range(16):
        receipt=source/f'formal/rank{rank:02d}/COMPLETE.json';d=read(receipt)
        assert d['view']=='four' and d['native_weights_frozen']
        assert ref(d['arrays']['path'])==d['arrays']
        with np.load(d['arrays']['path']) as z:
            ids=z['indices'];s=z['scene'];e=z['ego'];assert not seen[ids].any()
            if scene is None:
                scene=np.lib.format.open_memmap(destination/'scene.npy',mode='w+',dtype=np.float32,shape=(115434,*s.shape[1:]))
                ego=np.lib.format.open_memmap(destination/'ego.npy',mode='w+',dtype=np.float32,shape=(115434,*e.shape[1:]))
            assert np.isfinite(s).all() and np.isfinite(e).all();scene[ids]=s;ego[ids]=e;seen[ids]=True
        sources.append(ref(receipt));print('S214_CONTEXT_SHARD_REUSED',rank,flush=True)
    assert seen.all();scene.flush();ego.flush()
    save(destination/'COMPLETE.json',dict(status='READY_S214_EXACT_NATIVE_NAV2_FOUR_VIEW_CONTEXT',
        scenes=115434,scene=str(destination/'scene.npy'),ego=str(destination/'ego.npy'),
        scene_shape=list(scene.shape),ego_shape=list(ego.shape),source_acceptance=ref(B16/'accepted/A7_OFFICIAL_NAV2_REFERENCE_V1.json'),
        rank_sources=sources,weights=read(B16/'resources/OFFICIAL_NAV2_CHECKPOINT_V1.json')['weights'],
        offline_context_reuse_only_not_raw_image_latency=True))
    print('S214_ALL_CONTEXT_READY',flush=True)

if __name__=='__main__':main()
