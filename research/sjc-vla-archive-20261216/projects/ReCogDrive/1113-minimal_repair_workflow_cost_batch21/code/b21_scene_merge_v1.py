"""Pack only already-computed TRAIN/TUNE front features; TEST slots stay NaN."""
from b21_common_v1 import *
import resource


def main():
    import numpy as np
    start=time.perf_counter();cpu=time.process_time();proof=read(ROOT/'shared_prefix/raw_v2/COMPLETE.json')
    meta=read(NV/'resources/DATA.json');mapping=np.load(proof['mapping'],mmap_mode='r')
    folder=ROOT/'shared_prefix/scenes_v1';folder.mkdir(parents=True,exist_ok=False)
    scene=np.lib.format.open_memmap(folder/'scene.npy',mode='w+',dtype=np.float32,shape=(len(mapping),16,256));scene[:]=np.nan
    ego=np.lib.format.open_memmap(folder/'ego.npy',mode='w+',dtype=np.float32,shape=(len(mapping),1,256));ego[:]=np.nan
    count=0
    for shard,path in enumerate(proof['shards']):
        ids=np.flatnonzero(mapping[:,0]==shard);offset=mapping[ids,1]
        scene[ids]=np.load(Path(path)/'scene.npy',mmap_mode='r')[offset]
        ego[ids]=np.load(Path(path)/'ego.npy',mmap_mode='r')[offset]
        count+=len(ids);progress(count,103288,'B21_pack_existing_frozen_front_scene_features')
    scene.flush();ego.flush();ids=meta['indices']['TRAIN']+meta['indices']['TUNE']
    assert count==103288 and np.isfinite(scene[ids]).all() and np.isfinite(ego[ids]).all()
    assert np.isnan(scene[meta['indices']['TEST']]).all() and np.isnan(ego[meta['indices']['TEST']]).all()
    save(folder/'COMPLETE.json',dict(status='PASS_B21_OWN_FRONT_TRAIN_TUNE_SCENE_FEATURES',time=stamp(),
        source=ref(ROOT/'shared_prefix/raw_v2/COMPLETE.json'),scene=str(folder/'scene.npy'),ego=str(folder/'ego.npy'),
        TRAIN=85813,TUNE=17475,TEST_not_read_or_generated=True,global_row_slots=len(mapping),valid_rows=ids,
        GPU_count=0,new_visual_model_calls=0,wall_seconds=time.perf_counter()-start,CPU_seconds=time.process_time()-cpu,
        peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,updated_parameters=0))
    print('B21_SCENE_FEATURES_PACKED',count,flush=True)


if __name__=='__main__':main()
