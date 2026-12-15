"""JPEG header and exact upstream crop-grid audit; no model inference or pixel decode."""
from b21_common_v1 import *
import ast,pickle,concurrent.futures,multiprocessing,collections,argparse,resource


def one(item):
    from PIL import Image
    source=Path(item['raw_path']);frames=pickle.loads(source.read_bytes());shapes=collections.Counter();tiles=collections.Counter()
    preprocess=W/'1016-rl_representation_analysis/code/upstream/model/utils/internvl_preprocess.py'
    tree=ast.parse(preprocess.read_text());function=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='find_closest_aspect_ratio')
    namespace={};exec(compile(ast.Module(body=[function],type_ignores=[]),str(preprocess),'exec'),namespace)
    ratios=set((i,j) for n in range(1,13) for i in range(1,n+1) for j in range(1,n+1) if i*j<=12 and i*j>=1)
    ratios=sorted(ratios,key=lambda x:x[0]*x[1]);ids=[]
    for row in item['rows']:
        frame=frames[row['frame_index']];assert frame['token']==row['token']
        image=Path(row['sensor_root'])/frame['cams']['CAM_F0']['data_path']
        with Image.open(image) as opened:width,height=opened.size
        grid=namespace['find_closest_aspect_ratio'](width/height,ratios,width,height,448);count=grid[0]*grid[1];count+=int(count!=1)
        shapes[f'{width}x{height}']+=1;tiles[str(count)]+=1;ids.append(row['index'])
    return dict(indices=ids,shapes=dict(shapes),tiles=dict(tiles))


def main(a):
    meta=read(NV/'resources/DATA.json');ids=sorted(meta['indices']['TRAIN']+meta['indices']['TUNE'])
    if a.limit:assert a.engineering;ids=ids[:a.limit]
    groups={}
    for index in ids:
        row=meta['rows'][index];groups.setdefault(row['raw_path'],[]).append(dict(index=index,token=row['token'],frame_index=int(row['frame_index']),sensor_root=row['sensor_root']))
    jobs=[dict(raw_path=path,rows=rows) for path,rows in groups.items()];iterator=iter(jobs);shapes=collections.Counter();tiles=collections.Counter();seen=set()
    start=time.perf_counter();cpu=time.process_time()
    with concurrent.futures.ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        pending={pool.submit(one,item) for item in [next(iterator,None) for _ in range(min(2*a.workers,len(jobs)))] if item is not None}
        while pending:
            done,pending=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                value=future.result();assert not (seen&set(value['indices']));seen.update(value['indices']);shapes.update(value['shapes']);tiles.update(value['tiles'])
                item=next(iterator,None)
                if item is not None:pending.add(pool.submit(one,item))
            progress(len(seen),len(ids),'B21_P0_image_geometry_audit')
    assert seen==set(ids) and sum(shapes.values())==sum(tiles.values())==len(ids)
    path=ROOT/'engineering'/('P0_IMAGE_GEOMETRY_DSW_V1.json' if a.engineering else 'P0_IMAGE_GEOMETRY_FULL_V1.json')
    save(path,dict(status='PASS_B21_P0_RAW_IMAGE_GEOMETRY_AUDIT',time=stamp(),scenes=len(ids),JPEG_shapes=dict(shapes),
        InternVL_tiles_including_thumbnail=dict(tiles),fixed_visual_tile_count=len(tiles)==1,no_pixels_decoded_or_resized=True,
        no_GPU_or_model_calls=True,no_TEST_read=True,source=ref(NV/'resources/DATA.json'),
        preprocessing=ref(W/'1016-rl_representation_analysis/code/upstream/model/utils/internvl_preprocess.py'),
        engineering_only=a.engineering,cost_is_audit_not_method_construction=True,
        audit_cost=dict(wall_seconds=time.perf_counter()-start,parent_CPU_seconds=time.process_time()-cpu,
            child_CPU_seconds=resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime+resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime,GPU_count=0)))
    print('B21_RAW_IMAGE_GEOMETRY_AUDITED',len(ids),dict(shapes),dict(tiles),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=8);p.add_argument('--limit',type=int,default=0);p.add_argument('--engineering',action='store_true');main(p.parse_args())
