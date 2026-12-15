"""Real DLC CPU map-reader probe; same official builder, isolated outputs."""
from s215_common_v1 import *
import synthetic_cache_v1 as legacy
import argparse,lzma,pickle
if __name__=='__main__':
 assert read(ROOT/'resources/cache_worker_recovery_v4/DSW_IO_SCORES_ACCEPTANCE_V4.json')['status'].startswith('PASS')
 os.environ['OGR_SQLITE_PRAGMA']='mmap_size=0';os.environ['SQLITE_USE_OGR_VFS']='YES'
 rows,_=legacy.source_rows(argparse.Namespace(domain='enterprise',scope='formal'))
 by={r['token']:r for r in rows};checks=[]
 original_root=ROOT;private=ROOT/'resources/cache_worker_recovery_v4/DLC_IO_PROBE';legacy.ROOT=private
 for token in ['5142771a2a25c4da','4f563efb95933f25']:
  row=by[token];record=legacy.build_one(('enterprise',row,'DSW'));d=read(record['path'])
  with lzma.open(d['cache']['path'],'rb') as f:cache=pickle.load(f)
  assert cache.human_trajectory is None and str(cache.scene_type).endswith('SYNTHETIC')
  assert len(cache.observation.detections_tracks)==41 and len(cache.future_tracked_objects)==40
  checks.append(record);progress(len(checks),2,'private_GDAL_same_official_map_reader_probe')
 save(original_root/'resources/cache_worker_recovery_v4/DLC_IO_PROBE_ACCEPTANCE_V1.json',dict(
  status='PASS_ACTUAL_DLC_OFFICIAL_MAP_CACHE_IO_PROBE',node=os.environ['HOSTNAME'],cases=checks,
  DSW_score_parity=ref(original_root/'resources/cache_worker_recovery_v4/DSW_IO_SCORES_ACCEPTANCE_V4.json'),
  official_build_one=ref(original_root/'code/synthetic_cache_v1.py'),readonly_map_access_only=True,
  process_environment=dict(OGR_SQLITE_PRAGMA=os.environ['OGR_SQLITE_PRAGMA'],SQLITE_USE_OGR_VFS=os.environ['SQLITE_USE_OGR_VFS'])))
 print('ACTUAL_DLC_PRIVATE_MAP_READER_TWO_CASES_PASS',flush=True)
