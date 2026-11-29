"""Stream-compare official OpenScene test metadata to existing local logs."""
import argparse,hashlib,json,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];EXPECTED='871ba786da584e03f5151924674ab006e83782f796a979ee5dd144b5c6dca1ab'

def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for buf in iter(lambda:f.read(8*1024*1024),b''):h.update(buf)
 return h.hexdigest()

def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--local',type=Path,required=True);p.add_argument('--observations',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert digest(a.archive)==EXPECTED
 obs=json.loads(a.observations.read_text());assert obs['status']=='passed';required={Path(r['cameras']['cam_f0']['image_path']).parts[-3]+'.pkl' for r in obs['records'] if r['stage']=='stage_one'};assert required
 local={x.name:x for x in a.local.glob('*.pkl') if x.is_file()};records=[];seen=set()
 with tarfile.open(a.archive,'r|gz') as tar:
  for member in tar:
   path=Path(member.name)
   if not member.isfile() or path.suffix!='.pkl' or 'meta_datas' not in path.parts or 'test' not in path.parts:continue
   name=path.name;assert name not in seen,'duplicate official log basename';seen.add(name);h=hashlib.sha256();stream=tar.extractfile(member);assert stream
   for chunk in iter(lambda:stream.read(8*1024*1024),b''):h.update(chunk)
   remote=h.hexdigest();candidate=local.get(name);actual=digest(candidate) if candidate else None
   records.append({'name':name,'size':member.size,'official_sha256':remote,'local_sha256':actual,'equal':remote==actual,'required_by_stage_one':name in required})
 checks={r['name']:r for r in records};missing=sorted(required-set(checks));different=[r['name'] for r in records if r['required_by_stage_one'] and not r['equal']];ok=not missing and not different and len(required)==sum(r['required_by_stage_one'] for r in records)
 result={'status':'passed_required_original_logs' if ok else 'mismatch_or_missing','test_data_used_for_training':False,'archive':str(a.archive.resolve()),'archive_sha256':EXPECTED,'local_root':str(a.local.resolve()),'required_unique_stage_one_logs':len(required),'official_test_log_members':len(records),'required_equal':sum(r['required_by_stage_one'] and r['equal'] for r in records),'required_missing':missing,'required_different':different,'local_extra_logs':sorted(set(local)-set(checks)),'records':records,'scope':'Original OpenScene metadata log bytes only; no original camera or synthetic sensor images, map assets, or claimed exact checkpoint match.'}
 a.output.parent.mkdir(parents=True,exist_ok=True)
 with a.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
 print(json.dumps({k:v for k,v in result.items() if k!='records'}))
 if not ok:raise SystemExit(1)
if __name__=='__main__':main()
