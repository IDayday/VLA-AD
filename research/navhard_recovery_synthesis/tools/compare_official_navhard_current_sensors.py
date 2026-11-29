"""Compare every used stage-two current sensor image against official tar bytes."""
import argparse,hashlib,json,tarfile
from pathlib import Path
EXPECTED='1b95ccf2724ae3aff455cc91a5a6dd13e07937af170abac08bb4170255a19f2b'

def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for data in iter(lambda:f.read(8*1024*1024),b''):h.update(data)
 return h.hexdigest()

def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--observations',type=Path,required=True);p.add_argument('--sensor-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert digest(a.archive)==EXPECTED
 obs=json.loads(a.observations.read_text());assert obs['status']=='passed';expected={}
 for row in obs['records']:
  if row['stage']!='stage_two':continue
  for cam in row['cameras'].values():
   path=Path(cam['image_path']).resolve();relative=path.relative_to(a.sensor_root.resolve()).as_posix();assert path.is_file();expected[relative]=path
 assert expected
 seen={};records=[]
 with tarfile.open(a.archive,'r|gz') as tar:
  for member in tar:
   parts=Path(member.name).parts
   if not member.isfile() or 'sensor_blobs' not in parts:continue
   index=parts.index('sensor_blobs');relative=Path(*parts[index+1:]).as_posix()
   if relative not in expected:continue
   assert relative not in seen,'duplicate matching member in archive';seen[relative]=True;h=hashlib.sha256();stream=tar.extractfile(member);assert stream
   for buf in iter(lambda:stream.read(8*1024*1024),b''):h.update(buf)
   official=h.hexdigest();local=digest(expected[relative]);records.append({'relative_path':relative,'official_sha256':official,'local_sha256':local,'equal':official==local})
 missing=sorted(set(expected)-set(seen));different=[r['relative_path'] for r in records if not r['equal']];ok=not missing and not different and len(seen)==len(expected)
 result={'status':'passed_required_stage_two_current_sensors' if ok else 'mismatch_or_missing','archive_sha256':EXPECTED,'archive':str(a.archive.resolve()),'test_data_used_for_training':False,'expected_unique_current_images':len(expected),'equal_images':sum(r['equal'] for r in records),'missing':missing,'different':different,'records':records,'scope':'Stage-two four consumed current cameras only; original stage-one cameras, logs, other frames, and model checkpoint identity are separate.'}
 a.output.parent.mkdir(parents=True,exist_ok=True)
 with a.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
 print(json.dumps({k:v for k,v in result.items() if k!='records'}))
 if not ok:raise SystemExit(1)
if __name__=='__main__':main()
