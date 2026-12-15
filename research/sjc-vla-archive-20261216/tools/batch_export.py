#!/usr/bin/env python3
"""Checkpoint collection and export so a tool session can resume bounded batches."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import json
from pathlib import Path
import stat
import export_archive as exporter

def dump(path,data):
 path.parent.mkdir(parents=True,exist_ok=True)
 temporary=path.with_suffix(path.suffix+'.tmp')
 temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');temporary.replace(path)

def main():
 parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['collect','copy','finalize'])
 parser.add_argument('cache',type=Path);parser.add_argument('destination',type=Path)
 parser.add_argument('--part',type=int,default=0);parser.add_argument('--size',type=int,default=1000)
 args=parser.parse_args();destination=args.destination.resolve()
 if args.phase=='collect':
  if args.cache.exists(): raise SystemExit('Collection cache exists; refusing to overwrite')
  exporter.FAST_COLLECT=True
  inventory,excluded,skipped=exporter.collect()
  dump(args.cache,{'inventory':inventory,'excluded_counts':dict(excluded),'notable_exclusions':skipped,'collected_at_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'tasks':exporter.TASKS,'extra_trees':exporter.EXTRA_TREES})
  print(json.dumps({'collected':len(inventory),'bytes':sum(r['bytes'] for r in inventory.values()),'parts':(len(inventory)+args.size-1)//args.size}),flush=True);return
 cache=json.loads(args.cache.read_text());inventory=cache['inventory'];items=sorted(inventory.items())
 identity=exporter.digest(args.cache.read_bytes());parts=args.cache.parent/'export-parts'
 count=(len(items)+args.size-1)//args.size
 if args.phase=='copy':
  if not 0<=args.part<count: raise SystemExit('Part outside inventory')
  def one(item):
   rel,row=item;source=Path(row['source']);logical_source=source;raw_link=None
   try:
    link=source.lstat()
    if stat.S_ISLNK(link.st_mode):
     raw_link=str(source.readlink())
     try:resolved=source.resolve(strict=True)
     except FileNotFoundError:
      if not raw_link.startswith('/mnt/workspace/'):raise
      resolved=(exporter.SOURCE/raw_link.removeprefix('/mnt/workspace/')).resolve(strict=True)
     if not resolved.is_relative_to(exporter.SOURCE):return {'excluded':rel,'reason':'external_symlink'}
     source=resolved
     before=source.stat()
    else:before=link
   except OSError:return {'excluded':rel,'reason':'unreadable_or_broken_link'}
   if not stat.S_ISREG(before.st_mode):return {'excluded':rel,'reason':'not_regular_file'}
   limit=12*1024**2 if source.suffix.lower() in {'.html','.htm','.pdf'} else 3*1024**2
   if before.st_size>limit:return {'excluded':rel,'reason':'size_limit'}
   data=source.read_bytes();after=source.stat()
   if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise RuntimeError('Source changed: '+rel)
   out,redactions=exporter.sanitize(data)
   if out is None:return {'excluded':rel,'reason':'private_key_file_excluded'}
   outrel='projects/'+rel
   if source.name=='AGENTS.md':outrel=str(Path(outrel).with_name('SOURCE_GUIDELINES.md'))
   target=destination/outrel;target.parent.mkdir(parents=True,exist_ok=True)
   checksum=exporter.digest(out)
   reuse=target.is_file() and target.stat().st_size==len(out) and exporter.digest(target.read_bytes())==checksum
   if not reuse:target.write_bytes(out)
   target.chmod(0o755 if before.st_mode&stat.S_IXUSR and target.suffix=='.sh' or source.name=='gradlew' else 0o644)
   result={'path':outrel,'source_relative':rel,'source_sha256':exporter.digest(data),'sha256':checksum,'bytes':len(out),'source_mtime_utc':dt.datetime.fromtimestamp(after.st_mtime,dt.timezone.utc).isoformat()}
   if redactions:result['redactions']=redactions
   if raw_link:
    result['materialized_symlink']=raw_link
    result['resolved_source_relative']=source.relative_to(exporter.SOURCE).as_posix()
   return result
  with ThreadPoolExecutor(max_workers=12) as pool:rows=list(pool.map(one,items[args.part*args.size:(args.part+1)*args.size]))
  dump(parts/f'{args.part:04d}.json',{'inventory_sha256':identity,'part':args.part,'size':args.size,'rows':rows})
  print(json.dumps({'part':args.part,'parts':count,'files':sum('path' in r for r in rows),'bytes':sum(r.get('bytes',0) for r in rows)}),flush=True);return
 records=[];excluded=dict(cache['excluded_counts']);transformations=[];omitted=[]
 for index in range(count):
  part=json.loads((parts/f'{index:04d}.json').read_text())
  assert (part['inventory_sha256'],part['part'],part['size'])==(identity,index,args.size)
  for row in part['rows']:
   if 'excluded' in row:
    omitted.append(row)
    excluded[row['reason']]=excluded.get(row['reason'],0)+1;continue
   records.append(row)
   if row.get('redactions'):transformations.append({'path':row['path'],'redactions':row['redactions']})
 assert len({r['path'] for r in records})==len(records)
 provenance=destination/'provenance';provenance.mkdir(exist_ok=True)
 (provenance/'FILES.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
 projects={}
 for row in records:
  d=projects.setdefault(Path(row['source_relative']).parts[0],{'files':0,'bytes':0,'python':0})
  d['files']+=1;d['bytes']+=row['bytes'];d['python']+=row['path'].endswith('.py')
 dump(provenance/'EXPORT_SUMMARY.json',{'source_root':str(exporter.SOURCE),'projects':projects,'exported_files':len(records),'exported_bytes':sum(r['bytes'] for r in records),'excluded_counts':excluded,'notable_exclusions':cache['notable_exclusions'],'collected_at_utc':cache['collected_at_utc'],'exported_at_utc':dt.datetime.now(dt.timezone.utc).isoformat()})
 dump(provenance/'REDACTIONS.json',transformations)
 dump(provenance/'EXCLUDED_FILES.json',omitted)
 dump(provenance/'SELECTION.json',{'tasks':cache['tasks'],'extra_source_trees':cache['extra_trees'],'selected_papers':exporter.EXTRA_FILES,'pruned_directory_names':sorted(exporter.SKIP_DIRS),'original_source_root':str(exporter.SOURCE)})
 print(json.dumps({'finalized':len(records),'bytes':sum(r['bytes'] for r in records),'redacted_files':len(transformations),'projects':projects},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
