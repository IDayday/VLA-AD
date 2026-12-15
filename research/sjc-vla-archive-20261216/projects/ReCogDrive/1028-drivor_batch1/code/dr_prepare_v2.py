from dr_common import *
import subprocess,tarfile,shutil
setup('prepare')
source=Path('/mnt/yehr_workspace/DrivoR');commit=subprocess.check_output(['git','-C',str(source),'rev-parse','origin/main'],text=True).strip();assert commit=='f02665403df799c1b4ddd8b0d34e073f0555c13a'
DR.mkdir(parents=True,exist_ok=True)
p=subprocess.Popen(['git','-C',str(source),'archive',commit],stdout=subprocess.PIPE)
with tarfile.open(fileobj=p.stdout,mode='r|') as tf:
 for member in tf:
  target=(DR/member.name).absolute();assert target.is_relative_to(DR)
  
  if member.issym():assert (target.parent/member.linkname).resolve().is_relative_to(DR.resolve()),member.name
  if member.islnk():assert (DR/member.linkname).resolve().is_relative_to(DR.resolve()),member.name
  tf.extract(member,DR)
assert p.wait()==0
copied=[]
for name in ['model_weight/drivor_Nav1_25epochs.pth']+[str(p.relative_to(source)) for p in (source/'weights/vit_small_patch14_reg4_dinov2.lvd142m').iterdir() if p.is_file()]:
 src=source/name;dst=DR/name;dst.parent.mkdir(parents=True,exist_ok=True);assert not dst.exists();shutil.copy2(src,dst);assert sha(src)==sha(dst);copied.append(dict(relative_path=name,source=ref(src),copy=ref(dst)))
files=[dict(relative_path=str(p.relative_to(DR)),sha256=sha(p),bytes=p.stat().st_size) for p in sorted(DR.rglob('*')) if p.is_file()]
atomic(ROOT/'manifests/OFFICIAL_COPY.json',dict(status='PASS_OFFICIAL_SOURCE_AND_ASSET_COPY',time=stamp(),source=str(source),official_commit=commit,private_HEAD_not_used=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip(),files=files,assets=copied,bytes=sum(f['bytes'] for f in files),source_git_tree=subprocess.check_output(['git','-C',str(source),'rev-parse',commit+'^{tree}'],text=True).strip(),private_results_not_copied=True),True)
print('OFFICIAL_COPY_PASS',commit,len(files),sum(f['bytes'] for f in files),flush=True)
