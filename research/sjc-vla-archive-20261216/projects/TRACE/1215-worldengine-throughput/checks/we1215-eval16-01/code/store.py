"""Atomic per-rollout archives. Only open trusted, locally produced pickles."""
import hashlib,json,pickle,zipfile,os
from pathlib import Path
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def atomic(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=1)+'\n')
    tmp.replace(p)
def observation(meta,images):
    return dict(timestamp=int(meta['timestamp']),images=images,K={c:meta['cams'][c]['cam_intrinsic'] for c in images},
        pose=meta['ego2global'],motion=meta['ego_dynamic_state'],command=meta['driving_command'])
def commit(path,proof,frames,images,windows,keep,cameras):
    tmp=path.with_suffix('.tmp')
    names={};n=0
    with zipfile.ZipFile(tmp,'w',allowZip64=True) as z:
        for i in sorted({j for k in keep for j in range(k,k+4)}):
            names[i]={}
            for c in cameras:
                buf=images[i][c]
                name=hashlib.sha256(buf).hexdigest()+'.jpg'
                if name not in z.NameToInfo:
                    z.writestr(name,buf);n+=len(buf)
                names[i][c]=name
        # Context contains all predecessor states for EC; no high-score pixels.
        context=dict(schema=1,run=proof,selected=keep,images=names,windows=windows)
        z.writestr('context.pkl',pickle.dumps(context,protocol=5),compress_type=zipfile.ZIP_DEFLATED,compresslevel=2)
    tmp.replace(path)
    return dict(bytes=path.stat().st_size,sha256=digest(path),jpeg_bytes=n,files=len(z.NameToInfo)-1,
                naive_bytes=sum(len(images[j][c]) for k in keep for j in range(k,k+4) for c in cameras))
def load(archive):
    with zipfile.ZipFile(archive) as z:
        obj=pickle.loads(z.read('context.pkl'))
        for i in obj['selected']:
            frames=[]
            for j,meta in enumerate(obj['windows'][i][:4],i):
                images={k:z.read(n) for k,n in obj['images'][j].items()}
                if any(hashlib.sha256(b).hexdigest()+'.jpg'!=obj['images'][j][k] for k,b in images.items()):raise ValueError('frame digest')
                frames.append(observation(meta,images))
            yield {'id':(obj['run']['token'],i),'history':frames,'prediction':obj['run']['plans'][i],
                   'metrics':obj['run']['scores'][i],'privileged':obj['windows'][i],'source':obj['run']['driver']}
