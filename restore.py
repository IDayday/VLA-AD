"""Decrypt and authenticate the TRACE300 transfer. The key file stays outside this repository."""
import sys,io,hashlib,tarfile,tempfile,argparse,shutil
from pathlib import Path
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
root=Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('key',type=Path)
    ap.add_argument('--dest',type=Path,default=Path.cwd())
    a=ap.parse_args()
    dest=a.dest.resolve()
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'TRACE300').exists():sys.exit('TRACE300 already exists. Use --dest with a new directory.')
    key,manifest=a.key.read_text().split()
    cipher=AESGCM(bytes.fromhex(key))
    checks=(root/'SHA256SUMS').read_bytes()
    if hashlib.sha256(checks).hexdigest()!=manifest:sys.exit('Wrong transfer version or modified manifest')
    with tempfile.TemporaryDirectory(dir=dest) as d:
        for row in checks.decode('ascii').splitlines():
            h,name=row.split()
            blob=(root/name).read_bytes()
            if hashlib.sha256(blob).hexdigest()!=h:sys.exit('Corrupt file '+name)
            data=cipher.decrypt(blob[:12],blob[12:],name.encode())
            with tarfile.open(fileobj=io.BytesIO(data),mode='r:') as tf:
                for m in tf:
                    p=Path(m.name)
                    if not m.isfile() or p.parts[0]!='TRACE300' or '..' in p.parts:sys.exit('Unexpected archive member')
                    dst=d/p
                    dst.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
                    with dst.open('xb') as out,tf.extractfile(m) as inp:shutil.copyfileobj(inp,out)
                    dst.chmod(0o600)
        base=Path(d)/'TRACE300'
        count=len(list((base/'scenes').glob('*.pkl.gz')))
        if count!=300 or not (base/'trace300.py').is_file():sys.exit('Incomplete archive')
        base.chmod(0o700)
        base.rename(dest/'TRACE300')
    print('PASS 300 scenes restored to',dest/'TRACE300')
if __name__=='__main__':main()
