"""Public official scorer checkpoint, private task destination and digest check."""
from pathlib import Path
import json,urllib.request,hashlib,datetime,os
R=Path(__file__).resolve().parents[1]
def main():
    asset=json.loads((R/'resources/NATIVE_NAV2_OFFICIAL_ASSET.json').read_text());dest=R/'assets/official_nav2'/asset['name'];dest.parent.mkdir(parents=True,exist_ok=True);part=dest.with_suffix(dest.suffix+'.partial');assert not dest.exists() and not part.exists()
    req=urllib.request.Request(asset['browser_download_url'],headers={'User-Agent':'ReCogDrive-public-research-evaluation'})
    h=hashlib.sha256();n=0;nextlog=32<<20
    with urllib.request.urlopen(req,timeout=60) as source,part.open('xb') as out:
        while True:
            block=source.read(4<<20)
            if not block:break
            out.write(block);h.update(block);n+=len(block)
            if n>=nextlog:print('NAV2_PUBLIC_CHECKPOINT_BYTES',n,flush=True);nextlog+=32<<20
    assert n==asset['size'] and h.hexdigest()==asset['digest'].split(':')[1]
    os.rename(part,dest)
    receipt=R/'resources/OFFICIAL_NAV2_CHECKPOINT_V1.json';assert not receipt.exists();receipt.write_text(json.dumps(dict(status='PASS_OFFICIAL_NAV2_PUBLIC_RELEASE_BYTES_AND_DIGEST',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),weights=dict(path=str(dest),sha256=h.hexdigest(),bytes=n),official_asset=asset['browser_download_url'],release_asset_id=asset['id'],no_environment_or_shared_assets_modified=True),indent=2)+'\n');print('OFFICIAL_NAV2_CHECKPOINT_READY',dest,flush=True)
if __name__=='__main__':main()
