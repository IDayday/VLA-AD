"""Retrieve the allowlisted CC0 reference photographs, keeping their attribution."""
from pathlib import Path
import argparse, json, re, html, subprocess, time
from urllib.parse import quote
from hashlib import sha256
from PIL import Image
from geometry import save_json

ROOT=Path(__file__).resolve().parents[1]/'inputs/extension-assets'


def fetch(url,path):
    if path.is_file():return path.read_bytes()
    temp=path.with_suffix(path.suffix+'.part')
    subprocess.run(['curl','--proto','=https','--proto-redir','=https','-fsSL','--max-time','25',
                    '--max-filesize','16000000','-A','WM-Synthesis/1.0 (research reference asset retrieval)',
                    url,'-o',str(temp)],check=True)
    temp.replace(path)
    return path.read_bytes()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--extra',action='store_true')
    parser.add_argument('--previews',action='store_true')
    args=parser.parse_args()
    prefix='extra-' if args.extra or args.previews else ''
    approved=[]
    for r in json.loads((ROOT/(prefix+'requested.json')).read_text()):
        key=r['id']
        if args.previews and key not in ('cc_extra_3','cc_extra_8','cc_extra_0'):continue
        name=quote(r['name'].replace(' ','_'),safe='(),')
        link='https://commons.wikimedia.org/wiki/File:'+name
        page=ROOT/'commons'/(key+'.html')
        try:
            info=html.unescape(fetch(link,page).decode())
            if not re.search(r'licensetpl_short[^>]*>\s*CC0',info) or 'creativecommons.org/publicdomain/zero/1.0/' not in info:
                print('NO_CC0',key,flush=True)
                continue
            m=re.search(r'fileinfotpl_aut.*?</td>\s*<td[^>]*>(.*?)</td>',info,re.S)
            author=' '.join(re.sub('<[^>]+>',' ',re.sub(r'<style[^>]*>.*?</style>','',m[1],flags=re.S)).split())
            url=re.search(r'fullImageLink[^>]+>\s*<a href="(https://upload.wikimedia.org/[^"?]+)',info)[1]
            if args.previews:
                url=re.search(r'fullImageLink[^>]+>\s*<a href="[^"]+"><img[^>]+?src="(https://thumb.wikimedia.org/[^"?]+)',info)[1]
            file=ROOT/'commons'/(key+('-preview' if args.previews else '')+'.jpg')
            raw=fetch(url,file)
            with Image.open(file) as img:
                w,h=img.size
                img.verify()
            approved.append(dict(id=key,author=author,license='CC0-1.0',name=r['name'],page=link,download=url,
                                  path=str(file),size=[w,h],sha256=sha256(raw).hexdigest()))
            save_json(ROOT/('previews.json' if args.previews else prefix+'commons.json'),approved)
            print('CC0',key,author[:70],w,h,flush=True)
        except (subprocess.CalledProcessError,LookupError,TypeError,OSError) as e:
            print('SKIP',key,type(e).__name__,flush=True)
        time.sleep(7 if args.previews else 3.5)


if __name__=='__main__':main()
