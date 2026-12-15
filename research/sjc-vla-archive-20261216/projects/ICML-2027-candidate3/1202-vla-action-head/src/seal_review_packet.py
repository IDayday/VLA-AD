"""Freeze one anonymous combined PDF and record which content a private mock reviewer may consult."""
import argparse
import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path
import shutil
import re

ROOT=Path(__file__).resolve().parents[1]
PAPER=ROOT/'paper/replanning/build'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(label):
    if not re.fullmatch(r'[a-z][a-z0-9-]{1,48}',label):raise ValueError('Invalid attachment label')
    source=PAPER/'main.pdf';check=json.loads((PAPER/'selfcheck.json').read_text());fingerprint=sha(source)
    if check['status']!='PASS' or fingerprint!=check['pdf'] or check['anonymous_metadata']!='Anonymous Authors':
        raise ValueError('The self-check no longer refers to this anonymous PDF')
    evidence=ROOT/'reviews/ledger';evidence.mkdir(exist_ok=True,parents=True)
    folder=ROOT/'reviews/attachments'/label;folder.mkdir(exist_ok=True,parents=True)
    p=folder/'submission.pdf'
    if p.exists():
        if sha(p)!=fingerprint:raise ValueError('An issued review attachment is immutable')
    else:
        tmp=p.with_suffix('.pending');shutil.copyfile(source,tmp);tmp.replace(p);p.chmod(0o444)
    rec=evidence/(label+'.json')
    if not rec.exists():
        rec.write_text(json.dumps({'status':'ISSUED','utc':datetime.now(timezone.utc).isoformat(),'label':label,
            'pdf':fingerprint,'pages':check['pages'],'scope':'anonymous manuscript and appendix in the single PDF',
            'model':'gpt-6.2-astra','effort':'max','other_material_allowed':False,
            'selfcheck_at_issue':check},indent=2)+'\n')
    else:
        if json.loads(rec.read_text())['pdf']!=fingerprint:raise ValueError('Attachment ledger conflict')
    print(p,fingerprint)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('label');main(ap.parse_args().label)
