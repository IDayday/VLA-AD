"""Persistent per-proposal receipts; round number belongs to the individual scene."""
import argparse
from base import *
from batch_contract import exclusive

def submit(t,number,file):
    c=case(t)
    assert 1<=number<=49
    row=read(Path(file))
    assert row['token']==t and row['text'].strip()==row['text'] and row['text'] and '<' not in row['text']
    assert row.get('strategy') and row.get('evidence') and 'parent' in row
    raw=original(c)['assistant_text']; old=original(c)['reasoning']
    assert raw.endswith(old) and row['text']!=old
    full=raw[:-len(old)]+row['text']
    p=WORK3/'jobs'/t/f'{number:02d}'
    req={'token':t,'variant':str(number),'text':full,'proposal':row}
    with exclusive(p.parent/'.lock',wait=True):
        if (p/'request.json').exists():
            assert read(p/'request.json')==req,'Different proposal at this number'
        else:
            assert all(read(f)['text']!=full for f in p.parent.glob('*/request.json')),'Duplicate text'
            write(p/'request.json',req)
        if not (p/'decision.json').exists():
            old_marker=WORK3/'incoming'/f'{t}-{number:02d}.json'
            if not old_marker.exists():
                created=(p/'request.json').stat().st_mtime_ns
                marker=WORK3/'incoming'/f'z{created:020d}-{t}-{number:02d}.json'
                write(marker,str(p))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('token'); parser.add_argument('number',type=int);parser.add_argument('file')
    a=parser.parse_args();submit(a.token,a.number,a.file)
