"""Admit proposal-screen batches fairly, preserving numerical receipts and formal replay order."""
from collections import Counter
from pathlib import Path
import os,re,time
from state import DATA,read,write,exclusive
SLOTS=[
 ('pooledmotion','pooled'),('phase','parentedit'),(),('cornerbeam','conflict'),
 ('pooled','rankresponse'),('blockvalidation',),(),('phase','parentedit'),
 ('guidednative','nativeaction','visual'),('context','idiom'),('pooledmotion','pooled'),()]
def arrival(p):
    numbers=[int(s) for s in re.findall(r'(?<!\d)\d{18,22}(?!\d)',p.name)]
    plausible=[n for n in numbers if 10**18<n<10**19]
    return plausible[0] if plausible else p.stat().st_mtime_ns
def main():
    statefile=DATA/'screen-admission.json'
    s=read(statefile) if statefile.exists() else {'serial':0,'ticketed':{},'by_family':{},'anchor':time.time_ns()-7*86400*10**9}
    while not (DATA/'target-reached').exists() and not (DATA/'end-screen-priority').exists():
        if (DATA/'rotate').exists():time.sleep(4);continue
        files={p.name:p for p in (DATA/'screen-incoming').glob('*.json') if not p.name.startswith('calibrate-')}
        s['ticketed']={n:v for n,v in s['ticketed'].items() if n in files}
        choices=[]
        for n,p in files.items():
            if n in s['ticketed']:continue
            try:choices.append((arrival(p),n.split('-')[0],n))
            except FileNotFoundError:continue
        choices.sort()
        while len(s['ticketed'])<10 and choices:
            want=SLOTS[s['serial']%len(SLOTS)]
            i=next((j for j,v in enumerate(choices) if v[1] in want),0)
            _,family,n=choices.pop(i);p=files[n];stamp=s['anchor']+s['serial']*10**6
            try:os.utime(p,ns=(p.stat().st_atime_ns,stamp))
            except FileNotFoundError:continue
            s['by_family'][family]=s['by_family'].get(family,0)+1
            s['ticketed'][n]=s['serial'];s['serial']+=1
        write(statefile,s);time.sleep(5)
if __name__=='__main__':
    with exclusive(DATA/'screen-priority.lock',wait=True):main()
