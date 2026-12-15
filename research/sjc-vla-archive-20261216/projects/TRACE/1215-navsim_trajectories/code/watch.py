"""Foreground wait with early return on artifact errors, stalled bytes or a requested milestone."""
from progress import report,receipts,time,sys,Path
timeout,n=int(sys.argv[1]),int(sys.argv[2])
start=last=time.time()
prev=None
while True:
    size,counts,complete=report()
    for p in ('logs/resume.log','logs/stage.log'):
        if any(s in Path(p).read_text() for s in ('Traceback','mismatch',' failed ')):
            print('Review',p);sys.exit(2)
    if prev!=size:prev=size;last=time.time()
    if time.time()-last>130 and counts['NAV']<16:print('No new bytes');sys.exit(3)
    if (receipts/'staged.json').exists() or complete>=n or time.time()-start>=timeout:break
    time.sleep(30)
