"""Minute cloud-status observer for explicitly authorized queued successors."""
from b13_common import *
import argparse


def main(a):
    sys.path.insert(0,str(B1/'code'))
    from cloud_api import request
    auth=read(a.authorization);assert a.job in auth['jobs']
    out=Path(a.output).resolve();assert out.is_relative_to(ROOT);out.mkdir(parents=True,exist_ok=True)
    previous=None;errors=0
    while True:
        try:
            raw=request('pai-dlc','2020-12-03','GetJob','GET','/api/v1/jobs/'+a.job)
            row={k:raw.get(k) for k in ['JobId','DisplayName','Status','ReasonCode','ReasonMessage','GmtRunningTime']}
            row.update(time=stamp(),pid=os.getpid(),authorization=ref(a.authorization));errors=0
            atomic(out/'CURRENT.json',row)
            if row['Status']!=previous:
                atomic(out/f'STATE_{time.time_ns()}.json',row,True)
                print('QUEUED_NODE_STATE',json.dumps(row,ensure_ascii=False),flush=True)
            if row['Status'] not in ['Queuing','Pending','Created']:
                row['event']='AUTHORIZED_NODE_LEFT_QUEUE_NEEDS_ADMISSION' if row['Status'] not in ['Stopped','Failed','Succeeded'] else 'AUTHORIZED_NODE_TERMINAL_BEFORE_ADMISSION'
                atomic(out/'EVENT.json',row)
                print('NODE_ADMISSION_EVENT',json.dumps(row,ensure_ascii=False),flush=True)
                return
            previous=row['Status']
        except Exception as error:
            errors+=1
            atomic(out/'QUERY_ERROR.json',dict(time=stamp(),job=a.job,error_type=type(error).__name__,consecutive=errors))
            if errors>=3:raise RuntimeError('Queued-node query failed three times; see private observer record') from None
        time.sleep(60)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);p.add_argument('--authorization',required=True);p.add_argument('--output',required=True);main(p.parse_args())
