"""Estimate remaining walltime from completed job durations. Seed unobserved families with pilot times."""
from collections import Counter,defaultdict
from datetime import datetime,timezone,timedelta
import os,time,json,sys,statistics
from pathlib import Path
import numpy as np
KST=timezone(timedelta(hours=9))
def report(root):
    meta=json.loads((root/'manifest.json').read_text())
    status=json.loads((root/'status.json').read_text())
    counts=Counter(j[-1] for j in meta['jobs'])
    durations=defaultdict(list)
    for p in (root/'rows').glob('*.npz'):
        with np.load(p,allow_pickle=False) as w:
            x=json.loads(str(w['meta']))
        durations[x['job'][-1]].append(x['elapsed'])
    # Fallback from concurrent preflight divided by approximate concurrency.
    estimated=dict(matrix=570,controls=120,tolerance=245,norm=80,logged=36,repeat=330,time=180,factual=17)
    cost=0
    for k,n in counts.items():
        data=durations[k]
        if data:estimated[k]=statistics.mean(data)
        cost+=(n-len(data))*estimated[k]
    now=time.time()
    for gpu in meta['gpus']:
        p=root/f'worker{gpu}.json'
        if p.exists():
            w=json.loads(p.read_text())
            if w['state']=='running':
                cost-=min(max(0,now-w['started']),estimated[meta['jobs'][w['idx']][-1]])
    seconds=max(0,cost)/len(meta['gpus'])
    print(status['state'],{k:len(v) for k,v in durations.items()},'of',dict(counts))
    print('seconds per job', {k:round(v,1) for k,v in estimated.items()})
    print('start',datetime.fromtimestamp(meta['time'],KST).isoformat(timespec='seconds'))
    print('ETA',datetime.fromtimestamp(now+seconds,KST).isoformat(timespec='minutes'),'hours remaining',round(seconds/3600,2))
if __name__=='__main__':report(Path(sys.argv[1]))
