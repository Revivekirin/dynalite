"""Standalone development latency check, first five in the original calibration manifest."""
from pathlib import Path
import json,sys
import numpy as np
from command_stats import read,json_save
from command_full_report import timing
from command_campaign import check,digest

def report(root):
    target=root/'timing'
    conf=check(target)
    receipt=json.loads((target/'receipt.json').read_text())
    assert len(receipt['hashes'])==len(conf['jobs'])==5 and digest(target/'manifest.json')==receipt['manifest']
    records=[]
    for name,h in receipt['hashes'].items():
        p=target/'rows'/name
        assert digest(p)==h
        x=read(p)
        def align(k):
            jobs=json.loads((root/k/'manifest.json').read_text())['jobs']
            idx=jobs.index(x['meta']['job'][:5])
            return read(root/k/f'rows/{idx:04}.npz')
        m,r=align('matrix'),align('probe')
        assert m['meta']['job']==r['meta']['job']==x['meta']['job'][:5]
        ctrl={'probe_'+k:np.where(r[k]>.05,r[k],0) for k in conf['probes']}
        d=timing(x,m,ctrl)
        records.append(d)
    summary={k:{'median':float(np.median([a[k] for a in records])),'range':[float(f(a[k] for a in records)) for f in (min,max)]} for k in records[0]}
    assert all(s['range'][0]==1 for k,s in summary.items() if k.endswith('choice_parity'))
    json_save(target/'summary.json',dict(n=5,summary=summary))
    print({k:round(s['median'],2) for k,s in summary.items() if k.endswith('/seconds')})
if __name__=='__main__':report(Path(sys.argv[1]))
