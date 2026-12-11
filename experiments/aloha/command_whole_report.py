"""One additional probe, chosen after viewing the first eight development results.

The first and last ten are reported separately. We retain this for
evaluation iff it beats the like-for-like raw cheap control on both
halves for pairwise agreement against the independent raw reference.
"""
import json,sys
from pathlib import Path
import numpy as np
from command_stats import read,aggregate,metric,compare,episode_summary,json_save

def report(root,mat,partial=False):
    sel=json.loads((root/'manifest.json').read_text())['selection']
    rows={}
    for p in sorted((root/'rows').glob('*.npz')):
        q=mat/'rows'/p.name
        if partial and not q.exists():continue
        x,m=read(p),read(q)
        assert x['meta']['job']==m['meta']['job'] and np.array_equal(x['actions'],m['actions'])
        ep,t=x['meta']['job'][:2]
        z=aggregate(x['raw:whole:radius'][...,None])
        plain=aggregate(m['values_raw'][:,:,0,0,:1])
        d={}
        for ref in ('raw','donor'):
            target=m['reference_'+ref].mean(0)
            metric(d,ref+'/whole',z,target)
            metric(d,ref+'/plain',plain,target)
            compare(d,ref+'/gain',ref+'/whole',ref+'/plain')
        rows[x['meta']['idx']]=(t,ep,d)
    assert rows and (partial or len(rows)==20)
    ret=dict(n=len(rows),partial=partial)
    for k,ix in [('explore',sel['explore']),('check',sel['check']),('all',range(20))]:
        a=[rows[i] for i in ix if i in rows]
        if a:ret[k]=episode_summary(a,200 if partial else 3000)
    ret['advance']=not partial and all(ret[k]['raw/gain/pair']['mean']>0 for k in ('explore','check'))
    return ret

if __name__=='__main__':
    root,mat=map(Path,sys.argv[1:3])
    partial='--partial' in sys.argv
    r=report(root,mat,partial)
    json_save(root/('partial.json' if partial else 'summary.json'),r)
    print(r['n'],r['advance'],r['all']['raw/gain/pair']['mean'])
